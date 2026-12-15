"""Content encryption for the ansible-runner transmit/worker/process result stream.

Stream encryption PoC: the worker's stdout is the job result channel. On
Kubernetes the worker is the pod entrypoint, so the container runtime captures
that channel verbatim as container logs and ships it to cluster log
aggregation -- and the results stream includes the ``starting`` status line
with the full credential environment, plus the returned artifacts archive.

This module adds an opt-in encryption layer for that channel:

- The transmit side generates an ephemeral X25519 keypair. The public key is
  staged in the private data dir (so it rides the zip to the worker). The
  private key stays in the caller's memory when the caller supplies one (the
  AWX wiring, where transmit and process run in one process); when the
  transmit side generates it (the standalone CLI), it is persisted to the
  controller-side private data dir only *after* the zip has been streamed.
- The worker, finding a staged public key, generates its own ephemeral keypair,
  derives a session key (X25519 + HKDF-SHA256), emits a ``stream_encryption``
  handshake line as its first output, and seals every subsequent byte of worker
  output into armored AEAD chunk lines (``{"enc": "<b64 ct||tag>"}``). The
  nonce is a per-stream counter and each chunk is bound to its position via
  the AEAD associated data, so reordering, dropping, duplicating or splicing
  sealed chunks fails authentication loudly.
- The processor recognizes the handshake, derives the same session key from the
  staged private key, and transparently decrypts, reconstructing the original
  byte stream -- existing status/event/artifact handling is untouched, and
  nothing about the data plane moves off stdout.

Version skew is safe by construction: an old worker ignores the staged key file
and emits no handshake (the processor falls back to plaintext); an old processor
silently drops handshake and ``unavailable`` marker lines (they carry no counter
or uuid, so ``Processor.event_callback`` discards them). The staged key file
doubles as feature negotiation in both directions: transmit only stages it when
it is prepared to decrypt the response. A worker that DOES emit a handshake of
a different protocol version fails loudly on both sides (mismatched versions
cannot decrypt each other's chunks) rather than corrupting the stream.

Chunk plaintext size is bounded so armored lines stay well under the 16 KiB
bound where CRI log runtimes begin splitting long lines, keeping the encrypted
stream at least as log-facility-friendly as the plaintext zip runs it replaces.
"""

import base64
import io
import json
import os

from ansible_runner.output import debug

HELLO_KEY = 'stream_encryption'
ALG = 'x25519-chacha20poly1305'
# v2: chunk wire format changed -- the per-chunk random nonce was replaced by
# a per-stream counter nonce plus position-bound AEAD associated data, so
# chunk reordering/replay is detected. Mismatched versions fail loudly on the
# handshake instead of corrupting each other's streams.
PROTOCOL_VERSION = 2

STREAM_INFO = b'ansible-runner/stream-encryption/v1'

PUBKEY_FILENAME = '.stream_pubkey'
PRIVKEY_FILENAME = '.stream_privkey'
ENV_ENABLE = 'ANSIBLE_RUNNER_STREAM_ENCRYPTION'

CHUNK_SIZE = 10 * 1024
NONCE_SIZE = 12

MARKER_UNAVAILABLE = 'unavailable'


class StreamCryptoError(Exception):
    """Raised when stream encryption cannot be established or a sealed chunk is invalid."""


def _b64e(data: bytes) -> str:
    return base64.b64encode(data).decode('ascii')


def _b64d(data: str) -> bytes:
    try:
        return base64.b64decode(data, validate=True)
    except (ValueError, TypeError) as exc:
        raise StreamCryptoError('invalid base64 in stream encryption payload') from exc


def stream_encryption_enabled(explicit=None) -> bool:
    """Stream encryption is opt-in: an explicit argument (the transmit-side kwarg)
    or the ANSIBLE_RUNNER_STREAM_ENCRYPTION environment variable enables it."""
    if explicit is not None:
        return bool(explicit)
    return os.environ.get(ENV_ENABLE, '').strip().lower() in ('1', 'true', 'yes', 'on')


def _import_crypto():
    try:
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.asymmetric.x25519 import (
            X25519PrivateKey,
            X25519PublicKey,
        )
        from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
        from cryptography.hazmat.primitives.kdf.hkdf import HKDF
    except ImportError as exc:  # pragma: no cover - depends on site packages
        raise StreamCryptoError(
            "The 'cryptography' package is required for stream encryption "
            '(pip install cryptography), or unset '
            f'{ENV_ENABLE} to run without stream encryption.'
        ) from exc
    return hashes, X25519PrivateKey, X25519PublicKey, ChaCha20Poly1305, HKDF


def generate_ephemeral_keypair():
    """Generate a fresh X25519 keypair, returned as (private_raw, public_raw)."""
    _, X25519PrivateKey, _, _, _ = _import_crypto()
    private_key = X25519PrivateKey.generate()
    return (
        private_key.private_bytes_raw(),
        private_key.public_key().public_bytes_raw(),
    )


def derive_session_key(private_key: bytes, peer_public_key: bytes, own_public_key: bytes,
                       info: bytes = STREAM_INFO) -> bytes:
    """Derive the 32-byte session key from an X25519 exchange plus HKDF-SHA256.

    The salt is derived from both public keys in canonical (sorted) order so
    that both sides compute the same value without knowing which role they
    play. ``info`` domain-separates this key from any other purpose the
    handshake is later used for (e.g. an identity key).
    """
    hashes, X25519PrivateKey, X25519PublicKey, _, HKDF = _import_crypto()

    shared_secret = X25519PrivateKey.from_private_bytes(private_key).exchange(
        X25519PublicKey.from_public_bytes(peer_public_key)
    )
    salt_hash = hashes.Hash(hashes.SHA256())
    for key in sorted((own_public_key, peer_public_key)):
        salt_hash.update(key)
    return HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=salt_hash.finalize(),
        info=info,
    ).derive(shared_secret)


def _public_from_private(private_key: bytes) -> bytes:
    _, X25519PrivateKey, _, _, _ = _import_crypto()
    return X25519PrivateKey.from_private_bytes(private_key).public_key().public_bytes_raw()


class ChunkCipher:
    """ChaCha20Poly1305 sealing of arbitrary plaintext chunks with strict
    per-stream sequencing.

    The nonce is a monotonically increasing counter (never repeated under a
    key, removing any collision risk) and each chunk is bound to its position
    via the AEAD associated data, so a chunk that is reordered, dropped,
    duplicated or spliced from another position fails authentication loudly
    instead of decrypting to valid plaintext. Chunk boundaries still do not
    need to align with message boundaries -- any split of the plaintext
    stream round-trips byte-exactly -- but the ORDER of chunks is enforced.

    The counter lives in this object: use one instance per stream (the fresh
    session keys make the counters independent anyway). A failed open does
    not advance the counter; there is no resynchronization by design.
    """

    def __init__(self, key: bytes):
        _, _, _, ChaCha20Poly1305, _ = _import_crypto()
        if len(key) != 32:
            raise StreamCryptoError('session key must be 32 bytes')
        self._aead = ChaCha20Poly1305(key)
        self._counter = 0

    def _nonce(self) -> bytes:
        return self._counter.to_bytes(NONCE_SIZE, 'big')

    def _sequence_aad(self) -> bytes:
        # Free: associated data is authenticated but not transmitted. Binds
        # the chunk's position to its ciphertext (belt to the nonce's
        # suspenders) and domain-separates the AEAD from any other use of
        # the session key.
        return STREAM_INFO + self._counter.to_bytes(8, 'big')

    def seal_chunk(self, plaintext: bytes) -> bytes:
        blob = self._aead.encrypt(self._nonce(), plaintext, self._sequence_aad())
        self._counter += 1
        return blob

    def open_chunk(self, blob: bytes) -> bytes:
        tag_size = 16
        if len(blob) < tag_size:
            raise StreamCryptoError('sealed chunk is too short')
        try:
            plaintext = self._aead.decrypt(self._nonce(), blob, self._sequence_aad())
        except Exception as exc:
            # Never include chunk content in errors; it may hold secrets.
            raise StreamCryptoError(
                'sealed chunk failed authentication (tampering, stream desynchronization, or wrong key)'
            ) from exc
        self._counter += 1
        return plaintext


def write_key_file(path: str, key_bytes: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, 'w', encoding='ascii') as f:
        f.write(_b64e(key_bytes) + '\n')


def read_key_file(path: str):
    try:
        with open(path, encoding='ascii') as f:
            return _b64d(f.read().strip())
    except FileNotFoundError:
        return None


def stage_transmit_keys(private_data_dir: str, private_key: bytes | None = None) -> bytes:
    """Transmit-side setup: stage the ephemeral public key in the private data
    dir (it is public, and rides the zip to the worker). Return the private
    half.

    With ``private_key=None`` a fresh keypair is generated and the caller owns
    persistence: :func:`store_transmit_private_key` after the zip has been
    streamed. That is the cross-process stage handoff for the standalone
    ``transmit | worker | process`` CLI, where the private data dir is the only
    channel between the transmit and process stages.

    With ``private_key`` supplied by the caller (the AWX wiring, where both
    stages run in one process), the private half stays in the caller's memory
    and nothing is ever persisted to disk.

    Any stale private key from a previous attempt is removed first so a
    re-transmit can never zip it up."""
    if private_key is None:
        private_key, public_key = generate_ephemeral_keypair()
    else:
        if len(private_key) != 32:
            raise StreamCryptoError('provided stream-encryption private key has wrong length')
        public_key = _public_from_private(private_key)
    priv_path = os.path.join(private_data_dir, PRIVKEY_FILENAME)
    if os.path.exists(priv_path):
        os.remove(priv_path)
    write_key_file(os.path.join(private_data_dir, PUBKEY_FILENAME), public_key)
    return private_key


def store_transmit_private_key(private_data_dir: str, private_key: bytes) -> None:
    """Persist the ephemeral private key on the controller side only, for the
    processor stage (and job adoption) to use. Never stage this before the zip
    is streamed: utils.streaming.stream_dir also refuses to pack it."""
    write_key_file(os.path.join(private_data_dir, PRIVKEY_FILENAME), private_key)


def load_staged_public_key(private_data_dir: str):
    """Worker side: fetch the controller public key staged by transmit, if any."""
    return read_key_file(os.path.join(private_data_dir, PUBKEY_FILENAME))


def load_transmit_private_key(private_data_dir: str):
    """Processor side: fetch the controller private key persisted by transmit, if any."""
    return read_key_file(os.path.join(private_data_dir, PRIVKEY_FILENAME))


def build_worker_cipher(controller_public_key: bytes):
    """Worker-side handshake: given the staged controller public key, generate
    an ephemeral keypair and derive the session key. Returns the handshake
    line (a plain dict) and the cipher for the response stream."""
    if not controller_public_key or len(controller_public_key) != 32:
        raise StreamCryptoError('staged controller key has wrong length')
    private_key, own_public_key = generate_ephemeral_keypair()
    session_key = derive_session_key(private_key, controller_public_key, own_public_key)
    handshake = {
        'v': PROTOCOL_VERSION,
        'alg': ALG,
        'epubkey': _b64e(own_public_key),
    }
    return handshake, ChunkCipher(session_key)


def cipher_from_handshake(private_key: bytes, handshake: dict) -> ChunkCipher:
    """Processor-side handshake: verify the worker's handshake line and derive
    the same session key using the staged controller private key."""
    if not isinstance(handshake, dict):
        raise StreamCryptoError('malformed stream encryption handshake')
    if handshake.get('v') != PROTOCOL_VERSION or handshake.get('alg') != ALG:
        raise StreamCryptoError('unsupported stream encryption handshake')
    if 'epubkey' not in handshake:
        raise StreamCryptoError('stream encryption handshake missing worker key')
    worker_public_key = _b64d(handshake['epubkey'])
    if len(worker_public_key) != 32:
        raise StreamCryptoError('worker public key has wrong length')
    own_public_key = _public_from_private(private_key)
    session_key = derive_session_key(private_key, worker_public_key, own_public_key)
    return ChunkCipher(session_key)


def build_unavailable_marker(reason: str) -> dict:
    """A worker that cannot (or was not asked to) encrypt emits this marker as
    its first output line so capable processors can log why; old processors
    silently discard it (no counter/uuid keys)."""
    return {
        'v': PROTOCOL_VERSION,
        'status': MARKER_UNAVAILABLE,
        'reason': reason,
    }


class EncryptingWriter:
    """Write-side wrapper that seals the worker result stream into armored
    AEAD chunk lines. Chunk boundaries are incidental -- the decrypting reader
    reconstructs the original byte stream exactly, so the framing the existing
    protocol already relies on (newline-delimited JSON plus raw base64 zip
    runs) passes through unchanged beneath the encryption. Chunk ORDER is
    enforced: the cipher's per-stream sequencing makes any reorder, drop or
    duplication of sealed chunks fail loudly on the reading side.

    Presents a sufficient file-like surface for utils.streaming.Base64IO and
    stream_dir (which checks ``stream.name`` -- kept distinctly away from
    ``<stdout>`` so zip runs can never bypass the cipher via sys.stdout).
    """

    name = 'ansible-runner-encrypted-stream'
    closed = False

    def __init__(self, underlying, cipher: ChunkCipher, chunk_size: int = CHUNK_SIZE):
        self._underlying = underlying
        self._cipher = cipher
        self._chunk_size = chunk_size
        self._buffer = bytearray()

    def readable(self) -> bool:
        return False

    def writable(self) -> bool:
        return True

    def read(self, size=-1):  # pragma: no cover -attr surface only
        raise io.UnsupportedOperation('EncryptingWriter is write-only')

    def write(self, data) -> int:
        if isinstance(data, str):
            data = data.encode('utf-8')
        if not data:
            return 0
        self._buffer.extend(data)
        while len(self._buffer) >= self._chunk_size:
            self._seal(max(self._chunk_size, 0))
        return len(data)

    def _seal(self, size: int) -> None:
        chunk = bytes(self._buffer[:size])
        del self._buffer[:size]
        sealed = self._cipher.seal_chunk(chunk)
        armored = json.dumps({'enc': _b64e(sealed)}).encode('utf-8')
        self._underlying.write(armored)
        self._underlying.write(b'\n')

    def flush(self) -> None:
        if self._buffer:
            self._seal(len(self._buffer))
        self._underlying.flush()

    def close(self) -> None:
        # Like Base64IO, do not close the wrapped stream: the worker stream
        # continues past stream_dir() and this object's own lifetime.
        self.flush()


class DecryptingReader:
    """Read-side counterpart of EncryptingWriter: decrypts armored chunk lines
    and serves the original byte stream back through read()/readline(), the
    exact surface the processor loop, Base64IO and unstream_dir already use.
    """

    name = 'ansible-runner-encrypted-stream'
    closed = False

    def __init__(self, underlying, cipher: ChunkCipher):
        self._underlying = underlying
        self._cipher = cipher
        self._plain = bytearray()
        self._eof = False

    def readable(self) -> bool:
        return True

    def writable(self) -> bool:
        return False

    def write(self, data):  # pragma: no cover - attr surface only
        raise io.UnsupportedOperation('DecryptingReader is read-only')

    def flush(self) -> None:  # pragma: no cover - attr surface only
        pass

    def close(self) -> None:  # pragma: no cover - attr surface only
        self.closed = True

    def _fill(self) -> bool:
        line = self._underlying.readline()
        if not line:
            self._eof = True
            return False
        try:
            data = json.loads(line)
        except (json.decoder.JSONDecodeError, UnicodeDecodeError) as exc:
            raise StreamCryptoError('malformed armored chunk line in encrypted stream') from exc
        if not isinstance(data, dict) or 'enc' not in data:
            raise StreamCryptoError('expected an armored chunk line in the encrypted stream')
        self._plain.extend(self._cipher.open_chunk(_b64d(data['enc'])))
        return True

    def read(self, size=-1) -> bytes:
        if size is None or size < 0:
            while self._fill():
                pass
            out = bytes(self._plain)
            self._plain.clear()
            return out
        if size == 0:
            return b''
        while len(self._plain) < size and not self._eof:
            self._fill()
        out = bytes(self._plain[:size])
        del self._plain[:size]
        return out

    def readline(self) -> bytes:
        while b'\n' not in self._plain and not self._eof:
            self._fill()
        index = self._plain.find(b'\n')
        if index == -1:
            out = bytes(self._plain)
            self._plain.clear()
        else:
            out = bytes(self._plain[:index + 1])
            del self._plain[:index + 1]
        return out


def negotiate_worker_stream(private_data_dir: str):
    """Worker entry point: decide whether this run will encrypt its result
    stream. Returns (handshake_line_or_marker, cipher_or_None). Any problem
    on the worker side (unreadable or malformed staged key, missing crypto
    backend) degrades to an 'unavailable' marker plus a plaintext stream --
    the worker never fails a job over encryption setup."""
    try:
        controller_public_key = load_staged_public_key(private_data_dir)
        if controller_public_key is None:
            marker = build_unavailable_marker('transmit side staged no controller key')
            debug('stream encryption unavailable: no controller key staged by transmit')
            return marker, None
        handshake, cipher = build_worker_cipher(controller_public_key)
        return handshake, cipher
    except StreamCryptoError as exc:
        marker = build_unavailable_marker(f'worker-side handshake failed: {exc}')
        debug(f'stream encryption unavailable: {exc}')
        return marker, None
