"""Unit tests for the stream-encryption wrappers (stream_crypto)."""

import base64
import io
import os
import random
import stat

import pytest

from ansible_runner import stream_crypto as sc
from ansible_runner.stream_crypto import (
    DecryptingReader,
    EncryptingWriter,
    StreamCryptoError,
)
from ansible_runner.utils.base64io import Base64IO


@pytest.fixture
def pair():
    """A matched (encryptor-side cipher, decryptor-side cipher) over a fresh
    ephemeral keypair, exercising the full handshake derivation."""
    private_key, public_key = sc.generate_ephemeral_keypair()
    hello, worker_cipher = sc.build_worker_cipher(public_key)
    processor_cipher = sc.cipher_from_handshake(private_key, hello)
    return worker_cipher, processor_cipher


def _roundtrip(chunks, pair):
    worker_cipher, processor_cipher = pair
    wire = io.BytesIO()
    writer = EncryptingWriter(wire, worker_cipher)
    for chunk in chunks:
        writer.write(chunk)
    writer.flush()
    wire.seek(0)
    return DecryptingReader(wire, processor_cipher), wire


def test_roundtrip_random_writes(pair):
    random.seed(0x5EED)
    expected = b''
    chunks = []
    for _ in range(200):
        size = random.choice([0, 1, 7, 100, 999, 1024, 5000, 20000])
        data = os.urandom(size)
        chunks.append(data)
        expected += data
    reader, wire = _roundtrip(chunks, pair)

    # nothing readable on the wire, and every armored line is bounded
    for line in wire.getvalue().splitlines():
        assert set(__import__('json').loads(line)) == {'enc'}
        assert len(line) < 16384  # stays under the CRI 16KiB line-split bound

    assert reader.read() == expected


def test_roundtrip_string_writes(pair):
    reader, _ = _roundtrip([b'{"status": ', '"starting"}', b'\n'], pair)
    assert reader.readline() == b'{"status": "starting"}\n'


def test_readline_and_read_interleave(pair):
    payload = b'\n'.join(json_line(i) for i in range(50)) + b'\nLastRunWithoutNewline'
    reader, _ = _roundtrip([payload[i:i + 333] for i in range(0, len(payload), 333)], pair)
    for i in range(50):
        assert reader.readline() == json_line(i) + b'\n'
    assert reader.read(5) == b'LastR'
    assert reader.read() == b'unWithoutNewline'
    assert reader.read() == b''


def json_line(i):
    import json
    return json.dumps({'counter': i, 'stdout': 'x' * (i % 97)}).encode()


def test_zip_run_reconstruction_through_base64io(pair):
    """The acid test: a newline-less base64 zip run in the middle of the stream
    must round-trip byte-exactly through the unstream_dir read pattern."""
    zip_bytes = os.urandom(120_000)  # stand-in for a deflated zip, incompressible
    encoded = base64.b64encode(zip_bytes)
    header = b'{"zipfile": %d}\n' % len(zip_bytes)
    # NB: the real protocol has NO separator after the base64 run -- the next
    # JSON line starts immediately, since unstream consumes exactly b64len
    trailer = b'{"status": "successful", "runner_ident": "x"}\n{"eof": true}\n'

    reader, _ = _roundtrip([header, encoded, trailer], pair)

    assert reader.readline() == header

    decoded = io.BytesIO()
    with Base64IO(reader) as source:
        remaining = len(zip_bytes)
        while remaining > 0:
            data = source.read(min(1024 * 1000, remaining))
            assert data, 'stream ended early'
            decoded.write(data)
            remaining -= len(data)
    assert decoded.getvalue() == zip_bytes

    # and the stream continues normally after the zip run
    assert reader.readline() == b'{"status": "successful", "runner_ident": "x"}\n'
    assert reader.readline() == b'{"eof": true}\n'
    assert reader.readline() == b''


def test_short_read_returns_fewer_bytes(pair):
    reader, _ = _roundtrip([b'abcdef'], pair)
    assert reader.read(100) == b'abcdef'
    assert reader.read(10) == b''


def test_tampered_chunk_fails_closed(pair):
    worker_cipher, processor_cipher = pair
    wire = io.BytesIO()
    writer = EncryptingWriter(wire, worker_cipher)
    writer.write(b'{"status": "successful"}\n')
    writer.flush()
    raw = bytearray(wire.getvalue())
    # flip a bit inside the base64 body of the armored chunk
    index = raw.index(b'"enc": "') + len(b'"enc": "') + 10
    raw[index] = raw[index] ^ 0x01

    wire = io.BytesIO(bytes(raw))
    reader = DecryptingReader(wire, processor_cipher)
    with pytest.raises(StreamCryptoError):
        reader.readline()


def test_chunk_reorder_replay_and_splice_fail_closed(pair):
    """The whole point of the counter nonce + position-bound AAD: chunks are
    bound to their position in the stream, so reordering, replaying or
    splicing them fails authentication instead of decrypting."""
    worker_cipher, processor_cipher = pair
    sealed = [worker_cipher.seal_chunk(f'chunk-{i}'.encode()) for i in range(4)]

    # in order: all good
    assert processor_cipher.open_chunk(sealed[0]) == b'chunk-0'
    assert processor_cipher.open_chunk(sealed[1]) == b'chunk-1'

    # replay: sealed[1] again at position 2
    with pytest.raises(StreamCryptoError):
        processor_cipher.open_chunk(sealed[1])

    # a failed open does not advance the counter: the correct next chunk
    # still decrypts
    assert processor_cipher.open_chunk(sealed[2]) == b'chunk-2'

    # splice from the past (position 0 at position 3)
    with pytest.raises(StreamCryptoError):
        processor_cipher.open_chunk(sealed[0])

    # and the real position-3 chunk still works
    assert processor_cipher.open_chunk(sealed[3]) == b'chunk-3'


def test_chunk_drop_fails_closed(pair):
    worker_cipher, processor_cipher = pair
    sealed = [worker_cipher.seal_chunk(f'chunk-{i}'.encode()) for i in range(3)]

    assert processor_cipher.open_chunk(sealed[0]) == b'chunk-0'
    # sealed[1] dropped on the wire; sealed[2] arrives at position 1
    with pytest.raises(StreamCryptoError):
        processor_cipher.open_chunk(sealed[2])


def test_reordering_fails_at_reader_level(pair):
    """End to end through the framing layer: swapping two armored lines in
    the wire bytes makes the reader fail loudly on the first out-of-order
    chunk."""
    worker_cipher, processor_cipher = pair
    wire = io.BytesIO()
    writer = EncryptingWriter(wire, worker_cipher)
    writer.write(b'first line\n')
    writer.flush()  # force a chunk boundary
    writer.write(b'second line\n')
    writer.flush()
    lines = [line for line in wire.getvalue().splitlines(True) if line.strip()]
    assert len(lines) == 2

    swapped = io.BytesIO(lines[1] + lines[0])
    reader = DecryptingReader(swapped, processor_cipher)
    with pytest.raises(StreamCryptoError):
        reader.readline()


def test_equal_plaintext_chunks_have_distinct_ciphertext(pair):
    worker_cipher, _ = pair
    a = worker_cipher.seal_chunk(b'same plaintext')
    b = worker_cipher.seal_chunk(b'same plaintext')
    assert a != b, 'counter nonce must make each chunk unique'


def test_truncated_stream_short_read(pair):
    reader, _ = _roundtrip([b'{"status": "running"}\n'], pair)
    assert reader.readline() == b'{"status": "running"}\n'
    # EOF with nothing left: reactor treats as stream end, no exception
    assert reader.readline() == b''


def test_open_chunk_rejects_garbage():
    with pytest.raises(StreamCryptoError):
        sc.ChunkCipher(os.urandom(32)).open_chunk(b'tiny')
    with pytest.raises(StreamCryptoError):
        sc.ChunkCipher(os.urandom(16))  # wrong key length


def test_handshake_rejects_bad_values():
    private_key, public_key = sc.generate_ephemeral_keypair()
    hello, _ = sc.build_worker_cipher(public_key)
    with pytest.raises(StreamCryptoError):
        sc.cipher_from_handshake(private_key, {**hello, 'alg': 'rot13'})
    with pytest.raises(StreamCryptoError):
        # v1 is the pre-sequencing chunk format -- old and new refuse each
        # other's handshakes loudly rather than corrupting streams
        sc.cipher_from_handshake(private_key, {**hello, 'v': 1})
    with pytest.raises(StreamCryptoError):
        sc.cipher_from_handshake(private_key, {**hello, 'v': 3})
    with pytest.raises(StreamCryptoError):
        sc.cipher_from_handshake(private_key, {**hello, 'epubkey': '!!!notbase64!!!'})
    with pytest.raises(StreamCryptoError):
        sc.cipher_from_handshake(private_key, {**hello, 'epubkey': base64.b64encode(b'short').decode()})
    with pytest.raises(StreamCryptoError):
        sc.build_worker_cipher(b'short')


def test_transmit_key_hygiene(tmp_path):
    # a stale private key from a previous attempt must never ride the zip
    (tmp_path / sc.PRIVKEY_FILENAME).write_text('stale')

    private_key = sc.stage_transmit_keys(str(tmp_path))

    assert (tmp_path / sc.PUBKEY_FILENAME).exists()
    assert not (tmp_path / sc.PRIVKEY_FILENAME).exists(), 'stale private key must be removed before staging'
    assert stat.S_IMODE((tmp_path / sc.PUBKEY_FILENAME).stat().st_mode) == 0o600

    sc.store_transmit_private_key(str(tmp_path), private_key)
    assert stat.S_IMODE((tmp_path / sc.PRIVKEY_FILENAME).stat().st_mode) == 0o600
    assert sc.load_transmit_private_key(str(tmp_path)) == private_key


def test_stage_transmit_keys_with_provided_key(tmp_path):
    # the AWX wiring supplies its own key: only the public half is staged,
    # the private half never touches disk, and a stale file cannot survive
    (tmp_path / sc.PRIVKEY_FILENAME).write_text('stale')

    private_key, public_key = sc.generate_ephemeral_keypair()
    returned = sc.stage_transmit_keys(str(tmp_path), private_key)

    assert returned == private_key
    assert not (tmp_path / sc.PRIVKEY_FILENAME).exists(), 'provided key must never be persisted'
    assert sc.read_key_file(os.path.join(str(tmp_path), sc.PUBKEY_FILENAME)) == public_key
    with pytest.raises(sc.StreamCryptoError):
        sc.stage_transmit_keys(str(tmp_path), b'short')


def test_enabled_gating(monkeypatch):
    monkeypatch.delenv(sc.ENV_ENABLE, raising=False)
    assert not sc.stream_encryption_enabled()
    assert not sc.stream_encryption_enabled(False)
    assert sc.stream_encryption_enabled(True)
    monkeypatch.setenv(sc.ENV_ENABLE, '1')
    assert sc.stream_encryption_enabled()
    monkeypatch.setenv(sc.ENV_ENABLE, 'false')
    assert not sc.stream_encryption_enabled()


def test_unavailable_marker_is_old_streamer_safe():
    marker = sc.build_unavailable_marker('unit test')
    # old processors dispatch unknown JSON lines to event_callback, which
    # drops anything without counter/uuid
    assert 'counter' not in marker
    assert 'uuid' not in marker
    assert marker['v'] == sc.PROTOCOL_VERSION
    assert marker['status'] == 'unavailable'


def test_writer_name_is_not_stdout(pair):
    """stream_dir redirects to sys.stdout.buffer when stream.name == '<stdout>';
    the encrypting writer must never be mistaken for it."""
    worker_cipher, _ = pair
    writer = EncryptingWriter(io.BytesIO(), worker_cipher)
    assert writer.name != '<stdout>'


def test_writer_close_does_not_close_underlying(pair):
    worker_cipher, _ = pair
    underlying = io.BytesIO()
    underlying.name = 'x'
    writer = EncryptingWriter(underlying, worker_cipher)
    writer.write(b'data')
    writer.close()
    assert not underlying.closed
    # buffered plaintext got sealed on close
    assert b'enc' in underlying.getvalue()


def test_reader_through_base64io_write_side_guard(pair):
    """Base64IO requires read/write/close/closed/flush attrs on both sides."""
    worker_cipher, _ = pair
    for obj in (EncryptingWriter(io.BytesIO(), worker_cipher),
                DecryptingReader(io.BytesIO(b''), worker_cipher)):
        for attr in ('read', 'write', 'close', 'closed', 'flush'):
            assert hasattr(obj, attr), attr
