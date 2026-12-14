"""End-to-end encryption of the worker result stream.

Proves, over the same in-process buffer pattern the existing streaming tests
use, that:

- transmit stages an ephemeral public key that rides the zip, and keeps the
  private key on the controller side (never in the transmitted zip)
- the worker emits a handshake line and seals its ENTIRE result stream --
  the 'starting' status env dump (the credential leak class that motivates
  this PoC), events, keepalives, the artifacts zip and the eof marker
- the processor transparently decrypts, reconstructing byte-exact status/
  event/artifact data (including the env keys downstream consumers rely on)
- version-skew fallbacks behave: no staged key -> 'unavailable' marker +
  plaintext stream; old worker with no handshake -> plaintext processing
- tampering and missing controller keys fail loudly instead of silently
  dropping data
"""

import base64
import io
import json
import os
import zipfile

import pytest

from ansible_runner import stream_crypto
from ansible_runner.streaming import Processor, Transmitter, Worker


CANARY = 'CANARY_SECRET_encpoc_7f3d9c'


def _first_line(raw: bytes) -> bytes:
    for line in raw.splitlines():
        if not line.strip():
            continue
        if b'"event": "keepalive"' in line:
            continue  # keepalives can race ahead of the handshake
        return line
    raise AssertionError('worker produced no output')


def _extract_payload_zip(payload: bytes) -> bytes:
    """Pull the base64 zip run out of a transmit payload."""
    offset = 0
    for line in payload.split(b'\n'):
        if not line:
            offset += len(line) + 1
            continue
        data = json.loads(line)
        if 'zipfile' in data:
            size = data['zipfile']
            b64len = ((size + 2) // 3) * 4
            offset += len(line) + 1
            blob = payload[offset:offset + b64len]
            assert len(blob) == b64len, 'payload zip run truncated'
            return base64.b64decode(blob)
        offset += len(line) + 1
    raise AssertionError('no zipfile in transmit payload')


class TestEncryptedStreaming:
    @pytest.fixture
    def job_kwargs(self):
        return {'playbook': 'debug.yml', 'envvars': {'CANARY_PASSWORD': CANARY}}

    @staticmethod
    def _buffer(name):
        buf = io.BytesIO()
        buf.name = name  # stream_dir touches stream.name; never let it read <stdout>
        return buf

    def _transmit(self, transmit_dir, job_kwargs, encrypt=True):
        buf = self._buffer('payload')
        transmitter = Transmitter(
            _output=buf, private_data_dir=str(transmit_dir),
            stream_encryption=encrypt, **job_kwargs,
        )
        status, rc = transmitter.run()
        assert rc in (None, 0)
        assert status == 'unstarted'
        return buf

    def _worker(self, payload_buf, worker_dir, **kwargs):
        payload_buf.seek(0)
        results = self._buffer('results')
        worker = Worker(_input=payload_buf, _output=results, private_data_dir=str(worker_dir), **kwargs)
        assert worker.run() == ('successful', 0)
        return results

    def _process(self, results_buf, private_data_dir, artifact_dir, statuses):
        results_buf.seek(0)
        processor = Processor(
            _input=results_buf, private_data_dir=str(private_data_dir),
            artifact_dir=str(artifact_dir),
            status_handler=lambda d, runner_config=None: statuses.append(d),
        )
        return processor.run()

    def test_controller_key_in_memory_never_touches_disk(self, tmp_path, project_fixtures):
        """The AWX wiring hands the controller's ephemeral private key from the
        transmit stage to the process stage in memory: the private data dir
        must never contain .stream_privkey, and the process stage (given a
        fresh directory) must decrypt from the kwarg alone."""
        transmit_dir = project_fixtures / 'debug'
        worker_dir = tmp_path / 'for_worker'
        worker_dir.mkdir()
        process_dir = tmp_path / 'for_process'
        process_dir.mkdir()

        private_key, _ = stream_crypto.generate_ephemeral_keypair()

        payload = io.BytesIO()
        payload.name = 'payload'
        Transmitter(_output=payload, private_data_dir=str(transmit_dir),
                    playbook='debug.yml', stream_encryption_private_key=private_key).run()

        assert (transmit_dir / stream_crypto.PUBKEY_FILENAME).exists()
        assert not (transmit_dir / stream_crypto.PRIVKEY_FILENAME).exists()

        payload.seek(0)
        results = io.BytesIO()
        results.name = 'results'
        Worker(_input=payload, _output=results, private_data_dir=str(worker_dir)).run()

        raw = results.getvalue()
        assert b'"status": "starting"' not in raw
        assert 'stream_encryption' in json.loads(_first_line(raw))

        # process stage: fresh dir (no key file anywhere) + the in-memory key
        results.seek(0)
        statuses = []
        Processor(_input=results, private_data_dir=str(process_dir),
                  artifact_dir=str(process_dir), quiet=True,
                  stream_encryption_private_key=private_key,
                  status_handler=lambda d, runner_config=None: statuses.append(d)).run()

        assert statuses[0]['status'] == 'starting'
        assert 'ansible-playbook' in statuses[0]['command']

    def test_full_stack_encrypted(self, tmp_path, project_fixtures, job_kwargs):
        transmit_dir = project_fixtures / 'debug'
        worker_dir = tmp_path / 'for_worker'
        worker_dir.mkdir()
        process_dir = tmp_path / 'for_process'
        process_dir.mkdir()

        payload_buf = self._transmit(transmit_dir, job_kwargs)

        # controller-side staging: public key present and zipped to the worker;
        # private key held back on the controller
        assert (transmit_dir / stream_crypto.PUBKEY_FILENAME).exists()
        assert (transmit_dir / stream_crypto.PRIVKEY_FILENAME).exists()
        payload = payload_buf.getvalue()
        zf = zipfile.ZipFile(io.BytesIO(_extract_payload_zip(payload)))
        assert stream_crypto.PUBKEY_FILENAME in zf.namelist()
        assert stream_crypto.PRIVKEY_FILENAME not in zf.namelist()

        results_buf = self._worker(payload_buf, worker_dir)

        raw = results_buf.getvalue()
        handshake = json.loads(_first_line(raw))[stream_crypto.HELLO_KEY]
        assert handshake['v'] == stream_crypto.PROTOCOL_VERSION
        assert handshake['alg'] == stream_crypto.ALG
        assert 'epubkey' in handshake

        # THE LEAK IS CLOSED: nothing readable on the wire, not the env dump,
        # not events with playbook output, not even the eof marker
        assert CANARY.encode() not in raw
        assert b'"status": "starting"' not in raw
        assert b'Hello world!' not in raw
        assert b'"eof": true' not in raw
        # every line after the handshake is an armored chunk, keepalives included
        lines = [line for line in raw.splitlines() if line]
        first = _first_line(raw)
        handshake_index = lines.index(first)
        for line in lines[handshake_index + 1:]:
            assert set(json.loads(line)) == {'enc'}, line

        # processor: same controller private data dir transmit used (that is
        # where the ephemeral private key lives; also matches the AWX flow)
        statuses = []
        pstatus, prc = self._process(results_buf, transmit_dir, process_dir, statuses)
        assert pstatus == 'successful'
        assert [s['status'] for s in statuses] == ['starting', 'running', 'successful']

        starting = statuses[0]
        # byte-exact reconstruction: the env dump (with the leak canary) still
        # reaches the controller, along with the command downstream consumers use
        assert starting['env']['CANARY_PASSWORD'] == CANARY
        assert 'ansible-playbook' in starting['command']

        # artifacts survived the encrypted channel untouched
        assert (process_dir / 'rc').read_text() == '0'
        event_files = list((process_dir / 'job_events').glob('*.json'))
        assert event_files
        combined = '\n'.join(
            json.loads(f.read_text()).get('stdout', '') for f in event_files
        )
        assert 'Hello world!' in combined

    @pytest.mark.timeout(90)
    def test_encrypted_keepalive_spam(self, tmp_path, project_fixtures):
        """Keepalives racing the handshake and interleaving with sealed chunks
        must never corrupt the stream or leak in the clear."""
        transmit_dir = project_fixtures / 'sleep'
        worker_dir = tmp_path / 'for_worker'
        worker_dir.mkdir()
        process_dir = tmp_path / 'for_process'
        process_dir.mkdir()

        payload_buf = self._transmit(
            transmit_dir, {'playbook': 'sleep.yml', 'extravars': {'sleep_interval': 1}},
        )
        results_buf = self._worker(payload_buf, worker_dir, keepalive_seconds=0.05)

        raw = results_buf.getvalue()
        first = _first_line(raw)
        assert stream_crypto.HELLO_KEY in json.loads(first)
        # no plaintext keepalives anywhere in the sealed stream
        assert b'"event": "keepalive"' not in raw
        for line in raw.splitlines():
            if not line or line == first:
                continue
            assert set(json.loads(line)) == {'enc'}, line

        statuses = []
        pstatus, _ = self._process(results_buf, transmit_dir, process_dir, statuses)
        assert pstatus == 'successful'
        event_files = list((process_dir / 'job_events').glob('*.json'))
        combined = '\n'.join(
            json.loads(f.read_text()).get('stdout', '') for f in event_files
        )
        assert 'Sleep for a specified interval' in combined

    def test_no_staged_key_yields_marker_and_plaintext(self, tmp_path, project_fixtures, job_kwargs):
        """An unencrypted transmit (old controller / feature off) plus a new
        worker: explicit 'unavailable' marker, plaintext stream, everything still
        processes."""
        transmit_dir = project_fixtures / 'debug'
        worker_dir = tmp_path / 'for_worker'
        worker_dir.mkdir()
        process_dir = tmp_path / 'for_process'
        process_dir.mkdir()

        payload_buf = self._transmit(transmit_dir, job_kwargs, encrypt=False)
        assert not (transmit_dir / stream_crypto.PUBKEY_FILENAME).exists()
        assert not (transmit_dir / stream_crypto.PRIVKEY_FILENAME).exists()

        results_buf = self._worker(payload_buf, worker_dir)

        raw = results_buf.getvalue()
        marker = json.loads(_first_line(raw))[stream_crypto.HELLO_KEY]
        assert marker['status'] == 'unavailable'
        assert 'reason' in marker

        # plaintext stream underneath: the status lines are right there
        assert b'"status": "starting"' in raw

        statuses = []
        pstatus, _ = self._process(results_buf, transmit_dir, process_dir, statuses)
        assert pstatus == 'successful'
        assert statuses[0]['env']['CANARY_PASSWORD'] == CANARY

    def test_old_worker_plaintext_stream_processes_cleanly(self, tmp_path):
        """New processor, old worker that never heard of handshakes."""
        incoming = io.BytesIO(
            b'{"status": "starting", "runner_ident": "x", "command": ["true"], '
            b'"env": {"HOME": "/tmp"}, "cwd": "/tmp"}\n'
            b'{"status": "running", "runner_ident": "x"}\n'
            b'{"status": "successful", "runner_ident": "x"}\n'
            b'{"eof": true}\n'
        )
        incoming.name = 'old-worker'
        statuses = []
        processor = Processor(
            _input=incoming, private_data_dir=str(tmp_path), quiet=True,
            status_handler=lambda d, runner_config=None: statuses.append(d),
        )
        assert processor.run()[0] == 'successful'
        assert [s['status'] for s in statuses] == ['starting', 'running', 'successful']

    def test_tampered_chunk_fails_loudly(self, tmp_path, project_fixtures, job_kwargs):
        transmit_dir = project_fixtures / 'debug'
        worker_dir = tmp_path / 'for_worker'
        worker_dir.mkdir()
        process_dir = tmp_path / 'for_process'
        process_dir.mkdir()

        payload_buf = self._transmit(transmit_dir, job_kwargs)
        results_buf = self._worker(payload_buf, worker_dir)

        raw = bytearray(results_buf.getvalue())
        armored_index = raw.index(b'"enc": "')
        byte_index = armored_index + len(b'"enc": "') + 42  # inside the nonce/ct
        assert (raw[byte_index] ^ 0x01) != raw[byte_index]
        raw[byte_index] ^= 0x01

        statuses = []
        pstatus, _ = self._process(io.BytesIO(bytes(raw)), transmit_dir, process_dir, statuses)
        assert pstatus == 'error'
        assert any('stream' in json.dumps(s).lower() or 'chunk' in json.dumps(s).lower()
                   for s in statuses), statuses
        # and never payload content in the explanation
        assert CANARY not in json.dumps(statuses)

    def test_missing_controller_key_fails_loudly(self, tmp_path, project_fixtures, job_kwargs):
        transmit_dir = project_fixtures / 'debug'
        worker_dir = tmp_path / 'for_worker'
        worker_dir.mkdir()
        process_dir = tmp_path / 'for_process'
        process_dir.mkdir()

        payload_buf = self._transmit(transmit_dir, job_kwargs)
        results_buf = self._worker(payload_buf, worker_dir)

        # simulate adoption or a controller that lost its key material
        os.remove(transmit_dir / stream_crypto.PRIVKEY_FILENAME)

        statuses = []
        pstatus, _ = self._process(results_buf, transmit_dir, process_dir, statuses)
        assert pstatus == 'error'
        assert any('no controller private key' in s.get('job_explanation', '') for s in statuses)

    def test_cli_three_stage_pipeline(self, tmp_path, project_fixtures, cli):
        """The documented pipe pattern, with the new --stream-encryption flag:
        the middle (wire) stage is opaque, both ends work normally."""
        transmit_dir = project_fixtures / 'debug'
        payload = tmp_path / 'payload.bin'
        results = tmp_path / 'results.bin'

        with payload.open('wb') as out:
            ret = cli(['transmit', str(transmit_dir), '-p', 'debug.yml', '--stream-encryption'],
                      stdout=out)
        assert (transmit_dir / stream_crypto.PUBKEY_FILENAME).exists()
        assert (transmit_dir / stream_crypto.PRIVKEY_FILENAME).exists()

        with payload.open('rb') as inp, results.open('wb') as out:
            cli(['worker', f'--private-data-dir={tmp_path / "worker"}'], stdin=inp, stdout=out)

        raw = results.read_bytes()
        assert stream_crypto.HELLO_KEY.encode() in raw.splitlines()[0]
        assert b'"status": "starting"' not in raw
        assert b'"eof": true' not in raw

        # process reads the sealed stream and the transmit private data dir
        with results.open('rb') as inp:
            ret = cli(['process', str(transmit_dir)], stdin=inp)
        assert 'Hello world!' in ret.stdout
        assert (transmit_dir / 'artifacts').exists()
