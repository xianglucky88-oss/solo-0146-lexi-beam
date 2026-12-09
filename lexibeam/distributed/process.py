"""Subprocess transport: each shard worker runs in its own OS process.

Workers communicate over a Unix domain socket (no network exposure) using
newline-delimited JSON.  A worker process loads one private shard file and the
in-process path allowlist still rejects every path belonging to another shard,
so the process boundary and the file-permission model enforce the same
"worker sees only its fragment" rule as the in-process implementation.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading

from .spill import MemoryBudget
from .worker import ShardWorker, guarded_path


def _send(sock, payload):
    sock.sendall((json.dumps(payload, ensure_ascii=False) + '\n').encode('utf-8'))


def _recv(sock):
    chunks = []
    while not chunks or not chunks[-1].endswith(b'\n'):
        block = sock.recv(1 << 20)
        if not block:
            raise ConnectionError('worker process closed the connection')
        chunks.append(block)
    return json.loads(b''.join(chunks).decode('utf-8').strip())


def _default_project_root():
    # .../lexibeam/distributed/process.py -> repository root containing lexibeam/
    distributed_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.dirname(os.path.dirname(distributed_dir))


def worker_main():
    """Entry point for ``python -m lexibeam.distributed.process``."""
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--socket', required=True)
    parser.add_argument('--shard', required=True, type=int)
    parser.add_argument('--shard-path', required=True)
    parser.add_argument('--workspace', required=True)
    parser.add_argument('--max-bytes', type=int, default=1 << 20)
    parser.add_argument('--max-records', type=int, default=10_000)
    args = parser.parse_args()

    budget = MemoryBudget(args.max_bytes, args.max_records)
    shard_path = guarded_path(args.workspace, args.shard, args.shard_path)
    worker = ShardWorker.open(shard_path, args.workspace, budget)

    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.connect(args.socket)
        _send(sock, {'type': 'hello', 'shard': worker.id})
        while True:
            message = _recv(sock)
            if message['type'] == 'shutdown':
                _send(sock, {'type': 'bye'})
                break
            try:
                result = _dispatch(worker, message)
                _send(sock, {'type': 'ok', **result})
            except Exception as error:  # surfaced as FAILED on the coordinator
                _send(sock, {'type': 'error',
                             'error': f'{type(error).__name__}: {error}'})
        worker.close()


def _dispatch(worker, message):
    kind = message['type']
    if kind == 'seed':
        return {'run': worker.seed(message['recording'], message['spill_dir'])}
    if kind == 'labelled':
        return {'run': worker.expand_labelled(
            message['recording'], message['inbox'], message['frame'],
            message['frame_index'], tuple(message['prefix']), message['spill_dir'])}
    if kind == 'silent':
        return {'run': worker.expand_silent(
            message['recording'], message['inbox'],
            message['frame_index'], message['spill_dir'])}
    if kind == 'finals':
        return {'run': worker.mark_finals(message['inbox'], message['spill_dir'])}
    if kind == 'close_recording':
        worker.close_recording(message['recording'])
        return {'run': None}
    raise ValueError(f'unknown request {kind!r}')


class RemoteShardWorker:
    """Client stub exposing the same method surface as :class:`ShardWorker`."""

    def __init__(self, shard_id, shard_path, workspace, *, budget=None,
                 python=None, project_root=None):
        self.id = shard_id
        self.shard_path = shard_path
        self.workspace = os.path.abspath(workspace)
        self.budget = budget or MemoryBudget()
        self._python = python or sys.executable
        # The worker imports the trusted lexibeam package; make it importable
        # without relying on the launcher's current directory.
        self._project_root = project_root or _default_project_root()
        self._lock = threading.Lock()
        self._sock = None
        self._process = None
        self._listener = None
        self._start()

    def _start(self):
        directory = os.path.join(self.workspace, 'sockets')
        os.makedirs(directory, exist_ok=True)
        socket_path = os.path.join(directory, f'worker-{self.id}.sock')
        if os.path.exists(socket_path):
            os.unlink(socket_path)
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        listener.bind(socket_path)
        listener.listen(1)
        command = [self._python, '-c',
                   'import sys; sys.path.insert(0, %r); '
                   'from lexibeam.distributed.process import worker_main; '
                   'worker_main()' % self._project_root,
                   '--socket', socket_path, '--shard', str(self.id),
                   '--shard-path', self.shard_path,
                   '--workspace', self.workspace,
                   '--max-bytes', str(self.budget.max_bytes),
                   '--max-records', str(self.budget.max_records)]
        process = subprocess.Popen(command)
        try:
            conn, _ = listener.accept()
            hello = _recv(conn)
            if hello.get('type') != 'hello' or hello.get('shard') != self.id:
                raise ConnectionError(f'bad handshake from worker {self.id}: {hello}')
        except Exception:
            process.kill()
            listener.close()
            raise
        self._sock = conn
        self._process = process
        self._listener = listener
        self._socket_path = socket_path

    def _call(self, payload):
        with self._lock:
            try:
                _send(self._sock, payload)
                response = _recv(self._sock)
            except (BrokenPipeError, ConnectionError):
                self._restart()
                _send(self._sock, payload)
                response = _recv(self._sock)
        if response['type'] == 'error':
            raise RuntimeError(response['error'])
        return response

    def _restart(self):
        self.close()
        self._start()

    def seed(self, recording, spill_dir):
        return self._call({'type': 'seed', 'recording': recording,
                           'spill_dir': spill_dir})['run']

    def expand_labelled(self, recording, inbox, frame, frame_index,
                        prefix_words, spill_dir):
        return self._call({'type': 'labelled', 'recording': recording,
                           'inbox': inbox, 'frame': dict(frame),
                           'frame_index': frame_index,
                           'prefix': list(prefix_words),
                           'spill_dir': spill_dir})['run']

    def expand_silent(self, recording, inbox, frame_index, spill_dir):
        return self._call({'type': 'silent', 'recording': recording,
                           'inbox': inbox, 'frame_index': frame_index,
                           'spill_dir': spill_dir})['run']

    def mark_finals(self, inbox, spill_dir):
        return self._call({'type': 'finals', 'inbox': inbox,
                           'spill_dir': spill_dir})['run']

    def close_recording(self, recording):
        self._call({'type': 'close_recording', 'recording': recording})

    def close(self):
        if self._sock is not None:
            try:
                _send(self._sock, {'type': 'shutdown'})
                _recv(self._sock)
            except OSError:
                pass
            self._sock.close()
            self._sock = None
        if self._process is not None:
            self._process.wait(timeout=10)
            self._process = None
        if self._listener is not None:
            self._listener.close()
            self._listener = None
            if os.path.exists(self._socket_path):
                os.unlink(self._socket_path)

    @property
    def shard(self):
        # Coordinator only needs start/finals, which are identical across shards.
        return _ShardView(self)


class _ShardView:
    """Metadata the coordinator needs without touching graph adjacency."""

    def __init__(self, worker):
        self._worker = worker
        self.shard_id = worker.id
        self._data = None

    def _load(self):
        from .shard import load_shard
        if self._data is None:
            self._data = load_shard(self._worker.shard_path)
        return self._data

    @property
    def start(self):
        return self._load().start

    @property
    def finals(self):
        return self._load().finals

    def owns(self, state):
        return self._load().owns(state)
