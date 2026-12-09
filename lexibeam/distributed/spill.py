"""Disk-backed sorted runs and external reduction with bounded RAM.

Every large candidate collection in the distributed decoder is represented as
JSON-lines *run* files.  An :class:`ExternalSorter` keeps at most ``budget``
bytes/records in memory, flushing canonical sorted runs; :func:`group_reduce`
and :func:`sort_run` then stream those runs through a fixed-size heap.  No
operation materializes a whole frame on one node.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import os
from dataclasses import dataclass
from uuid import uuid4

_ENCODING = {'ensure_ascii': False, 'sort_keys': True, 'separators': (',', ':')}


def dump_record(record):
    return json.dumps(record, **_ENCODING)


def write_run(path, records):
    with open(path, 'w', encoding='utf-8') as handle:
        for record in records:
            handle.write(dump_record(record))
            handle.write('\n')
    return path


def read_run(path):
    with open(path, encoding='utf-8') as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


@dataclass(frozen=True, slots=True)
class MemoryBudget:
    """Approximate resident-set cap for one sorter buffer."""

    max_bytes: int = 1 << 20
    max_records: int = 10_000

    def __post_init__(self):
        if type(self.max_bytes) is not int or self.max_bytes < 64:
            raise ValueError('max_bytes must be an integer >= 64')
        if type(self.max_records) is not int or self.max_records < 1:
            raise ValueError('max_records must be positive')


class SpillStore:
    """Directory that mints uniquely named run files."""

    def __init__(self, root):
        self.root = os.path.abspath(root)
        os.makedirs(self.root, exist_ok=True)
        self._serial = 0

    @classmethod
    def at(cls, directory):
        """Reuse an already-created directory instead of nesting a new one."""
        return cls(directory)

    def child(self, name):
        path = os.path.join(self.root, name)
        os.makedirs(path, exist_ok=True)
        return path

    def new_run(self, prefix='run'):
        self._serial += 1
        return os.path.join(self.root, f'{prefix}-{uuid4().hex}-{self._serial}.jsonl')

    def cleanup(self):
        for name in os.listdir(self.root):
            path = os.path.join(self.root, name)
            if os.path.isfile(path):
                os.unlink(path)


class ExternalSorter:
    """Buffer-and-flush sorter; merged output never exceeds the heap budget."""

    def __init__(self, store, key, budget=None, prefix='run'):
        self.store = store
        self.key = key
        self.budget = budget or MemoryBudget()
        self.prefix = prefix
        self._buffer = []
        self._bytes = 0
        self.runs = []

    def add(self, record):
        self._buffer.append(record)
        self._bytes += len(dump_record(record))
        if (self._bytes >= self.budget.max_bytes
                or len(self._buffer) >= self.budget.max_records):
            self.flush()

    def flush(self):
        if not self._buffer:
            return None
        self._buffer.sort(key=self.key)
        path = self.store.new_run(self.prefix)
        write_run(path, self._buffer)
        self.runs.append(path)
        self._buffer = []
        self._bytes = 0
        return path

    def merged(self):
        """Yield every record in global key order (k-way heap merge)."""
        self.flush()
        if not self.runs:
            return
        streams = [read_run(path) for path in self.runs]
        yield from heapq.merge(*streams, key=self.key)

    def sorted_run(self):
        path = self.store.new_run(self.prefix + '-sorted')
        write_run(path, self.merged())
        self.runs = [path]
        return path


def sort_run(run_paths, key, store, budget=None, prefix='sorted'):
    """External sort of one or more runs; bounded by ``budget``."""
    if isinstance(run_paths, (str, os.PathLike)):
        run_paths = [run_paths]
    sorter = ExternalSorter(store, key, budget, prefix)
    total = 0
    for path in run_paths:
        for record in read_run(path):
            total += 1
            sorter.add(record)
    if total == 0:
        empty = store.new_run(prefix + '-empty')
        open(empty, 'a', encoding='utf-8').close()
        return empty
    return sorter.sorted_run()


def group_reduce(run_paths, key, better, store, budget=None, prefix='reduced'):
    """Collapse records sharing ``key`` keeping the canonical ``better`` one.

    Inputs are externally sorted by ``key`` first, so the reduction streams
    adjacent groups and never holds a frame's candidate set in memory.
    """
    sorted_path = sort_run(run_paths, key, store, budget, prefix + '-sort')
    output = store.new_run(prefix)
    current = None
    current_key = object()
    with open(output, 'w', encoding='utf-8') as handle:
        for record in read_run(sorted_path):
            record_key = key(record)
            if current is not None and record_key == current_key:
                if better(record, current):
                    current = record
                continue
            if current is not None:
                handle.write(dump_record(current))
                handle.write('\n')
            current = record
            current_key = record_key
        if current is not None:
            handle.write(dump_record(current))
            handle.write('\n')
    return output


def fingerprint(run_path):
    """Content hash independent of which worker produced the run."""
    digest = hashlib.sha256()
    with open(run_path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b''):
            digest.update(chunk)
    return digest.hexdigest()


def runs_identical(left, right):
    return fingerprint(left) == fingerprint(right)


def partition_run(run_path, part_of, part_count, store, budget=None, prefix='route'):
    """Stream a run into ``part_count`` plain JSONL files by ``part_of``.

    Buffered writes honor the memory budget; output order inside a part is
    irrelevant because every downstream consumer re-sorts externally.
    """
    budget = budget or MemoryBudget()
    paths = {part: store.new_run(f'{prefix}-{part}') for part in range(part_count)}
    handles = {part: open(path, 'w', encoding='utf-8') for part, path in paths.items()}
    bytes_seen = {part: 0 for part in range(part_count)}
    try:
        for record in read_run(run_path):
            part = part_of(record)
            line = dump_record(record) + '\n'
            handles[part].write(line)
            bytes_seen[part] += len(line)
            if bytes_seen[part] >= budget.max_bytes:
                handles[part].flush()
                bytes_seen[part] = 0
    finally:
        for handle in handles.values():
            handle.close()
    return paths


def head(run_path, limit):
    """Stream at most ``limit`` records from a run."""
    if limit is None:
        yield from read_run(run_path)
        return
    for index, record in enumerate(read_run(run_path)):
        if index >= limit:
            break
        yield record
