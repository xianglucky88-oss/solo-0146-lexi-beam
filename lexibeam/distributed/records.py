"""Candidate records, canonical ordering and disk-backed hypothesis chains.

A :data:`HYP` record is the only thing that crosses worker boundaries.  It
carries enough information for ranking and constraint checks but only a
*handle* to its derivation history.  Chain payloads are appended to per-shard
JSON-lines logs with a fixed-width index, so any alignment can be reconstructed
with O(path length) bounded random reads instead of copying whole trails.
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass

from .spill import dump_record

# Record kinds.
HYP = 'hyp'
# Hypothesis fields:
#   state   destination grammar state (global, sharding-independent name)
#   words   emitted word tuple, already materialized for canonical ordering
#   cost    folded path cost, identical bit pattern to full-graph decoding
#   handle  (shard, seq) pointer to the last chain log node
#   end     frame index after the last frame-consuming arc (-1 for roots)
#   final   True for entries parked in a final state's accepting run


def identity_key(record):
    """Merge identity used by the single-machine decoder: (state, words)."""
    return record['state'], record['words']


def rank_key(record):
    """Deterministic ranking: cost first, then words, then state (see Beam)."""
    return (record['cost'], record['words'], record['state'])


def ordered_key(record):
    """Total, shard-independent order: rank then the full step tuple.

    The step tuple holds global arc ids, so it is defined without any
    shard-local information and makes equal-rank pruning deterministic.
    """
    return rank_key(record), record['steps']


def make_hyp(state, words, cost, handle, end, steps, *, final=False):
    return {'kind': HYP, 'state': state, 'word_count': len(words),
            'words': list(words), 'cost': cost, 'handle': list(handle),
            'steps': steps, 'end': end, 'final': final}


def hyp_words(record):
    return tuple(record['words'])


def hyp_handle(record):
    return tuple(record['handle'])


# --------------------------------------------------------------------------- #
# Disk-backed chain log
# --------------------------------------------------------------------------- #

@dataclass(frozen=True, slots=True)
class ChainNode:
    previous: tuple | None          # (shard, seq) of the parent node
    arc_id: int                     # global arc id in the original Grammar
    frame: int                      # frame position, or -1 for a silent arc
    word: str | None                # emitted word when the arc emits one
    added: float                    # arc cost + acoustic cost folded in here


def root_node():
    return ChainNode(None, -1, -1, None, 0.0)


class ChainLog:
    """Append-only JSON-lines log plus a fixed-width ``<seq>`` index file."""

    def __init__(self, path):
        self.path = path
        self.index_path = path + '.idx'
        self._handle = open(path, 'a+', encoding='utf-8')
        self._index = open(self.index_path, 'a+b')
        self._index.seek(0, os.SEEK_END)
        self.seq = self._index.tell() // 8
        self._offsets = []

    def append(self, node: ChainNode):
        self._handle.seek(0, os.SEEK_END)
        offset = self._handle.tell()
        payload = {'previous': list(node.previous) if node.previous else None,
                   'arc_id': node.arc_id, 'frame': node.frame,
                   'word': node.word, 'added': node.added}
        self._handle.write(dump_record(payload))
        self._handle.write('\n')
        self._handle.flush()
        self._index.write(struct.pack('>Q', offset))
        self._index.flush()
        seq = self.seq
        self.seq += 1
        return seq

    def close(self):
        self._handle.close()
        self._index.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class ChainResolver:
    """Random-access reader over every shard's chain log."""

    def __init__(self, log_paths):
        self._paths = dict(log_paths)
        self._data = {}
        self._index = {}

    def _open(self, shard):
        if shard not in self._data:
            self._data[shard] = open(self._paths[shard], 'rb')
            self._index[shard] = open(self._paths[shard] + '.idx', 'rb')
        return self._data[shard], self._index[shard]

    def read(self, shard, seq):
        import json
        data, index = self._open(shard)
        index.seek(seq * 8)
        block = index.read(8)
        if len(block) != 8:
            raise KeyError(f'chain node {shard}:{seq} is missing')
        offset = struct.unpack('>Q', block)[0]
        data.seek(offset)
        return json.loads(data.readline().decode('utf-8'))

    def walk(self, handle):
        """Yield chain nodes root-first for ``(shard, seq)`` handle."""
        if handle is None:
            return
        chain = []
        current = handle
        while current is not None:
            shard, seq = current
            node = self.read(shard, seq)
            chain.append(node)
            current = tuple(node['previous']) if node['previous'] else None
        chain.reverse()
        yield from chain

    def steps(self, handle):
        """``(frame, global_arc_id)`` pairs, root and non-arcs excluded."""
        return tuple((node['frame'], node['arc_id'])
                     for node in self.walk(handle) if node['arc_id'] >= 0)

    def emitted_at(self, handle):
        return tuple(node['frame'] for node in self.walk(handle)
                     if node['word'] is not None)

    def close(self):
        for handle in self._data.values():
            handle.close()
        for handle in self._index.values():
            handle.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def better(record, other):
    """Canonical identity-merge predicate: rank, then full step tuple."""
    ra, rb = rank_key(record), rank_key(other)
    if ra != rb:
        return ra < rb
    if record['steps'] != other['steps']:
        return record['steps'] < other['steps']
    return tuple(record['handle']) < tuple(other['handle'])
