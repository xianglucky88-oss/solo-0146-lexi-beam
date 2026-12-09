"""Shard-local worker.

A worker loads exactly one :class:`ShardData` and can only read files under the
shared workspace that do not belong to another shard's private directory.  It
never merges hypotheses semantically: every expansion is spilled to a sorted
run and handed back to the coordinator, which owns all identity reduction and
ranking.  Thus no worker ever needs another shard's graph or chain log.
"""

from __future__ import annotations

import os
import threading

from ..costs import cost_sum
from .records import ChainLog, ChainNode, make_hyp, root_node
from .shard import ShardData, load_shard
from .spill import ExternalSorter, MemoryBudget, SpillStore, read_run


def guarded_path(workspace, shard_id, path):
    """Allowlist check: inside workspace and outside other shards' private dirs.

    Private directories follow fixed layouts:
      * graph:      ``shards/shard-<id>/``
      * chain logs: ``recordings/<rec>/chains/shard-<id>/``
    Shared spill/routing directories never contain graph adjacency and are
    readable by every worker.
    """
    root = os.path.realpath(workspace)
    target = os.path.realpath(path)
    if target != root and not target.startswith(root + os.sep):
        raise PermissionError(f'path {path!r} escapes the worker workspace')
    segments = target.split(os.sep)
    for index, component in enumerate(segments):
        if not component.startswith('shard-') or component == f'shard-{shard_id}':
            continue
        context = segments[index - 1] if index else ''
        if context == 'shards' or context == 'chains':
            raise PermissionError(
                f'worker {shard_id} cannot access private {component}')
    return target


class ShardWorker:
    def __init__(self, shard: ShardData, workspace, budget=None):
        self.shard = shard
        self.id = shard.shard_id
        self.workspace = os.path.abspath(workspace)
        self.budget = budget or MemoryBudget()
        self._chains = {}
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ #
    # Construction and path discipline
    # ------------------------------------------------------------------ #
    @classmethod
    def open(cls, shard_path, workspace, budget=None):
        shard = load_shard(shard_path)
        worker = cls(shard, workspace, budget)
        worker._guard(shard_path)
        return worker

    def _guard(self, path):
        return guarded_path(self.workspace, self.id, path)

    def _chain(self, recording):
        if recording not in self._chains:
            directory = os.path.join(self.workspace, 'recordings', recording,
                                     'chains', f'shard-{self.id}')
            os.makedirs(directory, exist_ok=True)
            self._chains[recording] = ChainLog(os.path.join(directory, 'chain.jsonl'))
        return self._chains[recording]

    def close_recording(self, recording):
        with self._lock:
            log = self._chains.pop(recording, None)
            if log is not None:
                log.close()

    def close(self):
        with self._lock:
            for log in self._chains.values():
                log.close()
            self._chains.clear()

    # ------------------------------------------------------------------ #
    # Hypothesis expansion primitives
    # ------------------------------------------------------------------ #
    def _append_chain(self, recording, parent, arc_id, frame, word, added):
        seq = self._chain(recording).append(
            ChainNode(parent, arc_id, frame, word, added))
        return (self.id, seq)

    def seed(self, recording, spill_dir):
        """Create the root hypothesis at the grammar start state."""
        with self._lock:
            if not self.shard.owns(self.shard.start):
                raise PermissionError('start state belongs to another shard')
            handle = (self.id, self._chain(recording).append(root_node()))
            record = make_hyp(self.shard.start, (), 0.0, handle, -1, [])
            sorter = ExternalSorter(_store_at(spill_dir), key=lambda item: (item['state'], item['words']),
                                    budget=self.budget, prefix='seed')
            sorter.add(record)
            return sorter.sorted_run()

    def expand_labelled(self, recording, inbox, frame, frame_index, prefix_words, spill_dir):
        """Consume one acoustic frame over the arcs owned by this shard."""
        with self._lock:
            self._guard(inbox)
            frame = dict(frame)
            sorter = ExternalSorter(_store_at(spill_dir),
                                    key=lambda item: (item['state'], item['words'], item['cost']),
                                    budget=self.budget, prefix='scan')
            for item in read_run(inbox):
                if not self.shard.owns(item['state']):
                    continue
                words = tuple(item['words'])
                if not _prefix_compatible(words, prefix_words):
                    continue
                indexed = self.shard.labelled.get(item['state'], {})
                for token in sorted(indexed.keys() & frame.keys()):
                    acoustic = frame[token]
                    for arc_id, arc in indexed[token]:
                        if arc.target not in self.shard.plan.owners:
                            continue  # unproductive state, same rule as the full decoder
                        emitted = arc.emit is not None
                        new_words = words + ((arc.emit,) if emitted else ())
                        if not _prefix_compatible(new_words, prefix_words):
                            continue
                        cost = cost_sum(item['cost'], arc.cost, acoustic)
                        handle = self._append_chain(
                            recording, tuple(item['handle']), arc_id, frame_index,
                            arc.emit, cost_sum(arc.cost, acoustic))
                        sorter.add(make_hyp(
                            arc.target, new_words, cost, handle, frame_index,
                            item['steps'] + [[frame_index, arc_id]]))
            return sorter.sorted_run()

    def expand_silent(self, recording, inbox, frame_index, spill_dir):
        """One relaxation round over this shard's epsilon (silent) arcs."""
        with self._lock:
            self._guard(inbox)
            sorter = ExternalSorter(_store_at(spill_dir),
                                    key=lambda item: (item['state'], item['words'], item['cost']),
                                    budget=self.budget, prefix='silent')
            for item in read_run(inbox):
                if not self.shard.owns(item['state']):
                    continue
                words = tuple(item['words'])
                for arc_id, arc in self.shard.silent.get(item['state'], ()):
                    if arc.target not in self.shard.plan.owners:
                        continue
                    cost = cost_sum(item['cost'], arc.cost)
                    handle = self._append_chain(
                        recording, tuple(item['handle']), arc_id, frame_index,
                        None, arc.cost)
                    sorter.add(make_hyp(
                        arc.target, words, cost, handle, item['end'],
                        item['steps'] + [[frame_index, arc_id]]))
            return sorter.sorted_run()

    def mark_finals(self, inbox, spill_dir):
        with self._lock:
            self._guard(inbox)
            sorter = ExternalSorter(_store_at(spill_dir),
                                    key=lambda item: (item['state'], item['words'], item['cost']),
                                    budget=self.budget, prefix='final')
            for item in read_run(inbox):
                if item['state'] in self.shard.finals:
                    item = dict(item)
                    item['final'] = True
                sorter.add(item)
            return sorter.sorted_run()

    # ------------------------------------------------------------------ #
    # Alignment chain logs are reconstructed by the coordinator resolver
    # ------------------------------------------------------------------ #


def _store_at(directory):
    return SpillStore.at(directory)


def _prefix_compatible(words, prefix_words):
    common = min(len(words), len(prefix_words))
    return words[:common] == prefix_words[:common]
