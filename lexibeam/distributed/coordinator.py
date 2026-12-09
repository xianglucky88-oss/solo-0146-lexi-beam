"""Coordinator for frame-synchronous decoding over sharded word graphs.

The coordinator holds no graph adjacency and never materializes a whole frame.
For every acoustic frame it:

1. partitions the current frontier run to the owning workers,
2. asks each worker to consume the frame and then relax its silent arcs,
3. iterates silent rounds across shards until a global fixed point,
4. performs one *global* external-memory identity reduction and beam select.

After identity reduction every surviving record has a unique ``(state, words)``
pair, so ``(cost, words, state)`` cannot tie anymore; the full-step canonical
tie break only has to fire inside a reduction.  Results are therefore
independent of shard count, ownership layout and worker response order.
"""

from __future__ import annotations

import os

from ..beam import Beam
from ..constraints import PrefixConstraint
from ..costs import cost_sum
from ..errors import DeadFrontier, Incomplete
from ..transcript import Transcript
from .records import (ChainResolver, better, hyp_handle, hyp_words,
                      identity_key, ordered_key)
from .shard import ShardPlan
from .spill import (ExternalSorter, MemoryBudget, SpillStore, group_reduce,
                    partition_run, read_run, runs_identical, sort_run,
                    write_run)


class ShardedDecoder:
    def __init__(self, workers, plan: ShardPlan, workspace, *,
                 beam=Beam(), prefix=PrefixConstraint(), budget=None,
                 shard_order=None):
        if len(workers) != plan.shard_count:
            raise ValueError('one worker per shard is required')
        self.workers = {worker.id: worker for worker in workers}
        self.plan = plan
        self.workspace = os.path.abspath(workspace)
        self.beam = beam
        self.prefix = prefix
        self.budget = budget or MemoryBudget()
        # Tests inject a permutation to prove response order cannot matter.
        self._order = tuple(shard_order) if shard_order is not None \
            else tuple(range(plan.shard_count))
        self._rec_root = os.path.join(self.workspace, 'recordings')
        os.makedirs(self._rec_root, exist_ok=True)

    # ------------------------------------------------------------------ #
    def _store(self, recording, name):
        return SpillStore(os.path.join(self._rec_root, recording, name))

    def _log_paths(self, recording):
        return {shard: os.path.join(self._rec_root, recording, 'chains',
                                    f'shard-{shard}', 'chain.jsonl')
                for shard in range(self.plan.shard_count)}

    def _global_reduce(self, runs, store, resolver, prefix):
        paths = runs if isinstance(runs, (list, tuple)) else [runs]
        return group_reduce(paths, identity_key, better,
                            store, self.budget, prefix)

    def _partition(self, run_path, store):
        return partition_run(run_path, lambda rec: self.plan.owner_of(rec['state']),
                             self.plan.shard_count, store, self.budget)

    def _closure(self, recording, seed_runs, frame_index, store, resolver):
        """Cross-shard epsilon closure via barrier relaxation to fixed point."""
        frontier = self._global_reduce(seed_runs, store, resolver, 'closure-seed')
        # One round per productive state is the worst-case relaxation depth.
        for round_no in range(len(self.plan.owners) + 1):
            routes = self._partition(frontier, store)
            produced = [frontier]
            for shard in self._order:
                produced.append(self.workers[shard].expand_silent(
                    recording, routes[shard], frame_index,
                    os.path.join(store.root, f'round-{round_no}-shard-{shard}')))
            reduced = self._global_reduce(produced, store, resolver,
                                          f'closure-{round_no}')
            if runs_identical(reduced, frontier):
                return reduced
            frontier = reduced
        raise RuntimeError('epsilon closure did not reach a fixed point')

    # ------------------------------------------------------------------ #
    def decode(self, recording, frames, k=1):
        if type(k) is not int or k < 1:
            raise ValueError('k must be positive')
        frames = tuple(frames)
        prefix_words = self.prefix.words
        start_state = self.workers[0].shard.start
        os.makedirs(os.path.join(self._rec_root, recording), exist_ok=True)
        with ChainResolver(self._log_paths(recording)) as resolver:
            init_store = self._store(recording, 'frame-0000-init')
            owner = self.plan.owner_of(start_state)
            seed = self.workers[owner].seed(
                recording, os.path.join(init_store.root, f'seed-shard-{owner}'))
            closed = self._closure(recording, [seed], -1, init_store, resolver)
            # Mirror open_frontier: the root closure is also beam-selected.
            ranked = sort_run(closed, ordered_key, init_store, self.budget, 'init-rank')
            frontier = self._beam_select(ranked, init_store)
            if not any(True for _ in read_run(frontier)):
                raise DeadFrontier(-1)

            for frame_index, frame in enumerate(frames):
                store = self._store(recording, f'frame-{frame_index + 1:04d}')
                routes = self._partition(frontier, store)
                scans = []
                for shard in self._order:
                    scans.append(self.workers[shard].expand_labelled(
                        recording, routes[shard], frame, frame_index,
                        prefix_words,
                        os.path.join(store.root, f'scan-shard-{shard}')))
                scanned = self._global_reduce(scans, store, resolver, 'scan-merge')
                if not any(True for _ in read_run(scanned)):
                    raise DeadFrontier(frame_index)
                frontier = self._closure(recording, [scanned], frame_index,
                                         store, resolver)
                # Total order (rank + canonical steps) lets width pruning stay
                # a bounded stream even when many hypotheses share a rank.
                ranked = sort_run(frontier, ordered_key, store, self.budget, 'rank')
                survivors = self._beam_select(ranked, store)
                if not any(True for _ in read_run(survivors)):
                    raise DeadFrontier(frame_index)
                frontier = survivors

            final_store = self._store(recording, 'finalize')
            routes = self._partition(frontier, final_store)
            marked = []
            for shard in self._order:
                marked.append(self.workers[shard].mark_finals(
                    routes[shard],
                    os.path.join(final_store.root, f'final-shard-{shard}')))
            return self._n_best(marked, resolver, final_store, k)

    def _beam_select(self, ordered_run, store):
        """Global Beam(width, delta) over a total-ordered, disk-backed run."""
        selected = ExternalSorter(store, ordered_key, self.budget, 'beam')
        best_cost = None
        kept = 0
        for record in read_run(ordered_run):
            if best_cost is None:
                best_cost = record['cost']
            if self.beam.delta is not None and record['cost'] - best_cost > self.beam.delta:
                break
            if self.beam.width is not None and kept >= self.beam.width:
                break
            selected.add(record)
            kept += 1
        if kept == 0:
            path = store.new_run('beam-empty')
            write_run(path, ())
            return path
        return selected.sorted_run()

    def _n_best(self, runs, resolver, store, k):
        reduced = self._global_reduce(runs, store, resolver, 'final-reduce')
        finals = self.workers[0].shard.finals

        # Final ranking includes the accepting-state cost (like Ending/cost).
        # Steps are appended as a total-order tie breaker; within one transcript
        # the cheapest accepting state still wins on the primary cost component.
        def final_order(record):
            terminal = cost_sum(record['cost'], finals[record['state']]) \
                if record.get('final') and record['state'] in finals else record['cost']
            return (terminal, tuple(record['words']), record['state'],
                    [list(step) for step in record['steps']])

        ranked = sort_run(reduced, final_order, store, self.budget, 'final-rank')
        chosen = []
        seen_words = set()
        for record in read_run(ranked):
            if not record.get('final') or not self.prefix.complete(hyp_words(record)):
                continue
            words = hyp_words(record)
            if words in seen_words:  # dedupe transcripts, keep cheapest alignment
                continue
            seen_words.add(words)
            handle = hyp_handle(record)
            steps = tuple((int(frame), int(arc_id)) for frame, arc_id in record['steps'])
            final_cost = cost_sum(record['cost'], finals[record['state']])
            chosen.append(Transcript(
                words, final_cost, record['state'],
                resolver.emitted_at(handle), steps))
            if len(chosen) == k:
                break
        if not chosen:
            raise Incomplete('no retained path ends in an accepting state '
                             'with the required prefix')
        return tuple(chosen)
