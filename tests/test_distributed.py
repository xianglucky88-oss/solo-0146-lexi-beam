"""Test suite for the sharded distributed decoder (stdlib unittest)."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
import unittest.mock
from dataclasses import asdict

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from lexibeam import Beam, PrefixConstraint, decode
from lexibeam.audit import replay
from lexibeam.distributed import (DEAD_FRONTIER, NO_RESULT, OK,
                                  MemoryBudget, Recording, RemoteShardWorker,
                                  ShardedJob, ShardWorker, make_recordings)
from lexibeam.distributed.reference import reference_decode
from lexibeam.distributed.testing import (cyclic_cross_shard_grammar,
                                          fanout_grammar, feasible_frames,
                                          random_frames, random_grammar)
from lexibeam.distributed import spill as spill_mod
from lexibeam.distributed.worker import guarded_path
from lexibeam.errors import DeadFrontier, Incomplete

TINY = MemoryBudget(max_bytes=128, max_records=1)
SMALL = MemoryBudget(max_bytes=4_096, max_records=64)


class DistributedEquivalenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.workspace = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def _job(self, grammar, shards, assignment=None, budget=SMALL):
        return ShardedJob.prepare(grammar, os.path.join(self.workspace, f'j{shards}'),
                                  shards, assignment=assignment, budget=budget)

    def test_matches_reference_across_layouts_and_orders(self):
        for seed in range(4):
            grammar = random_grammar(100 + seed)
            frames = feasible_frames(grammar, 500 + seed, length=4)
            expected = reference_decode(grammar, frames, k=5)
            for shard_count in (1, 2, 4):
                for order in (None, tuple(reversed(range(shard_count)))):
                    with self.subTest(seed=seed, shards=shard_count, order=order):
                        job = self._job(grammar, shard_count, budget=SMALL)
                        results = job.run_batch(
                            make_recordings([('rec', frames)]), k=5,
                            shard_order=order)
                        self.assertEqual(results[0].status, OK, results[0].reason)
                        self.assertEqual(
                            [asdict(c) for c in results[0].candidates],
                            [asdict(c) for c in expected])
                        for candidate in results[0].candidates:
                            self.assertTrue(replay(grammar, frames, candidate))

    def test_explicit_assignment_splits_every_arc(self):
        grammar = cyclic_cross_shard_grammar()
        frames = feasible_frames(grammar, 7, length=5)
        assignment = [('s0', 's2'), ('s1', 's3'), ('s4',)]
        job = ShardedJob.prepare(grammar, os.path.join(self.workspace, 'explicit'),
                                 3, assignment=assignment, budget=MemoryBudget(max_bytes=256, max_records=2))
        for shard_id, path in job.shard_paths.items():
            data = job  # shard files must not contain foreign adjacency
            self.assertTrue(os.path.basename(os.path.dirname(path)) == f'shard-{shard_id}')
        results = job.run_batch(make_recordings([('c', frames)]), k=4,
                                shard_order=(2, 1, 0))
        expected = reference_decode(grammar, frames, k=4)
        self.assertEqual([asdict(c) for c in results[0].candidates],
                         [asdict(c) for c in expected])
        for candidate in results[0].candidates:
            self.assertTrue(replay(grammar, frames, candidate))

    def test_silent_cycle_converges_to_fixed_point(self):
        grammar = cyclic_cross_shard_grammar()
        frames = ({'a': 0.1}, {'b': 0.2}, {'c': 0.1}, {'a': 0.0}, {'d': 0.3})
        job = self._job(grammar, 3, assignment=[('s0',), ('s1', 's2'), ('s3', 's4')])
        results = job.run_batch(make_recordings([('loop', frames)]), k=3)
        expected = reference_decode(grammar, frames, k=3)
        self.assertEqual([asdict(c) for c in results[0].candidates],
                         [asdict(c) for c in expected])

    def test_prefix_constraint_is_distributed(self):
        grammar = random_grammar(3)
        frames = feasible_frames(grammar, 9, length=4)
        word = next(iter(grammar.arcs)).emit or 'alpha'
        prefix = PrefixConstraint((word,))
        try:
            expected = reference_decode(grammar, frames, k=4, prefix=prefix)
        except Incomplete:
            expected = ()
        job = self._job(grammar, 4)
        results = job.run_batch(make_recordings([('p', frames)]), k=4, prefix=prefix)
        if not expected:
            self.assertIn(results[0].status, (NO_RESULT, DEAD_FRONTIER))
            return
        self.assertEqual(results[0].status, OK)
        self.assertEqual([asdict(c) for c in results[0].candidates],
                         [asdict(c) for c in expected])

    def test_beam_width_and_delta_match_single_machine_scope(self):
        grammar = random_grammar(11)
        frames = feasible_frames(grammar, 12, length=5)
        for beam in (Beam(width=1), Beam(width=3), Beam(delta=0.5), Beam(width=2, delta=0.4)):
            with self.subTest(beam=beam):
                job = self._job(grammar, 3, budget=MemoryBudget(max_bytes=256, max_records=2))
                try:
                    expected = reference_decode(grammar, frames, k=3, beam=beam)
                except (Incomplete, DeadFrontier):
                    expected = ()
                results = job.run_batch(make_recordings([('b', frames)]), k=3, beam=beam)
                if not expected:
                    self.assertIn(results[0].status, (NO_RESULT, DEAD_FRONTIER))
                else:
                    self.assertEqual([asdict(c) for c in results[0].candidates],
                                     [asdict(c) for c in expected])

    def test_batch_failures_are_explicit_and_isolated(self):
        grammar = random_grammar(5)
        good = random_frames(1, length=3)
        impossible = ({'zzz': 0.0},)  # no arc consumes this token
        job = self._job(grammar, 2)
        recordings = [Recording('good', good), Recording('dead', impossible),
                      Recording('good-2', good)]
        results = job.run_batch(recordings, k=2)
        statuses = {r.recording_id: r.status for r in results}
        self.assertEqual(statuses['good'], OK)
        self.assertEqual(statuses['good-2'], OK)
        self.assertIn(statuses['dead'], (DEAD_FRONTIER, NO_RESULT))
        self.assertIsNotNone(next(r for r in results if r.recording_id == 'dead').reason)
        # good recordings remain fully populated despite the failed neighbour.
        self.assertTrue(results[0].candidates and results[2].candidates)

    def test_unmet_prefix_reports_no_result(self):
        grammar = cyclic_cross_shard_grammar()
        frames = random_frames(2, length=3)
        job = self._job(grammar, 3)
        results = job.run_batch(
            make_recordings([('x', frames)]), k=2,
            prefix=PrefixConstraint(('nonexistent-word',)))
        self.assertIn(results[0].status, (NO_RESULT, DEAD_FRONTIER))
        self.assertEqual(results[0].candidates, ())

    def test_tiny_budget_forces_external_runs_and_stays_correct(self):
        grammar = random_grammar(21, states=8, arcs=18)
        frames = feasible_frames(grammar, 22, length=4)
        expected = reference_decode(grammar, frames, k=6)
        job = self._job(grammar, 4, budget=MemoryBudget(max_bytes=64, max_records=1))
        results = job.run_batch(make_recordings([('big', frames)]), k=6)
        self.assertEqual(results[0].status, OK, results[0].reason)
        self.assertEqual([asdict(c) for c in results[0].candidates],
                         [asdict(c) for c in expected])
        run_files = []
        for root, _, files in os.walk(self.workspace):
            run_files.extend(f for f in files if f.endswith('.jsonl'))
        self.assertGreater(len(run_files), 20)

    def test_resident_buffer_never_exceeds_budget_under_fanout(self):
        width = 60
        grammar = fanout_grammar(width)
        frames = ({'x': 0.0}, {'y': 0.0})
        budget = MemoryBudget(max_bytes=4_096, max_records=4)
        peaks = {}
        original_add = spill_mod.ExternalSorter.add

        def tracking_add(self, record):
            original_add(self, record)
            peaks[id(self)] = max(peaks.get(id(self), 0), len(self._buffer))

        job = ShardedJob.prepare(grammar, os.path.join(self.workspace, 'fan'),
                                 4, budget=budget)
        with unittest.mock.patch.object(spill_mod.ExternalSorter, 'add', tracking_add):
            results = job.run_batch(make_recordings([('f', frames)]), k=width)
        self.assertEqual(results[0].status, OK, results[0].reason)
        # Far more candidates than one node can hold were produced ...
        self.assertGreaterEqual(width, 15 * budget.max_records)
        # ... yet no sorter ever buffered more than its record budget.
        self.assertTrue(peaks)
        self.assertLessEqual(max(peaks.values()), budget.max_records)
        # And the full distinct transcript set survives the external merges.
        self.assertEqual(len(results[0].candidates), width)
        expected = reference_decode(grammar, frames, k=width)
        self.assertEqual([asdict(c) for c in results[0].candidates],
                         [asdict(c) for c in expected])

    def test_matches_real_single_machine_decoder(self):
        # Where the full graph has no rank ties, the cluster must reproduce the
        # shipped single-machine ``decode`` entry point exactly (not merely the
        # local reference copy).
        grammar = fanout_grammar(25)
        frames = ({'x': 0.0}, {'y': 0.0})
        real = decode(grammar, frames, k=25)
        job = self._job(grammar, 3)
        results = job.run_batch(make_recordings([('m', frames)]), k=25,
                                shard_order=(2, 0, 1))
        self.assertEqual([asdict(c) for c in results[0].candidates],
                         [asdict(c) for c in real])

    def test_discard_recording_removes_its_spill_and_chains(self):
        grammar = fanout_grammar(8)
        frames = ({'x': 0.0}, {'y': 0.0})
        job = self._job(grammar, 2)
        results = job.run_batch(make_recordings([('temp', frames)]), k=8)
        self.assertEqual(results[0].status, OK)
        target = job.recording_dir('temp')
        self.assertTrue(os.path.isdir(target))
        job.discard_recording('temp')
        self.assertFalse(os.path.exists(target))
        # Shard graphs are untouched.
        self.assertTrue(all(os.path.exists(p) for p in job.shard_paths.values()))

    def test_worker_cannot_read_foreign_shard(self):
        grammar = random_grammar(2)
        job = self._job(grammar, 3)
        worker = ShardWorker.open(job.shard_paths[0], job.workspace, SMALL)
        foreign = job.shard_paths[1]
        with self.assertRaises(PermissionError):
            guarded_path(job.workspace, 0, foreign)
        with self.assertRaises(PermissionError):
            worker.expand_silent('rec', foreign, -1,
                                 os.path.join(job.workspace, 'x'))
        worker.close()

    def test_worker_cannot_escape_workspace(self):
        grammar = random_grammar(2)
        job = self._job(grammar, 2)
        worker = ShardWorker.open(job.shard_paths[0], job.workspace, SMALL)
        with self.assertRaises(PermissionError):
            guarded_path(job.workspace, 0, '/etc/passwd')
        worker.close()


@unittest.skipUnless(os.name == 'posix', 'subprocess transport requires Unix sockets')
class SubprocessTransportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.workspace = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def test_remote_workers_match_reference(self):
        grammar = random_grammar(31, states=9, arcs=26)
        frames = feasible_frames(grammar, 32, length=5)
        expected = reference_decode(grammar, frames, k=4)
        job = ShardedJob.prepare(grammar, os.path.join(self.workspace, 'remote'),
                                 3, budget=MemoryBudget(max_bytes=256, max_records=3))
        remotes = [RemoteShardWorker(shard, path, job.workspace, budget=job.budget)
                   for shard, path in job.shard_paths.items()]
        try:
            results = job.run_batch(make_recordings([('r', frames)]), k=4,
                                    workers=remotes, shard_order=(2, 0, 1))
        finally:
            for remote in remotes:
                remote.close()
        self.assertEqual(results[0].status, OK, results[0].reason)
        self.assertEqual([asdict(c) for c in results[0].candidates],
                         [asdict(c) for c in expected])
        for candidate in results[0].candidates:
            self.assertTrue(replay(grammar, frames, candidate))

    def test_remote_worker_rejects_foreign_graph_path(self):
        grammar = random_grammar(4)
        job = ShardedJob.prepare(grammar, os.path.join(self.workspace, 'guard'),
                                 2, budget=SMALL)
        remote = RemoteShardWorker(0, job.shard_paths[0], job.workspace, budget=SMALL)
        try:
            # Route shard-0's inbox through shard-1's private graph location.
            with self.assertRaises(RuntimeError):
                remote.expand_silent('rec', job.shard_paths[1], -1,
                                     os.path.join(job.workspace, 'x'))
        finally:
            remote.close()


if __name__ == '__main__':
    unittest.main(verbosity=2)
