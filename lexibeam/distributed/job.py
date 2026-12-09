"""Batch decoding over a sharded word graph.

One recording never aborts the batch: failures are captured as an explicit
:class:`RecordingResult` with a machine-readable status.  Workers are shared
across recordings, but each recording gets private spill and chain directories.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from itertools import count

from ..beam import Beam
from ..constraints import PrefixConstraint
from ..errors import DeadFrontier, Incomplete
from .coordinator import ShardedDecoder
from .shard import ShardPlan, write_shards
from .spill import MemoryBudget
from .worker import ShardWorker

OK = 'ok'
NO_RESULT = 'no_result'          # legal lattice, but no retained accepting path
DEAD_FRONTIER = 'dead_frontier'  # prefix/beam left no path consuming some frame
FAILED = 'failed'                # infrastructure or bad input; reason attached


@dataclass(frozen=True, slots=True)
class Recording:
    recording_id: str
    frames: tuple


@dataclass(frozen=True, slots=True)
class RecordingResult:
    recording_id: str
    status: str
    candidates: tuple = ()
    reason: str | None = None
    details: dict = field(default_factory=dict)

    @property
    def ok(self):
        return self.status == OK


@dataclass(frozen=True, slots=True)
class ShardedJob:
    workspace: str
    plan: ShardPlan
    shard_paths: dict
    budget: MemoryBudget

    @classmethod
    def prepare(cls, grammar, workspace, shard_count, *, assignment=None,
                budget=None):
        budget = budget or MemoryBudget()
        plan = ShardPlan.build(grammar, shard_count, assignment)
        os.makedirs(workspace, exist_ok=True)
        shard_paths = write_shards(
            grammar, plan, os.path.join(workspace, 'shards'))
        return cls(os.path.abspath(workspace), plan, shard_paths, budget)

    def open_workers(self):
        return [ShardWorker.open(self.shard_paths[shard], self.workspace, self.budget)
                for shard in range(self.plan.shard_count)]

    def recording_dir(self, recording_id):
        return os.path.join(self.workspace, 'recordings', recording_id)

    def discard_recording(self, recording_id):
        """Delete one recording's spill runs and chain logs (bounded disk)."""
        import shutil
        path = self.recording_dir(recording_id)
        if os.path.isdir(path):
            shutil.rmtree(path)
        return recording_id

    def run_batch(self, recordings, *, k=1, beam=Beam(),
                  prefix=PrefixConstraint(), shard_order=None, workers=None):
        owned_workers = workers is None
        workers = workers or self.open_workers()
        try:
            return tuple(self._run_one(workers, recording, k, beam, prefix, shard_order)
                         for recording in recordings)
        finally:
            if owned_workers:
                for worker in workers:
                    worker.close()

    def _run_one(self, workers, recording, k, beam, prefix, shard_order):
        decoder = ShardedDecoder(workers, self.plan, self.workspace,
                                 beam=beam, prefix=prefix, budget=self.budget,
                                 shard_order=shard_order)
        try:
            candidates = decoder.decode(recording.recording_id,
                                        recording.frames, k=k)
        except DeadFrontier as error:
            return RecordingResult(recording.recording_id, DEAD_FRONTIER,
                                   reason=str(error),
                                   details={'frame': error.position})
        except Incomplete as error:
            return RecordingResult(recording.recording_id, NO_RESULT,
                                   reason=str(error))
        except (OSError, PermissionError, KeyError, ValueError, RuntimeError) as error:
            return RecordingResult(recording.recording_id, FAILED,
                                   reason=f'{type(error).__name__}: {error}')
        finally:
            for worker in workers:
                worker.close_recording(recording.recording_id)
        if not candidates:
            return RecordingResult(recording.recording_id, NO_RESULT,
                                   reason='no accepting hypothesis was retained')
        return RecordingResult(recording.recording_id, OK, candidates)


def make_recordings(items):
    """Build recordings from (id, frames) pairs or plain frame iterables."""
    serial = count()
    output = []
    for item in items:
        if isinstance(item, Recording):
            output.append(item)
        elif isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str):
            output.append(Recording(item[0], tuple(item[1])))
        else:
            output.append(Recording(f'rec-{next(serial):04d}', tuple(item)))
    return tuple(output)
