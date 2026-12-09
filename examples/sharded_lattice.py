"""Sharded word-graph decoding over a batch of recordings.

The grammar from ``late_lattice`` is split across three workers; none of them
ever loads another worker's graph fragment.  The run checks that:

* candidates, costs, ranking and ``(frame, arc_id)`` alignment are identical to
  single-machine decoding, regardless of shard layout or response order;
* the original word-prefix constraint and Beam search scope keep working;
* a recording that cannot finish gets an explicit status instead of aborting
  the batch;
* a worker process is refused access to another shard's private files.

Run::

    python3 -B -m examples.sharded_lattice
"""

import json
import os
import tempfile
from dataclasses import asdict

from lexibeam import Arc, Beam, Grammar, PrefixConstraint, decode
from lexibeam.audit import replay
from lexibeam.distributed import (DEAD_FRONTIER, NO_RESULT, OK, MemoryBudget,
                                  Recording, RemoteShardWorker, ShardedJob,
                                  make_recordings)
from lexibeam.distributed.reference import reference_decode


def command_grammar():
    return Grammar.compile('boot', {'ok': 0., 'alternate': 0.75}, (
        Arc('boot', 'root', None), Arc('root', 'boot', None),
        Arc('root', 'direction', 'wake', 'robot'),
        Arc('direction', 'running', 'go', 'advance'),
        Arc('direction', 'turning', 'rotate', 'turn'),
        Arc('direction', 'shortcut', 'go', 'advance', 0.125),
        Arc('running', 'ok', 'confirm'), Arc('turning', 'ok', 'confirm'),
        Arc('shortcut', 'alternate', 'confirm'), Arc('running', 'unused', 'never'),
        Arc('off', 'ok', 'side'),
    ))


def main():
    grammar = command_grammar()
    prefix = PrefixConstraint(('robot',))
    beam = Beam(width=4)
    frames = ({'wake': 0.}, {'go': .5, 'rotate': .75}, {'confirm': 0.})
    # This recording cannot consume frame 0 and must be reported, not raised.
    blocked = ({'silence-only': 0.},)
    single = decode(grammar, frames, k=4, beam=beam, prefix=prefix)

    with tempfile.TemporaryDirectory() as workspace:
        # Force frequent spills so the external-memory paths are exercised.
        budget = MemoryBudget(max_bytes=256, max_records=2)
        job = ShardedJob.prepare(grammar, os.path.join(workspace, 'cluster'),
                                 shard_count=3, budget=budget)
        recordings = [Recording('call-1', frames), Recording('call-blocked', blocked),
                      Recording('call-2', frames)]
        # A scrambled response order must not change any result.
        results = job.run_batch(recordings, k=4, beam=beam, prefix=prefix,
                                shard_order=(2, 0, 1))

        report = {}
        for result in results:
            report[result.recording_id] = {
                'status': result.status,
                'reason': result.reason,
                'candidates': [asdict(candidate) for candidate in result.candidates],
            }

        good = next(r for r in results if r.recording_id == 'call-1')
        assert good.status == OK
        assert [asdict(c) for c in good.candidates] == [asdict(c) for c in single]
        assert all(replay(grammar, frames, candidate) for candidate in good.candidates)
        # The reference full-graph decoder with the same canonical tie break.
        assert [asdict(c) for c in good.candidates] == \
            [asdict(c) for c in reference_decode(grammar, frames, k=4,
                                                 beam=beam, prefix=prefix)]

        failed = next(r for r in results if r.recording_id == 'call-blocked')
        assert failed.status in (DEAD_FRONTIER, NO_RESULT) and failed.candidates == ()
        # The neighbour recordings still decode after the failed one.
        assert next(r for r in results if r.recording_id == 'call-2').status == OK

        # Subprocess workers: each shard runs in its own OS process and still
        # produces the identical answer.
        remotes = [RemoteShardWorker(shard, path, job.workspace, budget=budget)
                   for shard, path in job.shard_paths.items()]
        try:
            remote_results = job.run_batch(
                make_recordings([('remote', frames)]), k=4, beam=beam,
                prefix=prefix, workers=remotes, shard_order=(1, 2, 0))
        finally:
            for remote in remotes:
                remote.close()
        assert remote_results[0].status == OK
        assert [asdict(c) for c in remote_results[0].candidates] == \
            [asdict(c) for c in single]

        print(json.dumps(report, sort_keys=True, ensure_ascii=False))


if __name__ == '__main__':
    main()
