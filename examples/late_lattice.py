from dataclasses import asdict
import json

from lexibeam import Arc, Beam, EditLimit, Grammar, PrefixConstraint, Stream, decode
from lexibeam.audit import replay
from lexibeam.coverage import inspect
from lexibeam.errors import DeadFrontier
from lexibeam.lookahead import minimum_tail_cost
from lexibeam.oracle import compare_beam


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
    frames = ({'wake': 0.}, {'go': .5, 'rotate': .75}, {'confirm': 0.})
    independent = decode(grammar, frames, k=4, prefix=prefix)
    assert [value.words[-1] for value in independent] == ['advance', 'turn']
    assert [value.cost for value in independent] == [.5, .75]
    assert all(replay(grammar, frames, result) for result in independent)
    stream = Stream(grammar, prefix=prefix, window=EditLimit(3))
    stream.append(frames[:2])
    committed = stream.commit(1)
    assert committed.committed_words == ('robot',)
    stream.append(frames[2:])
    assert stream.results(4) == independent
    changed = frames[:1] + ({'go': 2., 'rotate': .25},) + frames[2:]
    stream.replace(1, changed[1:])
    revised = stream.results(4)
    assert revised == decode(grammar, changed, k=4, prefix=prefix)
    assert revised[0].words == ('robot', 'turn')
    previous = stream.progress()
    try:
        stream.replace(1, ({'go': .1}, {'impossible': 0.}))
    except DeadFrontier as error:
        assert error.position == 2
    else:
        raise AssertionError('invalid suffix published')
    assert stream.progress() == previous and stream.results(4) == revised
    try:
        stream.replace(0, changed)
    except ValueError:
        pass
    else:
        raise AssertionError('a committed frame was rewritten')
    coverage = inspect(grammar)
    assert coverage.unreachable == ('off',) and coverage.dead_ends == ('unused',)
    assert minimum_tail_cost(grammar)['shortcut'] == .75
    comparison = compare_beam(grammar, frames, Beam(width=2), k=4)
    assert comparison[2] == .5
    print(json.dumps({'before': [asdict(x) for x in independent], 'revision': asdict(revised[0]),
                      'committed': asdict(committed), 'coverage': asdict(coverage), 'beam_recall': comparison[2]},
                     sort_keys=True))


if __name__ == '__main__':
    main()
