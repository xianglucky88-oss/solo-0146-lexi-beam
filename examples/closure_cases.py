import json
import sys

from lexibeam import Arc, Beam, EditLimit, Grammar, PrefixConstraint, Stream, decode
from lexibeam.audit import replay
from lexibeam.errors import Incomplete
from lexibeam.oracle import compare_beam


def ending():
    grammar = Grammar.compile('a', {'yes': .75, 'other': 0.}, (
        Arc('a', 'b', None), Arc('b', 'a', None),
        Arc('a', 'yes', 'm', 'close'), Arc('b', 'other', 'm', 'close', .25),
        Arc('b', 'other', 'n', 'open', .5),
    ))
    frames = ({'m': 0., 'n': 0.},)
    results = decode(grammar, frames, k=2, prefix=PrefixConstraint(('close',)))
    assert len(results) == 1 and results[0].state == 'other' and results[0].cost == .25
    assert replay(grammar, frames, results[0])
    assert compare_beam(grammar, frames, Beam(width=1), k=2)[2] == .5
    try:
        decode(grammar, (), prefix=PrefixConstraint(('close',)))
    except Incomplete:
        return results[0].steps
    raise AssertionError('accepted an unconsumed prefix')


def ceiling():
    grammar = Grammar.compile('hold', {'hold': 0}, (Arc('hold', 'hold', 'frame', 'tick'),))
    stream = Stream(grammar, window=EditLimit(2))
    visited = []

    def unbounded():
        while True:
            visited.append(len(visited))
            yield {'frame': .125}

    try:
        stream.append(unbounded())
    except ValueError:
        assert len(visited) == 3 and stream.progress().position == 0
    else:
        raise AssertionError('unbounded frame source escaped its edit window')
    for index in range(10):
        stream.append(({'frame': .125},))
        stream.commit(index + 1)
    result = stream.results()[0]
    assert result.words == ('tick',) * 10 and result.cost == 1.25
    assert replay(grammar, ({'frame': .125},) * 10, result)
    return {'position': stream.progress().position, 'retained_frame_states': len(stream.work())}


if __name__ == '__main__':
    scenarios = {'ending': ending, 'ceiling': ceiling}
    chosen = sys.argv[1:] or tuple(scenarios)
    print(json.dumps({case: scenarios[case]() for case in chosen}, sort_keys=True))
