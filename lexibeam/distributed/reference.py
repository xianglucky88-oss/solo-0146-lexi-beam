"""Full-graph reference decoder with the same canonical ordering as the cluster.

This module deliberately stays single-machine and in-memory.  It mirrors
``lexibeam.batch.decode`` step for step (epsilon closure, labelled scan,
identity merge, beam select, finalization) but resolves equal-cost,
equal-identity hypotheses by the complete ``(frame, arc_id)`` step sequence,
which is exactly what the distributed reduction does via chain logs.  Tests use
it to prove that sharding and response order cannot change content, ranking,
cost or alignment.
"""

from __future__ import annotations

import heapq
from itertools import count

from ..beam import Beam
from ..constraints import PrefixConstraint
from ..costs import cost_sum
from ..errors import DeadFrontier, Incomplete
from ..state import Hypothesis
from ..trail import Trail, unwind


def _steps_of(item):
    return unwind(item.trail) if item.trail is not None else ()


def _rank(item):
    return item.cost, item.words, item.state


def _canonical_better(item, other):
    """Identity-merge comparator matching ``records.better``.

    The first component is the exact single-machine ``rank``.  A complete
    ``(frame, global_arc_id)`` step comparison only breaks genuine rank ties,
    which the in-memory decoder resolves by iteration order; the global arc id
    makes that choice independent of shard layout and response order.
    """
    if _rank(item) != _rank(other):
        return _rank(item) < _rank(other)
    left, right = _steps_of(item), _steps_of(other)
    if left != right:
        return left < right
    return item.state < other.state


def _merge(children):
    best = {}
    for item in children:
        old = best.get(item.identity)
        if old is None or _canonical_better(item, old):
            best[item.identity] = item
    return list(best.values())


def _follow(item, arc_id, arc, position, acoustic=0.0):
    emitted = arc.emit is not None
    return Hypothesis(
        arc.target,
        item.words + ((arc.emit,) if emitted else ()),
        cost_sum(item.cost, arc.cost, acoustic),
        Trail(item.trail, arc_id, position),
        item.emitted_at + ((position,) if emitted else ()))


def _closure(grammar, seeds, position):
    best = {item.identity: item for item in seeds}
    queue = []
    serial = count()
    for item in best.values():
        heapq.heappush(queue, (_rank(item), next(serial), item))
    while queue:
        _, _, item = heapq.heappop(queue)
        if best[item.identity] is not item:
            continue
        for arc_id, arc in grammar.silent.get(item.state, ()):
            if arc.target not in grammar.productive:
                continue
            child = _follow(item, arc_id, arc, position)
            old = best.get(child.identity)
            if old is None or _canonical_better(child, old):
                best[child.identity] = child
                heapq.heappush(queue, (_rank(child), next(serial), child))
    return tuple(best.values())


def _beam_select(paths, beam):
    """Canonical beam: exact ``Beam`` rank, step tuple only breaks rank ties."""
    ordered = sorted(paths, key=lambda item: (_rank(item), _steps_of(item)))
    if ordered and beam.delta is not None:
        best = ordered[0].cost
        ordered = [item for item in ordered if item.cost - best <= beam.delta]
    return tuple(ordered[:beam.width])

def reference_decode(grammar, frames, *, k=1, beam=Beam(), prefix=PrefixConstraint()):
    paths = _closure(grammar, (Hypothesis(grammar.start),), -1)
    survivors = _beam_select(paths, beam)
    for position, observation in enumerate(frames):
        children = []
        for item in survivors:
            for token in sorted(grammar.labelled.get(item.state, {}).keys() & observation.keys()):
                for arc_id, arc in grammar.labelled[item.state][token]:
                    if arc.target in grammar.productive:
                        child = _follow(item, arc_id, arc, position, observation[token])
                        if prefix.compatible(child.words):
                            children.append(child)
        merged = _merge(children)
        if not merged:
            raise DeadFrontier(position)
        expanded = _closure(grammar, merged, position)
        survivors = _beam_select(expanded, beam)
        if not survivors:
            raise DeadFrontier(position)

    accepting = []
    for item in survivors:
        if item.state in grammar.finals and prefix.complete(item.words):
            accepting.append((cost_sum(item.cost, grammar.finals[item.state]), item))
    # Word-level dedup uses the same Ending/cost ordering as finalize.n_best:
    # (final_cost, words, state); different states for the same transcript are
    # therefore chosen by state name, never by the step tie break.
    ending_rank = lambda pair: (pair[0], pair[1].words, pair[1].state)
    unique = {}
    for final_cost, item in accepting:
        words = item.words
        if words not in unique or ending_rank((final_cost, item)) < ending_rank(unique[words]):
            unique[words] = (final_cost, item)
    if not unique:
        raise Incomplete('no retained path ends in an accepting state')
    ordered = sorted(unique.values(), key=ending_rank)
    from ..transcript import Transcript
    return tuple(Transcript(item.words, final_cost, item.state,
                            item.emitted_at, _steps_of(item))
                 for final_cost, item in ordered[:k])
