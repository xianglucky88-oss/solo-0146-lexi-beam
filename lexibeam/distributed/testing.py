"""Deterministic random lattice generator used by the distributed tests."""

from __future__ import annotations

import random

from ..arc import Arc
from ..grammar import Grammar

TOKENS = ('a', 'b', 'c', 'd')
WORDS = ('alpha', 'bravo', 'charlie', 'delta', 'echo')


def random_grammar(seed, *, states=8, arcs=22, finals=2):
    rng = random.Random(seed)
    names = [f's{i}' for i in range(states)]
    start = names[0]
    final_names = rng.sample(names[1:], k=min(finals, states - 1))
    finals = {name: rng.choice((0.0, 0.25, 0.5)) for name in final_names}
    built = []
    # Guarantee a labelled spine so an accepting path always exists.
    spine = [start] + rng.sample(names[1:], k=min(2, states - 1))
    if spine[-1] not in finals:
        finals[spine[-1]] = 0.0
    cursor = 0
    while cursor < len(spine) - 1:
        built.append(Arc(spine[cursor], spine[cursor + 1],
                         rng.choice(TOKENS), rng.choice(WORDS),
                         rng.choice((0.0, 0.1, 0.2))))
        cursor += 1
    seen = set(built)
    while len(built) < arcs:
        source = rng.choice(names)
        target = rng.choice(names)
        silent = rng.random() < 0.3
        token = None if silent else rng.choice(TOKENS)
        emit = None if silent else rng.choice(WORDS)
        arc = Arc(source, target, token, emit,
                  rng.choice((0.0, 0.05, 0.25, 0.75)))
        if arc in seen:
            continue
        seen.add(arc)
        built.append(arc)
    return Grammar.compile(start, finals, built)


def random_frames(seed, length, tokens=TOKENS, *, dense=False):
    rng = random.Random(seed)
    frames = []
    for _ in range(length):
        frame = {token: round(rng.random(), 3) for token in tokens
                 if dense or rng.random() > 0.25}
        if not frame:
            frame = {tokens[0]: 0.1}
        frames.append(frame)
    return tuple(frames)


def feasible_frames(grammar, seed, length):
    """Frames covering every grammar token so an accepting path stays open."""
    tokens = tuple(sorted(grammar.vocabulary)) or TOKENS
    return random_frames(seed, length, tokens, dense=True)


def cyclic_cross_shard_grammar():
    """Silent cycle and labelled loop that must hop shards on every step."""
    arcs = (
        Arc('s0', 's1', None),                 # silent cross-shard edge
        Arc('s1', 's0', None, cost=0.1),       # silent cycle back
        Arc('s0', 's2', 'a', 'one'),
        Arc('s2', 's3', 'b', 'two'),
        Arc('s3', 's0', 'c', 'loop', 0.2),     # labelled cross-shard loop
        Arc('s2', 's4', 'd', 'end', 0.4),
    )
    return Grammar.compile('s0', {'s4': 0.0, 's0': 0.6}, arcs)


def fanout_grammar(width):
    """One frame explodes into ``width`` distinct identities that reconverge.

    Every branch has a unique arc id and a distinct fractional cost, so no rank
    ties are possible; this is used to prove resident memory stays bounded even
    when one frame produces far more candidates than any node can hold.
    """
    arcs = [Arc('start', f'mid{i}', 'x', f'w{i}', (i + 1) / (width * 100.0))
            for i in range(width)]
    arcs += [Arc(f'mid{i}', 'end', 'y', 'stop') for i in range(width)]
    finals = {'end': 0.0}
    return Grammar.compile('start', finals, arcs)
