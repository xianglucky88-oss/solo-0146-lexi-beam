from dataclasses import dataclass
from math import isfinite
from types import MappingProxyType

from .partition import partition
from .reachable import reach


@dataclass(frozen=True, slots=True)
class Grammar:
    start: str
    finals: MappingProxyType
    silent: MappingProxyType
    labelled: MappingProxyType
    productive: frozenset[str]
    vocabulary: frozenset[str]
    arcs: tuple

    @classmethod
    def compile(cls, start, finals, arcs):
        if not isinstance(start, str) or not start or not finals:
            raise ValueError('grammar needs a start state and at least one final state')
        if any(not isinstance(key, str) or not key or not isfinite(cost) or cost < 0
               for key, cost in finals.items()):
            raise ValueError('invalid final-state costs')
        ordered = tuple(arcs)
        productive = reach(tuple(finals), ordered, reverse=True) & reach((start,), ordered)
        if start not in productive:
            raise ValueError('no accepting path from start')
        silent, labelled = partition(ordered)
        vocabulary = frozenset(arc.token for arc in ordered if arc.token is not None)
        return cls(start, MappingProxyType(dict(finals)), silent, labelled, productive, vocabulary, ordered)
