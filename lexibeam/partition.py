from collections import defaultdict
from types import MappingProxyType


def partition(arcs):
    silent = defaultdict(list)
    labelled = defaultdict(lambda: defaultdict(list))
    for number, arc in enumerate(arcs):
        if arc.token is None:
            silent[arc.source].append((number, arc))
        else:
            labelled[arc.source][arc.token].append((number, arc))
    return (
        MappingProxyType({state: tuple(row) for state, row in silent.items()}),
        MappingProxyType({state: MappingProxyType({t: tuple(row) for t, row in tokens.items()})
                          for state, tokens in labelled.items()}),
    )
