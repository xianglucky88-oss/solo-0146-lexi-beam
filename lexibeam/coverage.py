from dataclasses import dataclass

from .reachable import reach


@dataclass(frozen=True, slots=True)
class Coverage:
    productive_states: tuple[str, ...]
    unreachable: tuple[str, ...]
    dead_ends: tuple[str, ...]
    never_consumed_tokens: tuple[str, ...]


def inspect(grammar):
    states = {grammar.start, *grammar.finals}
    reachable = reach((grammar.start,), grammar.arcs)
    used = set()
    for arc in grammar.arcs:
        states.update((arc.source, arc.target))
        if arc.source in grammar.productive and arc.target in grammar.productive and arc.token is not None:
            used.add(arc.token)
    return Coverage(tuple(sorted(grammar.productive)), tuple(sorted(states - reachable)),
                    tuple(sorted(reachable - grammar.productive)), tuple(sorted(grammar.vocabulary - used)))
