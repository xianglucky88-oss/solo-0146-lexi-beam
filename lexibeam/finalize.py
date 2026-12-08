from dataclasses import dataclass

from .costs import cost_sum
from .errors import Incomplete
from .ranking import best_by
from .trail import unwind
from .transcript import Transcript


@dataclass(frozen=True, slots=True)
class Ending:
    path: object
    cost: float


def end_rank(ending):
    return ending.cost, ending.path.words, ending.path.state


def n_best(grammar, frontier, prefix, k):
    if type(k) is not int or k < 1:
        raise ValueError('k must be positive')
    accepting = [Ending(item, cost_sum(item.cost, grammar.finals[item.state]))
                 for item in frontier.paths if item.state in grammar.finals and prefix.complete(item.words)]
    unique = best_by(accepting, lambda ending: ending.path.words, end_rank)
    if not unique:
        raise Incomplete('no retained path ends in an accepting state with the required prefix')
    best = sorted(unique.values(), key=end_rank)[:k]
    return tuple(Transcript(row.path.words, row.cost, row.path.state,
                            row.path.emitted_at, unwind(row.path.trail)) for row in best)
