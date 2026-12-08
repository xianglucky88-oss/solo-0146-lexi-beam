from .costs import cost_sum
from .state import Hypothesis
from .trail import Trail


def follow(item, number, arc, position, acoustic_cost=0.0):
    emitted = arc.emit is not None
    return Hypothesis(arc.target,
                      item.words + (arc.emit,) if emitted else item.words,
                      cost_sum(item.cost, arc.cost, acoustic_cost),
                      Trail(item.trail, number, position),
                      item.emitted_at + (position,) if emitted else item.emitted_at)
