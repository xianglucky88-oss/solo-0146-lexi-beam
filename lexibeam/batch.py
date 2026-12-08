from .beam import Beam
from .constraints import PrefixConstraint
from .finalize import n_best
from .observation import freeze_frame
from .step import open_frontier, push_frame


def decode(grammar, frames, *, k=1, beam=Beam(), prefix=PrefixConstraint()):
    state = open_frontier(grammar, beam)
    for observation in frames:
        state = push_frame(grammar, beam, prefix, state, freeze_frame(observation))
    return n_best(grammar, state, prefix, k)
