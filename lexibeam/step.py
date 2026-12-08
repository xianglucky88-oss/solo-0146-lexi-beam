from .emissions import labelled_children
from .epsilon import epsilon_closure
from .errors import DeadFrontier
from .frontier import FrameState
from .ranking import best_by
from .state import Hypothesis
from .work import StepWork


def open_frontier(grammar, beam):
    paths, silent = epsilon_closure(grammar, (Hypothesis(grammar.start),), -1)
    picked = beam.select(paths)
    return FrameState(0, picked, StepWork(silent_arcs=silent, pruned=len(paths) - len(picked), survivors=len(picked)))


def push_frame(grammar, beam, prefix, state, observation):
    paths, consuming = labelled_children(grammar, state.paths, observation, state.position)
    legal = [item for item in paths if prefix.compatible(item.words)]
    merged = best_by(legal, lambda item: item.identity)
    expanded, silent = epsilon_closure(grammar, merged.values(), state.position)
    survivors = beam.select(expanded)
    if not survivors:
        raise DeadFrontier(state.position)
    work = StepWork(consuming, silent, len(legal) - len(merged), len(expanded) - len(survivors), len(survivors))
    return FrameState(state.position + 1, survivors, work)
