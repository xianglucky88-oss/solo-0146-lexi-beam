from .batch import decode
from .errors import DeadFrontier, Incomplete


def compare_beam(grammar, frames, beam, *, k=3):
    observations = tuple(frames)
    exact = decode(grammar, observations, k=k)
    try:
        approximate = decode(grammar, observations, k=k, beam=beam)
    except (DeadFrontier, Incomplete):
        approximate = ()
    reference = {item.words for item in exact}
    return exact, approximate, sum(item.words in reference for item in approximate) / len(reference)
