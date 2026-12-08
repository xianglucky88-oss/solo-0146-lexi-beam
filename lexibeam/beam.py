from dataclasses import dataclass
from math import isfinite

from .ranking import rank


@dataclass(frozen=True, slots=True)
class Beam:
    width: int | None = None
    delta: float | None = None

    def __post_init__(self):
        if self.width is not None and (type(self.width) is not int or self.width <= 0):
            raise ValueError('beam width must be positive')
        if self.delta is not None and (not isfinite(self.delta) or self.delta < 0):
            raise ValueError('beam delta must be finite and nonnegative')

    def select(self, paths):
        ordered = sorted(paths, key=rank)
        if ordered and self.delta is not None:
            best = ordered[0].cost
            ordered = [item for item in ordered if item.cost - best <= self.delta]
        return tuple(ordered[:self.width])
