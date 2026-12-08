from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True, slots=True)
class Arc:
    source: str
    target: str
    token: str | None
    emit: str | None = None
    cost: float = 0.0

    def __post_init__(self):
        if any(not isinstance(x, str) or not x for x in (self.source, self.target)):
            raise ValueError('arc endpoints require names')
        if any(x is not None and (not isinstance(x, str) or not x) for x in (self.token, self.emit)):
            raise ValueError('present labels must be nonempty strings')
        if self.token is None and self.emit is not None:
            raise ValueError('only frame-consuming arcs may emit text')
        if not isfinite(self.cost) or self.cost < 0:
            raise ValueError('arc cost must be finite and nonnegative')
