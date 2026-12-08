from dataclasses import dataclass

from .trail import Trail


@dataclass(frozen=True, slots=True)
class Hypothesis:
    state: str
    words: tuple[str, ...] = ()
    cost: float = 0.0
    trail: Trail | None = None
    emitted_at: tuple[int, ...] = ()

    @property
    def identity(self):
        return self.state, self.words
