from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Transcript:
    words: tuple[str, ...]
    cost: float
    state: str
    alignment: tuple[int, ...]
    steps: tuple[tuple[int, int], ...]
