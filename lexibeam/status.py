from dataclasses import dataclass

from .agreement import shared_words


@dataclass(frozen=True, slots=True)
class Progress:
    position: int
    committed_through: int
    committed_words: tuple[str, ...]
    shared_words: tuple[str, ...]
    live_hypotheses: int


def show(room, committed):
    return Progress(room.last.position, room.first, committed,
                    shared_words(room.last), len(room.last.paths))
