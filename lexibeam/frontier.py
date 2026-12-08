from dataclasses import dataclass

from .work import StepWork


@dataclass(frozen=True, slots=True)
class FrameState:
    position: int
    paths: tuple
    work: StepWork
