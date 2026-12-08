from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class StepWork:
    consuming_arcs: int = 0
    silent_arcs: int = 0
    merged: int = 0
    pruned: int = 0
    survivors: int = 0
