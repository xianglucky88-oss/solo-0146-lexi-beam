from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Trail:
    previous: 'Trail | None'
    arc_id: int
    frame: int


def unwind(tail):
    steps = []
    while tail is not None:
        steps.append((tail.frame, tail.arc_id))
        tail = tail.previous
    return tuple(reversed(steps))
