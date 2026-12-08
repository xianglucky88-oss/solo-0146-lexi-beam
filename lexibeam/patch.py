from .observation import freeze_frame
from .room import EditWindow
from .step import push_frame


def apply_suffix(grammar, beam, prefix, room, position, suffix):
    states, previous = room.through(position)
    candidate = list(states)
    fresh_frames = tuple(freeze_frame(frame) for frame in suffix)
    for frame in fresh_frames:
        candidate.append(push_frame(grammar, beam, prefix, candidate[-1], frame))
    return EditWindow(tuple(candidate), previous + fresh_frames)
