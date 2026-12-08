from .agreement import shared_words


def seal(room, position, already):
    states, _ = room.through(position)
    frontier = states[-1]
    common = shared_words(frontier)
    if common[:len(already)] != already:
        raise RuntimeError('frontier lost a committed word')
    return room.trim(position), common
