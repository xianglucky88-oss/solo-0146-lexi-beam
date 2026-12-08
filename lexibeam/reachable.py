from collections import defaultdict, deque


def reach(start, arcs, *, reverse=False):
    adjacency = defaultdict(list)
    for arc in arcs:
        origin, destination = (arc.target, arc.source) if reverse else (arc.source, arc.target)
        adjacency[origin].append(destination)
    queue = deque(start)
    found = set(start)
    while queue:
        for neighbour in adjacency[queue.popleft()]:
            if neighbour not in found:
                found.add(neighbour)
                queue.append(neighbour)
    return frozenset(found)
