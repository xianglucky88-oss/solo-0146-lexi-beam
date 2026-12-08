import heapq
from itertools import count

from .advance import follow
from .ranking import best_by, rank


def epsilon_closure(grammar, seeds, position):
    best = best_by(seeds, lambda item: item.identity)
    serial = count()
    queue = [(rank(item), next(serial), item) for item in best.values()]
    heapq.heapify(queue)
    scanned = 0
    while queue:
        _, _, item = heapq.heappop(queue)
        if best[item.identity] is not item:
            continue
        for number, arc in grammar.silent.get(item.state, ()):
            scanned += 1
            if arc.target not in grammar.productive:
                continue
            child = follow(item, number, arc, position)
            old = best.get(child.identity)
            if old is None or child.cost < old.cost:
                best[child.identity] = child
                heapq.heappush(queue, (rank(child), next(serial), child))
    return tuple(best.values()), scanned
