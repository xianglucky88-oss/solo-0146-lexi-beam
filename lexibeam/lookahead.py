import heapq
from collections import defaultdict

from .costs import cost_sum


def minimum_tail_cost(grammar):
    incoming = defaultdict(list)
    for arc in grammar.arcs:
        incoming[arc.target].append((arc.source, arc.cost))
    best = dict(grammar.finals)
    queue = [(score, state) for state, score in best.items()]
    heapq.heapify(queue)
    while queue:
        score, state = heapq.heappop(queue)
        if best[state] != score:
            continue
        for previous, cost in incoming[state]:
            projected = cost_sum(score, cost)
            if previous not in best or projected < best[previous]:
                best[previous] = projected
                heapq.heappush(queue, (projected, previous))
    return {key: best[key] for key in sorted(grammar.productive)}
