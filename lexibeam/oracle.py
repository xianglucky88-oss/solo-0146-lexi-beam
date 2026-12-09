from .batch import decode
from .errors import DeadFrontier, Incomplete
from .lattice import adjacency
from .reconcile import canonical_key


def compare_beam(grammar, frames, beam, *, k=3):
    observations = tuple(frames)
    exact = decode(grammar, observations, k=k)
    try:
        approximate = decode(grammar, observations, k=k, beam=beam)
    except (DeadFrontier, Incomplete):
        approximate = ()
    reference = {item.words for item in exact}
    return exact, approximate, sum(item.words in reference for item in approximate) / len(reference)


def common_enumerated(lattice_a, lattice_b, *, limit=1_000_000):
    """枚举两词图的全部候选求最低合计代价共同转写（仅小规模校验用）。

    返回 (words, cost, arcs_a, arcs_b) 或 None（无共同转写）；规范序与
    `reconcile_pair` 一致（`canonical_key`）。候选总数超过 limit 时抛
    ValueError——生产路径不可依赖本函数。
    """
    sides = []
    for lattice in (lattice_a, lattice_b):
        adj = adjacency(lattice)
        best, seen = {}, 0
        stack = [(node, cost, (), ()) for node, cost in lattice.initial.items()]
        while stack:
            at, cost, words, arcs = stack.pop()
            final = lattice.finals.get(at)
            if final is not None:
                candidate = (cost + final, (len(arcs), arcs))
                if words not in best or candidate < best[words]:
                    best[words] = candidate
            words_adj, silent = adj[at]
            for number, arc in silent:
                stack.append((arc.target, cost + arc.cost, words, arcs + (number,)))
            for word in words_adj:
                for number, arc in words_adj[word]:
                    stack.append((arc.target, cost + arc.cost, words + (word,), arcs + (number,)))
            seen += 1
            if seen > limit:
                raise ValueError('too many lattice paths to enumerate')
        sides.append(best)
    best_a, best_b = sides
    common = None
    for words in set(best_a) & set(best_b):
        (cost_a, (_, arcs_a)), (cost_b, (_, arcs_b)) = best_a[words], best_b[words]
        candidate = canonical_key(cost_a + cost_b, words, arcs_a, arcs_b)
        if common is None or candidate < common[0]:
            common = (candidate, words, cost_a + cost_b, arcs_a, arcs_b)
    return None if common is None else common[1:]
