"""复诵对账：两份词图的最低合计代价共同转写。

在两份词图的积（交）图上做最佳优先搜索。积图按需展开、永不物化，
任何一端都不枚举自己的全部候选转写（路径数随词图规模指数增长，
放不下也无需放下）；第一个被弹出的"接受"条目即全局最优。

堆键为 (合计代价, 词序列, A 弧序列, B 弧序列) 的规范序：代价之外
的变长序列一律按 shortlex（先比较长度、再比较字典序）。shortlex
在"追加后缀"下保持顺序，因此沿路径扩展键严格增大、先到状态的
路径严格占优，按状态剪枝不会丢掉规范解：
  * 每个积图状态第一次被弹出时，对应键就是到达它的最小键；
  * 第一个被弹出的接受条目就是规范序最小的共同转写——结果唯一，
    与分批方式、送达顺序、弧的传输顺序均无关。
"""
from dataclasses import dataclass
from heapq import heappop, heappush

from .errors import ProductOverflow
from .lattice import adjacency

_STATE, _ACCEPT = 0, 1


def canonical_key(cost, words, arcs_a, arcs_b):
    """共同转写的规范序键：先合计代价，再按 shortlex 比较各变长序列。"""
    return (cost, (len(words), words), (len(arcs_a), arcs_a), (len(arcs_b), arcs_b))


@dataclass(frozen=True, slots=True)
class AlignmentStep:
    word: str
    frame: int  # 该词在本端录音中发射的帧下标（可回放定位）
    cost: float


@dataclass(frozen=True, slots=True)
class EndPath:
    cost: float   # 本端路径总代价（起始 + 弧 + 终止）
    steps: tuple  # AlignmentStep 元组，仅词弧，按发射顺序
    arcs: tuple   # 本端词图弧 id 序列（含 ε），供 replay 审计


@dataclass(frozen=True, slots=True)
class CommonTranscript:
    words: tuple  # 共同转写（口令）
    cost: float   # 合计代价 = ends[0].cost + ends[1].cost
    ends: tuple   # (EndPath, EndPath)，下标 0/1 对应两端的送达角色 A/B


@dataclass(frozen=True, slots=True)
class ReconcileOutcome:
    common: CommonTranscript | None  # None 表示找不到共同转写
    visited: int                     # 访问的积图状态数（内存足迹）
    popped: int                      # 堆弹出次数


def reconcile_pair(lattice_a, lattice_b, *, max_states=None):
    """求两份词图合计代价最低的共同转写；找不到时返回的 common 为 None。

    max_states 是积图状态数安全上限；默认 None 表示精确求解不设限，
    超限抛出 ProductOverflow，绝不静默退化为近似解。
    """
    adj_a, adj_b = adjacency(lattice_a), adjacency(lattice_b)
    heap = []
    for node_a, cost_a in lattice_a.initial.items():
        for node_b, cost_b in lattice_b.initial.items():
            heappush(heap, (canonical_key(cost_a + cost_b, (), (), ()),
                            _STATE, node_a, node_b, -1, -1, -1, -1))
    visited, parent, popped = set(), {}, 0
    while heap:
        (key, kind, node_a, node_b, prev_a, prev_b, arc_a, arc_b) = heappop(heap)
        popped += 1
        if kind == _ACCEPT:
            moves = _unwind(parent, node_a, node_b)
            common = _build(lattice_a, lattice_b, key, moves, (node_a, node_b))
            return ReconcileOutcome(common, len(visited), popped)
        state = (node_a, node_b)
        if state in visited:
            continue
        visited.add(state)
        parent[state] = None if prev_a < 0 else ((prev_a, prev_b), arc_a, arc_b)
        if max_states is not None and len(visited) > max_states:
            raise ProductOverflow(max_states)
        cost, (_, words), (_, arcs_a), (_, arcs_b) = key
        final_a, final_b = lattice_a.finals.get(node_a), lattice_b.finals.get(node_b)
        if final_a is not None and final_b is not None:
            heappush(heap, (canonical_key(cost + final_a + final_b, words, arcs_a, arcs_b),
                            _ACCEPT, node_a, node_b, -1, -1, -1, -1))
        words_a, silent_a = adj_a[node_a]
        words_b, silent_b = adj_b[node_b]
        for number, arc in silent_a:  # ε：仅 A 端前进
            heappush(heap, (canonical_key(cost + arc.cost, words, arcs_a + (number,), arcs_b),
                            _STATE, arc.target, node_b, node_a, node_b, number, -1))
        for number, arc in silent_b:  # ε：仅 B 端前进
            heappush(heap, (canonical_key(cost + arc.cost, words, arcs_a, arcs_b + (number,)),
                            _STATE, node_a, arc.target, node_a, node_b, -1, number))
        for word in sorted(set(words_a) & set(words_b)):  # 词匹配：两端同步前进
            for number_a, arc_a_ in words_a[word]:
                for number_b, arc_b_ in words_b[word]:
                    heappush(heap, (canonical_key(cost + arc_a_.cost + arc_b_.cost, words + (word,),
                                                  arcs_a + (number_a,), arcs_b + (number_b,)),
                                    _STATE, arc_a_.target, arc_b_.target,
                                    node_a, node_b, number_a, number_b))
    return ReconcileOutcome(None, len(visited), popped)


def _unwind(parent, node_a, node_b):
    moves, state = [], (node_a, node_b)
    while parent[state] is not None:
        previous, arc_a, arc_b = parent[state]
        moves.append((arc_a, arc_b))
        state = previous
    moves.reverse()
    return moves


def _build(lattice_a, lattice_b, key, moves, meeting):
    cost, (_, words), _, _ = key
    ends = []
    for lattice, side, node in ((lattice_a, 0, meeting[0]), (lattice_b, 1, meeting[1])):
        total, steps, arcs = 0.0, [], []
        for move in moves:
            number = move[side]
            if number < 0:
                continue
            arc = lattice.arcs[number]
            arcs.append(number)
            total += arc.cost
            if arc.word is not None:
                steps.append(AlignmentStep(arc.word, arc.frame, arc.cost))
        if arcs:  # 该侧至少走过一条弧：补上起始与终止代价
            first, last = lattice.arcs[arcs[0]], lattice.arcs[arcs[-1]]
            total += lattice.initial[first.source] + lattice.finals[last.target]
        else:     # 空共同转写的边界：该侧停留在同一节点
            total += lattice.initial[node] + lattice.finals[node]
        ends.append(EndPath(total, tuple(steps), tuple(arcs)))
    return CommonTranscript(words, cost, tuple(ends))
