"""完整词图：一端录音的全部候选转写的紧凑表示。

端侧用 `extract_lattice` 把本地观测帧精确（不剪枝）解码成词图：
节点是 (帧位置, 文法状态)，弧携带词标签（或 ε）、代价与帧下标。
词图规模是 帧数×状态数 的多项式，而词图所表示的候选转写（路径）
数量随长度指数增长——任何一端都不枚举全部候选，只交换词图本身；
原始观测帧留在所属端。

弧按规范键排序，arc_id 即其在 `arcs` 中的下标；`from_dict` 会重新
规范化，因此弧在传输/落盘时的先后顺序不影响对账结果。
"""
from dataclasses import dataclass
from heapq import heappop, heappush
from math import inf, isfinite
from types import MappingProxyType

from .observation import freeze_frame

LATTICE_FORMAT = 'lexibeam-lattice/1'


@dataclass(frozen=True, slots=True)
class LatticeArc:
    source: int
    target: int
    word: str | None  # None 表示 ε（该帧不发射词，如停顿段）
    cost: float
    frame: int        # 词弧为发射该词的帧下标；ε 弧为其所在帧位置

    def __post_init__(self):
        if self.word is not None and (not isinstance(self.word, str) or not self.word):
            raise ValueError('arc word must be a nonempty string or None')
        if not isfinite(self.cost) or self.cost < 0:
            raise ValueError('arc cost must be finite and nonnegative')


@dataclass(frozen=True, slots=True)
class Lattice:
    nodes: tuple                 # nodes[i] = (帧位置, 文法状态名)
    initial: MappingProxyType    # node -> 起始代价（首帧前静音闭包代价）
    finals: MappingProxyType     # node -> 终止代价
    arcs: tuple                  # LatticeArc，规范序，下标即 arc_id
    frames: int                  # 本端录音的帧数（对齐可回放的定位范围）

    def to_dict(self):
        return {
            'format': LATTICE_FORMAT,
            'nodes': [list(node) for node in self.nodes],
            'initial': {str(key): value for key, value in self.initial.items()},
            'finals': {str(key): value for key, value in self.finals.items()},
            'arcs': [dict(source=arc.source, target=arc.target, word=arc.word,
                          cost=arc.cost, frame=arc.frame) for arc in self.arcs],
            'frames': self.frames,
        }

    @classmethod
    def from_dict(cls, obj):
        if not isinstance(obj, dict) or obj.get('format') != LATTICE_FORMAT:
            raise ValueError('not a lexibeam lattice')
        nodes = tuple((int(position), str(state)) for position, state in obj['nodes'])
        initial = {int(key): float(value) for key, value in obj['initial'].items()}
        finals = {int(key): float(value) for key, value in obj['finals'].items()}
        if any(not 0 <= node < len(nodes) for node in (*initial, *finals)):
            raise ValueError('lattice initial/final node out of range')
        arcs = tuple(LatticeArc(int(row['source']), int(row['target']), row['word'],
                                float(row['cost']), int(row['frame']))
                     for row in obj['arcs'])
        return cls(nodes, MappingProxyType(initial), MappingProxyType(finals),
                   _canon(arcs, len(nodes)), int(obj['frames']))


def _canon(arcs, count):
    """按规范键排序弧；与输入顺序无关，arc_id 因而规范。"""
    for arc in arcs:
        if not 0 <= arc.source < count or not 0 <= arc.target < count:
            raise ValueError('lattice arc endpoint out of range')
    key = lambda arc: (arc.source, arc.word is not None, arc.word or '',
                       arc.target, arc.cost, arc.frame)
    return tuple(sorted(arcs, key=key))


def _silent_distances(grammar):
    """静音子图（非负代价）上每个可达状态的单源最短路，与解码器的闭包语义一致。"""
    distances = {}
    for source in sorted(grammar.productive):
        best, queue = {source: 0.0}, [(0.0, source)]
        while queue:
            cost, state = heappop(queue)
            if cost > best.get(state, inf):
                continue
            for _, arc in grammar.silent.get(state, ()):
                if arc.target not in grammar.productive:
                    continue
                child = cost + arc.cost
                if child < best.get(arc.target, inf):
                    best[arc.target] = child
                    heappush(queue, (child, arc.target))
        distances[source] = best
    return distances


def extract_lattice(grammar, frames):
    """端侧解码：把本地观测帧转成完整词图（精确、不剪枝）。

    与 `decode` 逐帧同步的语义一致：首帧前做静音闭包（成为 initial 代价），
    每帧消费一个带 token 的弧，帧内后缀静音弧的代价折入该帧的词图弧。
    观测帧不离开本端；返回值即端间交换的唯一制品。
    """
    frames = tuple(freeze_frame(frame) for frame in frames)
    silent = _silent_distances(grammar)
    nodes, index = [], {}

    def node(position, state):
        key = (position, state)
        found = index.get(key)
        if found is None:
            found = index[key] = len(nodes)
            nodes.append(key)
        return found

    frontier = {}
    for state, cost in silent.get(grammar.start, {}).items():
        frontier[state] = cost
        node(0, state)
    initial = {index[(0, state)]: cost for state, cost in frontier.items()}
    arcs = []
    for position, frame in enumerate(frames):
        segments, nxt = {}, {}
        for state, base in frontier.items():
            for token in sorted(set(grammar.labelled.get(state, ())) & set(frame)):
                for _, arc in grammar.labelled[state][token]:
                    if arc.target not in grammar.productive:
                        continue
                    for target, tail in silent[arc.target].items():
                        key = (index[(position, state)], node(position + 1, target), arc.emit)
                        # 弧代价是本帧段的局部代价（文法弧 + 观测 + 后缀静音），
                        # 路径代价沿弧累加，因此不能混入 base。
                        segment = arc.cost + frame[token] + tail
                        if segment < segments.get(key, inf):
                            segments[key] = segment
                            nxt[target] = min(nxt.get(target, inf), base + segment)
        arcs.extend(LatticeArc(source, target, word, cost, position)
                    for (source, target, word), cost in segments.items())
        frontier = nxt
    finals = {index[(len(frames), state)]: grammar.finals[state]
              for state in frontier if state in grammar.finals}
    return Lattice(tuple(nodes), MappingProxyType(initial), MappingProxyType(finals),
                   _canon(tuple(arcs), len(nodes)), len(frames))


def adjacency(lattice):
    """node -> (ε 弧, {词: 弧})，弧以 (arc_id, LatticeArc) 形式给出，按 arc_id 有序。"""
    table = [({}, []) for _ in lattice.nodes]
    for number, arc in enumerate(lattice.arcs):
        words, silent = table[arc.source]
        if arc.word is None:
            silent.append((number, arc))
        else:
            words.setdefault(arc.word, []).append((number, arc))
    return tuple((MappingProxyType(words), tuple(silent)) for words, silent in table)


def path_count(lattice):
    """词图表示的候选转写总数（路径数）。词图是分层 DAG，动态规划即可。"""
    positions = [position for position, _ in lattice.nodes]
    count = [0] * len(lattice.nodes)
    for node in lattice.initial:
        count[node] = 1
    for arc in sorted(lattice.arcs, key=lambda arc: positions[arc.source]):
        if positions[arc.source] >= positions[arc.target]:
            raise ValueError('lattice arcs must go to a strictly later frame position')
        count[arc.target] += count[arc.source]
    return sum(count[node] for node in lattice.finals)


def replay(lattice, arcs, at=None):
    """按弧 id 序列在本端词图上回放：校验连通并累计代价。

    返回 (words, cost, alignment)；alignment 是逐词的 (word, frame)，
    frame 直接定位到本端录音帧，即可回放的对齐。空路径需用 at 指定节点。
    """
    if not arcs:
        if at is None or at not in lattice.initial:
            raise ValueError('empty replay needs a lattice node')
        if at not in lattice.finals:
            raise ValueError('empty replay does not finish legally')
        return (), lattice.initial[at] + lattice.finals[at], ()
    cost, words, alignment = 0.0, [], []
    current = None
    for number in arcs:
        if type(number) is not int or not 0 <= number < len(lattice.arcs):
            raise ValueError('replay references an unknown arc')
        arc = lattice.arcs[number]
        if current is None:
            if arc.source not in lattice.initial:
                raise ValueError('replay does not start at an initial node')
            cost += lattice.initial[arc.source]
        elif arc.source != current:
            raise ValueError('replay crosses disconnected nodes')
        current = arc.target
        cost += arc.cost
        if arc.word is not None:
            words.append(arc.word)
            alignment.append((arc.word, arc.frame))
    if current not in lattice.finals:
        raise ValueError('replay does not finish at a final node')
    return tuple(words), cost + lattice.finals[current], tuple(alignment)
