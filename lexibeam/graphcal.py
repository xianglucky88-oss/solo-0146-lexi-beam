"""把共享词图 :class:`lexibeam.Grammar` 接到校准核心。

本模块负责两件事：

1. 在给定当前共享弧代价 ``theta``（默认取各 ``Arc.cost``）下，精确计算
   人工稿的最低合法对齐，以及一条录音的**全部合法转写候选**
   （每个词序列只保留稳定的最低对齐），并按块产出
   :class:`~lexibeam.calibration.Candidate` 流。
2. 提供 :class:`WorkEndpoint`：录音与声学观测（原始观测）只保存在工作端
   本地，离开端的只有紧凑的参考对齐报告与候选记录；候选以生成器/分块
   方式喂给 :class:`~lexibeam.calibration.BatchCalibrator`，聚合器自身
   不保存候选，因此单端内存不必容纳一条录音的全部候选。

对齐代价与现有解码器 :func:`lexibeam.audit.replay` 的口径一致：
路径上每条弧的 ``theta[arc_id]`` 之和 + 所消耗声学帧的观测代价 +
到达终态的 ``Grammar.finals[state]``。只有弧代价是被校准的共享参数，
声学与终态代价视为固定常数。
"""

from __future__ import annotations

import heapq
from collections import defaultdict
from dataclasses import dataclass
from itertools import count
from typing import Iterator, Sequence

from .calibration import (
    BatchCalibrator,
    BatchCalibration,
    Candidate,
    ReferenceAlignment,
    ReferenceFailure,
)
from .grammar import Grammar
from .observation import freeze_frame

__all__ = [
    'Recording',
    'WorkEndpoint',
    'theta_vector',
    'reference_alignment',
    'enumerate_transcription_candidates',
    'iter_candidate_chunks',
    'iter_alignment_paths',
    'calibrate_graph_batch',
    'calibrate_graph_batch_streaming',
]


@dataclass(frozen=True, slots=True)
class Recording:
    """一条工作端保存的录音：编号、人工稿与逐帧观测代价（原始观测）。"""

    recording_id: str
    reference: tuple[str, ...]
    frames: tuple = ()

    def __post_init__(self) -> None:
        if not isinstance(self.recording_id, str) or not self.recording_id:
            raise ValueError('recording id must be a nonempty string')
        reference = tuple(self.reference)
        if any(not isinstance(word, str) or not word for word in reference):
            raise ValueError('human transcript must be a tuple of nonempty strings')
        # freeze_frame 会校验每个观测映射的 token 与非负有限代价。
        frames = tuple(freeze_frame(frame) for frame in self.frames)
        object.__setattr__(self, 'reference', reference)
        object.__setattr__(self, 'frames', frames)


def theta_vector(grammar: Grammar, theta: Sequence[float] | None) -> tuple[float, ...]:
    """把外部弧代价向量规范化为与 ``grammar.arcs`` 等长的浮点元组。"""

    if theta is None:
        return tuple(float(arc.cost) for arc in grammar.arcs)
    values = tuple(float(value) for value in theta)
    if len(values) != len(grammar.arcs):
        raise ValueError(
            f'theta has {len(values)} entries but the grammar has {len(grammar.arcs)} arcs'
        )
    return values


@dataclass(frozen=True, slots=True)
class _Label:
    """DP 标签：累计代价与规范弧路径；rank 即稳定选择键。"""

    cost: float
    arcs: tuple[int, ...]

    @property
    def rank(self) -> tuple:
        return (self.cost, len(self.arcs), self.arcs)


def _silent_closure(
    grammar: Grammar,
    theta: Sequence[float],
    seeds: Sequence[tuple[tuple, str, _Label]],
) -> dict[tuple, _Label]:
    """对一批种子标签做静音弧闭包，按 ``ident=(状态, 负载)`` 合并最优标签。

    静音弧即 ``Arc.token is None`` 的弧（且按 ``Arc`` 约束不发音），
    闭包不改变负载（候选枚举时负载是词序列，参考对齐时是已匹配词数）。
    代价非负，用堆做标签设定；并列时按 ``(代价, 弧数, 弧 id 序列)`` 取
    规范胜者，零代价环因弧数更多而不会替换短路径，因此结果有限且确定。
    """

    best: dict[tuple, _Label] = {}
    settled: set[tuple] = set()
    queue: list[tuple] = []
    serial = count()

    def consider(ident: tuple, state: str, label: _Label) -> None:
        old = best.get(ident)
        if old is None or label.rank < old.rank:
            best[ident] = label
            heapq.heappush(queue, (label.rank, next(serial), state, ident, label))

    for ident, state, label in seeds:
        consider(ident, state, label)

    while queue:
        _rank, _serial, state, ident, label = heapq.heappop(queue)
        if best.get(ident) is not label:
            continue
        # 合法域内 theta 非负，键序随扩展单调，首个弹出的当前最优标签
        # 即可定标（Dijkstra）；settled 守卫同时保证即使传入越界负代价
        # （例如有限差分扰动）遇到环时闭包也必然终止。
        if ident in settled:
            continue
        settled.add(ident)
        payload = ident[1]
        for arc_id, arc in grammar.silent.get(state, ()):
            if arc.target not in grammar.productive:
                continue
            child = _Label(label.cost + theta[arc_id], label.arcs + (arc_id,))
            consider((arc.target, payload), arc.target, child)
    return best


def _frame_tokens(grammar: Grammar, state: str, frame) -> Iterator[tuple[str, int, object, float]]:
    indexed = grammar.labelled.get(state)
    if not indexed:
        return
    for token in sorted(indexed.keys() & frame.keys()):
        sound = float(frame[token])
        for arc_id, arc in indexed[token]:
            if arc.target not in grammar.productive:
                continue
            yield token, arc_id, arc, sound


def enumerate_transcription_candidates(
    grammar: Grammar,
    frames: Sequence = (),
    theta: Sequence[float] | None = None,
) -> tuple[Candidate, ...]:
    """枚举一条录音在词图中的全部合法转写，返回去重后的候选元组。

    每个词序列只出现一次，且其 ``cost/arcs`` 是该转写所有合法对齐中
    按 :func:`~lexibeam.calibration.alignment_rank` 选出的稳定最低对齐。
    结果按词序列与弧路径排序，保证调用方看到的顺序确定。

    注意：该函数是端侧的精确枚举（小图/候选有限时使用）；需要严格控制
    端内存时改用 :func:`iter_alignment_paths` 流式源并直接送入 fold。
    """

    theta_values = theta_vector(grammar, theta)
    frame_list = tuple(freeze_frame(frame) for frame in frames)

    boundary = _silent_closure(
        grammar, theta_values,
        [((grammar.start, ()), grammar.start, _Label(0.0, ()))],
    )

    for frame in frame_list:
        seeds: list[tuple[tuple, str, _Label]] = []
        for (state, words), label in boundary.items():
            for _token, arc_id, arc, sound in _frame_tokens(grammar, state, frame):
                next_words = words + (arc.emit,) if arc.emit is not None else words
                child = _Label(
                    label.cost + theta_values[arc_id] + sound,
                    label.arcs + (arc_id,),
                )
                seeds.append(((arc.target, next_words), arc.target, child))
        if not seeds:
            boundary = {}
            break
        boundary = _silent_closure(grammar, theta_values, seeds)

    groups: dict[tuple[str, ...], list[_Label]] = defaultdict(list)
    for (state, words), label in boundary.items():
        if state in grammar.finals:
            completed = _Label(label.cost + float(grammar.finals[state]), label.arcs)
            groups[words].append(completed)

    candidates: list[Candidate] = []
    for words, labels in groups.items():
        winner = min(labels, key=lambda item: item.rank)
        candidates.append(Candidate(words=words, cost=winner.cost, arcs=winner.arcs))
    candidates.sort(key=lambda candidate: (candidate.words, candidate.arcs))
    return tuple(candidates)


def iter_candidate_chunks(
    grammar: Grammar,
    frames: Sequence = (),
    theta: Sequence[float] | None = None,
    chunk_size: int = 64,
) -> Iterator[tuple[Candidate, ...]]:
    """把 :func:`enumerate_transcription_candidates` 的结果按块产出。"""

    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError('chunk_size must be a positive integer')
    candidates = enumerate_transcription_candidates(grammar, frames, theta)
    for start in range(0, len(candidates), chunk_size):
        yield candidates[start:start + chunk_size]


def reference_alignment(
    grammar: Grammar,
    reference: Sequence[str],
    frames: Sequence = (),
    theta: Sequence[float] | None = None,
    recording_id: str = '',
) -> ReferenceAlignment | None:
    """求人工稿的最低合法对齐；不存在合法对齐时返回 ``None``。

    约束路径的发音弧 ``emit`` 必须依次等于人工稿词序列；不发音的耗帧弧
    与静音弧不消耗人工稿词。终态必须是 ``Grammar.finals`` 中的接受态并
    支付终态代价。并列时使用与候选枚举相同的稳定全序键。
    """

    theta_values = theta_vector(grammar, theta)
    reference_words = tuple(reference)
    frame_list = tuple(freeze_frame(frame) for frame in frames)

    boundary = _silent_closure(
        grammar, theta_values,
        [((grammar.start, 0), grammar.start, _Label(0.0, ()))],
    )

    for frame in frame_list:
        seeds = []
        for (state, matched), label in boundary.items():
            for _token, arc_id, arc, sound in _frame_tokens(grammar, state, frame):
                next_matched = matched
                if arc.emit is not None:
                    if matched >= len(reference_words) or arc.emit != reference_words[matched]:
                        continue
                    next_matched = matched + 1
                child = _Label(
                    label.cost + theta_values[arc_id] + sound,
                    label.arcs + (arc_id,),
                )
                seeds.append(((arc.target, next_matched), arc.target, child))
        if not seeds:
            return None
        boundary = _silent_closure(grammar, theta_values, seeds)

    winner: _Label | None = None
    for (state, matched), label in boundary.items():
        if matched != len(reference_words) or state not in grammar.finals:
            continue
        completed = _Label(label.cost + float(grammar.finals[state]), label.arcs)
        if winner is None or completed.rank < winner.rank:
            winner = completed
    if winner is None:
        return None
    return ReferenceAlignment(
        recording_id=recording_id,
        words=reference_words,
        cost=winner.cost,
        arcs=winner.arcs,
    )


def _silent_extensions(
    grammar: Grammar,
    state: str,
    visited: frozenset[str],
    prefix: tuple[int, ...],
) -> Iterator[tuple[tuple[int, ...], str]]:
    """枚举从 ``state`` 出发的无重复状态静音段（含每个前缀段）。"""

    for arc_id, arc in grammar.silent.get(state, ()):
        if arc.target in visited or arc.target not in grammar.productive:
            continue
        segment = prefix + (arc_id,)
        yield segment, arc.target
        yield from _silent_extensions(
            grammar, arc.target, visited | {arc.target}, segment
        )


def _silent_segments(grammar: Grammar, state: str) -> Iterator[tuple[tuple[int, ...], str]]:
    """枚举从 ``state`` 出发的全部简单静音段，首项为空段 ``((), state)``。"""

    yield (), state
    yield from _silent_extensions(grammar, state, frozenset({state}), ())


def iter_alignment_paths(
    grammar: Grammar,
    frames: Sequence = (),
    theta: Sequence[float] | None = None,
) -> Iterator[Candidate]:
    """有界内存的合法对齐路径流（DFS 生成器，逐条产出）。

    每个产出是一条完整合法路径对应的 :class:`Candidate`（词序列、路径
    全代价、弧 id 序列）。静音段只枚举无重复状态的简单段：任何含非负
    代价环的路径都不可能成为规范最低胜者（正代价环抬高代价，零代价环
    增加弧数而在并列键中落败），因此该流包含校准所需的全部规范候选。

    把这个生成器（可再切成任意块、任意打乱）直接送入
    :class:`BatchCalibrator` 与送入去重后的转写候选元组得到完全相同的
    规范胜者与梯度——这正是“单端内存装不下全部候选”时的送达方式。
    """

    theta_values = theta_vector(grammar, theta)
    frame_list = tuple(freeze_frame(frame) for frame in frames)

    def walk(
        position: int,
        state: str,
        words: tuple[str, ...],
        arcs: tuple[int, ...],
        cost: float,
    ) -> Iterator[Candidate]:
        for silent_ids, silent_target in _silent_segments(grammar, state):
            segment_cost = sum(theta_values[arc_id] for arc_id in silent_ids)
            arcs_after_silent = arcs + silent_ids
            cost_after_silent = cost + segment_cost

            if position == len(frame_list):
                if silent_target in grammar.finals:
                    yield Candidate(
                        words=words,
                        cost=cost_after_silent + float(grammar.finals[silent_target]),
                        arcs=arcs_after_silent,
                    )
                continue

            frame = frame_list[position]
            for _token, arc_id, arc, sound in _frame_tokens(grammar, silent_target, frame):
                next_words = words + (arc.emit,) if arc.emit is not None else words
                yield from walk(
                    position + 1,
                    arc.target,
                    next_words,
                    arcs_after_silent + (arc_id,),
                    cost_after_silent + theta_values[arc_id] + sound,
                )

    yield from walk(0, grammar.start, (), (), 0.0)


class WorkEndpoint:
    """一个工作端：原始录音/观测留在本地，只向外输出紧凑校准记录。

    典型部署::

        endpoint = WorkEndpoint('node-1', grammar, theta)
        endpoint.hold(Recording('r1', ('robot', 'advance'), frames1))
        endpoint.hold(Recording('r2', ('robot', 'turn'), frames2))

        coordinator = BatchCalibrator(len(grammar.arcs))
        endpoint.drain(coordinator)          # 分块流式灌入协调端
        report = coordinator.finalize()      # 或 coordinator.merge(endpoint.summarize())

    多个端可以把各自的 :meth:`summarize` 结果 ``merge`` 到同一协调器；
    合并与送达顺序无关。
    """

    def __init__(
        self,
        endpoint_id: str,
        grammar: Grammar,
        theta: Sequence[float] | None = None,
    ) -> None:
        if not isinstance(endpoint_id, str) or not endpoint_id:
            raise ValueError('endpoint id must be a nonempty string')
        self.endpoint_id = endpoint_id
        self.grammar = grammar
        self.theta = theta
        self._recordings: list[Recording] = []

    def hold(self, recording: Recording) -> None:
        if not isinstance(recording, Recording):
            raise TypeError('endpoint only holds Recording instances')
        self._recordings.append(recording)

    @property
    def recordings(self) -> tuple[Recording, ...]:
        return tuple(self._recordings)

    def drain(
        self,
        calibrator: BatchCalibrator,
        *,
        chunk_size: int = 64,
    ) -> BatchCalibrator:
        """把本端全部录音的参考报告与候选分块流写入给定聚合器。"""

        theta_values = theta_vector(self.grammar, self.theta)
        for recording in self._recordings:
            reference = reference_alignment(
                self.grammar, recording.reference, recording.frames,
                theta_values, recording.recording_id,
            )
            if reference is None:
                calibrator.add_failure(ReferenceFailure(
                    recording.recording_id,
                    reason='human transcript has no legal alignment in the shared word graph',
                    detail=f'endpoint={self.endpoint_id}',
                ))
                continue
            calibrator.add_reference(reference)
            for chunk in iter_candidate_chunks(
                self.grammar, recording.frames, theta_values, chunk_size,
            ):
                calibrator.add_candidates(
                    recording.recording_id, chunk,
                    reference_words=recording.reference,
                )
        return calibrator

    def summarize(self, *, chunk_size: int = 64) -> BatchCalibrator:
        """在本端本地完成流式折叠，返回可上交/合并的聚合器摘要。"""

        calibrator = BatchCalibrator(len(self.grammar.arcs))
        return self.drain(calibrator, chunk_size=chunk_size)


def calibrate_graph_batch(
    grammar: Grammar,
    recordings: Sequence[Recording],
    theta: Sequence[float] | None = None,
    *,
    chunk_size: int = 64,
    calibrator: BatchCalibrator | None = None,
) -> BatchCalibration:
    """对一批 :class:`Recording` 执行端到端校准并返回整批损失与梯度。

    任一录音的人工稿无合法对齐时，:meth:`BatchCalibrator.finalize` 抛出
    :class:`~lexibeam.calibration.BatchAlignmentFailure`，即整批失败。
    传入已有 ``calibrator`` 可把多批/多端结果累计到同一聚合器。

    候选侧使用精确去重枚举并按 ``chunk_size`` 分块送达；聚合器本身始终
    只保留每录音一个胜者。需要端侧也不持有全部候选时，改用
    :func:`calibrate_graph_batch_streaming`。
    """

    theta_values = theta_vector(grammar, theta)
    aggregator = calibrator or BatchCalibrator(len(grammar.arcs))
    endpoint = WorkEndpoint('batch', grammar, theta_values)
    for recording in recordings:
        endpoint.hold(recording)
    endpoint.drain(aggregator, chunk_size=chunk_size)
    return aggregator.finalize()


def calibrate_graph_batch_streaming(
    grammar: Grammar,
    recordings: Sequence[Recording],
    theta: Sequence[float] | None = None,
    *,
    calibrator: BatchCalibrator | None = None,
) -> BatchCalibration:
    """内存有界的端到端校准入口。

    参考稿用约束 DP 求最低合法对齐；候选侧直接把
    :func:`iter_alignment_paths` 的 DFS 生成器逐条送入聚合器，端侧与
    协调侧都不需要一次性容纳一条录音的全部转写候选。归约在“所有合法
    路径”上取最小调整代价，与在“去重转写及其最低对齐”上取最小完全
    等价（同一全序键），因此结果与 :func:`calibrate_graph_batch` 一致。
    """

    theta_values = theta_vector(grammar, theta)
    aggregator = calibrator or BatchCalibrator(len(grammar.arcs))
    for recording in recordings:
        reference = reference_alignment(
            grammar, recording.reference, recording.frames,
            theta_values, recording.recording_id,
        )
        if reference is None:
            aggregator.add_failure(ReferenceFailure(
                recording.recording_id,
                reason='human transcript has no legal alignment in the shared word graph',
            ))
            continue
        aggregator.add_reference(reference)
        aggregator.add_candidates(
            recording.recording_id,
            iter_alignment_paths(grammar, recording.frames, theta_values),
            reference_words=recording.reference,
        )
    return aggregator.finalize()
