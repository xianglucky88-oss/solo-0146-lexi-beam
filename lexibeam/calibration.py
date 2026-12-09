"""共享弧代价校准：整批训练损失、弧代价梯度与顺序无关的流式聚合。

数学约定
========

共享词图的弧按 ``grammar.arcs`` 的位置编号为 ``0..m-1``，共享弧代价向量为
``theta``。一条合法对齐路径 ``pi`` 的代价是

    C(pi; theta) = sum_{弧 a 出现在 pi 中} theta[a] + 固定代价

固定代价包括声学观测代价与终态代价，不参与弧代价梯度。

对每条录音 ``i``，人工稿词序列为 ``r_i``：

* 人工稿的最低合法对齐代价
  ``A_i = min_{pi: words(pi) = r_i} C(pi; theta)``；
  若不存在这样的合法对齐，该录音的人工稿不可对齐，**整批失败**。
* 每个合法转写（词序列）``h`` 的最低对齐代价为
  ``A(h) = min_{pi: words(pi) = h} C(pi; theta)``，
  其调整代价为 ``J(h) = A(h) - d(h, r_i)``，``d`` 是词级编辑距离。
* 录音损失 ``L_i = A_i - min_h J(h)``（由于人工稿自身也是合法转写，
  故 ``L_i >= 0``）。
* 整批损失按每条有效录音等权：``L = (1/N) sum_i L_i``。
* 设 ``pi_r_i`` 为人工稿的稳定最低对齐路径，``pi_*_i`` 为取得最小调整
  代价的转写所对应的稳定最低对齐路径，``n_a(pi)`` 为弧 ``a`` 在路径中的
  出现次数，则

      dL / dtheta_a = (1/N) sum_i (n_a(pi_r_i) - n_a(pi_*_i))。

  在代价并列处，本模块用唯一的全序键选定胜者，返回该选定分段的斜率
  （即一个合法次梯度）；选择规则与送达顺序、分批方式无关。

分布式与内存契约
================

* ``Candidate`` / ``ReferenceAlignment`` 是离开工作端的紧凑记录，不包含
  原始录音或声学观测；原始观测由 :mod:`lexibeam.graphcal` 中的
  ``WorkEndpoint`` 保存在所属端。
* :class:`RecordingFold` 逐条吸收候选，只保留当前规范胜者，单录音的聚合
  状态与候选总数无关（O(1)），因此一条录音即使有海量候选也可以流式送达。
* :class:`BatchCalibrator` 按录音 id 持有 fold，并可与另一个
  ``BatchCalibrator`` 做结合律合并（对应各工作端先本地折叠、再上交摘要）。
* 最终损失用 :func:`math.fsum` 对各录音损失按录音 id 排序后求和，梯度为
  整数计数向量的精确相加再除以 N，因此无论分批大小与送达顺序如何，
  结果都与集中处理一致。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

from .editdist import word_edit_distance

__all__ = [
    'Candidate',
    'ReferenceAlignment',
    'ReferenceFailure',
    'RecordingReport',
    'BatchCalibration',
    'BatchResult',
    'CalibrationError',
    'BatchAlignmentFailure',
    'alignment_rank',
    'adjusted_rank',
    'arc_usage',
    'RecordingFold',
    'BatchCalibrator',
    'BatchInput',
    'calibrate_batch',
]


class CalibrationError(ValueError):
    """校准输入或聚合状态不合法。"""


class BatchAlignmentFailure(CalibrationError):
    """批次中存在人工稿找不到合法对齐的录音，整批校准失败。"""

    def __init__(self, failures: Sequence['ReferenceFailure']):
        self.failures = tuple(failures)
        ids = ', '.join(item.recording_id for item in self.failures) or '<unknown>'
        super().__init__(
            f'batch calibration failed: {len(self.failures)} recording(s) '
            f'have no legal reference alignment: {ids}'
        )


@dataclass(frozen=True, slots=True)
class Candidate:
    """一个合法转写候选（或一条合法对齐路径）的紧凑摘要。

    ``words`` 是转写词序列；``cost`` 是该转写在当前共享弧代价下的最低
    对齐代价；``arcs`` 是取得该最低代价的稳定规范对齐路径（按 traversal
    顺序的弧 id 元组，允许同一弧重复出现）。
    """

    words: tuple[str, ...]
    cost: float
    arcs: tuple[int, ...]

    def __post_init__(self) -> None:
        words = tuple(self.words)
        # 允许空词序列（带帧模型中可能有“只耗帧不发音”的路径），
        # 但每个词都必须是非空字符串。
        if any(not isinstance(word, str) or not word for word in words):
            raise ValueError('candidate words must be nonempty strings')
        cost = float(self.cost)
        if not math.isfinite(cost):
            raise ValueError('candidate alignment cost must be finite')
        arcs = tuple(self.arcs)
        if any(type(arc_id) is not int or arc_id < 0 for arc_id in arcs):
            raise ValueError('candidate arcs must be nonnegative integer arc ids')
        object.__setattr__(self, 'words', words)
        object.__setattr__(self, 'cost', cost)
        object.__setattr__(self, 'arcs', arcs)


@dataclass(frozen=True, slots=True)
class ReferenceAlignment:
    """人工稿的最低合法对齐结果。"""

    recording_id: str
    words: tuple[str, ...]
    cost: float
    arcs: tuple[int, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.recording_id, str) or not self.recording_id:
            raise ValueError('recording id must be a nonempty string')
        words = tuple(self.words)
        if any(not isinstance(word, str) or not word for word in words):
            raise ValueError('reference words must be nonempty strings')
        cost = float(self.cost)
        if not math.isfinite(cost):
            raise ValueError('reference alignment cost must be finite')
        arcs = tuple(self.arcs)
        if any(type(arc_id) is not int or arc_id < 0 for arc_id in arcs):
            raise ValueError('reference arcs must be nonnegative integer arc ids')
        object.__setattr__(self, 'words', words)
        object.__setattr__(self, 'cost', cost)
        object.__setattr__(self, 'arcs', arcs)


@dataclass(frozen=True, slots=True)
class ReferenceFailure:
    """某条录音的人工稿不存在合法对齐。"""

    recording_id: str
    reason: str = 'no legal alignment for the human transcript'
    detail: str = ''


@dataclass(frozen=True, slots=True)
class BatchInput:
    """一条录音的批次输入：人工稿对齐报告 + 候选记录可迭代流。"""

    recording_id: str
    reference: ReferenceAlignment | ReferenceFailure
    candidates: Iterable[Candidate] = ()


def alignment_rank(cost: float, arcs: Sequence[int]) -> tuple:
    """同一词序列在多条对齐之间的稳定全序键。

    主关键字是对齐代价；代价并列时优先弧数更少的路径（消去零代价环，
    使候选集合有限且唯一）；再按弧 id 序列字典序确定最终胜者。
    """

    return (float(cost), len(arcs), tuple(arcs))


def adjusted_rank(
    reference_words: Sequence[str], candidate: Candidate
) -> tuple[tuple, int, float]:
    """返回调整代价候选的规范选择键，以及编辑距离和调整代价。

    键的顺序是 ``(调整代价, 转写词序列, 路径弧数, 弧 id 序列)``，
    对有限候选集合构成与送达顺序无关的全序。词序列先于弧序列参与
    比较，保证不同转写在调整代价并列时仍有确定性的唯一胜者。
    """

    distance = word_edit_distance(reference_words, candidate.words)
    adjusted = candidate.cost - float(distance)
    rank = (adjusted, candidate.words, len(candidate.arcs), candidate.arcs)
    return rank, distance, adjusted


def arc_usage(arcs: Sequence[int], arc_count: int) -> tuple[int, ...]:
    """统计路径中每条共享弧的出现次数（弧代价对路径代价的整数斜率）。"""

    if type(arc_count) is not int or arc_count <= 0:
        raise ValueError('arc_count must be a positive integer')
    usage = [0] * arc_count
    for arc_id in arcs:
        if type(arc_id) is not int or not 0 <= arc_id < arc_count:
            raise ValueError(f'arc id {arc_id!r} is outside the shared arc range [0, {arc_count})')
        usage[arc_id] += 1
    return tuple(usage)


@dataclass(frozen=True, slots=True)
class RecordingReport:
    """单条录音的校准明细（可审计、可序列化）。"""

    recording_id: str
    reference_words: tuple[str, ...]
    reference_cost: float
    reference_arcs: tuple[int, ...]
    best_words: tuple[str, ...]
    best_alignment_cost: float
    best_arcs: tuple[int, ...]
    edit_distance: int
    adjusted_cost: float
    loss: float
    gradient: tuple[int, ...]

    def to_dict(self) -> dict:
        return {
            'recording_id': self.recording_id,
            'reference': {
                'words': list(self.reference_words),
                'cost': self.reference_cost,
                'arcs': list(self.reference_arcs),
            },
            'best_adjusted': {
                'words': list(self.best_words),
                'alignment_cost': self.best_alignment_cost,
                'arcs': list(self.best_arcs),
                'edit_distance': self.edit_distance,
                'adjusted_cost': self.adjusted_cost,
            },
            'loss': self.loss,
            'gradient': list(self.gradient),
        }


@dataclass(frozen=True, slots=True)
class BatchCalibration:
    """整批校准结果：等权平均损失与共享弧代价梯度。"""

    loss: float
    gradient: tuple[float, ...]
    gradient_sum: tuple[int, ...]
    loss_sum: float
    recording_count: int
    arc_count: int
    recordings: tuple[RecordingReport, ...]

    def gradient_by_arc(self, arc_ids: Sequence[int] | None = None) -> dict[int, float]:
        """以弧 id 为键返回梯度；``arc_ids`` 可传入与弧对齐的外部编号。"""

        if arc_ids is None:
            return {arc_id: value for arc_id, value in enumerate(self.gradient) if value != 0.0}
        if len(arc_ids) != self.arc_count:
            raise ValueError('arc_ids length must match arc_count')
        return {int(arc_ids[i]): self.gradient[i] for i in range(self.arc_count) if self.gradient[i] != 0.0}

    def to_dict(self) -> dict:
        return {
            'loss': self.loss,
            'gradient': list(self.gradient),
            'gradient_sum': list(self.gradient_sum),
            'loss_sum': self.loss_sum,
            'recording_count': self.recording_count,
            'arc_count': self.arc_count,
            'recordings': [item.to_dict() for item in self.recordings],
        }


@dataclass(frozen=True, slots=True)
class BatchResult:
    """不抛异常版本的批次终态：``ok=False`` 时 ``failures`` 给出整批失败原因。"""

    ok: bool
    calibration: BatchCalibration | None
    failures: tuple[ReferenceFailure, ...]

    def raise_if_failed(self) -> BatchCalibration:
        if not self.ok or self.calibration is None:
            raise BatchAlignmentFailure(self.failures)
        return self.calibration


class RecordingFold:
    """单条录音的流式归约器：逐候选吸收，只保留规范胜者，内存 O(1)。

    参考稿锚点（:class:`ReferenceAlignment` 或至少其词序列）需要在候选
    流之前/之时登记；候选本身可以任意分批、任意乱序送达。
    """

    __slots__ = (
        'recording_id',
        'ref_words',
        'anchored',
        'reference',
        'winner',
        'winner_rank',
        'winner_ed',
        'winner_adjusted',
        'seen',
    )

    def __init__(
        self,
        recording_id: str,
        ref_words: Sequence[str] = (),
        *,
        anchored: bool = False,
    ) -> None:
        if not isinstance(recording_id, str) or not recording_id:
            raise ValueError('recording id must be a nonempty string')
        self.recording_id = recording_id
        self.ref_words = tuple(ref_words)
        # 空词序列也是合法的人工稿；anchored 表示参考词已被权威登记，
        # 不能用“元组非空”来判断是否已知。
        self.anchored = bool(anchored) or bool(ref_words)
        self.reference: ReferenceAlignment | None = None
        self.winner: Candidate | None = None
        self.winner_rank: tuple | None = None
        self.winner_ed: int | None = None
        self.winner_adjusted: float | None = None
        self.seen = 0

    def attach_reference(self, reference: ReferenceAlignment) -> None:
        if not isinstance(reference, ReferenceAlignment):
            raise TypeError('reference must be a ReferenceAlignment')
        if reference.recording_id != self.recording_id:
            raise CalibrationError(
                f'reference id {reference.recording_id!r} does not match fold {self.recording_id!r}'
            )
        if self.reference is not None and self.reference != reference:
            raise CalibrationError(
                f'recording {self.recording_id!r} received conflicting reference alignments'
            )
        self.reference = reference
        self.ref_words = reference.words
        self.anchored = True

    def add(self, candidate: Candidate) -> 'RecordingFold':
        if not isinstance(candidate, Candidate):
            raise TypeError('candidate must be a Candidate')
        if not self.anchored:
            raise CalibrationError(
                f'recording {self.recording_id!r}: register the human transcript before streaming candidates'
            )
        rank, distance, adjusted = adjusted_rank(self.ref_words, candidate)
        if self.winner_rank is None or rank < self.winner_rank:
            self.winner = candidate
            self.winner_rank = rank
            self.winner_ed = distance
            self.winner_adjusted = adjusted
        self.seen += 1
        return self

    def add_many(self, candidates: Iterable[Candidate]) -> int:
        count = 0
        for candidate in candidates:
            self.add(candidate)
            count += 1
        return count

    def merge(self, other: 'RecordingFold') -> None:
        """合并同一录音的两个候选分片归约器（结合律、与顺序无关）。"""

        if other.recording_id != self.recording_id:
            raise CalibrationError('cannot merge folds for different recording ids')
        if other.reference is not None:
            self.attach_reference(other.reference)
        elif other.anchored:
            self.ref_words = other.ref_words
            self.anchored = True
        if other.winner is not None:
            if self.winner is None or other.winner_rank < self.winner_rank:
                self.winner = other.winner
                self.winner_rank = other.winner_rank
                self.winner_ed = other.winner_ed
                self.winner_adjusted = other.winner_adjusted
        self.seen += other.seen

    def report(self, arc_count: int) -> RecordingReport:
        if self.reference is None:
            raise CalibrationError(f'recording {self.recording_id!r} is missing its reference alignment')
        if self.winner is None or self.winner_ed is None or self.winner_adjusted is None:
            raise CalibrationError(f'recording {self.recording_id!r} has no transcription candidates')
        ref = self.reference
        loss = ref.cost - self.winner_adjusted
        ref_usage = arc_usage(ref.arcs, arc_count)
        best_usage = arc_usage(self.winner.arcs, arc_count)
        gradient = tuple(ref_usage[a] - best_usage[a] for a in range(arc_count))
        return RecordingReport(
            recording_id=self.recording_id,
            reference_words=ref.words,
            reference_cost=ref.cost,
            reference_arcs=ref.arcs,
            best_words=self.winner.words,
            best_alignment_cost=self.winner.cost,
            best_arcs=self.winner.arcs,
            edit_distance=self.winner_ed,
            adjusted_cost=self.winner_adjusted,
            loss=loss,
            gradient=gradient,
        )


class BatchCalibrator:
    """整批流式聚合器。

    用法（任意分批/顺序）::

        cal = BatchCalibrator(len(grammar.arcs))
        cal.add_reference(ref)                 # 人工稿合法对齐
        cal.add_candidates(rid, chunk)         # 候选分块，可乱序
        # 或：coordinator.merge(endpoint.summarize())
        result = cal.finalize()                # 失败时抛 BatchAlignmentFailure

    该对象不保存任何候选列表，每个录音只保留一个规范胜者。
    """

    def __init__(self, arc_count: int) -> None:
        if type(arc_count) is not int or arc_count <= 0:
            raise ValueError('arc_count must be a positive integer')
        self.arc_count = arc_count
        self._folds: dict[str, RecordingFold] = {}
        self.failures: list[ReferenceFailure] = []

    def fold_for(
        self, recording_id: str, reference_words: Sequence[str] | None = None
    ) -> RecordingFold:
        fold = self._folds.get(recording_id)
        if fold is None:
            # reference_words 显式给出（包括空元组）即视为参考词已锚定。
            fold = RecordingFold(
                recording_id,
                reference_words if reference_words is not None else (),
                anchored=reference_words is not None,
            )
            self._folds[recording_id] = fold
        elif reference_words is not None and not fold.anchored:
            fold.ref_words = tuple(reference_words)
            fold.anchored = True
        return fold

    def add_reference(self, reference: ReferenceAlignment) -> RecordingFold:
        fold = self.fold_for(reference.recording_id, reference.words)
        fold.attach_reference(reference)
        return fold

    def add_failure(self, failure: ReferenceFailure) -> None:
        if not isinstance(failure, ReferenceFailure):
            raise TypeError('failure must be a ReferenceFailure')
        self.failures.append(failure)

    def add_candidate(
        self,
        recording_id: str,
        candidate: Candidate,
        *,
        reference_words: Sequence[str] | None = None,
    ) -> None:
        self.fold_for(recording_id, reference_words).add(candidate)

    def add_candidates(
        self,
        recording_id: str,
        candidates: Iterable[Candidate],
        *,
        reference_words: Sequence[str] | None = None,
    ) -> int:
        fold = self.fold_for(recording_id, reference_words)
        return fold.add_many(candidates)

    def add_recording(self, item: BatchInput) -> None:
        if isinstance(item.reference, ReferenceFailure):
            self.add_failure(item.reference)
            return
        self.add_reference(item.reference)
        self.add_candidates(item.recording_id, item.candidates,
                            reference_words=item.reference.words)

    def merge(self, other: 'BatchCalibrator') -> 'BatchCalibrator':
        """合并两个聚合器（例如协调端合并各工作端的本地摘要）。

        合并是结合且交换的：同一录音的候选分片按同一全序键取胜者，
        失败列表与录音集合取并集。
        """

        if not isinstance(other, BatchCalibrator):
            raise TypeError('can only merge another BatchCalibrator')
        if self.arc_count != other.arc_count:
            raise CalibrationError(
                f'cannot merge calibrators with arc counts {self.arc_count} and {other.arc_count}'
            )
        self.failures.extend(other.failures)
        for recording_id, other_fold in other._folds.items():
            own = self._folds.get(recording_id)
            if own is None:
                cloned = RecordingFold(
                    recording_id, other_fold.ref_words,
                    anchored=other_fold.anchored,
                )
                cloned.reference = other_fold.reference
                cloned.winner = other_fold.winner
                cloned.winner_rank = other_fold.winner_rank
                cloned.winner_ed = other_fold.winner_ed
                cloned.winner_adjusted = other_fold.winner_adjusted
                cloned.seen = other_fold.seen
                self._folds[recording_id] = cloned
            else:
                own.merge(other_fold)
        return self

    @property
    def recording_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._folds))

    def candidate_seen(self) -> int:
        return sum(fold.seen for fold in self._folds.values())

    def finalize(self) -> BatchCalibration:
        """计算整批损失与梯度；任何人工稿不可对齐都抛出整批失败异常。"""

        if self.failures:
            raise BatchAlignmentFailure(tuple(self.failures))
        if not self._folds:
            raise CalibrationError('cannot finalize an empty batch')

        reports: list[RecordingReport] = []
        losses: list[float] = []
        gradient_sum = [0] * self.arc_count
        for recording_id in sorted(self._folds):
            report = self._folds[recording_id].report(self.arc_count)
            reports.append(report)
            losses.append(report.loss)
            for arc_id, value in enumerate(report.gradient):
                gradient_sum[arc_id] += value

        count = len(reports)
        # fsum 对求和顺序不敏感，保证分批/送达顺序不改变返回的损失位值。
        loss_sum = math.fsum(losses)
        loss = loss_sum / count
        gradient = tuple(value / count for value in gradient_sum)
        return BatchCalibration(
            loss=loss,
            gradient=gradient,
            gradient_sum=tuple(gradient_sum),
            loss_sum=loss_sum,
            recording_count=count,
            arc_count=self.arc_count,
            recordings=tuple(reports),
        )

    def finalize_result(self) -> BatchResult:
        """与 :meth:`finalize` 相同，但把整批失败包装成 :class:`BatchResult`。"""

        try:
            calibration = self.finalize()
        except BatchAlignmentFailure as error:
            return BatchResult(False, None, error.failures)
        return BatchResult(True, calibration, ())


def calibrate_batch(
    arc_count: int, inputs: Iterable[BatchInput | tuple]
) -> BatchCalibration:
    """集中式/流式统一入口：把一批录音输入喂给 :class:`BatchCalibrator`。

    每个输入可以是 :class:`BatchInput`，或三元组
    ``(recording_id, ReferenceAlignment | ReferenceFailure, candidates)``。
    候选可以是任意可迭代对象（生成器、分块列表），无需一次性装入内存。
    """

    calibrator = BatchCalibrator(arc_count)
    for item in inputs:
        if isinstance(item, BatchInput):
            calibrator.add_recording(item)
        elif isinstance(item, tuple) and len(item) == 3:
            recording_id, reference, candidates = item
            calibrator.add_recording(BatchInput(recording_id, reference, candidates))
        else:
            raise TypeError('batch input must be a BatchInput or a (id, reference, candidates) tuple')
    return calibrator.finalize()
