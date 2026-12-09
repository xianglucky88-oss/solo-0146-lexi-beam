"""批量复诵校验：多对录音的共同口令对账。

每一对独立求解，结果按 pair_id 排序并附内容摘要（digest）。
因此无论把多对录音如何分批、以什么顺序送达，每一对的结果都相同；
单对出错不影响其余各对。
"""
from dataclasses import asdict, dataclass
from hashlib import sha256
import json

from .reconcile import CommonTranscript, reconcile_pair

OK = 'ok'
NO_COMMON = 'no_common_transcription'
ERROR = 'error'


@dataclass(frozen=True, slots=True)
class PairReport:
    pair_id: str
    status: str                      # OK / NO_COMMON / ERROR
    common: CommonTranscript | None  # status 为 OK 时非空
    detail: str
    digest: str                      # 本对结果的内容摘要，便于跨批核对


def reconcile_batch(pairs, *, max_states=None):
    """pairs 是 (pair_id, lattice_a, lattice_b) 的可迭代对象，顺序任意。

    返回按 pair_id 排序的 PairReport 元组；同一对无论落在哪一批、
    以什么顺序送达，报告内容都逐字节一致。
    """
    reports = []
    for pair_id, lattice_a, lattice_b in pairs:
        if not isinstance(pair_id, str) or not pair_id:
            raise ValueError('pair_id must be a nonempty string')
        try:
            outcome = reconcile_pair(lattice_a, lattice_b, max_states=max_states)
        except Exception as error:  # 单对失败不拖垮整批
            reports.append(_report(pair_id, ERROR, None, f'{type(error).__name__}: {error}'))
            continue
        if outcome.common is None:
            detail = '两份词图不存在共同词序列，无法确定共同口令'
            reports.append(_report(pair_id, NO_COMMON, None, detail))
        else:
            reports.append(_report(pair_id, OK, outcome.common, ''))
    if len({report.pair_id for report in reports}) != len(reports):
        raise ValueError('duplicate pair_id in batch')
    return tuple(sorted(reports, key=lambda report: report.pair_id))


def _report(pair_id, status, common, detail):
    body = {'pair_id': pair_id, 'status': status, 'common': _view(common), 'detail': detail}
    blob = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
    return PairReport(pair_id, status, common, detail, sha256(blob.encode('utf-8')).hexdigest())


def _view(common):
    return None if common is None else asdict(common)
