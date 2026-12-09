"""弧代价校准演示：整批损失、共享弧梯度与分布式顺序无关性。

运行（仓库根目录）::

    python3 -B -m examples.calibration_demo

场景复用 ``examples.late_lattice`` 的命令词图：录音三帧
``wake / go|rotate / confirm``，人工稿是 ``robot advance``。
离线解码的首选路径代价只给出 ``advance=0.5``、``turn=0.75`` 的排序；
校准目标把词级编辑距离计入调整代价后，``turn`` 的调整代价为
``0.75 - 1 = -0.25``，反而成为最违反 margin 的转写，损失为
``A(robot advance)=0.5 - (-0.25) = 0.75``。梯度精确指向两条路径
各自的专属弧：提高 turn 路径弧（4、7）、降低 advance 路径弧（3、6）
即可把损失推到 0。
"""

import json
import random

from examples.late_lattice import command_grammar
from lexibeam.calibration import BatchCalibrator
from lexibeam.graphcal import (
    Recording,
    calibrate_graph_batch,
    enumerate_transcription_candidates,
    reference_alignment,
)

FRAMES = ({'wake': 0.0}, {'go': 0.5, 'rotate': 0.75}, {'confirm': 0.0})
REFERENCE = ('robot', 'advance')
RECORDING_ID = 'rec-robot-advance'


def shuffled_chunk_feed(grammar, ref, candidates, seed):
    """模拟候选按任意顺序、任意分批送达一个流式聚合器。"""
    rng = random.Random(seed)
    calibrator = BatchCalibrator(len(grammar.arcs))
    items = list(candidates)
    rng.shuffle(items)
    calibrator.add_reference(ref)
    position = 0
    while position < len(items):
        size = rng.randint(1, 3)
        calibrator.add_candidates(
            ref.recording_id,
            items[position:position + size],
            reference_words=ref.words,
        )
        position += size
    return calibrator.finalize()


def finite_difference_check(grammar, theta_base, recording, eps=1e-5):
    base = calibrate_graph_batch(
        grammar, [recording], theta=theta_base,
    )
    max_error = 0.0
    per_arc = []
    for arc_id in range(len(grammar.arcs)):
        theta_plus = list(theta_base)
        theta_minus = list(theta_base)
        theta_plus[arc_id] += eps
        theta_minus[arc_id] -= eps
        loss_plus = calibrate_graph_batch(
            grammar, [recording], theta=theta_plus,
        ).loss
        loss_minus = calibrate_graph_batch(
            grammar, [recording], theta=theta_minus,
        ).loss
        numerical = (loss_plus - loss_minus) / (2.0 * eps)
        error = abs(numerical - base.gradient[arc_id])
        max_error = max(max_error, error)
        if error > 1e-7:
            per_arc.append({'arc': arc_id, 'analytic': base.gradient[arc_id],
                            'finite_diff': numerical, 'error': error})
    return base, max_error, per_arc


def projected_descent(grammar, steps=8, lr=0.5):
    """用解析梯度做非负投影 SGD，观察误词弧代价如何被更新。"""
    theta = [float(arc.cost) for arc in grammar.arcs]
    trajectory = []
    for step in range(steps):
        report = calibrate_graph_batch(
            grammar, [Recording(RECORDING_ID, REFERENCE, FRAMES)], theta=theta,
        )
        row = report.recordings[0]
        trajectory.append({
            'step': step,
            'loss': report.loss,
            'winner_words': list(row.best_words),
            'theta_arc3_advance_go': theta[3],
            'theta_arc6_advance_confirm': theta[6],
            'theta_arc4_turn_rotate': theta[4],
            'theta_arc7_turn_confirm': theta[7],
        })
        theta = [
            max(0.0, theta[arc_id] - lr * report.gradient[arc_id])
            for arc_id in range(len(grammar.arcs))
        ]
    return trajectory


def main():
    grammar = command_grammar()
    recording = Recording(RECORDING_ID, REFERENCE, FRAMES)

    # 1) 整批损失与共享弧代价梯度（当前弧代价 = Arc.cost）
    batch = calibrate_graph_batch(grammar, [recording])
    detail = batch.recordings[0]
    assert batch.recording_count == 1
    assert batch.loss == 0.75
    assert detail.best_words == ('robot', 'turn')
    assert detail.best_arcs == (0, 2, 4, 7)

    arc_updates = [
        {
            'arc_id': arc_id,
            'source': arc.source,
            'target': arc.target,
            'token': arc.token,
            'emit': arc.emit,
            'base_cost': arc.cost,
            'gradient': batch.gradient[arc_id],
            'meaning': (
                '参考稿专属弧：梯度 +1，下降其代价'
                if batch.gradient[arc_id] > 0
                else '误词路径专属弧：梯度 -1，上升其代价'
                if batch.gradient[arc_id] < 0
                else '两条路径共用或无关弧：梯度 0'
            ),
        }
        for arc_id, arc in enumerate(grammar.arcs)
        if batch.gradient[arc_id] != 0.0
    ]

    # 2) 任意顺序/分批的流式结果必须与一次集中处理逐值一致
    reference = reference_alignment(
        grammar, REFERENCE, FRAMES, recording_id=RECORDING_ID,
    )
    candidates = enumerate_transcription_candidates(grammar, FRAMES)
    invariance_trials = 24
    for seed in range(invariance_trials):
        streamed = shuffled_chunk_feed(grammar, reference, candidates, seed)
        assert streamed.loss == batch.loss, seed
        assert streamed.gradient == batch.gradient, seed
        assert streamed.recordings[0].best_arcs == detail.best_arcs, seed

    # 3) 解析梯度与中心有限差分一致（正偏移内部点，避开并列分段）
    theta_interior = tuple(arc.cost + 0.25 for arc in grammar.arcs)
    fd_base, fd_max_error, fd_mismatches = finite_difference_check(
        grammar, theta_interior, recording,
    )
    assert fd_max_error < 1e-7, fd_mismatches

    # 4) 沿梯度做投影更新：损失应在数步内降到 0
    trajectory = projected_descent(grammar)
    assert trajectory[0]['loss'] == 0.75
    assert trajectory[-1]['loss'] == 0.0, trajectory[-1]
    assert trajectory[-1]['theta_arc4_turn_rotate'] > 0.0
    assert trajectory[-1]['theta_arc7_turn_confirm'] > 0.0

    payload = {
        'batch': {
            'recording_count': batch.recording_count,
            'weight_per_recording': 1.0 / batch.recording_count,
            'loss': batch.loss,
            'gradient': list(batch.gradient),
            'gradient_sum': list(batch.gradient_sum),
        },
        'recording': {
            'id': RECORDING_ID,
            'human_transcript': list(REFERENCE),
            'reference_cost': detail.reference_cost,
            'reference_arcs': list(detail.reference_arcs),
            'best_adjusted': {
                'words': list(detail.best_words),
                'alignment_cost': detail.best_alignment_cost,
                'arcs': list(detail.best_arcs),
                'edit_distance_to_reference': detail.edit_distance,
                'adjusted_cost': detail.adjusted_cost,
            },
            'loss': detail.loss,
        },
        'arc_updates': arc_updates,
        'order_invariance': {'trials': invariance_trials, 'identical': True},
        'finite_difference': {'eps': 1e-5, 'max_abs_error': fd_max_error},
        'projected_sgd_trajectory': trajectory,
    }
    print(json.dumps(payload, sort_keys=True, ensure_ascii=False))


if __name__ == '__main__':
    main()
