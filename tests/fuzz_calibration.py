"""随机小图交叉验证：三种计算路径必须给出相同的整批结果。

  1. calibrate_graph_batch           （精确去重枚举 + 分块 fold）
  2. calibrate_graph_batch_streaming （DFS 合法路径生成器直送 fold）
  3. 枚举候选 -> 随机打乱、随机分块 -> BatchCalibrator

并核对“人工稿无合法对齐”在各入口下都表现为整批失败。

直接运行：``python3 -B tests/fuzz_calibration.py``（仅标准库）。
"""

import os
import random
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lexibeam import Arc, Grammar  # noqa: E402
from lexibeam.calibration import BatchAlignmentFailure, BatchCalibrator  # noqa: E402
from lexibeam.graphcal import (  # noqa: E402
    Recording,
    calibrate_graph_batch,
    calibrate_graph_batch_streaming,
    enumerate_transcription_candidates,
    reference_alignment,
)

RNG = random.Random(20261209)
TOKENS = ['t0', 't1']
WORDS = ['w0', 'w1', 'w2']
CASES = int(os.environ.get('CAL_FUZZ_CASES', '400'))


def make_graph():
    n = RNG.randint(2, 5)
    states = [f's{i}' for i in range(n)]
    final_state = states[-1]
    finals = {final_state: RNG.choice([0.0, 0.0, 0.25, 0.75])}
    arcs = []
    for i in range(n - 1):  # 保证一条结构上可达终态的主干
        if RNG.random() < 0.7:
            tok = RNG.choice(TOKENS)
            emit = RNG.choice(WORDS) if RNG.random() < 0.8 else None
            arcs.append(Arc(states[i], states[i + 1], tok, emit, RNG.uniform(0, 1)))
        else:
            arcs.append(Arc(states[i], states[i + 1], None, None, RNG.uniform(0, 1)))
    for _ in range(RNG.randint(0, 8)):  # 随机额外弧：环、跨边、并行弧
        source, target = RNG.choice(states), RNG.choice(states)
        if RNG.random() < 0.65:
            tok = RNG.choice(TOKENS)
            emit = RNG.choice(WORDS) if RNG.random() < 0.8 else None
            arcs.append(Arc(source, target, tok, emit, RNG.uniform(0, 1)))
        else:
            arcs.append(Arc(source, target, None, None, RNG.uniform(0, 1)))
    try:
        return Grammar.compile('s0', finals, arcs)
    except ValueError:
        return None


def main() -> int:
    mismatches = errors = checked = fail_cases = 0
    for case in range(CASES):
        graph = make_graph()
        if graph is None:
            continue
        frames = []
        for _ in range(RNG.randint(0, 3)):
            frame = {tok: RNG.choice([0.0, 0.1, 0.5, 1.0])
                     for tok in TOKENS if RNG.random() < 0.7}
            frames.append(frame)
        reference = tuple(RNG.choice(WORDS) for _ in range(RNG.randint(0, 3)))
        recording = Recording('r', reference, frames)

        def run(fn):
            try:
                return ('ok', fn(graph, [recording]))
            except BatchAlignmentFailure as failure:
                return ('fail', [item.recording_id for item in failure.failures])

        try:
            materialized = run(calibrate_graph_batch)
            streaming = run(calibrate_graph_batch_streaming)
            checked += 1
            if materialized[0] == 'fail' or streaming[0] == 'fail':
                fail_cases += 1
                assert materialized[0] == streaming[0] == 'fail', (case, materialized, streaming)
                assert materialized[1] == ['r'] and streaming[1] == ['r']
                continue

            a, b = materialized[1], streaming[1]
            if a.loss != b.loss or a.gradient != b.gradient or \
               [r.best_arcs for r in a.recordings] != [r.best_arcs for r in b.recordings]:
                mismatches += 1
                print('MISMATCH materialized vs streaming', case)
                continue

            ref_align = reference_alignment(graph, reference, frames, recording_id='r')
            candidates = enumerate_transcription_candidates(graph, frames)
            assert ref_align is not None
            cal = BatchCalibrator(len(graph.arcs))
            cal.add_reference(ref_align)
            items = list(candidates)
            RNG.shuffle(items)
            pos = 0
            while pos < len(items):
                size = RNG.randint(1, 4)
                cal.add_candidates('r', items[pos:pos + size], reference_words=reference)
                pos += size
            shuffled = cal.finalize()
            top = a.recordings[0]
            if shuffled.loss != a.loss or shuffled.gradient != a.gradient or \
               shuffled.recordings[0].best_arcs != top.best_arcs:
                mismatches += 1
                print('MISMATCH shuffled fold', case)
        except Exception:  # noqa: BLE001 - 模糊运行器汇总
            errors += 1
            print('ERROR case', case, 'ref=', reference, 'frames=', frames)
            traceback.print_exc()

    print(f'fuzz cases={CASES} checked={checked} reference_failures={fail_cases} '
          f'mismatches={mismatches} errors={errors}')
    return 1 if mismatches or errors else 0


if __name__ == '__main__':
    raise SystemExit(main())
