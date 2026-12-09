"""lexibeam 弧代价校准子系统的自检套件。

既可直接运行::

    python3 -B tests/test_calibration.py

也可在安装了 pytest 的环境中用 ``pytest tests/test_calibration.py`` 收集。
全部断言只依赖标准库。
"""

from __future__ import annotations

import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lexibeam import Arc, Grammar  # noqa: E402
from lexibeam.calibration import (  # noqa: E402
    BatchAlignmentFailure,
    BatchCalibrator,
    BatchInput,
    Candidate,
    RecordingFold,
    ReferenceAlignment,
    ReferenceFailure,
    calibrate_batch,
    word_edit_distance,
)
from lexibeam.graphcal import (  # noqa: E402
    Recording,
    WorkEndpoint,
    calibrate_graph_batch,
    calibrate_graph_batch_streaming,
    enumerate_transcription_candidates,
    iter_alignment_paths,
    reference_alignment,
)
from examples.late_lattice import command_grammar  # noqa: E402


# ---------------------------------------------------------------------------
# 辅助构造
# ---------------------------------------------------------------------------

def tie_grammar() -> Grammar:
    """两个不同转写调整代价精确并列、且与人工稿不同的共享词图。

    弧编号：
      0 s->r      token x emit refword cost 0   (人工稿路径)
      1 s->alpha  token x emit alpha   cost 0
      2 s->beta   token x emit beta    cost 0
      3 r->f 静音；4 alpha->f 静音；5 beta->f 静音
    帧只有一帧 {'x': 0}，终态 f 代价 0。
    ref=('refword',)：A_ref=0；alpha/beta 与 ref 都是整词替换，ED=1，
    二者 A=0，调整代价均为 -1，并列时按词序列字典序选 alpha。
    """
    return Grammar.compile('s', {'f': 0.0}, (
        Arc('s', 'r', 'x', 'refword', 0.0),
        Arc('s', 'alpha', 'x', 'alpha', 0.0),
        Arc('s', 'beta', 'x', 'beta', 0.0),
        Arc('r', 'f', None),
        Arc('alpha', 'f', None),
        Arc('beta', 'f', None),
    ))


def final_tie_grammar() -> Grammar:
    """同一转写两条等代价对齐、不同终态的并列图。"""
    return Grammar.compile('s', {'f1': 0.0, 'f2': 0.0}, (
        Arc('s', 'm', 'x', 'w', 0.0),
        Arc('m', 'f1', None),
        Arc('m', 'f2', None),
    ))


def cycle_grammar() -> Grammar:
    """带零代价静音环和重复发音自环的小图（验证环不产生无限/不稳定胜者）。"""
    return Grammar.compile('h', {'h': 0.0, 'f': 1.0}, (
        Arc('h', 'h', None),              # 0 零代价静音自环
        Arc('h', 'go', 'frame', 'tick'),  # 1 每帧发音 tick
        Arc('go', 'h', None),             # 2 发音后静音回 h
        Arc('h', 'f', None),              # 3 直接到终态（仅在无帧时有用）
    ))


COMMAND_FRAMES = ({'wake': 0.0}, {'go': 0.5, 'rotate': 0.75}, {'confirm': 0.0})
COMMAND_REF = ('robot', 'advance')


def naive_centralized(arc_count, inputs):
    """独立的朴素集中实现：先集齐每条录音全部候选，再用同一全序键取 min。"""
    expected_reports = {}
    losses = []
    grad_sum = [0] * arc_count
    for recording_id, ref, candidates in inputs:
        if isinstance(ref, ReferenceFailure):
            raise BatchAlignmentFailure((ref,))
        best = None
        best_key = None
        best_ed = None
        best_adj = None
        for cand in candidates:
            ed = word_edit_distance(ref.words, cand.words)
            adj = cand.cost - ed
            key = (adj, cand.words, len(cand.arcs), cand.arcs)
            if best_key is None or key < best_key:
                best, best_key, best_ed, best_adj = cand, key, ed, adj
        loss = ref.cost - best_adj
        ref_usage = [0] * arc_count
        win_usage = [0] * arc_count
        for a in ref.arcs:
            ref_usage[a] += 1
        for a in best.arcs:
            win_usage[a] += 1
        grad = tuple(ref_usage[a] - win_usage[a] for a in range(arc_count))
        expected_reports[recording_id] = (ref, best, best_ed, best_adj, loss, grad)
        losses.append(loss)
        for a in range(arc_count):
            grad_sum[a] += grad[a]
    n = len(inputs)
    return math.fsum(losses) / n, tuple(v / n for v in grad_sum), expected_reports


def feed_shuffled(cal, recording_id, ref, candidates, rng, chunk_lo=1, chunk_hi=7):
    """把候选打乱并切成随机块喂入聚合器。"""
    items = list(candidates)
    rng.shuffle(items)
    cal.add_reference(ref)
    pos = 0
    while pos < len(items):
        size = rng.randint(chunk_lo, chunk_hi)
        cal.add_candidates(recording_id, items[pos:pos + size],
                           reference_words=ref.words)
        pos += size


# ---------------------------------------------------------------------------
# 测试
# ---------------------------------------------------------------------------

def test_edit_distance_known_cases():
    assert word_edit_distance((), ('a', 'b')) == 2
    assert word_edit_distance(('a', 'b'), ()) == 2
    assert word_edit_distance(('robot', 'advance'), ('robot', 'advance')) == 0
    assert word_edit_distance(('robot', 'advance'), ('robot', 'turn')) == 1
    assert word_edit_distance(('a', 'b', 'c'), ('a', 'x', 'c', 'd')) == 2
    # 整词替换：任意不同单词都只算一次替换
    assert word_edit_distance(('advance',), ('turn',)) == 1
    assert word_edit_distance(('a', 'b'), ('b', 'a')) == 2
    # 确定性：重复调用结果一致
    for _ in range(10):
        assert word_edit_distance(('a', 'b', 'c'), ('x', 'b', 'y', 'c')) == 2


def test_command_grammar_known_loss_and_gradient():
    g = command_grammar()
    report = calibrate_graph_batch(g, [Recording('cmd', COMMAND_REF, COMMAND_FRAMES)])
    assert report.recording_count == 1
    assert report.loss == 0.75
    assert report.gradient == (0.0, 0.0, 0.0, 1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 0.0, 0.0)
    r = report.recordings[0]
    assert r.reference_arcs == (0, 2, 3, 6)
    assert r.reference_cost == 0.5
    assert r.best_words == ('robot', 'turn')
    assert r.best_arcs == (0, 2, 4, 7)
    assert r.edit_distance == 1
    assert r.adjusted_cost == -0.25
    assert r.loss == 0.75
    assert r.gradient == (0, 0, 0, 1, -1, 0, 1, -1, 0, 0, 0)


def test_synthetic_three_way_tie_is_stable():
    arc_count = 12
    ref = ReferenceAlignment('tie', ('robot',), 0.0, (0,))
    candidates = [
        Candidate(('advance',), 1.0, (10,)),
        Candidate(('turn',), 1.0, (11,)),
        Candidate(('robot',), 0.0, (0,)),
    ]
    expected_winner_arcs = (10,)  # 三个调整代价均为 0，词序列字典序 advance 最小
    for seed in range(50):
        rng = random.Random(seed)
        cal = BatchCalibrator(arc_count)
        feed_shuffled(cal, 'tie', ref, candidates, rng, 1, 3)
        result = cal.finalize()
        assert result.recordings[0].best_arcs == expected_winner_arcs, seed
        assert result.recordings[0].best_words == ('advance',)
        assert result.loss == 0.0
        # 并列值相同但规范胜者是 advance（弧 10）而非参考 robot（弧 0），
        # 返回的是所选分段的斜率：弧 0 +1、弧 10 -1。
        assert result.gradient == (1.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                   0.0, 0.0, 0.0, 0.0, -1.0, 0.0)


def test_graph_tie_canonical_winner_and_gradient():
    g = tie_grammar()
    frames = ({'x': 0.0},)
    report = calibrate_graph_batch(g, [Recording('tie-g', ('refword',), frames)])
    r = report.recordings[0]
    assert r.best_words == ('alpha',)          # alpha/beta 调整代价并列，字典序 alpha
    assert r.best_arcs == (1, 4)
    assert r.edit_distance == 1
    assert r.adjusted_cost == -1.0
    assert r.loss == 1.0
    # ref 路径弧 (0,3)；并列规范胜者 alpha 路径弧 (1,4)；beta 未入选
    assert r.gradient == (1, -1, 0, 1, -1, 0)


def test_final_state_tie_picks_short_lex_path():
    g = final_tie_grammar()
    ref = reference_alignment(g, ('w',), ({'x': 0.0},), recording_id='e')
    assert ref is not None and ref.arcs == (0, 1)
    cands = enumerate_transcription_candidates(g, ({'x': 0.0},))
    assert len(cands) == 1 and cands[0].arcs == (0, 1) and cands[0].cost == 0.0


def test_dfs_path_stream_matches_dedup_candidates():
    grammars = [
        ('command', command_grammar(), COMMAND_FRAMES, COMMAND_REF),
        ('tie', tie_grammar(), ({'x': 0.0},), ('refword',)),
        ('final-tie', final_tie_grammar(), ({'x': 0.0},), ('w',)),
        ('cycle', cycle_grammar(), ({'frame': 0.125},) * 3, ('tick', 'tick', 'tick')),
    ]
    for name, g, frames, ref_words in grammars:
        graph_report = calibrate_graph_batch(
            g, [Recording(name, ref_words, frames)],
        )
        ref = reference_alignment(g, ref_words, frames, recording_id=name)
        assert ref is not None, name
        path_cal = BatchCalibrator(len(g.arcs))
        path_cal.add_reference(ref)
        paths = list(iter_alignment_paths(g, frames))
        rng = random.Random(7)
        rng.shuffle(paths)
        path_cal.add_candidates(name, paths, reference_words=ref_words)
        path_report = path_cal.finalize()

        a = graph_report.recordings[0]
        b = path_report.recordings[0]
        assert b.best_words == a.best_words, name
        assert b.best_arcs == a.best_arcs, (name, b.best_arcs, a.best_arcs)
        assert b.loss == a.loss, name
        assert b.gradient == a.gradient, name
        assert path_report.loss == graph_report.loss, name

        # 与朴素集中 min 一致
        cands = enumerate_transcription_candidates(g, frames)
        loss, grad, expected = naive_centralized(
            len(g.arcs), [(name, ref, cands)],
        )
        exp_ref, exp_best, _ed, _adj, exp_loss, exp_grad = expected[name]
        assert b.best_arcs == exp_best.arcs, name
        assert abs(path_report.loss - loss) < 1e-12, name
        assert path_report.gradient == tuple(v / 1 for v in exp_grad), name


def test_batch_equal_weight_order_and_chunk_invariance():
    g = command_grammar()
    m = len(g.arcs)
    # 同一共享图上的 5 条录音（不同帧序列与人工稿），全部有合法对齐。
    recordings_spec = [
        ('r1', COMMAND_REF, COMMAND_FRAMES),
        ('r2', ('robot', 'turn'), COMMAND_FRAMES),
        ('r3', ('robot', 'advance'),
         ({'wake': 0.0}, {'go': 0.1, 'rotate': 0.9}, {'confirm': 0.0})),
        ('r4', ('robot', 'turn'),
         ({'wake': 0.2}, {'go': 0.5, 'rotate': 0.25}, {'confirm': 0.0})),
        ('r5', ('robot', 'advance'),
         ({'wake': 0.0}, {'go': 0.5, 'rotate': 0.75}, {'confirm': 0.5})),
    ]

    prepared = []
    inputs = []
    for rid, ref_words, frames in recordings_spec:
        ref = reference_alignment(g, ref_words, frames, recording_id=rid)
        assert ref is not None, rid
        cands = enumerate_transcription_candidates(g, frames)
        prepared.append((rid, ref, cands, frames))
        inputs.append((rid, ref, cands))

    expected_loss, expected_grad, _ = naive_centralized(m, inputs)

    # 一次规范的 BatchInput 集中入口
    direct = calibrate_batch(
        m, [BatchInput(rid, ref, cands) for rid, ref, cands, _frames in prepared],
    )
    assert direct.recording_count == 5
    assert direct.loss == expected_loss
    assert direct.gradient == expected_grad

    # 任意录音顺序 × 候选乱序 × 随机分块：结果位值与梯度必须完全一致
    for seed in range(30):
        rng = random.Random(1000 + seed)
        order = list(prepared)
        rng.shuffle(order)
        cal = BatchCalibrator(m)
        for rid, ref, cands, _frames in order:
            feed_shuffled(cal, rid, ref, cands, rng, 1, 11)
        result = cal.finalize()
        assert result.loss == expected_loss, (seed, result.loss, expected_loss)
        assert result.gradient == expected_grad, seed
        assert [r.recording_id for r in result.recordings] == sorted(
            rid for rid, _, _, _ in prepared
        )
        for got, (_rid, ref, cands, _f) in zip(result.recordings, sorted(prepared, key=lambda x: x[0])):
            assert got.reference_arcs == ref.arcs

    # 多工作端模拟：录音分到 3 个端，端内再随机分块；协调端按随机顺序 merge
    endpoints = [WorkEndpoint(f'node-{i}', g) for i in range(3)]
    for index, (rid, _ref, _cands, frames) in enumerate(prepared):
        endpoints[index % 3].hold(Recording(rid, recordings_spec[index][1], frames))
    summaries = []
    for ep in endpoints:
        summaries.append(ep.summarize(chunk_size=random.Random(hash(ep.endpoint_id) & 0xffff).randint(1, 9)))
    rng = random.Random(4242)
    rng.shuffle(summaries)
    coordinator = BatchCalibrator(m)
    for summary in summaries:
        coordinator.merge(summary)
    distributed = coordinator.finalize()
    assert distributed.loss == expected_loss
    assert distributed.gradient == expected_grad

    # drain 推送式等价
    coordinator2 = BatchCalibrator(m)
    for ep in endpoints:
        ep.drain(coordinator2, chunk_size=3)
    assert coordinator2.finalize().loss == expected_loss


def test_streaming_entry_matches_materialized_batch():
    from lexibeam.graphcal import calibrate_graph_batch_streaming

    g = command_grammar()
    specs = [
        ('s1', COMMAND_REF, COMMAND_FRAMES),
        ('s2', ('robot', 'turn'), COMMAND_FRAMES),
        ('s3', ('robot', 'advance'),
         ({'wake': 0.0}, {'go': 0.1, 'rotate': 0.9}, {'confirm': 0.0})),
    ]
    recordings = [Recording(rid, ref_words, frames) for rid, ref_words, frames in specs]
    materialized = calibrate_graph_batch(g, recordings)
    streaming = calibrate_graph_batch_streaming(g, recordings)
    assert streaming.loss == materialized.loss
    assert streaming.gradient == materialized.gradient
    assert [r.best_arcs for r in streaming.recordings] == \
        [r.best_arcs for r in materialized.recordings]
    assert [r.loss for r in streaming.recordings] == \
        [r.loss for r in materialized.recordings]

    # 同一批中多个不可对齐录音要一次性全部明确上报
    bad_batch = [
        Recording('b1', ('nope',), COMMAND_FRAMES),
        Recording('b2', ('robot', 'zzz'), COMMAND_FRAMES),
    ]
    try:
        calibrate_graph_batch_streaming(g, bad_batch)
    except BatchAlignmentFailure as error:
        assert [f.recording_id for f in error.failures] == ['b1', 'b2']
    else:
        raise AssertionError('streaming entry must fail the whole batch')


def test_empty_reference_transcript_is_a_valid_anchor():
    # start 自身是终态；无帧时人工稿为空，零长度静音对齐即合法。
    g = Grammar.compile('s', {'s': 0.0, 'f': 0.0}, (
        Arc('s', 's', token=None, cost=0.0),
        Arc('s', 'f', token=None, cost=0.0),
        Arc('s', 's', 'x', 'w', 0.0),
    ))
    rec = Recording('empty', (), ())
    ref = reference_alignment(g, (), (), recording_id='empty')
    assert ref is not None and ref.words == () and ref.arcs == () and ref.cost == 0.0
    report = calibrate_graph_batch(g, [rec])
    assert report.loss == 0.0 and report.gradient == (0.0, 0.0, 0.0)
    assert report.recordings[0].best_words == ()

    # 记录级路径：显式传入空参考词也必须能锚定并折叠
    cal = BatchCalibrator(3)
    cal.add_candidates('empty', enumerate_transcription_candidates(g, ()),
                       reference_words=())
    cal.add_reference(ref)
    result = cal.finalize()
    assert result.recordings[0].loss == 0.0

    # 流式 DFS 入口同样支持空稿
    streaming = calibrate_graph_batch_streaming(g, [rec])
    assert streaming.loss == 0.0


def test_reference_missing_fails_whole_batch():
    g = command_grammar()
    good = Recording('good', COMMAND_REF, COMMAND_FRAMES)
    bad = Recording('bad', ('robot', 'no_such_word'), COMMAND_FRAMES)
    try:
        calibrate_graph_batch(g, [good, bad])
    except BatchAlignmentFailure as error:
        ids = [f.recording_id for f in error.failures]
        assert ids == ['bad']
    else:
        raise AssertionError('expected whole-batch BatchAlignmentFailure')

    # 只有坏录音也失败，且不返回任何校准结果
    cal = BatchCalibrator(len(g.arcs))
    cal.add_failure(ReferenceFailure('bad', reason='x'))
    outcome = cal.finalize_result()
    assert outcome.ok is False and outcome.calibration is None
    assert [f.recording_id for f in outcome.failures] == ['bad']
    try:
        outcome.raise_if_failed()
    except BatchAlignmentFailure:
        pass
    else:
        raise AssertionError('raise_if_failed must raise')

    # 帧观测与所需 token 不匹配同样判为无合法对齐
    g2 = final_tie_grammar()
    assert reference_alignment(g2, ('w',), ({'unrelated': 0.0},)) is None
    try:
        calibrate_graph_batch(g2, [Recording('bad-frame', ('w',), ({'unrelated': 0.0},))])
    except BatchAlignmentFailure as error:
        assert error.failures[0].recording_id == 'bad-frame'
    else:
        raise AssertionError('frame mismatch must fail the batch')

    # 记录级入口同样显式失败
    try:
        calibrate_batch(len(g.arcs), [
            BatchInput('good', reference_alignment(g, COMMAND_REF, COMMAND_FRAMES, recording_id='good'), []),
            BatchInput('bad', ReferenceFailure('bad'), []),
        ])
    except BatchAlignmentFailure:
        pass
    else:
        raise AssertionError('record-level batch must fail')


def test_streaming_fold_keeps_only_one_winner():
    ref = ReferenceAlignment('stream', ('r',), 0.0, (0,))
    fold_cal = BatchCalibrator(4)
    fold = fold_cal.fold_for('stream', ('r',))
    fold.attach_reference(ref)

    def huge_stream():
        for i in range(200_000):
            # 第 12345 条是唯一全局最优，其余代价更高或词更远
            if i == 12345:
                yield Candidate(('winner',), -5.0, (3, 1))
            else:
                yield Candidate((f'word{i % 5}',), 100.0 + (i % 7), (i % 4,))

    count = fold.add_many(huge_stream())
    assert count == 200_000 and fold.seen == 200_000
    assert fold.winner is not None and fold.winner.words == ('winner',)
    assert fold.winner.arcs == (3, 1)
    # fold 的全部槽位都不是候选集合/列表，聚合状态 O(1)
    for slot in RecordingFold.__slots__:
        value = getattr(fold, slot)
        assert not isinstance(value, (list, set, dict)), slot
    result = fold_cal.finalize()
    assert result.recordings[0].best_arcs == (3, 1)


def test_gradient_matches_central_differences():
    g = tie_grammar()
    m = len(g.arcs)
    frames = ({'x': 0.0},)
    ref_words = ('refword',)
    #  interior theta 使 beta 成为唯一调整胜者（避开并列分段）
    theta0 = (0.1, 0.3, 0.2, 0.1, 0.1, 0.1)
    base = calibrate_graph_batch(g, [Recording('fd', ref_words, frames)], theta=theta0)
    r = base.recordings[0]
    assert r.best_words == ('beta',)
    assert r.gradient == (1, 0, -1, 1, 0, -1)

    eps = 1e-5
    for arc_id in range(m):
        plus = list(theta0)
        minus = list(theta0)
        plus[arc_id] += eps
        minus[arc_id] -= eps
        loss_plus = calibrate_graph_batch(
            g, [Recording('fd', ref_words, frames)], theta=plus,
        ).loss
        loss_minus = calibrate_graph_batch(
            g, [Recording('fd', ref_words, frames)], theta=minus,
        ).loss
        finite_diff = (loss_plus - loss_minus) / (2 * eps)
        analytic = base.gradient[arc_id]
        assert abs(finite_diff - analytic) < 1e-7, (arc_id, finite_diff, analytic)

    # 真实命令图在“整体正偏移”的内部点做全弧有限差分
    # （所有规范路径弧数相同，均匀偏移不改变胜者；且 ±eps 仍满足非负域）
    g_cmd = command_grammar()
    theta_cmd = tuple(a.cost + 0.25 for a in g_cmd.arcs)
    base_cmd = calibrate_graph_batch(
        g_cmd, [Recording('fd-cmd', COMMAND_REF, COMMAND_FRAMES)], theta=theta_cmd,
    )
    assert base_cmd.recordings[0].best_words == ('robot', 'turn')
    for arc_id in range(len(g_cmd.arcs)):
        plus = list(theta_cmd)
        minus = list(theta_cmd)
        plus[arc_id] += eps
        minus[arc_id] -= eps
        lp = calibrate_graph_batch(
            g_cmd, [Recording('fd-cmd', COMMAND_REF, COMMAND_FRAMES)], theta=plus,
        ).loss
        lm = calibrate_graph_batch(
            g_cmd, [Recording('fd-cmd', COMMAND_REF, COMMAND_FRAMES)], theta=minus,
        ).loss
        fd = (lp - lm) / (2 * eps)
        assert abs(fd - base_cmd.gradient[arc_id]) < 1e-7, (
            arc_id, fd, base_cmd.gradient[arc_id],
        )


def test_projective_descent_direction_raises_misread_arcs():
    """用解析梯度做几步投影 SGD：误词路径弧代价应上升，损失应下降到 0。"""
    g = command_grammar()
    theta = [float(a.cost) for a in g.arcs]
    losses = []
    for _step in range(8):
        report = calibrate_graph_batch(
            g, [Recording('opt', COMMAND_REF, COMMAND_FRAMES)], theta=theta,
        )
        losses.append(report.loss)
        grad = report.gradient
        theta = [max(0.0, theta[a] - 0.5 * grad[a]) for a in range(len(theta))]
    assert losses[0] == 0.75
    assert losses[-1] == 0.0, losses
    # 第 4、7 号弧服务于误词 turn 路径，梯度为 -1，投影后代价上升
    assert theta[4] > 0.0 and theta[7] > 0.0
    # 参考路径专属的 3、6 号弧梯度为 +1，从 0 下降被非负投影截断在 0
    assert theta[3] == 0.0 and theta[6] == 0.0


def test_json_serializable_report():
    g = tie_grammar()
    report = calibrate_graph_batch(g, [Recording('json', ('refword',), ({'x': 0.0},))])
    import json
    text = json.dumps(report.to_dict(), sort_keys=True)
    decoded = json.loads(text)
    assert decoded['loss'] == report.loss
    assert len(decoded['gradient']) == len(g.arcs)
    assert decoded['recordings'][0]['best_adjusted']['words'] == ['alpha']


# ---------------------------------------------------------------------------
# 直接运行入口（无需 pytest）
# ---------------------------------------------------------------------------

def _run_all() -> int:
    tests = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith('test_') and callable(fn)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
        except Exception as error:  # noqa: BLE001 - 测试运行器需要汇总
            failed += 1
            print(f'FAIL {name}: {type(error).__name__}: {error}')
            import traceback
            traceback.print_exc()
        else:
            print(f'PASS {name}')
    print(f'\n{len(tests) - failed}/{len(tests)} calibration tests passed')
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(_run_all())
