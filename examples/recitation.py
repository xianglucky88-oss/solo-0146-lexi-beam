"""复诵校验场景：从不同工作端保存的两份录音里找出共同口令。

流程与边界：
  * 端侧（end_side）：本地观测帧 → 现有离线解码的 1-best 转写（对照组），
    以及精确、不剪枝的完整词图。原始观测帧不离开本端，跨端交换的只有
    词图 JSON；候选转写（路径）数量随长度指数增长，任何一端都不枚举。
  * 对账方（reconciler_side）：只见词图 JSON，批量求每对的最低合计代价
    共同转写、合计代价与两端各自可回放的对齐；找不到共同转写时明确报告。
  * 核对：词图抽取对现有解码无损；对账结果与穷举参考一致；回放复算
    对齐成立；改变分批方式、送达顺序、弧的传输顺序，每对结果不变。
"""
from dataclasses import asdict
import json
import random

from lexibeam import Arc, Grammar, Lattice, decode, extract_lattice, reconcile_batch, reconcile_pair
from lexibeam.errors import DeadFrontier, Incomplete, ProductOverflow
from lexibeam.lattice import path_count, replay
from lexibeam.oracle import common_enumerated
from lexibeam.recitation import NO_COMMON, OK

SILENCE = {'sil': 0.0625}


def onset(true, true_cost, **priced):
    # 首音节帧：真实音节便宜，其余音节按干扰价（词图因此包含大量错误候选）
    frame = {token: 1.25 for token in ('tai', 'tai4', 'chang', 'huang', 'ming')}
    frame.update(priced)
    frame[true] = true_cost
    return frame


def coda(true, true_cost):
    # 尾音节帧：真实韵脚便宜，其余韵脚为干扰
    frame = {token: 1.25 for token in ('shan', 'cheng', 'he', 'yue')}
    frame[true] = true_cost
    return frame


def passphrase_grammar():
    def word(onset, coda, emitted):
        return (
            Arc('hub', f'p_{onset}', onset),
            Arc(f'p_{onset}', f'p_{onset}', onset, None, 0.0625),   # 首音节可拉长
            Arc(f'p_{onset}', f'q_{onset}', coda, emitted),
            Arc(f'q_{onset}', f'q_{onset}', coda, None, 0.0625),    # 尾音节可拉长
            Arc(f'q_{onset}', 'hub', None),
        )

    return Grammar.compile('start', {'hub': 0.0}, (
        Arc('start', 'hub', None),
        Arc('hub', 'hub', 'sil'),                                    # 停顿帧不发射词
        *word('tai', 'shan', '泰山'), *word('tai4', 'shan', '太山'),  # 近音混淆对
        *word('chang', 'cheng', '长城'),
        *word('huang', 'he', '黄河'),
        *word('ming', 'yue', '明月'),
    ))


def pair_one():
    # 真实口令“泰山 长城”：两端节奏不同，B 端把 tai 听偏成 tai4（1-best 不一致）
    frames_a = (
        dict(SILENCE),
        onset('tai', 0.125, tai4=1.0),
        coda('shan', 0.125),
        dict(SILENCE),
        onset('chang', 0.125),
        coda('cheng', 0.125),
        dict(SILENCE),
    )
    frames_b = (
        dict(SILENCE), dict(SILENCE),
        onset('tai4', 0.125, tai=0.5),
        onset('tai4', 0.25, tai=0.5),   # 首音节拉长
        coda('shan', 0.125),
        coda('shan', 0.25),             # 尾音节拉长
        dict(SILENCE),
        onset('chang', 0.125),
        coda('cheng', 0.125),
        dict(SILENCE),
    )
    return 'pair-泰山长城', frames_a, frames_b


def pair_two():
    # 两端复诵了不同口令（泰山 / 黄河），词表不相交 → 找不到共同转写
    frames_a = (dict(SILENCE), {'tai': 0.125, 'tai4': 0.75}, {'shan': 0.125, 'he': 1.25}, dict(SILENCE))
    frames_b = (dict(SILENCE), {'huang': 0.125, 'ming': 1.25}, {'he': 0.125, 'shan': 1.25},
                {'he': 0.25}, dict(SILENCE))
    return 'pair-无共同', frames_a, frames_b


def pair_three():
    # 真实口令“明月”：节奏差异大（B 端拉长首音节）但两端一致
    frames_a = (dict(SILENCE), onset('ming', 0.125), coda('yue', 0.125), dict(SILENCE))
    frames_b = (dict(SILENCE), dict(SILENCE), onset('ming', 0.125), onset('ming', 0.25),
                coda('yue', 0.125), dict(SILENCE))
    return 'pair-明月', frames_a, frames_b


def pair_four():
    # 真实口令“泰山 黄河 明月”（三词）：候选数随词数指数增长，B 端仍把 tai 听偏
    frames_a = (
        dict(SILENCE),
        onset('tai', 0.125, tai4=1.0), coda('shan', 0.125),
        dict(SILENCE),
        onset('huang', 0.125), coda('he', 0.125),
        dict(SILENCE),
        onset('ming', 0.125), coda('yue', 0.125),
        dict(SILENCE),
    )
    frames_b = (
        dict(SILENCE), dict(SILENCE),
        onset('tai4', 0.125, tai=0.5), onset('tai4', 0.25, tai=0.5),
        coda('shan', 0.125),
        dict(SILENCE),
        onset('huang', 0.125), coda('he', 0.125), coda('he', 0.25),
        dict(SILENCE),
        onset('ming', 0.125), coda('yue', 0.125),
        dict(SILENCE),
    )
    return 'pair-泰山黄河明月', frames_a, frames_b


def end_side(grammar, frames):
    """端侧：本地观测 → (现有解码的 1-best, 完整词图 JSON)。观测不出端。"""
    top = decode(grammar, frames, k=2)
    lattice = extract_lattice(grammar, frames)
    # 词图抽取对现有解码无损：词图上的最优代价 == 解码器 1-best 代价；
    # 无代价并列时最优词序列也一致
    words, cost, _, _ = common_enumerated(lattice, lattice)
    assert cost == 2 * top[0].cost
    if len(top) == 1 or top[1].cost > top[0].cost:
        assert words == top[0].words
    return top[0], json.dumps(lattice.to_dict(), ensure_ascii=False, sort_keys=True)


def reconciler_side(delivered):
    """对账方：只见到 (pair_id, 词图JSON, 词图JSON)，顺序任意。"""
    return reconcile_batch(tuple(
        (pair_id, Lattice.from_dict(json.loads(lattice_a)), Lattice.from_dict(json.loads(lattice_b)))
        for pair_id, lattice_a, lattice_b in delivered))


def fuzz_round(seed, rounds):
    """固定种子的随机对照：对账结果必须与穷举参考逐例一致（可重复）。"""
    syllables = ('ta', 'shi', 'ma', 'he', 'shan', 'gui', 'lin', 'feng')
    vocab = ('泰山', '华山', '黄河', '长江', '明月', '清风', '白云', '高峰')
    costs = (0.0625, 0.125, 0.25, 0.5, 0.75, 1.0, 1.25)
    rng = random.Random(seed)
    common = 0
    for _ in range(rounds):
        words = rng.sample(vocab, 4)
        arcs, prons = [Arc('start', 'hub', None), Arc('hub', 'hub', 'sil')], {}
        for i, word in enumerate(words):
            a, b = rng.sample(syllables, 2)
            prons[word] = (a, b)
            arcs += [Arc('hub', f'p{i}', a), Arc(f'p{i}', f'p{i}', a, None, 0.0625),
                     Arc(f'p{i}', f'q{i}', b, word), Arc(f'q{i}', f'q{i}', b, None, 0.0625),
                     Arc(f'q{i}', 'hub', None)]
        grammar = Grammar.compile('start', {'hub': 0.0}, tuple(arcs))

        def frames(truth):
            made = [dict(SILENCE)]
            for word in truth:
                for syllable in prons[word]:
                    for _ in range(rng.randint(1, 3)):
                        frame = {syllable: rng.choice(costs[:4])}
                        for token in rng.sample(syllables, rng.randint(0, 3)):
                            frame.setdefault(token, rng.choice(costs[3:]))
                        made.append(frame)
                made.append(dict(SILENCE))
            return tuple(made)

        truth = tuple(rng.choice(words) for _ in range(rng.randint(1, 3)))
        other = tuple(rng.choice(words) for _ in range(rng.randint(1, 3)))
        frames_a, frames_b = (frames(truth), frames(truth)) if rng.random() < 0.7 \
            else (frames(truth), frames(other))
        lattice_a = extract_lattice(grammar, frames_a)
        lattice_b = extract_lattice(grammar, frames_b)
        outcome = reconcile_pair(lattice_a, lattice_b)
        expected = common_enumerated(lattice_a, lattice_b)
        if expected is None:
            assert outcome.common is None
            continue
        words_, cost, arcs_a, arcs_b = expected
        found = outcome.common
        assert found is not None and found.words == words_ and found.cost == cost
        assert found.ends[0].arcs == arcs_a and found.ends[1].arcs == arcs_b
        for lattice, end in ((lattice_a, found.ends[0]), (lattice_b, found.ends[1])):
            assert replay(lattice, end.arcs)[:2] == (found.words, end.cost)
        for lattice, frame_seq in ((lattice_a, frames_a), (lattice_b, frames_b)):
            own = common_enumerated(lattice, lattice)
            try:
                top = decode(grammar, frame_seq, k=2)
            except (DeadFrontier, Incomplete):
                assert own is None
            else:
                assert own is not None and own[1] == 2 * top[0].cost
        common += 1
    return {'rounds': rounds, 'with_common': common}


def main():
    grammar = passphrase_grammar()
    first_best, pairs = {}, {}
    for pair_id, frames_a, frames_b in (pair_one(), pair_two(), pair_three(), pair_four()):
        best_a, lattice_a = end_side(grammar, frames_a)   # A 端本地解码
        best_b, lattice_b = end_side(grammar, frames_b)   # B 端本地解码
        first_best[pair_id] = (best_a.words, best_b.words)
        pairs[pair_id] = (lattice_a, lattice_b)
    # 现有离线解码分别给出两份转写：这两对两端 1-best 不一致，无法确定共同结果
    assert first_best['pair-泰山长城'] == (('泰山', '长城'), ('太山', '长城'))
    assert first_best['pair-泰山黄河明月'] == (('泰山', '黄河', '明月'), ('太山', '黄河', '明月'))

    delivered = tuple((pair_id, lattice_a, lattice_b)
                      for pair_id, (lattice_a, lattice_b) in pairs.items())
    reports = reconciler_side(delivered)
    by_id = {report.pair_id: report for report in reports}

    one = by_id['pair-泰山长城']
    assert one.status == OK and one.common.words == ('泰山', '长城')
    assert one.common.cost == 2.6875
    assert one.common.ends[0].cost == 0.6875 and one.common.ends[1].cost == 2.0
    assert [step.frame for step in one.common.ends[0].steps] == [2, 5]   # A 端可回放对齐
    assert [step.frame for step in one.common.ends[1].steps] == [4, 8]   # B 端节奏不同

    two = by_id['pair-无共同']
    assert two.status == NO_COMMON and two.common is None and two.detail

    three = by_id['pair-明月']
    assert three.status == OK and three.common.words == ('明月',) and three.common.cost == 1.125

    four = by_id['pair-泰山黄河明月']
    assert four.status == OK and four.common.words == ('泰山', '黄河', '明月')
    assert four.common.cost == 3.3125
    assert four.common.ends[0].cost == 1.0 and four.common.ends[1].cost == 2.3125
    assert [step.frame for step in four.common.ends[0].steps] == [2, 5, 8]
    assert [step.frame for step in four.common.ends[1].steps] == [4, 7, 11]

    for pair_id, report in by_id.items():
        lattice_a = Lattice.from_dict(json.loads(pairs[pair_id][0]))
        lattice_b = Lattice.from_dict(json.loads(pairs[pair_id][1]))
        # 与穷举参考一致（完整词图下的全局最优，而非 N-best 列表的交集）
        expected = common_enumerated(lattice_a, lattice_b)
        if expected is None:
            assert report.status == NO_COMMON
            continue
        words, cost, arcs_a, arcs_b = expected
        assert report.common.words == words and report.common.cost == cost
        assert report.common.ends[0].arcs == arcs_a and report.common.ends[1].arcs == arcs_b
        # 两端各自可回放：按弧序列在本端词图上复算词、代价与逐词帧对齐
        for lattice, end in ((lattice_a, report.common.ends[0]), (lattice_b, report.common.ends[1])):
            words, cost, alignment = replay(lattice, end.arcs)
            assert words == report.common.words and cost == end.cost
            assert alignment == tuple((step.word, step.frame) for step in end.steps)
            assert all(0 <= frame < lattice.frames for _, frame in alignment)

    # 改变送达顺序、改用其他分批方式、打乱弧的传输顺序：每一对结果都一样
    assert reconciler_side(tuple(reversed(delivered))) == reports
    merged = reconciler_side(delivered[:1]) + reconciler_side(delivered[1:])
    assert tuple(sorted(merged, key=lambda report: report.pair_id)) == reports
    rng = random.Random(20261209)
    shuffled = []
    for pair_id, lattice_a, lattice_b in delivered:
        dict_a, dict_b = json.loads(lattice_a), json.loads(lattice_b)
        rng.shuffle(dict_a['arcs'])
        rng.shuffle(dict_b['arcs'])
        shuffled.append((pair_id, json.dumps(dict_a, ensure_ascii=False),
                         json.dumps(dict_b, ensure_ascii=False)))
    assert reconciler_side(tuple(shuffled)) == reports

    # 内存足迹：候选转写（路径）数随词数指数增长、两端都枚举不起，
    # 而最佳优先搜索只访问少量积图状态（上界为两端节点数之积）
    lat_a = Lattice.from_dict(json.loads(pairs['pair-泰山黄河明月'][0]))
    lat_b = Lattice.from_dict(json.loads(pairs['pair-泰山黄河明月'][1]))
    outcome = reconcile_pair(lat_a, lat_b)
    assert outcome.common.words == ('泰山', '黄河', '明月')
    bound = len(lat_a.nodes) * len(lat_b.nodes)
    assert outcome.visited <= bound
    try:
        reconcile_pair(lat_a, lat_b, max_states=1)
    except ProductOverflow:
        pass
    else:
        raise AssertionError('state limit was not enforced')

    # 固定种子的随机对照：对账结果与穷举参考逐例一致（回归网）
    fuzz = fuzz_round(20261209, 300)
    assert fuzz['with_common'] > 0

    summary = {
        'first_best': {pair_id: [list(words) for words in both]
                       for pair_id, both in first_best.items()},
        'pairs': {report.pair_id: {
            'status': report.status,
            'common': None if report.common is None else asdict(report.common),
            'digest': report.digest,
        } for report in reports},
        'lattice_four': {
            'nodes': [len(lat_a.nodes), len(lat_b.nodes)],
            'candidates': [path_count(lat_a), path_count(lat_b)],
            'product_states_bound': bound,
            'product_states_visited': outcome.visited,
        },
        'fuzz': fuzz,
    }
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))


if __name__ == '__main__':
    main()
