# 弧代价校准：整批训练损失与共享弧代价梯度

面向“词图维护者用各工作端保存的录音与人工稿校准共享弧代价”的需求，
`lexibeam` 在既有解码器之上新增了 `lexibeam.calibration`（记录级数学核心
与流式聚合）和 `lexibeam.graphcal`（对接 `Grammar` 的精确对齐、候选流与
工作端边界）。仅依赖 Python 3.11 标准库，不改动既有解码/流会话行为。

## 1. 目标函数

共享词图的弧按 `grammar.arcs` 的位置编号为 `0..m-1`，共享弧代价向量为
`θ`（默认取各 `Arc.cost`，也可在求解时传入 `theta` 覆盖）。一条合法对齐
路径 `π` 的代价与既有 `audit.replay` 口径一致：

```
C(π; θ) = Σ_{弧 a 出现在 π 中} θ[a] + 声学观测代价 + 终态代价
```

后两项是固定常数，不产生弧代价梯度。

对每条录音 `i`（人工稿词序列 `r_i`）：

- 人工稿的最低合法对齐代价
  `A_i = min_{π: words(π) = r_i} C(π; θ)`。
  若不存在这样的合法对齐，**整批立即失败**，报告所有不可对齐的录音 id。
- 每个合法转写 `h` 的最低对齐代价为 `A(h)`，其调整代价为

  ```
  J(h) = A(h) - d(h, r_i)          # d 为词级 Levenshtein 距离（整词为单位）
  ```

- 录音损失：

  ```
  L_i = A_i - min_{h 是合法转写} J(h)
  ```

  人工稿自身是合法转写且 `d(r_i, r_i)=0`，所以 `L_i ≥ 0`。
- 每条有效录音等权，整批损失与梯度为：

  ```
  L     = (1/N) Σ_i L_i
  ∂L/∂θ_a = (1/N) Σ_i ( n_a(π^r_i) - n_a(π*_i) )
  ```

  其中 `π^r_i` 是人工稿的稳定最低对齐路径，`π*_i` 是取得最小调整代价的
  转写所对应的稳定最低对齐路径，`n_a(π)` 是弧 `a` 在路径中的出现次数。
  因此梯度就是两条规范路径的弧使用计数之差（整数）再按录音数平均。

训练方向直观：梯度为 `+1` 的弧是参考稿路径专属弧，应降低代价；梯度为
`-1` 的弧是误词胜者路径专属弧，应提高代价。

## 2. 并列与稳定性

所有选择共用一个确定性全序键，与候选送达顺序、分批大小无关：

- 同一词序列的多条对齐之间：`(对齐代价, 弧数, 弧 id 序列)`。
  代价并列时优先更短路径，消去零代价环，使规范路径有限且唯一。
- 跨转写的调整胜者：
  `(调整代价, 词序列, 路径弧数, 弧 id 序列)`。
  调整代价由记录中的对齐代价减去**确定性**词级编辑距离得到。

批次终值的数值聚合也做了顺序无关处理：各录音损失先按录音 id 排序，再用
`math.fsum` 求和后除以 `N`；梯度是整数计数向量的精确相加后除以 `N`。
多次随机打乱、随机分块、多端 merge 的结果在测试中与集中处理**逐位一致**
（胜者弧序列、损失、梯度）。

在精确代价并列处，返回的是规范选定分段的斜率（一个合法次梯度）；
有限差分核对应选取非并列内部点（测试使用正偏移 `θ` 与 `eps=1e-5`，
最大误差约 `1e-11`）。

## 3. 用法一：直接对 `Grammar` + 录音做整批校准

```python
from lexibeam import Arc, Grammar, Recording, calibrate_graph_batch

grammar = Grammar.compile('boot', {'ok': 0.0}, (
    Arc('boot', 'root', None),
    Arc('root', 'direction', 'wake', 'robot'),
    Arc('direction', 'running', 'go', 'advance'),
    Arc('running', 'ok', 'confirm'),
))
frames = ({'wake': 0.0}, {'go': 0.5}, {'confirm': 0.0})

result = calibrate_graph_batch(
    grammar,
    [Recording('rec-1', ('robot', 'advance'), frames)],
)
print(result.loss)          # 整批损失（N=1）
print(result.gradient)      # 与 grammar.arcs 等长的共享弧梯度
print(result.to_dict())     # 可 JSON 序列化的完整审计明细
```

`result.recordings[i]` 给出每条录音的参考对齐（代价、弧序列）、调整胜者
（词、最低对齐代价、弧序列、编辑距离、调整代价、单录音损失、整数梯度）。

传入 `theta=[...]` 可在不重建 `Grammar` 的情况下评估任意共享弧代价点
（例如训练迭代）；合法弧代价按 `Arc` 契约非负，优化时建议投影到 `≥ 0`。

## 4. 用法二：各工作端保留原始观测，只上交紧凑摘要

```python
from lexibeam import BatchCalibrator, WorkEndpoint

node_a = WorkEndpoint('node-a', grammar, theta)
node_a.hold(Recording('r1', ('robot', 'advance'), frames_a))  # 录音/帧留在本端
node_b = WorkEndpoint('node-b', grammar, theta)
node_b.hold(Recording('r2', ('robot', 'turn'), frames_b))

coordinator = BatchCalibrator(len(grammar.arcs))
node_a.drain(coordinator)          # 端内：求参考对齐 + 候选分块流，逐块折叠
node_b.drain(coordinator)          # 或：coordinator.merge(node_a.summarize()) ...
batch = coordinator.finalize()      # 任一参考稿不可对齐 -> BatchAlignmentFailure
```

离开工作端的只有 `ReferenceAlignment` 与 `Candidate`
（词序列、对齐代价、规范弧路径），不含录音或声学观测。

### 内存契约

- `RecordingFold` / `BatchCalibrator` 对每条录音只保留当前规范胜者与计数，
  不保存候选列表，聚合状态与候选总数无关（测试以 200,000 条流式候选
  验证 fold 槽位中不存在任何候选集合）。
- `WorkEndpoint.drain` 默认通过 `iter_candidate_chunks` 产出去重候选块；
  需要端侧也不物化全部候选时，使用内存有界的 DFS 路径源：

  ```python
  from lexibeam import calibrate_graph_batch_streaming
  batch = calibrate_graph_batch_streaming(grammar, recordings, theta)
  ```

  该入口把 `iter_alignment_paths`（深度优先生成器，递归深度仅帧长 +
  简单静音段长度）逐条送入 fold。在“所有合法路径”上最小化
  `C(π) - d(words(π), r)` 与在“去重转写及其最低对齐”上最小化
  `A(h) - d(h, r)` 数学等价（内层最小可合并），且共用同一全序键，
  因此胜者与梯度完全相同（14 项测试 + 400 例随机模糊交叉验证）。

- 候选也可以来自任意现有离线解码器（如 `lexibeam.decode` 的
  `Transcript`，其 `steps` 给出弧轨迹），只需映射为
  `Candidate(words=t.words, cost=t.cost, arcs=tuple(arc_id for _, arc_id in t.steps))`。

## 5. 用法三：纯记录级集中/流式入口

当候选分片由外部系统送达时，直接使用与图结构解耦的核心 API：

```python
from lexibeam import (
    BatchCalibrator, Candidate, ReferenceAlignment,
    BatchInput, calibrate_batch, word_edit_distance,
)

ref = ReferenceAlignment('r1', ('robot', 'advance'), cost=0.5, arcs=(0, 2, 3, 6))
candidate_stream = (
    Candidate(('robot', 'turn'), 0.75, (0, 2, 4, 7)),
    # ... 任意多、任意分块、任意顺序的生成器
)

batch = calibrate_batch(len(grammar.arcs), [BatchInput('r1', ref, candidate_stream)])

cal = BatchCalibrator(len(grammar.arcs))
cal.add_reference(ref)
cal.add_candidates('r1', chunk_iterable, reference_words=ref.words)
cal.merge(other_endpoint_summary)     # 结合、可交换的合并
batch = cal.finalize()
outcome = cal.finalize_result()        # 不抛异常：ok=False 时带 failures
```

## 6. 失败契约

- 任一录音的人工稿在共享词图与所给观测下没有合法对齐（词序列无法精确
  匹配、帧 token 缺失、无法到达接受态等），`finalize()` 抛出
  `BatchAlignmentFailure`，其 `.failures` 是 `ReferenceFailure` 元组，
  包含全部失败录音 id 与原因；**不返回任何部分损失/梯度**。
- `BatchCalibrator.finalize_result()` 返回 `BatchResult(ok, calibration,
  failures)`，便于服务端把“整批失败”作为显式状态上报。
- 批次为空、某录音只有参考没有候选等非法状态抛 `CalibrationError`。

## 7. 验证与复现

```sh
# 原有三个工作流（保持通过）
python3 -B -m examples.late_lattice
python3 -B -m examples.closure_cases ending
python3 -B -m examples.closure_cases ceiling

# 校准演示：打印损失/梯度/并列与乱序一致性/有限差分/投影更新轨迹
python3 -B -m examples.calibration_demo

# 14 项自检（无 pytest 依赖；也可被 pytest 收集）
python3 -B tests/test_calibration.py

# 400 例随机小图三实现交叉模糊（CAL_FUZZ_CASES 可调）
python3 -B tests/fuzz_calibration.py
```

在 `late_lattice` 命令图上的实测数值（人工稿 `robot advance`，三帧
`wake / go|rotate / confirm`）：

| 量 | 值 |
| --- | --- |
| 参考最低对齐 `A_r` | `0.5`，弧路径 `(0,2,3,6)` |
| 候选 `robot advance` 调整代价 | `0.5 - 0 = 0.5` |
| 候选 `robot turn` 调整代价 | `0.75 - 1 = -0.25`（规范胜者） |
| 录音/整批损失 | `0.75` |
| 梯度（弧 id） | `arc3=+1, arc6=+1`（advance 专属）；`arc4=-1, arc7=-1`（turn 专属）；其余 0 |
| 中心有限差分最大误差 | `≈ 6.6e-12` |
| 投影 SGD（lr=0.5，θ≥0）一步后 | 弧 4/7 升至 `0.5`，胜者翻回 advance，损失 `0` |

新增模块：`lexibeam/editdist.py`、`lexibeam/calibration.py`、
`lexibeam/graphcal.py`；新增测试与示例：`tests/test_calibration.py`、
`tests/fuzz_calibration.py`、`examples/calibration_demo.py`。
包根 `lexibeam/__init__.py` 已导出全部公共入口。
