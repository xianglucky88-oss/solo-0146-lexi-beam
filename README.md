# Lexi Beam

带时间后缀修订的语音转写解码器。输入是 `Grammar` 定义的带权有限状态转导器以及每帧的观测代价。`decode` 返回去重后的 N-best 转写和路径成本，`Stream` 保留已提交前缀之外的帧状态，用于修正迟到声学帧。

## 在 Linux 上运行

依赖 Python 3.11.2 的标准库。在仓库根目录编译并运行第一个示例。

```sh
python3 -m compileall -q lexibeam examples
python3 -B -m examples.late_lattice
```

| 场景 | 命令 | 核对结果 |
| --- | --- | --- |
| 已提交前缀后的转写改写 | `python3 -B -m examples.late_lattice` | 替换帧后首选从 robot advance 变成 robot turn；非法改写原子回退 |
| 终态验证与不同束宽 | `python3 -B -m examples.closure_cases ending` | 无剪枝搜索保留最终可接受路径，有限束宽的候选召回率为 0.5 |
| 无界输入迭代器与窗口进度 | `python3 -B -m examples.closure_cases ceiling` | 拒绝超限批次后进度仍为 0，逐帧提交后产出 10 个 tick |
| 弧代价整批损失与梯度 | `python3 -B -m examples.calibration_demo` | 损失 0.75；梯度定位 turn 路径弧 4/7 为 -1、advance 弧 3/6 为 +1；乱序分块结果一致；有限差分误差 ~1e-11 |

弧代价校准子系统（`lexibeam.calibration` / `lexibeam.graphcal`）按
`L_i = A(人工稿) - min_h (A(h) - 词级编辑距离)` 计算每条等权录音的损失，
返回整批损失与共享弧代价梯度（规范对齐路径的弧使用计数差）。候选以流/分块
方式聚合，单录音聚合状态 O(1)，支持多工作端摘要合并；并列用确定性全序键
裁定，任意分批与送达顺序均与集中处理一致；人工稿无合法对齐时抛出
`BatchAlignmentFailure` 报告整批失败。完整公式、API 与分布式契约见
[CALIBRATION.md](CALIBRATION.md)，自检：`python3 -B tests/test_calibration.py`
（14 项）与 `python3 -B tests/fuzz_calibration.py`（400 例随机交叉验证）。

[生产模块和维护边界](PROJECT_SPEC.md)
