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
| 分片词图批量解码 | `python3 -B -m examples.sharded_lattice` | 三分片与全图解码的候选、排名、代价、对齐逐位一致；乱序回传不变；无法完成的录音返回显式状态；独立进程工作端同样一致 |

[生产模块和维护边界](PROJECT_SPEC.md) ｜ [分片分布式解码设计](lexibeam/distributed/README.md)
