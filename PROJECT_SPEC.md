# Lexi Beam 规格

输入是 `Grammar` 定义的带权有限状态转导器以及每帧的观测代价。`decode` 返回去重后的 N-best 转写和路径成本，`Stream` 保留已提交前缀之外的帧状态，用于修正迟到声学帧。

## 模块职责

源码位于 `lexibeam/`，生产入口由 `lexibeam/__init__.py` 导出。

| 模块组 | 职责 | 文件名 |
| --- | --- | --- |
| `grammar` | 转导器结构、成本空间及可达路径 | `arc`, `grammar`, `costs`, `reachable`, `coverage`, `lookahead` |
| `decode` | 静音闭包、声学帧扩展、剪枝和终态选择 | `advance`, `beam`, `emissions`, `epsilon`, `frontier`, `ranking`, `step`, `finalize`, `oracle` |
| `transcript` | 路径轨迹、文字约束与批量候选 | `audit`, `batch`, `constraints`, `observation`, `trail`, `transcript` |
| `stream` | 更新流会话、提交前缀并管理可修订帧 | `agreement`, `commit`, `limits`, `partition`, `patch`, `room`, `session`, `state`, `status`, `work` |
| `interface` | 解码公共接口和错误类型 | `__init__`, `errors` |
| `distributed` | 按语法状态分片的外存分布式解码 | `distributed/` 下 `shard`, `worker`, `coordinator`, `spill`, `records`, `job`, `process`, `reference` |

## 运行契约

- **已提交前缀后的转写改写**。从 `Stream.replace / decode` 进入。替换帧后首选从 robot advance 变成 robot turn；非法改写原子回退。无法形成候选时保持上次有效会话。
- **终态验证与不同束宽**。从 `decode / compare_beam` 进入。无剪枝搜索保留最终可接受路径，有限束宽的候选召回率为 0.5。束宽过小可能丢弃终态路径。
- **无界输入迭代器与窗口进度**。从 `Stream` 进入。拒绝超限批次后进度仍为 0，逐帧提交后产出 10 个 tick。超过会话编辑窗即可停止消耗输入。

## 范围

闭包支持非负代价静音弧。束宽含近似剪枝，有限束可能剪掉此后才能完成的路径。不剪枝的参考求解在歧义图中可能指数增长。帧修订窗有上限，已提交文字和可审计路径仍随会话增长。输入直接提供声学代价。

分布式解码按语法状态分片，弧随源状态归属且保留全局弧 id；工作端只能访问自己的分片与链日志。跨片静音闭包以屏障松弛到不动点，候选经外存有序 run 归约，常驻内存受 `MemoryBudget` 约束。`(cost, words, state)` 并列时用完整 `(frame, 全局弧 id)` 步骤做与分片无关的规范决胜；无并列时与单机解码逐位一致。单条录音失败以 `RecordingResult` 显式返回，不中断整批。

支持 Linux 上的 Python 3.11.2。示例使用固定输入并检查结果，便于跨架构重复执行。
