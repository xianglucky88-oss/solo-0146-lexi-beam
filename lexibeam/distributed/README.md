# 分片词图分布式解码

`lexibeam.distributed` 在不改动单机解码器的前提下，把一张带权 WFST 按
**语法状态**切到多个工作端，用帧同步 + 屏障迭代解码一批录音。

## 核心不变量

| 需求 | 实现保证 |
| --- | --- |
| 各端只访问自己的片段 | 弧随源状态归属，分片文件只含本端邻接表；`guarded_path` 拒绝访问 `shards/shard-*` 与 `recordings/*/chains/shard-*` 下的其他端私有目录；子进程模式另有独立 OS 进程与 `0600/0700` 权限 |
| 与全图解码一致 | 同一身份 `(state, words)`、同一代价折叠顺序、同一规范决胜；身份归约后每帧做一次**全局** `Beam(width, delta)`，语义与单机 `Beam.select` 相同 |
| 与分片方式、回传顺序无关 | 跨片静音闭包用松弛迭代到全局不动点；所有排序键只含全局状态名、全局弧 id；`shard_order` 可任意置换 |
| 单端装不下整帧候选 | 候选全部落盘为 JSON-lines run；缓冲超 `MemoryBudget` 即刷盘，归并用固定大小堆的 k 路外存归并，常驻缓冲受预算约束（有扇出测试验证） |
| 可追溯到原词图的对齐 | 弧保留**全局 id**；每个派生节点写入分片链日志（定长索引随机读），记录内嵌完整 `(frame, arc_id)` 步骤，终态输出 `Transcript.steps / alignment` |
| 无法完成也有结果 | 批次中单条录音失败不影响其他录音，返回 `RecordingResult.status`：`ok / no_result / dead_frontier / failed` 并带 `reason/details` |
| 保留词前缀与搜索范围 | `PrefixConstraint` 下发各端在扩展时过滤；`Beam` 由协调端全局执行 |

## 规范决胜（为什么并列也确定）

单机 `Beam.select` 对 `(cost, words, state)` 完全并列的候选，其取舍依赖字典
插入顺序；分片后这一顺序无法重建。分布式定义全序：

```
ordered_key = (cost, words, state), [(frame, global_arc_id), ...]
```

- 主序与单机 `rank` 完全相同，**没有并列时结果逐位一致**；
- 只有真正并列时才用完整步骤（全局弧 id，分片无关）打破平局；
- 终态排序再加入终态代价，与单机 `Ending/cost` 一致；同一转写按
  `(终态代价, words, state)` 去重。

`distributed/reference.py` 是带同一规范决胜的全图参考解码器，测试用它证明任意
分片数、任意回传顺序下候选内容、排名、代价与对齐完全相同；无并列图则直接对照
发布入口 `lexibeam.decode`。

## 磁盘布局

```
<workspace>/
  shards/shard-<id>/graph.jsonl          # 私有分片（仅本端可读）
  recordings/<rec>/chains/shard-<id>/chain.jsonl(+.idx)
  recordings/<rec>/frame-0000-init/...   # 每帧的 run、路由、归约、beam 文件
  recordings/<rec>/frame-0001/...
  recordings/<rec>/finalize/...
```

`ShardedJob.discard_recording(id)` 删除单条录音的全部中间产物；分片图可被多批
录音复用。

## 两种部署形态

- **进程内**：`ShardWorker`，路径守卫在库内强制执行，便于测试与单机多核封装。
- **独立进程**：`RemoteShardWorker` 经 Unix 域套接字驱动，每个分片一个 OS 进程，
  只加载自己的分片文件，体现真实的物理隔离。

## 入口

```python
from lexibeam import Beam, PrefixConstraint
from lexibeam.distributed import ShardedJob, make_recordings, MemoryBudget

job = ShardedJob.prepare(grammar, workspace, shard_count=3,
                         budget=MemoryBudget(max_bytes=4096, max_records=64))
results = job.run_batch(make_recordings([('call-1', frames), ...]),
                        k=4, beam=Beam(width=8), prefix=PrefixConstraint(('robot',)))
```
