# 在线记录与诊断协议

## 哪些地方会产生记录

实现固定在 [NCCL v2.28.7-1](https://github.com/NVIDIA/nccl/tree/v2.28.7-1)。[prepare.py](../native/prepare.py) 校验原文件，再给以下路径加探针。

| 位置 | 信息 | 下游用途 |
| --- | --- | --- |
| [enqueue.cc](https://github.com/NVIDIA/nccl/blob/v2.28.7-1/src/enqueue.cc) 和 [all_reduce.h](https://github.com/NVIDIA/nccl/blob/v2.28.7-1/src/device/all_reduce.h#L13-L82) | 本次工作号、前后 rank、收发连接起点、每个 chunk 的片数和每片 step 数 | 反查目标角色及动作号 |
| [waitPeer()](https://github.com/NVIDIA/nccl/blob/v2.28.7-1/src/device/prims_simple.h#L108-L180) | 动作号、实际轮询读数、真实不足位、非空片入口 E | 已完成的等待方向和持续轮询的现场 |
| [首个 subBarrier() 返回处](https://github.com/NVIDIA/nccl/blob/v2.28.7-1/src/device/prims_simple.h#L228-L299) | 同一 worker 读 G，核对方向和目标，合并两个角色的不足位 | 计算前后两段，异常才记录耗时 |
| [TX proxy](https://github.com/NVIDIA/nccl/blob/v2.28.7-1/src/transport/net.cc#L1313-L1355) | 成功提交、确认发送完成、写回 head | GPU 等 SPACE 时的请求阶段 |
| [RX proxy](https://github.com/NVIDIA/nccl/blob/v2.28.7-1/src/transport/net.cc#L1480-L1595) | 成功挂接、确认接收完成、满足可见性要求后写回 tail | GPU 等 DATA 时的请求阶段 |

`postPeer()` 仍由 NCCL 正常执行。机内可以找到负责推进计数的动作，无法用这里的记录确定 GPU 实际写回的瞬间。

## 连接与动作

`work` 是本 rank 的工作号，`action` 是本工作的 Channel 内从 0 开始的动作号。空片也占编号。一个收发融合动作具有一个动作号和两套独立的 step。具体顺序见 [Work](../waittrail/model.py) 和 [设备算术](../native/wt_model.h)。

设各方向当前起点为 s，步长为 q，窗口为 N。接收缺 DATA 时找能让 tail 达到 s + q 的发送。发送缺 SPACE 时找能让 head 达到 s + q − N 的接收。该值不大于 0 时初始空间足够。

- P2P 按通信器、Channel、相邻 rank、对应方向和绝对 step 反查。接收与发送的 rank 对调。允许命中较早的工作。只在已观测的动作上继续，缺失、被覆盖、中止或多解时停止。
- NET 查本 rank 的相应队列。请求按 Channel、peer、方向、proxy opCount 和实际 step 区间识别。匹配规则为 `lo < target <= hi`。opCount 不能当作 GPU work 编号。软件确认时间还包括 proxy 调度与轮询。
- 多跳最多跟随 8 层，默认单条告警至多 64 条边。遇到回路报告 `cycle_candidate`。历史记录只证明曾经读到不足，两处等待的时间可能没有重叠。
- 一个方向从缓存即可通过、或第一次真实刷新即可通过，记 0。至少一次真实刷新仍不足，记 1。没有提交有效位时，无论缓冲原值是什么都视为未知。

## 数据格式

每个通信器的每个 rank 由一个 CPU 观察线程追加一个 `wt-*.ndjson` 文件，进程正常释放时写 `close`。文件打开使用独占创建，权限为 0600。每行一个 JSON 对象。以下是一条示意事件。

```json
{"v":1,"comm":"deca","rank":0,"world":4,"seq":3,"ns":5000000,"ch":0,"type":"live","work":1,"action":8,"version":1,"x":[1,18,8,100]}
```

`comm` 是通信器代次标识。`seq` 是本文件连续序号。`ns` 来自观察线程的本机单调钟。`ch=-1` 表示全局事件或 proxy 队列溢出。`version` 用于识别槽位更新。原生格式中的 `x` 固定写 10 项，未使用项填零。解析器也接受仅含有效项的测试流。

| type | x 的有效项，按位置从左至右 | 说明 |
| --- | --- | --- |
| open | floor_ns, hard_ns, factor, warmup, poll_us | 配置与观察线程启动 |
| begin | prev, next, rx_route, tx_route, recv_base, send_base, slices_per_chunk, q, N | route 取 0 未支持、1 P2P、2 NET |
| bits | n, valid, data, space | `action` 是段首。低位对应较早动作。n 最大为 32 |
| live / clear | side, goal, seen, beat | 0 为 DATA，1 为 SPACE。goal 是 s + q，SPACE 的原始 head 目标另减 N |
| slow | bytes, phase, misses, check_ns, after_ns, reason, ref_check_ns, ref_after_ns | misses 的最低位代表 DATA，下一位代表 SPACE。reason 的 1、2、4 分别表示前段、后段和总间隔超阈值 |
| net | ch, peer, stage, lo, hi, op, stage_ns | stage 按下表编码，stage_ns 是本机 proxy 采样时间 |
| end | aborted | `action` 为动作总数。中止时不使用未完成的历史 |
| gap | lost | 序号不连续或有界队列溢出 |
| pulse / close | 无 | 观察线程的定期心跳和正常结束 |

`phase` 从 0 到 4 依次代表 send、recv-reduce-send、recv-reduce-copy-send、recv-copy-send、recv。

| 方向 | 第一步 | 第二步 | 第三步 |
| --- | --- | --- | --- |
| TX | 0 tx_submitted | 1 tx_confirmed | 2 head_returned |
| RX | 3 rx_posted | 4 rx_received | 5 tail_published |

## 怎样判断异常

**Hang** 需要看到已经开始的工作、同一动作和方向、相同的不足读数，以及不断变新的活跃槽。进度改变时重置计时。GPU 复用 NCCL 检查中止的节奏，每 10,000 次原有轮询仍不足时才更新活跃槽。观察线程可以跳过中间版本。读数不变且版本停止刷新时报告 `stalled`。监控端收不到观察线程的输出时会另报 `observer_silent`。

**Slow** 在下一片的 E 到来时计算 `G − E`、`下一次 E − G` 和总间隔，仅对同一工作内相邻的非空有效片计算。两次读钟均由 worker 0 完成，使用设备的全局计时器。空片、末片和失去连续边界的片没有完整时长。前段包含 worker 会合，后段包含搬运、规约、同步、写回流程、下一片准备和探针自身开销。

每个通信器和 Channel 独立维护 256 个直接映射的基线槽。完整的键包含片长、收发路线、当前阶段和下一阶段。槽位冲突时重建。未触发的健康样本先更新均值，样本数达到 32 后以 1/32 的权重更新。预热后，每个量超过 `max(floor, factor × 基线)` 触发，对超过或等于 hard 的量无需预热。报告中的基线 0 表示尚未形成参考或参考值为 0。

- 前段异常且有真实不足证据时沿对应方向查。两侧均不足就保留两个候选。前段异常且两位均为 0 时优先查条件检查和 worker 会合。
- 后段单独异常时记录本地推进慢。两段均异常时同时给出本地耗时和等待候选。仅总间隔异常时保留总时长，不强分方向。
- 换到对端动作后，若对端也有慢片明细，使用同样的分段规则。遇到只在后段变慢的动作便停止向外归因。
- 事件源的本机时间只用于本地间隔。监控端的到达时间只用于缓冲和判断失联。回放按每个文件首条记录的相对时间交织输入，无法重建真实跨机先后关系。

## 配置与资源预算

| 环境变量 | 默认 | 含义 |
| --- | ---: | --- |
| WT_DIR | 未设置 | 仅非空时启用采集 |
| WT_POLL_US | 500 | 主机读取间隔，单位为微秒 |
| WT_MIN_US | 30 | 相对阈值下限，单位为微秒 |
| WT_HARD_US | 1000 | 绝对慢片阈值，单位为微秒 |
| WT_WARMUP | 8 | 每类建立基线所需的正常样本数 |
| WT_FACTOR | 5 | 相对基线倍率 |

`monitor` 默认每 10 ms 读取一次文件，等待新证据 20 ms 再输出告警。默认 `--hang-ms 1000`，`--stale-ms` 默认等于 Hang 阈值。可按文件系统刷新延迟调节 `--settle-ms`。历史上限分别是每个 Channel 的 128 个工作、1024 个位图片段、1024 个慢片明细和每条网络队列的 2048 个请求。详见 `python3 -m waittrail monitor --help`。

每个 GPU Channel 有两个最新状态槽和 512 个历史槽，每个 proxy 有 8192 个历史槽。主机检查偶数版本并复核前后两次读取的版本。压力过大时会显式报告历史丢失。活跃槽本来就只保存最新状态。

连续 32 个动作每个方向的不足位净载荷为 4 B，另有有效位、首部、时间明细和 proxy 记录。映射槽大小和磁盘上的 JSON 开销更大。文件会随运行时长增长，长时间作业需预留磁盘并检查是否出现 `gap`。当前阈值是可调默认值，仍需针对目标机器标定。
