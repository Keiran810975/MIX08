# WaitTrail

WaitTrail 从一个卡住或变慢的 NCCL slice 出发，先读它实际等过的条件，再沿连接上的绝对 step 查找对端 GPU 的收发动作或本机 proxy 的请求阶段。

实现针对 **NCCL v2.28.7-1、双边 Ring AllReduce、Simple 协议**。支持普通未注册的机内 P2P 和本机 proxy 推进的非共享 NET。同一个 Ring 可以同时经过两种路径。每个 Channel 独立诊断。

## 先跑通诊断器

在仓库根目录执行。Python 3.9 及以上即可，无第三方依赖。

```bash
python3 -m waittrail demo --text
```

这是固定的合成事件。4 个 rank 的 Ring 中，演示只提供 R0 和 R1 两条事件流。默认输出 2 条持续等待告警和 3 条慢片报告，标准输出为报告，标准错误为统计。三个子命令都支持 `--text` 中文解释或 `--pretty` 缩进 JSON，省略两者则每行输出一条 JSON。动作号从 0 开始，片号从 1 开始。

| 现场 | 反查结果 |
| --- | --- |
| R0 发第 9 片，head 为 8，至少要到 10 | 缺 SPACE。查 R1 收第 5 片的动作 |
| R1 同时发第 7 片，head 为 4，至少要到 6 | 此处也缺 SPACE。查 R1 的 TX proxy |
| 请求 23 覆盖 (4, 6] | 告警时只观察到 `tx_submitted`。随后收到确认并归还空间 |

记录和回放使用与实时监控相同的诊断器。每次使用新目录，避免不同作业混在一起。

```bash
run=$(mktemp -d)
python3 -m waittrail demo --save "$run" > "$run/demo.jsonl"
python3 -m waittrail replay "$run" > "$run/replay.jsonl"
cmp "$run/demo.jsonl" "$run/replay.jsonl"
```

## 构建与测试

```bash
bash scripts/test.sh
```

上面的命令需要 C++17 编译器和 Python。它会运行探针算术、等待位图、并发读写、跨调用依赖、实时文件尾读、异常处理和启动脚本测试。多进程测试使用受控的测试子进程。

插桩构建需要 Linux、GNU Make、Git、C++ 编译器、Python 和 CUDA Toolkit。运行还需要匹配的 NVIDIA 驱动与 GPU。以下配置面向 A100。

```bash
export CUDA_HOME=/usr/local/cuda
export SM=80 JOBS=4
bash scripts/build.sh full
```

脚本拉取固定版本的 [NCCL](https://github.com/NVIDIA/nccl/tree/v2.28.7-1)，校验修改位置所在文件的 SHA-256，把探针装到独立构建目录，生成 `build/current/lib/libnccl.so` 和 `build/current/bin/allreduce`。原始 checkout 和系统库不变。已有干净源码时可以避免下载，并直接测试打过补丁的原始轮询代码。

```bash
export NCCL_SRC=/absolute/path/to/nccl-2.28.7-1
bash scripts/test.sh
bash scripts/build.sh --prepare
bash scripts/build.sh smoke
```

`--prepare` 只验证并生成源码。`smoke` 只为 FP32 Sum Ring/Simple AllReduce 编译内核，适合示例，训练请用完整构建。两种构建都只生成指定 SM 的设备代码。每次成功构建后 `build/current` 指向该版本。上游代码的许可见 [NCCL-LICENSE.txt](native/NCCL-LICENSE.txt)。

## 单机验证

```bash
python3 scripts/smoke.py --gpus 2 --mode p2p
python3 scripts/smoke.py --gpus 2 --mode socket
```

第一条要求观察到 P2P。第二条强制使用本机 Socket 回环，检验 NET 的 TX 和 RX 阶段。回环不能验证跨机链路和 RDMA。硬件路径不确定时可以用 `--mode auto` 查看实际连接。

脚本先启动实时监控，再调用 FP32 AllReduce。示例逐元素检查末轮结果。验收还要求各 rank 打开并关闭记录、每轮有完整的有效片段、相邻 rank 的方向和 step 一致、NET 请求具有完整阶段、没有丢失或中止。失败返回非零退出码。首次测试建议保留默认的 16 MiB、12 轮和 120 秒超时。

## 两机各两张 A100

两台机器各自构建同一版本。选择两机同一用户可读写、能及时看见追加写的**共享目录**，每次换一个空路径。两端 `--run-dir` 必须指向相同目录。节点 0 启动监控并汇总，节点 1 等待启动信息。每台机器起两个进程，每个进程仅看到一张卡。

在节点 0 执行

```bash
CUDA_VISIBLE_DEVICES=0,1 python3 scripts/smoke.py --nodes 2 --node-rank 0 --gpus 2 \
  --mode mixed --run-dir /shared/waittrail/check-001 --timeout 180
```

在节点 1 执行

```bash
CUDA_VISIBLE_DEVICES=0,1 python3 scripts/smoke.py --nodes 2 --node-rank 1 --gpus 2 \
  --mode mixed --run-dir /shared/waittrail/check-001 --timeout 180
```

`mixed` 会检查实际拓扑中同时存在 P2P 和跨节点 NET。网络由 NCCL 在机器的可用设备中选择。需要限定网卡时，在两端设置各自的 `NCCL_SOCKET_IFNAME` 和 `NCCL_IB_HCA`。可以打开 `NCCL_DEBUG=INFO` 核实传输。机器间只依赖 NCCL 自身通信和共享目录，不要求 MPI。

### 做一次可恢复的等待实验

在一次独立运行中，给某个 rank 的中间一轮加入有限的 GPU 启动延迟。单机可直接执行以下命令。两机实验要在上面两条命令中同时换用新目录并添加同样的延迟参数。

```bash
python3 scripts/smoke.py --gpus 2 --mode p2p --iterations 12 --mib 16 \
  --delay-rank 0 --delay-ms 1800 --hang-ms 1000 --require-hang --require-slow
```

延迟发生在进入 collective 之前，不改协议计数。它有机会使邻居在轮询中超时，随后恢复。是否达到阈值取决于实际调度。`--require-hang` 和 `--require-slow` 会在对应告警缺失时明确失败。它们只验证告警出现，定位结论仍要与注入位置核对。

启动器会打印运行目录。每个 `wt-*.ndjson` 对应一条原始 rank 流，`reports.jsonl` 存实时告警，验收成功才写 `finished.json`。共享目录内的 `nccl.id` 用于初始化，请将整份运行目录保留在私有存储。

## 接入现有程序

在所有 rank 启动前选用新库并设置 `WT_DIR`。目录须已经存在，且每次使用新的作业目录。示例中的环境变量限定在当前 shell。

```bash
export WT_DIR=/shared/waittrail/check-002
mkdir -m 700 -p "$WT_DIR"
export LD_LIBRARY_PATH="$PWD/build/current/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export NCCL_ALGO=Ring NCCL_PROTO=Simple NCCL_PXN_DISABLE=1
export NCCL_NET_SHARED_BUFFERS=0 NCCL_SHM_DISABLE=1 NCCL_P2P_USE_CUDA_MEMCPY=0
python3 -m waittrail monitor "$WT_DIR" --until-closed 4 --timeout 300
```

另一个终端用相同环境运行动态链接 NCCL 的作业。若应用内置 NCCL，先核对进程实际加载的库和输出目录下的事件。独立监控时省略 `--until-closed` 可持续监听，按 Ctrl-C 结束。它统计关闭的通信器与 rank 二元组，多通信器时需相应调整。未设置 `WT_DIR` 时关闭采集。开启时无法创建新文件或申请观测缓冲区会让通信器初始化失败。

## 怎样读报告

| 字段或状态 | 解释 |
| --- | --- |
| `rank / ch / work / action` | 异常所在的本机动作。跨 rank 按方向和 step 关联 |
| `hang` | 同一目标、相同不足读数持续超过阈值，并且观察到新心跳。等待可能恢复 |
| `stalled` | 心跳中断、无新片段或观察线程失联，原因待查 |
| `slow` | 相邻非空片入口间隔或其中一段超过阈值 |
| `check_ns / after_ns` | 条件检查与 worker 会合、会合后的搬运或规约与同步等推进时间 |
| `dependencies` | 逐跳结果。两个方向都可能相关时保留两支 |
| `active / history / slow_record` | 活跃状态、历史不足位、已记录的异常片。历史只表明曾经不足 |
| `gap / aborted / unknown` | 覆盖丢失、中止或证据不足。缺失信息不会作为零等待处理 |

完整事件字段、告警规则、探针位置、资源限制和调参说明见 [诊断协议](docs/events.md)。

## 验证范围

已在 CPU 上运行探针与诊断器测试，包括从固定版本 NCCL 取出的轮询代码，在 Linux ARM64、CUDA 12.6 上为 `sm_80` 编译并链接完整库与示例。可用 [旧日志核对脚本](scripts/check_trace.py) 对已有 WaitTrail 审计 CSV 检查动作反查。此仓库不包含现场日志。

仍需在目标机器验证新版 CUDA 探针在运行中的可见性、双机真实传输、注入后的定位准确率和端到端开销。当前不支持单边通信、其他集合算法、注册缓冲、共享 NET、远端 PXN、共享通信器或 CUDA Graph 回放的 GPU 诊断。没有额外的 GPU `postPeer()` 探针，不推断精确写回时刻、链路带宽、硬件根因或跨 Channel 的优化收益。
