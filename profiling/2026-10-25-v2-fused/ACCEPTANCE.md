# LayerNorm 融合 v2 验收与档案

归档：2026-10-25。结论：**融合收益与已测正确性通过；尚不满足停止优化标准。** 本轮整理既有证据，没有再次运行 GPU，也未修改 kernel。

进度和逐项解释见 [优化实验台账](../../OPTIMIZATION_LOG.md)；下一步候选见 [优化清单](../../OPTIMIZATION_OPTIONS.md)。

## 结果

RTX 3070 Ti / CUDA 12.6 / driver 610.60 / NCU 2024.3.2。FP32 [64,1024]、eps=1e-5、Y+mean+variance 输出。NCU full、clock-control base、cache-control all，跳过一轮完整 LN，采三轮；v1 按轮合计三个 kernel。

| 实现 | NCU 完整 LN 中位数 | 定位 |
|---|---:|---|
| v1 | 13.184 μs | 三 kernel 基线 |
| 当前 v2 | 7.360 μs | 1.791×；比基线少 44.2% 时间 |
| 独立 CUDA port | 6.720 μs | 本地参考；v2 比其慢 9.52%，不是行业最佳结论 |

NCU per-kernel replay 不测提交间隙。另一个 resident benchmark 的 [64,1024] 中位数为 20.036→11.012 μs；含拷贝墙钟为 127.420→160.535 μs，后者本轮变慢。不能混用三个计时口径。

## 对照附件验收标准

| 项目 | 事实 | 判定 |
|---|---|---|
| 正确性 | 既有 Release/Debug 各 42 组通过；最大绝对输出误差约 2.368e-7；原容差未变；memcheck/synccheck 各 0 errors | 已测范围通过 |
| 本步收益 | NCU 1.791×，resident [64,1024] 1.819× | 阶段收益通过 |
| 合并访问、shared conflict | 读 sectors/request=4；shared 读/写 conflict 均为 0 | 未见明显问题 |
| 距硬件屋顶 | SM 16.07%、DRAM 6.47%；短小归约，SOL 双低 | 大尺寸纯访存≥85%门槛不适用；瓶颈未收敛 |
| 流量效率≥0.9 | 理论唯一数据 532,992 B；三次 DRAM 为 409,728/277,888/277,888 B | unique/DRAM 为 1.301/1.918/1.918，不能直接判优；口径未闭合 |
| 行业最强对标 | 当前只有本地 port，v2 慢 9.52%；PyTorch/Apex/TE 未同机同语义测量 | 以落后≤5%为目标时，本地参考项未过；行业项缺证据 |
| 停止条件：主要只剩访存等待 | 同口径 Barrier=7.46 > Long Scoreboard=6.69 | 未满足；ratio 不是时间百分比，Long Scoreboard 也不只指 HBM |
| 端到端收益 | 未测真实模型 LN 占比；1024 含拷贝本轮慢 26.0% | 未建立系统收益 |

附件 85%/5%/10% 是分场景经验目标，不是硬件定律。不能因 DRAM 低就要求“打满带宽”，也不能因流量比超过 1 就宣称效率超过 100%。剩余屏障可否减少需要 A/B，不能从 stall 比值直接推导可省时间。

## 流量推导

M=64、N=1024、FP32。最小唯一数据定义为 X+Y+一份 gamma/beta+mean/variance：

`B_unique = 4×(2MN+2N+2M) = 532,992 B`。

当前源码三次读 X，每行还读 gamma/beta，写 Y 和统计量：

`B_source = 4×(6MN+2M) = 1,573,376 B`。

它是逻辑请求字节，不是 DRAM 字节。NCU v2 全局 sector 字节为 `(40,960+8,320)×32=1,576,960 B`，多出的 3,584 B 来自统计量的部分线程 sector 写入。

输入驻留理论上可少两次 X 逻辑读取，共 `2MN×4=524,288 B`；它可能减少 L1 请求/指令，不保证少同量 DRAM 流量，也不保证同比加速。

DRAM 统计中的回写时机、缓存与 replay 边界使 B_unique 不等于单次采集窗口字节；本次两个样本 DRAM write=0，但源码并未省掉输出。因此先保留原始读写值，不用这个比值单独验收。参考 [NCU 缓存控制、replay 与精度说明](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#cache-control)。

## 档案内容与核验

- [evidence.zip](evidence.zip)：源码/依赖、EXE、三个 NCU 报告、采集参数、CSV、测试日志、分析脚本与本文快照。
- [manifest.json](manifest.json)：ZIP 和各成员的 SHA256、字节数、代码基准提交。
- [acceptance-data.json](acceptance-data.json)：v2 三个原始样本、完整 metric 名称/单位、定义与中位数。
- [per-kernel-metrics.csv](per-kernel-metrics.csv)：v1 三 kernel、v2、参考 port 的逐 kernel 中位数，供后续比较。
- [comparison-data.json](comparison-data.json)：逐 kernel 指标与完整 LN 可相加计数器样本。

v2 工作区快照基于 cc43fe2，不冒充新 Git 提交。归档脚本先核对原始 manifest 中的源码/EXE 哈希，再检查 ZIP CRC、逐成员哈希和三个报告数；拒绝覆盖既有 evidence.zip。后续台账会更新，ZIP 保留本次快照。

原 v2 报告也保留在 [layernorm_full.ncu-rep](v2.ncu-rep)。原报告目录同时保存 details.txt、metrics-raw.csv 和 arguments.json。ZIP 内的对应路径为 evidence/ncu/v2/。

建议下一步：先单独测试 v2 线程数，再单独测试 X 寄存器驻留。每项先定目标、执行正确性与延迟对照，再用 NCU 验证机制。本轮没有实施这些候选。
