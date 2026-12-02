# LayerNorm 优化实验台账

更新：2026-10-25。主线：原始草稿 → 正确 v1 → 融合 v2 → 后续逐项实验。

阅读顺序：**改了什么 → 预计改变什么 → 实测改变什么 → 验收是否通过**。预期机制不是实测收益；本地参考不是主线版本。

## 进度总表

| ID | 优化/工作 | 状态 | 已知结果或下一步 |
|---|---|---|---|
| H00 | 编译、方差、同步、重复调用与测试基线 | 历史完成 | 2026-10-06；正确性修复，不计算错误版本的性能加速 |
| H01 | v1 block 128 → 1024 | 历史已测 | 同轮 resident 中位数小幅降低，样本重叠；不能认定普遍更优 |
| LN01 | average/variant/output 融合 | 已实现、已测、已归档；尚未 Git 提交 | NCU 13.184 → 7.360 μs；阶段收益通过，停止优化条件未满足 |
| LN02 | v2 block 128/256/512/1024 | 待确认、未实施 | 固定输入，先只改线程数 |
| LN03 | X 寄存器驻留 | 待确认、未实施 | 固定配置，验证少读 X 是否降低指令/sector/延迟及有无 spill |
| LN04 | float4 安全向量化 | 待确认、未实施 | 对齐与尾部 fallback；重点看指令数，非 DRAM 字节四倍下降 |
| LN05 | 展开、ILP、shape 特化 | 待确认、未实施 | 每线程多元素时再评估 |
| LN06 | 稳定统计/同步重构 | 部分已有，新增实验待确认 | 中心化方差、warp 分层归约、rstd 行内共享已做；Welford 对照未做 |
| LN07 | affine/L2 复用 | 条件项 | 工作负载显示收益后再测 |
| LN08 | ping-pong / cp.async | 暂缓 | 当前每行 4 KiB；宽行多 tile 时再评估 |
| LN09 | 上下游融合 / CUDA Graph | 条件项 | 需要真实调用链和热点占比 |
| ME01 | 同机业界基线、流量窗口、端到端验证 | 缺证据 | 是测量工作，不当作 kernel 优化 |

具体方案、限制和来源见 [优化清单](C:/Users/sasadada/Documents/ChatGPT/AI_Infra/CUDA_Kernel_Samples/layernorm/OPTIMIZATION_OPTIONS.md)。后续实验使用 [统一模板](C:/Users/sasadada/Documents/ChatGPT/AI_Infra/CUDA_Kernel_Samples/layernorm/OPTIMIZATION_RECORD_TEMPLATE.md)，每次追加记录，不覆盖旧记录。

## H00 / H01：历史记录

H00：修正统计量累加污染、平方差归约、缺少同步、任意宽度处理和 CPU 参考精度。历史日志记录 Debug/Release 各 21 组通过，memcheck/racecheck/synccheck/initcheck 均无报告错误。详见 [VALIDATION.md](C:/Users/sasadada/Documents/ChatGPT/AI_Infra/CUDA_Kernel_Samples/layernorm/VALIDATION.md)。这些检查属于历史 v1，不转记为当前 v2 已执行四类检查。

H01：2026-10-06，同轮将 v1 block 从 128 改为 1024。

### H01 到底改了什么

H 表示历史实验。提交 33c6061 的算法文件差异确认：将 `BLOCK_SIZE=128` 改成 `1024`，另加 launch/计时打印。仍是 average → variant → output 三 kernel，每个 kernel 的 grid 仍是 64 个 block，每个 block 负责一行。

以每行 1024 列为例，在每个遍历阶段：

| 分工 | block=128 | block=1024 |
|---|---|---|
| 每行配置的线程数 | 128 | 1024 |
| 每 block 的 warp 数 | 128÷32=4 | 1024÷32=32 |
| 每线程负责的元素数 | 1024÷128=8 | 1024÷1024=1 |
| 线程 0 的列号 | 0,128,256,…,896 | 0 |
| 线程 1 的列号 | 1,129,257,…,897 | 1 |

这是把同一行的工作分给更多线程：每线程循环变短，跨 warp 归约涉及的 warp 变多，SM 资源占用和可同时驻留的 block 数也会改变。因此线程数与速度不是线性关系。两种配置下 warp 内都可以连续读取，不能将 H01 的收益归因于“修复不合并访问”。

方法依据：[NVIDIA Thread and Block Heuristics](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#thread-and-block-heuristics) 要求同时平衡延迟隐藏、资源和 block 大小，并明确更大 block/更高 occupancy 不保证更快。

| shape | 128 resident | 1024 resident | 128 含拷贝 | 1024 含拷贝 |
|---|---:|---:|---:|---:|
| [64,1024] | 19.874 μs | 19.450 μs | 132.580 μs | 130.170 μs |
| [64,2048] | 27.241 μs | 25.011 μs | 199.625 μs | 189.630 μs |

当时样本有重叠；没有同轮 NCU 线程数对照，硬件原因未确认。这不能代替融合 v2 的线程调优。依据：[历史说明与原 CSV](C:/Users/sasadada/Documents/ChatGPT/AI_Infra/CUDA_Kernel_Samples/layernorm/BLOCK_SIZE_COMPARISON.md)。不将此表与 10-25 的绝对时间跨日连乘。

2026-10-25 复算原始 CSV：1024 列 resident 耗时少 2.14%，2048 列少 8.19%。1024 列的五轮范围为 128 线程 18.147–22.399 μs、1024 线程 19.267–27.300 μs；2048 列分别为 23.436–37.859 μs 与 22.713–31.058 μs。范围明显重叠，不足以证明稳定胜出；这也不是统计显著性检验。

H01 的验收缺口：已有测试支持正确性；只有五轮 benchmark、没有同轮 NCU 线程配置对照，没有同机行业或应用对照。因此记录为“历史已测、最优性未证”，而非“线程调优完成”。融合改变了同步与依赖，LN02 应重新测 v2，不能复用 H01 结论。

## LN01：只融合三个 kernel

日期：2026-10-25。状态：用户确认代码；当前保存工作区快照，基准提交 cc43fe2。核心源码 SHA256：D634FE0E62D42088CDD6AE0D304237D3F02504090B3EFBA0E04FBE9C6AF4712F。原始文件、EXE、日志、NCU 报告的哈希见归档 manifest。

**实际改动**：三次启动变一次；统计量在 shared 中传给后续阶段；rstd 每行计算一次。保持 1024 线程、一行一个 block、FP32、中心化总体方差、affine 和 mean/variance 输出。已有 warp 归约结构继续使用，v2 共四次 block 屏障。没有寄存器输入缓存、向量化、展开、预取或 Welford。

**预测**：减少启动边界和统计量重复读取。不是保证少两遍 X：当前源码仍有三阶段 X 加载。设计及与 port 的差异见 [FUSION_VALIDATION.md](C:/Users/sasadada/Documents/ChatGPT/AI_Infra/CUDA_Kernel_Samples/layernorm/FUSION_VALIDATION.md)。

### 测量条件

RTX 3070 Ti / sm_86；驱动 610.60；CUDA 12.6；NCU 2024.3.2。NCU 输入 FP32 [64,1024]、整数 1..65536、gamma=1、beta=0、eps=1e-5。输出 Y、mean、variance。

NCU full / base 时钟 / cache-control all；跳过一轮完整 LN，采三轮。v1 skip 3/count 9，v2 skip 1/count 3；v1 三 kernel duration 按轮相加。参数完整保存在各报告目录的 arguments.json。NCU replay 的时长不含 kernel 间提交空隙，不代替应用计时。

benchmark：固定种子 20261006、随机整数输入及非平凡 affine；20 次预热、5 轮；resident 每轮 200 次，copy 每轮 20 次。resident 是 event 批量平均；copy 是含 pageable H2D/D2H 的墙钟，不含分配。与 NCU 分开解释。

### 正确性记录

| 检查 | 既有日志结果 | 边界 |
|---|---|---|
| Release / Debug GPU 测试 | 各自 v1/v2 共 42 组、126 次调用通过 | N=1/31/32/33/128/1024/1025/2048，常数/随机/连续整数，统计量预填脏值，重复调用 |
| 数值误差 | Release 两版最大绝对输出误差约 2.368e-7 | 独立 double 参考；abs_error≤1e-4+1e-4×abs(ref)，未放宽 |
| memcheck / synccheck | 各 0 errors | 本次 v2 未新增 racecheck/initcheck 记录 |
| benchmark 输出 | 20 条记录全部 PASS | 每个计时路径均校验输出 |

### 效果：完整 LN 延迟

| 口径 / shape | v1 | v2 | 实测结论 |
|---|---:|---:|---|
| NCU / [64,1024] | 13.184 μs | 7.360 μs | 1.791×；耗时少 44.2% |
| resident / [64,1024] | 20.036 μs | 11.012 μs | 1.819× |
| resident / [64,2048] | 22.320 μs | 8.950 μs | 2.494× |
| 含拷贝 / [64,1024] | 127.420 μs | 160.535 μs | v2 慢 26.0%；本场景改善未获支持 |
| 含拷贝 / [64,2048] | 246.615 μs | 231.500 μs | 本轮较快约 1.065×；不能泛化到真实应用 |

NCU 三样本：v1 为 13.280/13.184/13.152 μs，v2 为 7.360/7.328/7.360 μs。仅三样本，不证明长期波动很小。benchmark 每轮样本见归档 CSV，不挑选有利结果替换负结果。

### 效果：可按完整 LN 相加的计数器

每轮先对 v1 三 kernel 相加，再取三轮中位数。计数器属于当前 NCU replay 条件，不是正常应用的硬件流量承诺。

| 指标 | v1 完整 LN | v2 完整 LN | 如何理解 |
|---|---:|---:|---|
| kernel 数 | 3 | 1 | 少两个启动边界 |
| 全局读 request | 16,384 | 10,240 | 少 37.5%，包含去除统计量重复读取的影响 |
| 全局读 sector | 47,104 | 40,960 | 少 13.0%；不能与 request 百分比混用 |
| 全局写 sector | 8,320 | 8,320 | 相同输出继续写回 |
| L1 全局读写 sector 字节 | 1,773,568 B | 1,576,960 B | 每 sector 32 B；不是 DRAM 字节 |
| L2 sector 字节 | 1,724,224 B | 1,006,560 B | 本次 replay 少 41.6%，不代表真实链路同幅度下降 |
| DRAM 读写字节 | 886,656 B | 277,888 B | 各 kernel 冷缓存与写回窗口影响很大，不能只据此宣称算法流量减少 68.7% |

### 效果：百分比与 stall 保持逐 kernel

以下为各自三个样本的中位数。**不把 v1 的百分比相加/简单平均成完整 LN 利用率；stall ratio 也不是时间占比。**

| 指标 | v1 average | v1 variant | v1 output | v2 fused |
|---|---:|---:|---:|---:|
| SM throughput % | 13.34 | 13.68 | 8.75 | 16.07 |
| DRAM throughput % | 11.07 | 10.80 | 11.44 | 6.47 |
| 实际 occupancy % | 54.05 | 55.46 | 51.32 | 59.60 |
| registers/thread | 16 | 16 | 20 | 23 |
| static shared/block B | 128 | 128 | 0 | 136 |
| 全局读 sectors/request | 4.0 | 2.5 | 2.8 | 4.0 |
| shared 读/写 bank conflict | 0/0 | 0/0 | 0/0 | 0/0 |
| Barrier ratio | 2.40 | 3.06 | 0 | 7.46 |
| Long Scoreboard ratio | 7.13 | 6.99 | 38.89 | 6.69 |

variant/output 的统计量广播会降低平均 sectors/request；不是低于 4 就访问异常。v2 的完整连续标量加载达到 4；统计量由少量线程写入，使平均 store sectors/request≈3.824，不要求它等于 4。

**这一步学到什么**：v2 明显更快，但 DRAM 吞吐百分比更低；吞吐百分比不是总评分。Barrier 比值高于 Long Scoreboard，只能提示同步值得检查，不能直接读成“同步花了 7.46%”。融合前后指令构成和归一化分母变化，不能把两个 stall 数之差当成节省时间。

### 按验收标准判定

| 验收项 | 当前结果 | 结论 |
|---|---|---|
| 正确性与访存/同步检查 | 上述日志通过，容差未变 | 已测范围通过 |
| 阶段优化有效 | NCU 与 resident 同向改善 | 通过阶段收益验收 |
| 合并访问与 bank conflict | 读 ratio=4；shared conflict=0 | 未见对应问题 |
| 大尺寸 DRAM≥85% | 当前短小、有归约、SOL 双低 | 不适用，不能硬套 |
| 流量效率≥0.9 | unique/DRAM 为 1.301/1.918/1.918 | 超过 1 暴露缓存/写回口径差异；证据不足，不能直接通过 |
| 不落后同机最佳实现 | port 为 6.720 μs，v2 慢 9.52%；行业实现未测 | 若采用“落后不得超 5%”，本地参考项未过；行业项缺证据 |
| 剩余 stall 主要是访存等待 | Barrier 7.46 > Long Scoreboard 6.69 | 不满足附件停止条件；Long Scoreboard 本身也不等于只等 HBM |
| 真实应用端到端收益 | 缺 LN 占比；1024 含拷贝本轮更慢 | 未建立 |

判定：**保留融合 v2，继续受控实验；不能宣布已到硬件或行业上限。** 附件的 85%/5%/10% 为分场景经验阈值，后续每个实验应明确采用哪个目标。

## REF01：独立 CUDA port，仅作参考

同轮 NCU 中位数 6.720 μs。256 线程、平移 Welford、shared 树归约、九次 block 屏障、30 registers/thread、3072 B shared。实际 occupancy 中位数 21.37%，低于 v2 仍更快，说明不能只看 occupancy 排名。其线程、统计算法和数据复用同时不同，无法把差异单独归因于某一项；也不是原始 XPU kernel 的性能。

## 下次记录方式

### 2026-10-25：当前 v2 缺口复核与优先级

本次重新检查提交差异、历史 CSV、NCU 原始数据与归档哈希；源码/EXE 仍与采集版本匹配，没有新 GPU 运行。附件标准用于分别判断阶段改善、行业水平与是否停止；这些是不同验收层次。

| 缺口/已知事实 | 当前判定 | 优先处理什么、怎样判断有效 |
|---|---|---|
| 正确性、scalar 合并访问、shared bank conflict | 已测范围通过；读 sectors/request=4、conflict=0 | 持续回归；目前无需专门做 padding 或“修复合并访问” |
| H01 未证明 v2 最佳线程配置；v2 Barrier 7.46、Long Scoreboard 6.69，eligible warps/scheduler=0.64 | 同步/依赖是候选原因，尚不能据 ratio 推导时间占比或可省时间 | 首个代码实验：固定 shape、统计算法、缓存方式，只比较 block 128/256/512/1024。先比完整 LN 延迟分布，再查 Barrier、issue、registers/spill；不预设更小 block 必胜 |
| X 仍在源码三阶段读取 | 存在可检验的输入复用机会；实际收益未测 | 第二个代码实验：固定线程配置保存 X。检查 load 指令、L1 sector、registers/spill 和延迟。理论少 524,288 B 逻辑 X 读取，不保证少等量 DRAM |
| 本地 port 6.720 μs；v2 7.360 μs | v2 落后 9.52%；行业最好仍未知 | 优先补测量：同机、同 shape/dtype/eps/输出语义的成熟实现。若暂用本地 port 的落后≤5%门槛，v2 应≤7.056 μs，尚需少 0.304 μs，即当前耗时的 4.13% |
| unique/DRAM>1，两次 DRAM 写入计数为 0 | 流量判据口径尚未闭合，不能标为通过或宣称只需提高命中率 | 优先补解释：保留 L1/L2/DRAM 各层原始字节，区分源码复用、缓存/回写/短窗口计数；具体成因尚需核验，不以单个比值打分 |
| 缺真实应用 LN 占比；1024 列含拷贝本轮慢 26% | 算子 resident 改善已测，系统收益未建立 | 若目标是上线，先测应用热点及提交/传输占比，再决定 Graph、上下游融合或传输优化优先级 |
| SM 16.07%、DRAM 6.47%；短小且带归约 | 尚未证明带宽饱和；大尺寸纯访存≥85%门槛不适用 | 不将“补到85%”当当前目标。大 shape 另做独立实验；小 shape 先用完整 LN 延迟验收 |

代码实验顺序：LN02 线程配置 → LN03 输入驻留 → LN04 向量化 → LN05 展开。LN06 的同步重构仅在前两步后仍有证据时进入；保留正确的统计发布屏障。ping-pong 当前暂缓。这里的优先级来自当前证据与实验成本，不是预报收益。

5% 是附件提供的候选相对门槛；7.056 μs 只是将它应用于本轮本地 port 的推导，不是行业最优目标或实测结果。判断微小改善时还需多轮、交替顺序与原始分布支持，不能以一次低值验收。

每次实验追加 ID、父版本和源码/EXE 哈希。先写假设与验收目标，再填实际测试、原始样本、NCU 指标和结论。用“未测”保留空缺，不用推算值冒充采集值。未改善或回退同样保留；仅胜出版本更新“当前推荐”。

当前档案：[验收与证据入口](C:/Users/sasadada/Documents/ChatGPT/AI_Infra/CUDA_Kernel_Samples/layernorm/profiling/2026-10-25-v2-fused/ACCEPTANCE.md)。本文件是记录规范，不是自动监控或定时任务。

## 2026-11-28：后续 NCU 采集配置更新

用户确认后续完整 FP32 采集在 `--set full` 基础上增加 `--section SpeedOfLight_HierarchicalSingleRooflineChart`。已更新可复用的 CUDA port 采集脚本、README 和本目录记录规则；以后 A/B 版本采用相同 section，新报告检查 Single Precision 分层 Roofline。

本次只执行 PowerShell 语法解析和 NCU `--list-metrics` 参数检查，均通过；没有运行 GPU 采集、修改 kernel 或产生新性能结果。10-25 原始报告、采集脚本和 ZIP 保持历史状态。

## 2026-12-03：LN02–LN06 及最终 shape 路由

每项改动、父版对照、资料页码、负结果、复现命令及验收见 [本轮报告](experiments/README.md)。当前推荐 call_layernorm_best。完整 LN 的三种 shape 分别比历史融合算法（同轮重测）快 1.84×、1.96×、2.81×。原始样本、hash 与最终 sanitizer/Debug 校验均在 experiments 对应实验目录。DRAM 硬件指标、行业最好与系统级极限尚待独立证据。
