# LayerNorm 实操课 · 一次调用到底花了多久

2026-12-19 · RTX 3070 Ti · FP32 · 基线 `feba75f` · 分支 `codex/layernorm-round-replay`

先做两件事。用 [时间线表](trace-v1.csv) 算出 1 次 v1 的完整耗时，再用 [整段计时表](rounds-summary.csv) 看 903 次的中位数。熟悉 NCU 后再读第 3～6 节。每节先自己算，再打开答案。

**初步结论**　64×1024 的主路径耗时从 14.336 降到 6.144 µs。4096×1024 主路径达到 504.74 GB/s，离按理论峰值计算的 85% 还差 12.06 GB/s。提前读取 γ、β 的实验路径达到 512.63 GB/s。两者都没过 85%，本轮保留原默认入口。

[复现命令、协议和文件清单](REPRODUCE.md) · [CUDA 源码](../../layernorm.cu) · [计时源码](../../round_study.cu) · [历史逐项实验](../../experiments/README.md)

## 1　从数据流出发，先约定“算一次”的含义

打开 `layernorm.cu`，搜索 `call_layernorm_v1`。A 读一行 x，算均值 μ。B 再读 x 和 μ，算总体方差 v。C 读 x、μ、v，按列做仿射变换。三个版本都要写出 y、μ、v，ε 为 1e−5。

`yᵢⱼ = γⱼ × (xᵢⱼ − μᵢ) × rsqrt(vᵢ + ε) + βⱼ`

| 入口 | 一次 LN 的 GPU 工作 | 观察重点 |
|---|---|---|
| `call_layernorm_v1` | A → B → C，各 1024 线程/行 | 后一个 kernel 能否复用前一个留下的数据，启动间隔有多长 |
| `call_layernorm_v2` | 一次 `layernorm_fused_kernel`，1024 线程/行 | 共享行统计量，源码仍遍历 x 三遍 |
| `call_layernorm_best`，表中 final | 一次 `cached_layernorm`，小尺寸 512、大尺寸 256 线程/行 | 固定宽度，线程保留对应的 x，缩短第二级规约。其他形状回退 v2 |
| early，单独实验 | final 的线程数和算法，仿射参数提前加载 | 是否用两轮规约隐藏读 γ、β 的等待 |

**动手算**　如果 x、y 各需要 MN 个 float，γ、β 各 N 个，μ、v 各 M 个，最少要处理多少逻辑字节？先算 64×1024。这里按每个不同输入只读一次、每个输出只写一次建模。

<details><summary>核对字节、计算量和脊点</summary>

`B_algo = 4 × (2MN + 2N + 2M) = 8(MN + N + M)`。三组分别是 **532,992、1,065,472、33,595,392 B**。旧 copy 表有时只算 X+Y，本轮 LN 计入全部六个张量，copy 仍只算 X+Y。固定形状的所有 LN 版本共用分子。

粗略按每元素均值累加 1、方差减乘加 3、输出减乘乘加 4，共约 8 FLOP。另有每行常数项，忽略除法、rsqrt 的不同代价和实际 shuffle 指令开销。64×1024 算法强度约 `524288 / 532992 = 0.984 FLOP/B`。该卡按 [3070 Ti 参考规格](https://www.msi.com/Graphics-Card/GeForce-RTX-3070-Ti-VENTUS-3X-PLUS-8G/Specification) 估算，显存 `19 × 256 / 8 = 608 GB/s`，FP32 FMA 峰值 `6144 × 2 × 1.77 = 21749.76 GFLOP/s`，脊点约 `35.77 FLOP/B`。远在脊点左边，先查访存。小任务还可能受等待、启动和并行度限制。

NCU 的分层 Roofline 按实际指令、各层字节和采样时钟计算。手算用来预测，图上的点不需要恰好等于 0.984。
</details>

## 2　NSYS 看边界，Event 判快慢

用 Nsight Systems 打开本目录的 `trace-v1.nsys-rep`，展开 CUDA GPU → Kernels → Stream 7，放大第一个 `evict` 后的三个矩形。对照 [trace-v1.csv](trace-v1.csv)。**从 A 左边缘到 C 右边缘是多少？** 如果只加三个矩形宽度，少了多少？

<details><summary>第一轮时间线与测量修正</summary>

~~~text
未计时                     |<---------- 一次 v1，单位 µs ---------->|
evict 128.415 → Start Event → A 4.064 → 1.376 → B 3.008 → 1.856 → C 3.040 → Stop Event
~~~

三个矩形加起来 10.112 µs，两个间隔共 3.232 µs，合计 **13.344 µs**。5 轮跨度中位数 13.311 µs。四个 GPU 操作依次在同一 stream，A/B/C 之间没有驱逐和主动同步。间隔的来源还需对照 CPU 提交时间，不能把它全部叫做 CPU 开销。NSYS 只用来检查顺序和间隔，另起进程做正式计时。

旧的 NCU 逐 kernel 冷测会打断自然缓存复用，同时丢掉间隔。两个偏差可能方向相反。不能拿旧的 13.184 µs 和新 Event 相减，宣称那就是缓存收益。新协议在每次 LN 前读写独立 32 MiB，再记录 Start，完成整次 LN 后记录 Stop，只等 Stop。v2 和 final 也每轮驱逐一次。16 倍 L2 的 [复测](probe-summary.csv) 得到相同的三组 final p50。驱逐近似冷缓存，不能保证每条缓存线都无效。
</details>

**正式结果**　下表为 8 倍 L2 驱逐后，普通调用的整段 GPU Event p50 / p95，单位 µs。数据常驻 GPU。加速比用 p50 相除。

| M×N | v1 | v2 | final | v1→v2 | v2→final | v1→final |
|---|---:|---:|---:|---:|---:|---:|
| 64×1024 | 14.336 / 14.336 | 8.192 / 9.216 | 6.144 / 7.168 | 1.75× | 1.33× | 2.33× |
| 64×2048 | 15.424 / 16.384 | 10.240 / 10.368 | 7.168 / 7.168 | 1.51× | 1.43× | 2.15× |
| 4096×1024 | 291.840 / 292.864 | 184.320 / 185.344 | 66.560 / 69.632 | 1.58× | 2.77× | 4.38× |

每组 3 批 × 301 个样本，p95 取排序后第 858 个。计时值大量集中在 1.024 µs 的整数倍，不能据小幅差距下结论。`warm` 是前置同一运算一次，64×1024 final p50 / p95 为 6.176 / 18.432 µs，尾部波动很大。前置工作改变了提交环境，不能用 warm−cold 推算缓存代价。Graph 批量吞吐另见第 6 节。

## 3　打开 NCU，看带宽和多读

用 Nsight Compute 的 File → Open，先选 `final-64-x-1024-full.ncu-rep`，再选 `v2-64-x-1024-full.ncu-rep`、`v1-64-x-1024-full.ncu-rep`。在 Details 切换结果。v1 有 3 个结果，其余是 1 个。用 Add Baseline 比较 v2 和 final。没有本地二进制时按 [full.csv](full.csv) 的 rows、width、path、kernel 筛选。

1. **GPU Speed Of Light Throughput** 找 SM 和 DRAM。64×1024 final 为 15.98% 和 13.76%。低带宽可能意味着发不出足够请求。
2. **GPU Speed Of Light Hierarchical Roofline Chart (Single Precision)** 对照 L1 (Global/Local)、L2、DRAM。逐层确认采用的流量分母。单看一条斜线无法分辨数据重复和等待。
3. **Memory Workload Analysis → Tables** 找 Global Loads 的 Requests、Sectors。在 v2 和 final 分别算 Sectors / Request。若没有展开项，在 Raw 搜 `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum`。
4. **Raw** 搜 `dram__bytes_read.sum`、`dram__bytes_write.sum`、`lts__t_bytes.sum`。整段计数用 `*-range.ncu-rep`。单核 Full 可用 `lts__t_sectors.sum × 32` 估计 L2 字节。**大矩阵的 v1 真的读得更多吗？**

<details><summary>核对命中、流量放大和两个容易混淆的百分数</summary>

64×1024 的 v2 为 40,960 / 10,240 = 4，final 为 24,576 / 6,144 = 4。满 warp 连续读 32 个 FP32 正好 128 B，覆盖四个 32 B sector。这里两者都已合并访问，final 将加载请求减少了 40%。对应 x、γ、β 各读一份的线程级工作量，γ、β 仍由多行重复请求。被缓存命中的请求不会全部到显存。

`α = (DRAM 读 + 写) / B_algo`，`有效带宽 = B_algo / Event p50`，`U_eff = 有效带宽 / 608`。同一采样、同一分母和时间下才有 `U_actual = α × U_eff`。不要把 NCU 的 DRAM 百分数直接除以另一轮测得的 α。

| 4096×1024 | Range 读 / 写 B | α DRAM | α L2 | 整图 α DRAM | Event GB/s | 占 608 |
|---|---:|---:|---:|---:|---:|---:|
| v1 | 53,346,688 / 16,805,504 | 2.088 | 2.125 | 2.111 | 115.12 | 18.93% |
| v2 | 19,527,680 / 15,282,816 | 1.036 | 1.105 | 1.097 | 182.27 | 29.98% |
| final | 17,244,672 / 15,069,568 | 0.962 | 1.035 | 0.949 | 504.74 | 83.02% |
| early | 18,720,000 / 15,272,064 | 1.012 | 1.079 | 0.993 | 512.63 | 84.31% |

两种采集都支持大矩阵 v1 有明显额外显存流量。每个 x 矩阵 16 MiB，超过 4 MiB L2。v2 的三次遍历在同一个 block 内紧邻发生，已经可以复用缓存，因而 final 对 v2 的收益不能全部归功于省 DRAM。α 略小于 1 可能涉及缓存、写回时机与采样边界。这里仅有一次 Range 和一次单图采集，不能用小数点后的差距排序。

**小矩阵计数失真**　64×1024 的 v2，Range 报 375.968 µs、α=6.553，整图报 186.496 µs、α=4.188，Full 单核仅 7.360 µs，Event 为 8.192 µs。final 的 Range 和整图 α 分别为 1.591 和 2.038。部分写计数甚至为零。采集开销、写回窗口和显示卡并发活动都需排查，未锁定单一成因。保留 [Range](range.csv) 和 [Graph](graph.csv) 原值，不据此验收小尺寸 DRAM 流量或推断确切的缓存节省量。
</details>

## 4　从 Grid 一直看到调度器

仍在 Details，把 `final-4096-x-1024-full.ncu-rep` 加进来。**理论占用率都是 100%，为什么小矩阵跑不满？**

| GUI 章节 | 指标 | 64×1024 final | 4096×1024 final |
|---|---|---:|---:|
| Launch Statistics | Grid / Block / Waves Per SM | 64 / 512 / 0.44 | 4096 / 256 / 14.22 |
| Occupancy | Theoretical / Achieved | 100% / 39.35% | 100% / 92.27% |
| Scheduler Statistics | Active / Eligible Warps 每调度器 | 5.01 / 0.17 | 10.98 / 0.29 |
| Scheduler Statistics | Issue Active | 11.42% | 20.33% |
| Warp State Statistics | Long Scoreboard / Barrier | 18.78 / 6.99 | 32.81 / 8.21 |
| Speed Of Light | DRAM Throughput | 13.76% | 86.82% |

<details><summary>核对任务量、等待和固定线程数对照</summary>

小形状只有 64 个 block。48 个 SM 每个可容纳 3 个这样的 block，`64/(48×3)≈0.44`。理论驻留容量很高，任务总量却填不满一波。实际驻留的 warp 又常常没有准备好下一条指令。大矩阵 Long Scoreboard 仍高，但 DRAM 已经很忙。优化要看等待减少后吞吐是否改善。

两条默认路径同时改变了 M 和线程数。为隔离 M，在 [表格](rounds-summary.csv) 中筛 `cold,t512`，保持 N=1024、每行 512 线程，M 从 64 增至 4096 时 p50 从 6.144 到 65.536 µs，逻辑带宽从 86.75 升至 512.63 GB/s。扩大 M 还会增大工作集，不能断言所有提升只来自 Grid。
</details>

## 5　定位是哪条指令在等

在 **Warp State Statistics** 看 Long Scoreboard，再到 **Source → CUDA-C / SASS**，定位 `cached_layernorm`，对照 [SASS 摘录](sass.txt) 查 `LDG.E` 与四个 `BAR.SYNC` 的相对位置。等待可能记在使用数据的指令上，向前追踪寄存器的生产者。采样次数少时，先检查指令顺序，再做单变量实验。

**Compute Workload Analysis / Raw**　小矩阵 final 的 FP32 FADD、FMUL、FFMA 每时钟总量为 78.67、9.55、19.07。按 FFMA 计两次算术，合计约 126.36 FLOP/cycle。这个口径只覆盖这三类指令，既不同于算法 FLOP，也不同于综合 SM Throughput。这里没有 Tensor Core 矩阵运算。

**先排除无证据的优化**　小矩阵 final 的 local load/store sectors 和共享内存 bank conflicts 均为 0。大矩阵 final 的 bank conflict 计数为 1,542，early 为 1,576，应继续按共享访问数归一化并定位到行。不能把小矩阵的零推广到所有形状。

## 6　一次只改一件事

**LN07，线程数复扫**　固定驻留、标量访存和短规约，只变每行线程数。冷 p50 单位 µs。

| M×N | 128 | 256 | 512 | 1024 |
|---|---:|---:|---:|---:|
| 64×1024 | 7.168 | 7.008 | 6.144 | 7.168 |
| 64×2048 | 10.240 | 8.192 | 7.168 | 8.192 |
| 4096×1024 | 65.536 | 66.560 | 65.536 | 131.072 |

小矩阵保留 512。大矩阵的 128 和 512 与 256 只差一个常见计时台阶，先不改路由。

**LN08，提前加载**　以原 final 为父版，固定线程数，提前把 γ、β 放到线程私有变量。观察 `layernorm.cu` 的 `Early` 分支。64×1024 的 SASS 从前两条 LDG、四个屏障、后四条 LDG 变成六条 LDG 都在首屏障之前。没有减少加载数。

| 64×1024 Full | final | early |
|---|---:|---:|
| Registers / thread | 24 | 26 |
| Long Scoreboard | 18.78 | 8.16 |
| Barrier | 6.99 | 8.66 |
| Eligible / Issue Active | 0.17 / 11.42% | 0.22 / 14.46% |
| 单 kernel 时长 µs | 4.608 | 4.160 |
| 冷 Event p50 / p95 µs | 6.144 / 7.168 | 6.144 / 6.240 |

64×2048 的 Long Scoreboard 从 25.47 降到 11.87，冷 p50 保持 7.168 µs。4096×1024 的 p50 / p95 从 66.560 / 69.632 降至 65.536 / 68.608 µs。16 倍驱逐得到相同的大矩阵结果，小矩阵 p95 优势未复现。

另用 [批量 Graph](graph-medians.txt) 放大微小差异。三批 final / early 加速比分别为 1.063、1.065、1.067（64×1024），1.025、1.027、1.022（64×2048），1.006、1.005、0.998（4096×1024）。大矩阵同核对照自身就有约 1.3% 波动。小矩阵批量吞吐有收益，普通单次延迟缺少稳定改善证据。保留 early 供实验，默认仍为 final。

## 7　历史依据和下一轮验收

| 已做的单项改动 | 依据与仓库提交 | 当时的证据与选择 |
|---|---|---|
| v1 修正统计量覆盖、增加数值校验 | `f46c5de`，[测试](../../tests/gpu_reference_test.cu) | 脏缓冲重复调用，确保三输出不依赖初值 |
| LN01 三核融合，行均值与逆标准差在块内共享 | 《算子开发》p.10，[融合验证](../../FUSION_VALIDATION.md)，`b1f5cb0` 已有融合基线 | 本轮三形状整段提速 1.51～1.75× |
| LN02 / 02b 每行线程数扫描、同核 Graph 校准 | p.10，`53b7845`、`3ac6d32` | 早期普通调用噪声过大。历史 Graph 主形状 4.918 → 3.474 µs |
| LN03 固定宽度，线程保留 x | p.2/10、上游 sgemm/src/kernel6.cu，`2319d75` | 64×1024 历史 Graph 3.770 → 3.302 µs，包含编译期特化影响 |
| LN04 / 04b 先 float4 输入，再打包 affine 与输出 | p.9、上游 reduce/sum v5，`77dd9e1`、`b23ded6` | 64×2048 输入单独向量化 3.558 → 5.068，配套打包 5.046 → 3.532，未替代标量 |
| LN05 手动展开方差循环 | p.10，`7018e70` | 3.326 → 3.320 µs，跨形状不稳定，未采用 |
| LN06 缩短跨 warp 规约，保留发布屏障 | p.8/10、上游 reduce/sum v4，`b65f70d`、`146e2be` | 小矩阵 3.302 → 2.910 µs，按已验形状分派 |
| LN07 / LN08 | 本轮第 4、5 节的 Grid 和等待证据 | 见第 6 节。各自对 final，未叠加两项变化 |

出处为《算子开发》笔记、[上游 CUDA 示例](https://github.com/Tongkaio/CUDA_Kernel_Samples/) 和 [逐项原始实验](../../experiments/README.md)。历史计时属于不同批次，只看同一行的配对结果。

- **小矩阵**关注同形状 p50、p95。下一轮先只在 64×1024 用 512 线程比较 final 与 early，采集更多独立时间线，量 A 起点到末尾，区分单次和持续吞吐。建议至少三批同向、p50 提升 ≥5%、p95 不回退才切默认。这是下一轮建议的项目门槛。
- **大矩阵**按 85% 经验线，要求 ≥516.8 GB/s，即整段 ≤65.007 µs 左右。此次同尺寸 float4 copy 为 512 GB/s。先在空闲 GPU 重测同尺寸 copy、final、early 并记录频率。若 copy 也低于目标，分开报告硬件理论值和实测参照。Full 的 86.82% DRAM 或 early 的 90.19% 无法替代 Event 有效带宽验收。
- **下一处代码实验**固定 4096×1024、256 线程、原始 final 的加载顺序，只把每线程四项方差的单累加器拆成两条独立链。检查求和顺序变化后的三输出误差、寄存器、spill、Eligible、等待和 p95，再决定是否保留。之后才单独尝试规约同步变化。尚未和同输出契约的 PyTorch/Triton 对照，不能认定达到极限。
