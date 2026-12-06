# LayerNorm 优化清单：融合 v2 之后

更新：2026-10-25。RTX 3070 Ti，FP32 前向 LayerNorm。本轮只更新清单和归档，不继续修改 kernel。

v2 正确性和融合收益已有证据；还不能按附件停止条件宣布优化完成。下一步先固定形状比较 block 128/256/512/1024，再验证输入寄存器复用。batch_size 是输入规模，不能改大后当作同任务优化。

完整验收见 [ACCEPTANCE.md](profiling/2026-10-25-v2-fused/ACCEPTANCE.md)。v2 归档为工作区快照，基准提交 cc43fe2，本轮未新增 Git 提交。

## 当前证据

NCU 采集于 2026-10-25：FP32 [64,1024]，输入 1..65536，gamma=1、beta=0、eps=1e-5；full、base 时钟、cache-control all。v1 每轮三个 kernel 相加；v2/port 每轮一个。各取三个完整调用的中位数。

| 实现 | 中位数 | 结论 |
|---|---:|---|
| v1 三 kernel | 13.184 μs | 本轮基线 |
| 当前 v2 | 7.360 μs | 比 v1 快 1.791 倍，耗时少 44.2% |
| benchmark_code 独立 CUDA port | 6.720 μs | v2 比它慢 9.52%；这是本地参考，尚非行业最优基线 |

v2：1024 threads/block、23 registers/thread、136 B static shared、四次 block 屏障。全局读 sectors/request=4，shared 读写 bank conflict=0。Barrier=7.46，Long Scoreboard=6.69，均为 per_issue_active.ratio；不是耗时百分比，Long Scoreboard 也不只代表 HBM。

独立 benchmark 的 [64,1024] resident 中位数：20.036 → 11.012 μs，约 1.819 倍。含拷贝墙钟：127.420 → 160.535 μs，本轮 v2 慢约 26.0%；不能宣称传输场景或整模型已有加速。

## 候选清单

优先级是后续讨论顺序；本轮不实施。未测收益只说明机制，不承诺百分比，各项收益不能相加。

| 状态 | 方案 | 作用与限制 | 一句来源 |
|---|---|---|---|
| 已完成 | 三 kernel 融合 | 统计、affine 放在一个 kernel，保留 mean/variance 输出；收益见上表。 | 当前 v2；[Triton forward](https://github.com/triton-lang/triton/blob/main/python/tutorials/05-layer-norm.py) 也采用融合结构。 |
| 已完成基础结构 | warp 分层归约 | warp 内 shuffle，shared 暂存每 warp 结果，再跨 warp 求和。v2 已是四次 block 屏障，不是 port 的九次。 | 本地 [reduce v4](https://github.com/Tongkaio/CUDA_Kernel_Samples/blob/a4cc72ac301448c50f6e05e5f2f8d3db34612d7d/reduce/sum/sum.cu#L147)。 |
| 部分完成 | 稳定统计、行级常量 | 保留中心化方差；rstd 每行算一次并共享。以后单独比较 Welford；不用易消减的 E[x²]−E[x]² 换速度。 | [Triton](https://github.com/triton-lang/triton/blob/main/python/tutorials/05-layer-norm.py) 的中心化方差；[Apex](https://github.com/NVIDIA/apex/blob/master/csrc/layer_norm_cuda_kernel.cu) 的 Welford/Chan。 |
| P0 待验证 | block 128/256/512/1024 | 固定 [64,1024]，只改变线程数。更少 warp 可能降低同步成本，也会增加每线程工作；occupancy 更高不保证更快。短行再考虑 warp 一行。 | [PyTorch CUDA LayerNorm](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/cuda/layer_norm_kernel.cu) 的线程/向量路径选择；本地 [softmax 单 warp 行归约](https://github.com/Tongkaio/CUDA_Kernel_Samples/blob/a4cc72ac301448c50f6e05e5f2f8d3db34612d7d/reduce/softmax_matrix/softmax_matrix.cu#L94)。 |
| P0 待验证 | 输入寄存器驻留 | 保存 X，三阶段复用，少两遍源码读取。固定线程数先 A/B，检查 registers/spill；不保证 DRAM 字节和耗时同比下降。 | [Transformer Engine 的 xf[]](https://github.com/NVIDIA/TransformerEngine/blob/main/transformer_engine/common/normalization/layernorm/ln_fwd_kernels.cuh)；本地 [SGEMM v6 寄存器 fragments](https://github.com/Tongkaio/CUDA_Kernel_Samples/blob/a4cc72ac301448c50f6e05e5f2f8d3db34612d7d/sgemm/src/kernel6.cu#L35)。 |
| P1 待验证 | float4 对齐读写 | 16 B 对齐且列数可整除时走快速路径，尾部/未对齐安全 fallback。当前标量读取已合并，目标是少发指令，不是减少四倍字节；float4 全 warp 理想 sectors/request 为 16。 | [PyTorch vectorized forward](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/cuda/layer_norm_kernel.cu)；本地 [reduce v5](https://github.com/Tongkaio/CUDA_Kernel_Samples/blob/a4cc72ac301448c50f6e05e5f2f8d3db34612d7d/reduce/sum/sum.cu#L187)，其尾部保护不能直接照抄。 |
| P1 待验证 | 循环展开、ILP、特化 | 线程配置确定后，展开固定的每线程多元素循环。当前 1024 列配 1024 线程，每线程一项，单纯展开原读循环价值有限。检查 SASS。 | 本地 [SGEMM v6](https://github.com/Tongkaio/CUDA_Kernel_Samples/blob/a4cc72ac301448c50f6e05e5f2f8d3db34612d7d/sgemm/src/kernel6.cu#L69) 的固定循环和独立累加。 |
| P2 条件项 | gamma/beta 与缓存复用 | 多行一个 CTA 时再评估 affine 参数复用；同时检查 grid 缩小的代价，不只追求命中率。 | [Transformer Engine](https://github.com/NVIDIA/TransformerEngine/blob/main/transformer_engine/common/normalization/layernorm/ln_fwd_kernels.cuh) 将部分 affine 加载放在 row loop 外。 |
| P2 暂缓 | ping-pong、cp.async | 当前一行只有 4 KiB，先测寄存器复用。宽行、多 tile 且有可隐藏的访存等待时再加双缓冲；输出仍需等待全行统计。 | 本地 [SGEMM v7](https://github.com/Tongkaio/CUDA_Kernel_Samples/blob/a4cc72ac301448c50f6e05e5f2f8d3db34612d7d/sgemm/src/kernel7.cu#L76)；[NVIDIA async-copy](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#asynchronous-copy-from-global-memory-to-shared-memory)。 |
| P2 暂缓 | shared padding、分支、L2 策略 | 当前 bank conflict 为 0，分支效率高；没有证据将这些列为主攻方向，出现对应问题再处理。 | 本地 [transpose padding/swizzle](https://github.com/Tongkaio/CUDA_Kernel_Samples/blob/a4cc72ac301448c50f6e05e5f2f8d3db34612d7d/transpose/transpose.cu#L69) 适用于 bank conflict，不能机械迁移。 |
| P2 条件项 | 上下游融合、CUDA Graph | 有真实调用链后，评估 residual/bias 融合和提交开销。Graph 不会自动把三个 kernel 融成一个。 | [NVIDIA APOD](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#assess-parallelize-optimize-deploy) 的热点与系统收益评估。 |
| 缺测量 | 同机行业基线、大 shape、系统收益 | 当前只有本地 port；补等价输出的 PyTorch/Apex/TE 等对照，大尺寸另看带宽，真实调用链另看端到端。 | 用户附件 Part 6 的硬件、流量、行业、系统四层验收。 |

## 后续每一步的验收

1. 固定 shape、dtype、eps、输出和计时口径，一次改一个因素。
2. 独立 double 参考、边界尾部、常数、高偏移、重复调用继续通过；不放宽容差。同步/访存变更后跑相应 sanitizer。
3. 先看完整 LN 的 resident 延迟多轮分布，胜出候选再用 NCU 定位原因；保留负收益结果。
4. 线程数实验重点看延迟、Barrier、eligible warps、registers/spill；输入驻留实验重点看实际 load 指令、L1 sectors 和 spill。
5. NCU replay 时长、event 批量平均、含拷贝墙钟分开报告，不混算。
6. 附件大尺寸纯访存算子 DRAM≥85% 不直接用于当前短小、带归约的 LayerNorm。流量比超过 1 先解释缓存和写回窗口，不能直接判优。

方法来源：用户附件 Part 4/Part 6；[NCU Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)。截图命令只是示例，本轮没有重新采集。GitHub main/master 会变化，实施时应固定所用 revision。
