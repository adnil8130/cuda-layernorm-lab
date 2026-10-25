# 在 NVIDIA 上运行这份 LayerNorm 思路

原始 layer_norm.host.py 和 layer_norm.kernel.py 实际是百度 XPU C++，依赖 XPU SDK；它们保留原样。这里新增独立 CUDA C++ 程序。只覆盖本次比较需要的 FP32；不代表原始 XPU kernel 在 XPU 上的性能，也未实现 BF16。

## 移植关系

| 原 XPU 代码 | 当前 CUDA 版本 |
|---|---|
| core/cluster 分配整行 | 每行一个 block，256 线程协作 |
| XPU SIMD 与 GM2LM/LM2GM | CUDA FP32 指令与合并 global load/store |
| 一次 kernel 做统计与 affine | 一次 layernorm_cuda_fused kernel 完成全部输出 |
| E[x²]−E[x]² | 原公式留作 moments-check 诊断；默认改为平移 FP32 parallel Welford |
| mean、variance 或 rstd | 支持，统计输出可为空 |
| scale/bias | 支持非空、单侧为空、全部为空 |

稳定统计对每行先取 origin=x[0]，对 x−origin 做 Welford 归约。输出计算 ((x−origin)−mean_delta) / sqrt(var+eps) × gamma + beta。这样避免 E[x²]−E[x]² 的大数相减，以及高偏移均值舍入后再用于归一化的误差。归一化使用总体方差，除以列数。

这一步同时改变了硬件映射、kernel 数量和统计实现。结果是整套 CUDA 移植实现的比较，不能把收益全部归因于某一项。

## 文件与模式

- layernorm_cuda.cu：独立 kernel、CPU double 参考、正确性检查和四种运行模式。
- build.ps1：调用已安装 MSVC 和 CUDA 12.6；sm_86、-O3、-lineinfo，不使用 fast-math。
- test_cuda_port.py：端到端验收；需要指定 --exe，无第三方 Python 依赖。
- collect-ncu.ps1：串行采集旧三 kernel 与新 fused kernel；现有计数器权限要求管理员。
- export-reports.ps1：从已有报告导出原始 CSV 和 Details；不会执行 GPU 程序。
- compare_ncu.py：验证记录和单位，计算整次 LayerNorm 的隔离时长对比。

程序模式：

| 参数 | 行为 |
|---|---|
| --self-test 或无参数 | 10 种正确性用例，检查输出、均值和统计量 |
| --moments-check | 复现原 FP32 矩公式在旧输入上的误差；数值检查失败返回 1 是诊断结果 |
| --profile | 固定输入，恰好四次完整 LayerNorm；供 NCU 跳过一轮、采三轮 |
| --time | 20 次 warmup 后，CUDA Event 计时 500 次；与 NCU 数据分开解释 |

## 固定比较条件

RTX 3070 Ti，FP32 [64,1024]，输入 1..65536，gamma=1，beta=0，eps=1e-5。

旧版本每次依次运行 average → variant → output。新版本每次只运行一个 fused kernel。NCU 均用 full set、base 时钟、cache-control all；旧版本 skip 3/count 9，新版本 skip 1/count 3。一次完整 LayerNorm 的 warmup 和采样次数一致，而非强制 kernel launch 数一致。

旧版本每轮三个 duration 相加，再对三轮取中位数；新版本对三个 duration 取中位数。这个比较不包含 kernel 之间的间隙、CPU 提交和 H2D/D2H。旧三个 kernel 分别冷缓存 replay，与 fused 一次冷缓存的边界不同。

## 本次输出位置

构建、正确性和 memcheck 日志：

`C:/Users/sasadada/Documents/ChatGPT/AI_Infra/CUDA_Kernel_Samples/layernorm/build/benchmark-cuda-20261017/`

新旧 NCU 报告与比较结果：

`C:/Users/sasadada/Documents/ChatGPT/AI_Infra/CUDA_Kernel_Samples/layernorm/build/benchmark-cuda-20261017/ncu-compare-4c7216a9/`

先读 COMPARISON.md；比较数值和逐条计数器在 comparison.json、selected-metrics.csv。baseline/ 与 fused/ 下分别有 ncu-rep、采集命令、日志、原始 CSV 和 Details。

本次已验证结果：

| 实现 | 完整 LayerNorm 的 NCU kernel 耗时中位数 |
|---|---:|
| 原先报告：每轮三 kernel 合计 | 13.216 μs |
| 本次旧 EXE 重测：每轮三 kernel 合计 | 13.152 μs |
| CUDA 移植版：单 fused kernel | 6.688 μs |

相对本次重测约 1.967 倍，相对原报告约 1.976 倍。这是上述隔离 kernel 时间口径，不能写成端到端加速。三个 fused 样本均为 6.688 μs；只有三样本，不能据此推断长期波动为零。

正确性：10 case 全部通过，跨 case 最大绝对输出误差 5.734e-7；旧固定输入的输出误差为 8.147e-8。Compute Sanitizer memcheck：0 errors。矩公式诊断在这份 CUDA 映射下的最大绝对方差误差为 170.75，输出误差约 0.001688；这是公式路径诊断，不是原始 XPU 二进制执行结果。

重新编译：在 PowerShell 执行完整路径的 build.ps1。重新采集时，将 collect-ncu.ps1 的 -OutputDirectory 指向一个新目录，并以管理员权限运行；脚本不会覆盖已有 ncu-rep。采集后运行 export-reports.ps1，再运行 compare_ncu.py --help 查看四个输入/输出路径参数。

## 在 NCU 看 sectors/request

Details → Memory Workload Analysis → 区块右上角下拉 Memory Tables → L1/TEX Cache → Global Load/Global Store → Sectors/Req。

如果当前看到的是数据流方框图，先从 Memory Chart 切到 Memory Tables。Requests、Sectors 和 Sectors/Req 要来自同一个表、同一行。

对于 L1/TEX Global Load：

```text
Sectors/Req = l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum
              / l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum
```

旧 average_kernel 第一条为 8192/2048=4。只有在 32 个线程各读一个 FP32、地址连续且对齐时，4 才是相应理想值。不能把 4 当所有访问的统一目标，也不能将 L2 的 request 计数拿来作这个分母。

本次 fused 的 Global Load 为 33280/8704=3.823529，Global Store 为 8320/2176=3.823529。它们是整次 kernel 多种请求的平均值，包含行首广播、均值/统计量单线程写入等；小于 4 不代表相对旧版本的访问模式更优。若要定位到某条指令，需要结合 Source 页面与活跃线程数。

[NVIDIA Memory Tables 文档](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#memory-tables)
