# LayerNorm v2：只融合三个 kernel

日期：2026-10-25。GPU：RTX 3070 Ti，CUDA 12.6，sm_86。当前变更供审阅，尚未提交。

## 实现变化

原 v1 保留：`call_layernorm_v1` 顺序启动 average_kernel、variant_kernel、output_kernel。

新 v2：`call_layernorm_v2` 只启动一个 `layernorm_fused_kernel`。一个 block 完成一行：

```text
读 X → warp/block 求和 → thread 0 写 shared mean 与 mean 输出
                      ↓ block 同步
再读 X → 累加 (X-mean)² → warp/block 求和
        → thread 0 写 variance 输出，并计算 shared rstd
                      ↓ block 同步
再读 X、gamma、beta → 写 Y
```

两版均保持 BLOCK_SIZE=1024、FP32、总体方差、eps=1e-5、相同的 warp 分层求和顺序，以及非空 input/output/mean/variance/gamma/beta 的原接口。新版本直接共享本行统计量，不必重新从全局统计缓冲读取；rstd 由 thread 0 每行计算一次后共享。mean 和 variance 仍写回，调用者语义不变。

每次 block 求和内部有一次屏障；两次统计发布各有一次屏障，共四次 block 屏障。不能只复制三段计算而省掉统计发布屏障。

本轮没有添加输入寄存器缓存、float4、线程数调优、循环特化、Welford 或 ping-pong。输入仍在源码的三个阶段加载；后续可以逐项验证其他优化。

默认 demo 改为 v2。`--baseline` 选 v1，`--random` 可单独或组合使用。PowerShell 的对应开关为 `-Baseline`、`-Random`。

## 与两个 benchmark 文件的区别

| 项目 | 当前 layernorm.cu v2 | benchmark_code/cuda_port/layernorm_cuda.cu |
|---|---|---|
| 定位 | 对原实现只做融合，便于控制变量 | 之前从 XPU 思路移植的独立 CUDA 参考 |
| 每次完整 LN 的 kernel 数 | 1 | 1 |
| 线程数 | 1024 | 256 |
| 统计方法 | 与 v1 相同的均值、中心化方差 | 平移 FP32 Welford |
| 归约 | warp shuffle，跨 warp shared 暂存 | 256 槽 shared 全树合并 |
| block 屏障数 | 4 | 9 |
| 源码中的 X 加载阶段 | 3 | 2，加行首 origin 读取 |
| 本次 NCU registers/thread | 23 | 30 |
| 本次 NCU static shared/block | 136 B | 3072 B |
| 可选接口 | 保留原非空 gamma/beta、mean/variance | 支持 null affine/统计量、variance 或 rstd |

`benchmark.cu` 则不是另一套 kernel：它 include `layernorm.cu`，重命名 demo main 后提供独立计时入口。现在使用同一输入同时调用真实 v1/v2，输出各自测量值及比值。它没有自动调用上述独立 CUDA port。

## 正确性和运行检查

- RED：先扩展测试，编译明确因缺少 call_layernorm_v2 失败，然后实现 v2。
- Release 与 Debug：v1/v2 各 21 组，共 42 组、126 次完整 LN；检查独立 double 参考、均值、方差、输出、非有限值和重复调用。
- 覆盖宽度 1/31/32/33/128/1024/1025/2048、常数行、随机 affine、64 行连续整数输入。
- 原容差保持 abs_error <= 1e-4 + 1e-4*abs(reference)。两版测试中最大绝对输出误差均约 2.368e-7。
- Compute Sanitizer memcheck、synccheck：均为 0 errors。
- CPU 参考回归通过，测试中的 NaN 报错是预期的异常拒绝检查。
- demo 的默认、--baseline、--random 及两开关组合均通过。

## 同轮性能：NCU 隔离 kernel 时长

数据为连续整数 1..65536，gamma=1，beta=0，FP32 [64,1024]。三个实现串行采集，均用 full、clock-control base、cache-control all。

v1 skip 3/count 9；v2 与 reference_port skip 1/count 3，均跳过一轮完整 LN 后采三轮。v1 对每组三个 kernel duration 求和，再取三组中位数。新 v2 和 port 则取三个单 kernel duration 的中位数。

| 实现 | 三个完整调用样本 / μs | 中位数 / μs |
|---|---|---:|
| v1 三 kernel 合计 | 13.280, 13.184, 13.152 | 13.184 |
| 新 v2 融合版 | 7.360, 7.328, 7.360 | 7.360 |
| 独立 CUDA port | 6.720, 6.720, 6.752 | 6.720 |

v1/v2=1.791 倍。新 v2 比 port 慢约 9.52%。两种融合版的线程映射、统计方法、访存和同步都不同，不能单独归因于其中一项。

NCU 是 per-kernel replay；这些时间不包含 kernel 间提交空隙，不是完整应用延迟。只有三个样本，短 kernel 的 PM Sampling 不用于划分阶段。

## 同轮性能：benchmark.cu 的连续调用平均

固定种子20261006的整数随机输入、非平凡 gamma/beta。20 次预热、5 轮；resident 每轮每实现200次，copy 每轮每实现20次。每轮CPU只测一批；GPU v1/v2交替先后，所有结果校验通过。

| Shape | v1 resident / μs | v2 resident / μs | v1/v2 | v1 含拷贝 / μs | v2 含拷贝 / μs |
|---|---:|---:|---:|---:|---:|
| [64,1024] | 20.036 | 11.012 | 1.819× | 127.420 | 160.535 |
| [64,2048] | 22.320 | 8.950 | 2.494× | 246.615 | 231.500 |

resident 使用一对 CUDA Event 包围200次主机提交，包含 GPU 等待提交形成的空隙，排除 H2D/D2H 和分配。copy 使用CPU墙钟，包含 pageable主机缓冲的上传、全部kernel、Y回读，不含分配。

1024列含拷贝的v2在这一轮更慢；波动明显，不能据此声称传输场景已有收益。本次不通过挑选重测结果来替换它。输入、计时、缓存和时钟条件与 NCU 不同，因此不将两张表的绝对耗时混算。

## 运行

在仓库根目录 PowerShell 中执行；建议新目录，避免覆盖历史报告对应的 EXE：

```powershell
.\layernorm\run.cmd -Configuration Release -OutputDirectory C:\Users\sasadada\Documents\ChatGPT\AI_Infra\CUDA_Kernel_Samples\layernorm\build\fusion-review
.\layernorm\run.cmd -Configuration Release -Baseline -OutputDirectory C:\Users\sasadada\Documents\ChatGPT\AI_Infra\CUDA_Kernel_Samples\layernorm\build\fusion-review
.\layernorm\run.cmd -Configuration Release -Test -OutputDirectory C:\Users\sasadada\Documents\ChatGPT\AI_Infra\CUDA_Kernel_Samples\layernorm\build\fusion-review
.\layernorm\run.cmd -Configuration Release -Benchmark -OutputDirectory C:\Users\sasadada\Documents\ChatGPT\AI_Infra\CUDA_Kernel_Samples\layernorm\build\fusion-review
```

构建脚本另加 --use-local-env，修复当前 MSVC 环境被 NVCC 重复初始化的问题；-Baseline 只用于 demo，测试/benchmark 自动比较两个版本。

## 证据位置

- 本轮日志、manifest、采集脚本和NCU汇总：`layernorm/build/fusion-20261025/`。
- NCU原报告：该目录的 `ncu/v1/`、`ncu/v2/`、`ncu/reference_port/`，各有 `layernorm_full.ncu-rep`、`arguments.json`、`metrics-raw.csv`、`details.txt`。
- 原始benchmark CSV保留于 `layernorm/benchmarks/2026-10-25-fusion.csv`，共20条测量记录。
- 2026-10-17的原报告和EXE保持原样。本轮新输出使用独立目录。
