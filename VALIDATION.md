# LayerNorm 第 1 项：编译、正确性和 CPU/GPU 性能

日期：2026-10-06。起点为 `f292d66`（昨天原样保存的 GPU 草稿）。第 2 项详细工具链讲解、第 3 项成熟实现对比、第 4 项 PyTorch/pybind 环境，留待本项 review 后继续。

本文件保存初版修复和 BLOCK_SIZE=128 的历史结果；当前源码已按用户要求改为 1024。最新测量及 sum 对照见 [BLOCK_SIZE_COMPARISON.md](BLOCK_SIZE_COMPARISON.md)。

## 实际执行过程

1. 检查分支、工作区、源码、nvcc 和 GPU。分支为 `codex/layernorm-cpu`，开始时工作区干净。
2. 编译昨天版本的 Release：失败，`EPSILON is undefined in device code`。将普通 `const float` 改为可作为编译期值使用的 `constexpr float`。
3. 只修这一处后运行原算法：CPU 第一项为 `-1.730355`，GPU 为 `0`；校验打印 Error，但程序退出码仍为 0。
4. 添加 GPU 测试，使用独立 double 公式对照，并故意给统计缓冲区填入 123。首个 `[2,1024]` 测试失败：GPU mean 为 `-38`，应为 `-0.157226562`；variance 为 Inf。
5. 修复均值覆盖写入后：均值正确，方差仍错误。修复平方差归约、方差覆盖写入和缺少的同步后：`[2,1024]` 连续三次调用通过。
6. `N=1` 测试失败，暴露 `hidden_size` 直接作为 block 线程数的限制。改用固定 128 线程和步进循环，处理任意正宽度，同时保证 full mask 归约使用完整 warp。
7. 随机和常数行通过后，连续整数大输入暴露 CPU 顺序 float 求和误差：`[64,1024]` 第 18606 项为 `-0.606131`，double 公式为 `-0.606299941`。CPU 改为 double 局部累加，再覆盖 float 统计输出。
8. Debug/Release 数值测试通过，执行 Compute Sanitizer 四类检查，然后在没有检查器运行的情况下测量 Release 性能。

## 修复对照

| 原版问题 | 本次修改 | 作用 |
|---|---|---|
| GPU 读取普通主机浮点常量 EPSILON | `constexpr float EPSILON` | 通过设备编译 |
| 原子加读取旧统计量，重复调用继续累加 | 每行一个写入者，使用 `mean[row] = ...`、`variance[row] = ...` | 不需要 cudaMemset，每次调用独立 |
| 方差在 shuffle 过程中才计算平方差，并读取均值总和 | 每线程先计算 `(x - mean)²`，再做纯求和归约 | 实现正确方差公式 |
| 方差 shared 写入与跨 warp 读取间缺同步 | 补 `__syncthreads()` | 消除 shared 读写竞争 |
| 原版输出按总和除 N；修复后统计量改为直接存均值/方差 | 对应调整 output，去掉除 N | 这是配套修改，原输出除 N 本身不是独立错误 |
| block 线程数等于 N | 固定 128 线程，col += blockDim.x | 支持 N=1 和 N>1024 |
| CPU float 顺序累加失真 | double 局部累加，最终写回 float | CPU 对照组准确，统计缓冲区不用预清零 |
| 忽略校验 bool 返回值 | FAIL 返回退出码 1 | 脚本能够发现数值失败 |
| 漏释放 GPU 缓冲区和回读输出 | cudaFree / free | 正常结束不泄漏 |
| kernel launch 不检查错误 | 每次 launch 后 cudaGetLastError | 及时报告启动错误 |

保留三个 kernel 和原有两级 warp/block 归约结构，暂未融合为单个 kernel，也未添加向量化、FP16 或 PyTorch 接入。

## 验证结果

- Debug 和 Release：GPU 21/21 组通过；每组重复三次。
- 同时检查 mean、variance、最终输出，GPU 对照 CPU 以及独立 double 公式。
- 容差：`1e-4 + 1e-4 * abs(reference)`；NaN/Inf 不通过。
- 本轮 GPU 对 double 输出的最大绝对误差约 `2.57e-7`；这是已测试数据的观测值，不代表所有输入的误差上界。
- CPU 原有小测试通过，包括常数行、N=1、非平凡 gamma/beta、重复调用和 NaN 拒绝。
- GPU 主程序默认输入、随机输入都返回 PASS 和退出码 0。
- CPU-only 主程序正常运行，输出只有 CPU 计时。
- Compute Sanitizer memcheck：0 errors，0 bytes leaked。
- racecheck：0 hazards、0 errors、0 warnings。
- synccheck 和 initcheck：各 0 errors。

检查器日志在 `layernorm/build/Release/{memcheck,racecheck,synccheck,initcheck}.log`。这些检查作用于 GPU 测试程序；正常示例也已补齐资源释放。

## 性能比较

环境：Intel Core i7-12700KF、NVIDIA RTX 3070 Ti（compute capability 8.6）、驱动 610.60、CUDA Toolkit 12.6.85、Windows、MSVC x64，Release 使用 nvcc `-O3` 与主机 `/O2`。

CPU 是单线程 C++ 对照组，double 累加、float 输入/输出；GPU 使用 float 累加。这是现有参考实现与 GPU v1 的比较，不是与最佳 CPU 实现或 PyTorch 的比较。

两者采用相同固定种子输入，非平凡 gamma/beta。预热 20 次，五轮各自计算平均耗时，再取这五个平均值的中位数。

| Shape | CPU | GPU 数据驻留 | CPU/GPU | GPU 含 H2D+D2H | CPU/含传输 GPU |
|---|---:|---:|---:|---:|---:|
| [64,1024] | 0.140130 ms | 0.020291 ms | 6.91× | 0.127585 ms | 1.10× |
| [64,2048] | 0.279954 ms | 0.025314 ms | 11.06× | 0.179775 ms | 1.56× |

GPU 数据驻留：一对 CUDA event 包住 200 次调用，每次三个 kernel；不含分配、H2D/D2H、预热。该时间是 stream 中这批工作经过的时间，可能包含提交间隙，并非只把三个 kernel 的指令执行时间相加。

GPU 含传输：CPU 时钟，包含 input/gamma/beta H2D、三个 kernel、output D2H；普通 pageable 主机缓冲区，每轮 20 次，复用 GPU 内存，不含分配。模型中 tensor 本来在 GPU 上时，更接近驻留数据场景。

原始十组样本保存在 `benchmarks/2026-10-06-rtx3070ti.csv`。本轮含传输的 [64,1024] 波动为约 0.117～0.172 ms，1.10× 的中位数优势很小，不应理解为稳定的大幅加速。

## 自己复现

仓库根目录 PowerShell：

```powershell
.\layernorm\run.cmd -Configuration Release
.\layernorm\run.cmd -Configuration Release -Test
.\layernorm\run.cmd -Configuration Debug -Test
.\layernorm\run_cpu.cmd -Configuration Release -Test
.\layernorm\run.cmd -Configuration Release -Benchmark
```

脚本的最短流程是：CMD 绕过本进程 PowerShell 脚本限制 → vswhere 找 Visual Studio → vcvars64 配置 MSVC → nvcc 编译两个源文件并添加 include 路径 → 链接 exe → 运行 → 检查退出码。后续第 2 项将逐项解释各工具、参数、编译阶段和调试入口。

官方检查工具说明：[NVIDIA Compute Sanitizer](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html)。
