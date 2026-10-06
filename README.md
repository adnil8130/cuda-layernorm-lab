# LayerNorm CPU / GPU v1

输入、输出为 `[M, N]`，gamma、beta 为 `[N]`，mean、variance 为 `[M]`。

```text
mean[i]     = sum(x[i, :]) / N
variance[i] = sum((x[i, :] - mean[i])²) / N
y[i, j]    = gamma[j] * (x[i, j] - mean[i]) / sqrt(variance[i] + 1e-5) + beta[j]
```

CPU 对照组采用 double 局部累加并写回 float。GPU 保留三个 kernel：均值、方差、输出；一行一个 block，当前为 1024 个线程，步进处理列。统计量直接覆盖写入，因此每次调用不需要额外清零。

## 运行命令

在仓库根目录 `CUDA_Kernel_Samples` 的 PowerShell 中执行：

```powershell
# 快速运行 layernorm.cu：显示 CPU/GPU 耗时、PASS/FAIL、简易驻留数据加速比
.\layernorm\run.cmd -Configuration Release

# 随机输入、gamma、beta（随机工具生成 [-10, 10] 的整数值）
.\layernorm\run.cmd -Configuration Release -Random

# GPU 自动校验，包括 CPU 与独立 double 公式对照
.\layernorm\run.cmd -Configuration Release -Test
.\layernorm\run.cmd -Configuration Debug -Test

# 正式比较性能：源码设置的 shape，以及同 batch 的 2048 列，五轮测量取中位数
.\layernorm\run.cmd -Configuration Release -Benchmark

# 之前的 CPU-only 入口仍然保留
.\layernorm\run_cpu.cmd -Configuration Release
.\layernorm\run_cpu.cmd -Configuration Release -Test

# 只编译，便于随后调试
.\layernorm\run.cmd -Configuration Debug -BuildOnly
```

脚本需要 CUDA Toolkit（`nvcc` 在 PATH 中）、Visual Studio C++ x64 工具链。脚本自动调用 `vswhere` 和 `vcvars64.bat` 配置 MSVC，编译 `layernorm.cu` 与 `src/utils.cu`，并通过 `-I` 添加 `include`。`run.cmd` 使用进程级 PowerShell ExecutionPolicy Bypass，不修改系统策略。当前 GPU 编译架构为本机 `sm_86`。

可执行文件位于 `layernorm/build/Debug` 或 `Release`。CPU-only 使用 `LAYERNORM_CPU_ONLY` 宏排除 main 中的 GPU 执行路径；仍通过 nvcc 编译。

## 默认示例

默认 shape 为 `[64,1024]`，输入依次为 1 到 65536，gamma 全 1、beta 全 0。

- 第 i 行均值：`i * 1024 + 512.5`（i 从 0 开始）。
- 每行方差：`(1024² - 1) / 12 = 87381.25`。
- 每行第一个输出约为 `-1.730355`，各行归一化结果相同。
- 完整矩阵打印目前保留为注释；正常运行打印 shape、grid/block、计时、校验状态及简易加速比。

## 校验与测量

GPU 测试包含 21 组输入，每组连续调用三次，并故意预置非零统计缓冲区。覆盖宽度 1、31、32、33、128、1024、1025、2048，常数行、非平凡 gamma/beta，以及 `[64,1024]` / `[64,2048]` 随机和连续整数输入。容差为 `abs_error <= 1e-4 + 1e-4 * abs(reference)`，非有限值直接失败。

CPU 小测试中的 NaN 用例会故意打印一条 Error，随后 PASS 表示成功拒绝异常值。

`-Benchmark` 使用固定种子 20261006。CPU 和 GPU 使用相同输入，预热 20 次、测量 5 轮。每轮 CPU 与 GPU 驻留数据路径重复 200 次；含传输路径重复 20 次。所有测量轮次都检查输出。CSV 写入对应 build 目录的 `benchmark.csv`。

GPU 驻留数据耗时使用批量 CUDA event；含传输耗时使用 CPU 时钟，包含 input/gamma/beta 的 H2D、三个 kernel、output 的 D2H。两种测量均不含内存分配。主程序的 10 次简易计时用于观察流程，正式性能结论使用 `-Benchmark`。

`layernorm.cu` 是算法和快速示例，`tests/gpu_reference_test.cu` 是多种输入的正确性测试，`benchmark.cu` 是固定输入、预热和多轮统计的性能测试。后两者通过 include 复用 `layernorm.cu` 的真实函数与 kernel，不复制实现。测试文件重命名原 main 并提供各自的 main；修改算法后重新运行对应脚本即可生效，修改原 main 的打印不会影响测试 main。

修改 `BATCH_SIZE` / `HIDDEN_SIZE` 后，快速示例和 benchmark 第一组均跟随这些常量；完整正确性测试继续使用固定边界用例。benchmark 在宽度不是 2048 时另测同 batch 的 2048 列。简易加速比是原 main 的 10 次计时结果，正式比较采用 `-Benchmark` 的五轮中位数，二者会有波动。

初版根因、修复和 128 线程测量见 [VALIDATION.md](VALIDATION.md)。当前 1024 线程数据、与 sum 的计时对照及文件分工见 [BLOCK_SIZE_COMPARISON.md](BLOCK_SIZE_COMPARISON.md)。尚未接入 PyTorch；这里的 CPU 不是优化后的 PyTorch CPU LayerNorm。
