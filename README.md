# LayerNorm CPU 对照组

当前 `layernorm.cu` 实现二维输入 `[M, N]` 的逐行 LayerNorm：

```text
mean[i]     = sum(x[i, :]) / N
variance[i] = sum((x[i, :] - mean[i])²) / N
y[i, j]    = gamma[j] * (x[i, j] - mean[i]) / sqrt(variance[i] + 1e-5) + beta[j]
```

输入和输出均为 `[M, N]`；`gamma`、`beta` 为 `[N]`；每行一个均值和方差，缓冲区均为 `[M]`。方差使用分母 N。

## 编译运行

先安装 CUDA Toolkit 和 Visual Studio C++ x64 工具链，保证终端能找到 `nvcc`。在仓库根目录 `CUDA_Kernel_Samples` 的 PowerShell 中执行：

```powershell
.\layernorm\run_cpu.cmd
```

也可以先进入 `layernorm` 目录，再执行 `.\run_cpu.cmd`。脚本自动加载 MSVC 环境，重新编译并运行。CMD 入口使用进程级 `ExecutionPolicy Bypass` 调用 PowerShell，不需要修改系统执行策略。

虽然 `.cu` 文件由 nvcc 编译，本版本的 LayerNorm 全部在 CPU 上计算；运行路径不会启动 CUDA kernel 或创建 CUDA event。CPU 计时使用 `std::chrono::steady_clock`。

```powershell
# 随机输入、gamma 和 beta（当前随机工具生成 [-10, 10] 的整数值）
.\layernorm\run_cpu.cmd -Random

# Release 编译运行
.\layernorm\run_cpu.cmd -Configuration Release

# 只编译 Debug，随后可调试 CPU 函数
.\layernorm\run_cpu.cmd -BuildOnly
```

默认生成 `layernorm/build/Debug/layernorm_cpu.exe`；Release 生成在对应的 `Release` 目录。修改 `BATCH_SIZE`、`HIDDEN_SIZE` 或算法后，重新运行脚本即可。

## 默认答案

默认输入为 `[4, 4]`，数据依次为 1 到 16；`gamma = [1, 1, 1, 1]`，`beta = [0, 0, 0, 0]`。

```text
Mean:     [2.5, 6.5, 10.5, 14.5]
Variance: [1.25, 1.25, 1.25, 1.25]
Output（四行相同）:
[-1.341635, -0.447212, 0.447212, 1.341635]
```

例如第一行 `[1, 2, 3, 4]`：均值为 2.5，方差为 `(2.25 + 0.25 + 0.25 + 2.25) / 4 = 1.25`。各行只相差一个常数，所以归一化结果相同。

## 自动校验

```powershell
.\layernorm\run_cpu.cmd -Test
.\layernorm\run_cpu.cmd -Test -Configuration Release
```

测试直接调用实际 CPU 函数，对照 double 精度公式，覆盖已知均值/方差、非平凡 gamma/beta、常数行、重复调用、N=1，以及校验工具对 NaN 的拒绝。成功时打印 `PASS`，失败时返回非零退出码。NaN 测试会故意打印一条 `Error: mat1[0]=...`，随后出现 `PASS` 表示成功识别异常值。

每次计算前都在函数内部清零 `mean[i]`、`variance[i]`，因此不依赖 malloc 缓冲区的初值，也不会累积上次运行的统计量。示例计时数据规模很小，仅用于观察流程。

后续再添加 CUDA kernel；现有 `scripts/dev.ps1` 和 `debugging/CMakeLists.txt` 已包含 `src/utils.cu` 和 `include`，可继续使用原来的工程入口。
