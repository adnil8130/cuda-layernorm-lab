# LayerNorm：Tensor Core、dtype 与 shape 小实验

先打开 [index.html](index.html)。它无需网络。三个主题可以分别阅读；“再看一层”放较深的细节。

这份中文材料参考 ASD-STE100 的表达原则：短句、常用词、单动作步骤、术语先定义。它不是该英语标准的认证材料。

## 先记住三个区别

**Tensor Core 是矩阵乘加硬件。** CUDA core 做常规算术。CUDA 线程可以使用这些不同的执行单元；线程不与某一个 core 永久对应。FP16 不自动启用 Tensor Core。LayerNorm 主要做归约与逐元素运算，先优化访存、归约与融合。另用 matmul 学 Tensor Core。

**dtype 是数据类型。** dtype 泛化是让接口正确处理约定的多种数据类型。它需要明确输入、输出、gamma/beta 和统计量的类型，并增加分派、转换、检查与测试。不能只把所有 `float` 换成 `half`。

| 类型 | 字节 / 元素 | 指数位 / 小数位 | 最大有限正数 | 1 附近间隔 |
|---|---:|---:|---:|---:|
| FP32 | 4 | 8 / 23 | 约 3.403e38 | 2^-23 |
| FP16 | 2 | 5 / 10 | 65504 | 2^-10 |
| BF16 | 2 | 8 / 7 | 约 3.390e38 | 2^-7 |

表中的小数位不含正常数的隐藏首位。范围与精度是不同的指标。FP16/BF16 的每元素存储更小，但不保证任何算子都更快。

常见混合精度路径：低精度输入 → 转 FP32 → FP32 均值、方差和归一化 → 转回输出类型。参数类型也要约定。输入转换时丢掉的信息不能恢复。

**shape 是张量形状。** shape 泛化是让接口正确处理约定的尺寸与布局。它涉及线程步进、尾部保护、完整 warp、宽度分派与 stride。stride 是沿某维走一步时跨过的元素数。

## 当前代码已经支持什么

起点：`codex/layernorm-cpu`，HEAD `33c6061751be504c17768c6922ce8a7a3dd2f61c`。

原实现是二维连续 row-major FP32。gamma/beta 为 [N]。一行一个 block。block 为 1024 个线程。三个 kernel 分别算均值、中心化方差和输出。GPU 用 float；CPU 局部求和用 double，但统计量缓冲区仍为 float。

核心循环已有宽度步进：`col=tid; col<N; col+=blockDim.x`。它不要求 N 是 32 的倍数。均值与方差中的无数据线程贡献 0，并继续参与 full-mask shuffle。不能在 shuffle 前提前返回。

| Shape | 当前 grid / block | 每线程工作 | 证据 |
|---|---|---|---|
| [64,1024] | 64 / 1024 | 每线程 1 列 | 既有 GPU 测试覆盖 |
| [64,2048] | 64 / 1024 | 每线程 2 列 | 既有 GPU 测试覆盖 |
| [3,33] | 3 / 1024 | 33 个线程各读 1 列；991 个不读输入 | 既有 GPU 测试覆盖 |
| [2,4096] | 2 / 1024 | 每线程 4 列 | 从源码推导；既有 21 组测试未覆盖 |

例如 [2,4096] 中，tid=7 处理列 7、1031、2055、3079。两个 block 可能不足以充分利用 GPU。分工图不等于性能测试。

学习范围是正尺寸、数值适中的有限输入，宽度 1..4096。原始指针接口没有完整 host 输入检查；它不处理任意 stride，也不自动支持 FP16/BF16。`row*N+col` 使用 int，不能直接承诺超大张量索引安全。新增支持需补检查和测试。

PyTorch `normalized_shape` 覆盖最后一个或多个维度。例如 [2,3,4]：指定 (3,4) 时按 12 元素归一化；指定 (4,) 时按 4 元素归一化。当前二维接口不会自动推断这些语义。连续输入可分别整理为 [2,12]、[6,4]；非连续输入需要明确的 stride 实现或显式连续化策略。

## 实验 1：手算后再点动画

1. 打开“dtype 与精度”。
2. 选择 [1,2,3,4]。
3. 保持 FP32 存储与统计量。
4. 比较下面的手算值。

均值为 (1+2+3+4)/4=2.5。偏差为 [-1.5,-0.5,0.5,1.5]。
方差为 (2.25+0.25+0.25+2.25)/4=1.25。这里除以 N，不除以 N-1。
在 gamma=1、beta=0、eps=1e-5 时，输出约为 [-1.341635,-0.447212,0.447212,1.341635]。

## 实验 2：区分输入舍入和累加舍入

在仓库根目录运行：

```powershell
python -B layernorm/learning_tensor_dtype_shape/precision_lab.py
```

本脚本仅依赖 Python 标准库。它不执行 CUDA 或 PyTorch。Python 变量仍是 binary64 的 `float`；通过 `struct` 和位操作模拟目标格式的存储与每次算术舍入。不是一个真实 FP16/BF16 tensor。

它运行 10 种行输入，每种 5 条路径：FP32、FP16+FP32、FP16+FP16、BF16+FP32、BF16+BF16。输入与输出用同一模拟存储类型。gamma=1、beta=0。

1. 找到 `close4`。
2. 比较 FP16/BF16 存储后的精度影响。
3. 比较 `err_same` 与 `err_original`。
4. 找到 `extreme60000`。
5. 检查方差是否为 Inf。
6. 找到 `width4096`。
7. 比较 FP32 与低精度顺序累加的误差。

`err_same` 使用存储后输入的 double 参考。它包含计算和输出舍入。`err_original` 使用转换前 FP32 输入的 double 参考。它还包含输入舍入。不能简单相减来分解两种误差。

预期现象：常数行在正 eps 下输出零；相近值可能合并；长行的低精度顺序累加可能丢掉增量；60000 本身能存入 FP16，但平方超出 FP16 范围；70000 转 FP16 会溢出。约 3e38 的有限 FP32 输入平方也能使 FP32 方差溢出。

eps 加在平方根内部。FP16 的 1e-5 是可表示的次正规数，不自动等于 0。模型不模拟 GPU 的 flush-to-zero、FMA、rsqrt 或 warp 归约次序。真实结果可能不同。

`FINITE` 只表示输入、统计量与输出均有限，不是正确性 PASS。`NONFINITE_STATS/INPUT/OUTPUT` 必须作为失败或支持边界处理。测试中的固定阈值不因结果不好而自动放宽。

## 实验 3：宽度尾部与真实 CUDA 检查

1. 在页面选择 [3,33]。
2. 保持 1024 线程方案。
3. 切换到 warp 1。
4. 观察 tid=32 读第 32 列。
5. 改为 32 线程模型。
6. 点击“下一轮读取”。

第二轮只有 tid=0 读取第 32 列。其余线程本轮贡献 0。这是模拟；页面没有改变原 kernel 的 block 大小。

真实 FP32 正确性检查可复用已有入口。在其他 GPU 测量结束后，于仓库根目录运行：

```powershell
./layernorm/run.ps1 -Mode GPU -Configuration Release -Test
```

预期为 21 组 PASS。命令会编译并调用原实现，检查统计量与输出，覆盖 [3,33]、[64,1024]、[64,2048]，每组重复调用。既有测试用固定容差 `1e-4 + 1e-4*abs(reference)`，拒绝非有限结果。本会话未重跑它。不要把页面验证当成这条命令通过。

要实测 [2,4096]，下一次可在独立 harness 中加入该 case。沿用既有 tests/gpu_reference_test.cu 的 double 参考与有限值检查。先加 case，再编译，再运行，再记录误差。本轮没有修改该测试文件或宣称该 GPU case 通过。

## Python 接入完成后：真实 dtype 实验

本次检查的 `C:\Python313\python.exe` 是 Python 3.13.3，未发现 torch 或 numpy。`py -0p` 只列出这个解释器；两个项目根目录的 `.venv` 未发现。不代表机器上绝无其他环境。本轮没有安装依赖。

1. 使用主线已经验证的 Python/PyTorch 环境。
2. 打印 Python 路径、torch 版本、torch CUDA 版本和 GPU 名称。
3. 检查 `torch.cuda.is_available()`。
4. 检查 `torch.cuda.is_bf16_supported()`。
5. 创建 FP32 原输入。
6. 转为 FP16 或 BF16。
7. 打印实际 `x.dtype`、`y.dtype`、shape 与 stride。
8. 对存储后输入计算 double 参考。
9. 与 `torch.nn.functional.layer_norm(x, (N,), eps=1e-5)` 比较。
10. 检查输入、均值、方差与输出的有限性。

固定测试包括常数行、相近值、[3,33]、[2,4096]、±60000 和转换前有限的 ±70000。先区分输入转换已溢出的 case。对接自己的扩展时，仅将明确支持的 dtype 传给它；当前 FP32 指针接口不能直接接收 half tensor。

比较“低精度累加”时，必须确认每次算术与归约的实际类型。`x.half().sum()` 不足以证明内部使用 FP16 累加。可以在独立 scalar/自定义 kernel 中明确实施每次舍入，并记录归约次序。不要把这个反例当成 PyTorch 的内部算法。

扩展验收应先固定每种 dtype、每类输入的误差标准。测量最大绝对误差和按 `atol + rtol*abs(ref)` 的逐元素通过情况；接近零的参考值不能只看相对误差。超出标准时报告失败，不能静默改容差。本教学目录只验收模型已知值，不替将来的 CUDA dtype 扩展制定性能或误差承诺。

## 业界代码阅读：三个落点

- [PyTorch v2.8.0 LayerNorm CUDA 源码](https://github.com/pytorch/pytorch/blob/v2.8.0/aten/src/ATen/native/cuda/layer_norm_kernel.cu#L914-L976)：连续输入假设；按 dtype 分派；对齐与宽度条件选择向量化融合路径，否则统计量与输出分开。
- [PyTorch v2.8.0 AccumulateType.h](https://github.com/pytorch/pytorch/blob/v2.8.0/aten/src/ATen/AccumulateType.h#L119-L129)：CUDA Half/BFloat16/float 的累加类型为 float。
- [Triton 官方 LayerNorm 教程](https://triton-lang.org/main/getting-started/tutorials/05-layer-norm.html)：mask 保护尾部；FP32 统计量；融合输出；按宽度选 warp 数和限制支持范围。逻辑块大小不等于 CUDA 线程数。

分派阈值不是通用定律。短行可考虑一 warp/行，宽行可考虑多个 warp/行；超宽行可能分段。性能取决于行数、宽度、dtype、访存和硬件。每新增一种支持路径，都需要检查和测试。

硬件依据：[NVIDIA CUDA 12.6 WMMA](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-programming-guide/index.html#warp-matrix-functions)，[GA10x 白皮书第 26 页](https://images.nvidia.com/aem-dam/en-zz/Solutions/geforce/ampere/pdf/NVIDIA-ampere-GA102-GPU-Architecture-Whitepaper-V1.pdf)。sm_86 支持常见 FP16/BF16/TF32 矩阵路径；具体累加类型、形状和 API 要看对应指令。GA10x 不具备 A100 那样的 FP64 Tensor Core 加速。WMMA 的 FP16×FP16→FP32 常见示例块为 16×16×16；本页 2×2 只讲数学。

语义依据：[PyTorch LayerNorm API](https://docs.pytorch.org/docs/main/generated/torch.nn.LayerNorm.html)。核实日期：2026-10-06。成熟项目行为按已链接版本理解，不假设所有库都有同一分派规则。

## 验收命令与短学习路径

```powershell
python -B -m unittest discover -s layernorm/learning_tensor_dtype_shape -p test_models.py -v
node layernorm/learning_tensor_dtype_shape/test_page.cjs
```

第一条核对已知舍入、手算值、常数行、信息丢失与溢出。第二条检查页面中的真实数值代码、matmul，以及 8 种宽度×4 种 block 的列覆盖。没有 GPU 性能测量。

主线先完成 Python 接入。之后按兴趣逐项学习：

1. 加 shape 和布局检查；用小输入解释线程分工。
2. 加一种低精度输入；保持 FP32 统计量；验证误差。
3. 比较一次融合与原有三个 kernel；用相同数据测量。
4. 在独立 matmul 中学习 WMMA；确认 Tensor Core 指令路径。

本轮不更改 layernorm.cu、ROADMAP、编译环境或其他会话负责的文件。
