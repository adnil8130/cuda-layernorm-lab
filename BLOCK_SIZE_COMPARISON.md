# 1024 线程测量、sum 计时对照与快速运行

日期：2026-10-06。当前 `BLOCK_SIZE=1024`，一行一个 block。RTX 3070 Ti、i7-12700KF、CUDA 12.6，Release `-O3`、主机 `/O2`。

## 重新校验和测量

1024 线程下，Debug 和 Release 的 21 组 GPU 正确性测试均通过，覆盖小宽度、常数行、重复调用、1025/2048 列和连续整数输入。本次 Release 输出相对 double 公式的最大绝对误差约 2.37e-7。

先在本轮会话重测 128 线程，再改为 1024 线程。固定种子 20261006、相同输入、预热 20 次、5 轮取中位数；每轮 CPU / GPU 驻留路径重复 200 次，含传输路径重复 20 次。表中 1024 数据来自最终独立运行，期间没有同时运行 GPU 测试。一次与 Debug GPU 测试有重叠的测量未采用。

| BLOCK_SIZE | Shape | CPU ms | GPU 驻留 ms | CPU/GPU | GPU 含传输 ms | CPU/含传输 GPU |
|---:|---|---:|---:|---:|---:|---:|
| 128 | [64,1024] | 0.139490 | 0.019874 | 7.02× | 0.132580 | 1.05× |
| 1024 | [64,1024] | 0.137451 | 0.019450 | 7.07× | 0.130170 | 1.06× |
| 128 | [64,2048] | 0.281868 | 0.027241 | 10.35× | 0.199625 | 1.41× |
| 1024 | [64,2048] | 0.274849 | 0.025011 | 10.99× | 0.189630 | 1.45× |

GPU 驻留数据：仅包围三次 kernel 的调用批次，不含内存分配、H2D/D2H。含传输路径：普通 pageable 主机缓冲区，每次重新上传 input/gamma/beta 并回读整个 output，不含内存分配。CPU 是单线程对照组、double 累加，GPU 为 float 累加，不是优化 CPU/PyTorch 的比较。

最新一轮 1024 列的 GPU 驻留样本约 0.0193～0.0273 ms，2048 列约 0.0227～0.0311 ms，线程配置间样本有重叠。另一轮独立的 1024 线程测量曾得到 6.47× / 11.46×，见 block1024-first.csv。因此没有证据说明 1024 在所有情况下明显胜过 128，更不能由这些时间单独确认硬件瓶颈。

原始数据：

- `benchmarks/2026-10-06-rtx3070ti-block128.csv`：本轮 128 基线。
- `benchmarks/2026-10-06-rtx3070ti-block1024.csv`：最新独立 1024 测量，对应上表。
- `benchmarks/2026-10-06-rtx3070ti-block1024-first.csv`：另一轮独立 1024 测量。
- 最初 `2026-10-06-rtx3070ti.csv` 保留为历史记录。

## 对照 reduce/sum

### 原版 sum.cu

main 的输入 N=100000000（约 400 MB）。完整 input H2D 在 TIME_RECORD 外面，因此不计入各 GPU 版本的时间。

v3/v4/v5 的 TIME_RECORD 包围 call_reduce 包装函数。包装函数执行：

```text
4 字节零值 H2D → 一个 reduce kernel → 4 字节结果 D2H → 同步
```

所以这些原版时间不是纯 kernel 时间，但也没有包含整份 400 MB 输入的上传。v0/v1/v2 则回读所有 block 的部分和，并在 CPU 再求和，计时范围还包含这部分等待/处理。

原版 CPU host_reduce 也被 CUDA event 的 TIME_RECORD 包围；这不是合适的 CPU 墙钟计时方式。LayerNorm CPU 使用 std::chrono::steady_clock。

### compare_v3_v4.cu

这个后加的文件直接 include sum.cu 并重命名 main，复用原 kernel，与 LayerNorm 的辅助文件方式相同。

measure 函数的范围是：

```text
清零 → start event → 一个 kernel → stop event → D2H 与校验
```

输入 H2D、输出清零和 D2H 都排除在计时外；5 次预热、21 次独立测量、交替 v3/v4 顺序，取中位数。报告的 1.4477× 是 GPU v3 时间 / GPU v4 时间，不是 CPU/GPU 加速比。

### LayerNorm benchmark.cu

驻留数据范围与 sum 的 kernel-only 比较接近，但 LayerNorm 一次有三个 kernel，用一个 event 对包住 200 次调用，取五轮平均值的中位数。sum compare 则每次单独包住一个 kernel。因此统计和提交方式仍有区别，不应把两组倍数直接对比。

LayerNorm [64,1024] 只有 65536 个元素、输入约 256 KiB；[64,2048] 只有 131072 个元素、输入约 512 KiB。sum 有一亿元素。LayerNorm 还输出整个矩阵，sum v3/v4 只回读一个 float。小工作量、三次 launch 和全矩阵传输使其更容易受到固定开销影响；这是根据代码的解释，尚未通过 profiler 分解各项占比。

下一步若优化，优先考察三个 kernel 融合及减少统计中间读写，而不是仅增加线程数。线程数会同时改变每线程工作、warp 数和资源使用，结果须实测。

## 三个源文件的分工

| 文件 | 目的 | 检查/测量范围 |
|---|---|---|
| layernorm.cu | 算法实现 + 最短运行示例 | 当前 shape，CPU/GPU 对照和 10 次简易计时 |
| tests/gpu_reference_test.cu | 正确性测试 | 21 组输入、double 公式、统计量、输出、重复调用 |
| benchmark.cu | 正式性能测试 | 固定种子、预热、多轮、驻留/传输两种范围、加速比 |

完全可以把这些流程都放进 layernorm.cu 的 main；分文件只是为避免学习算子的主体被测试流程淹没，并不是 CUDA 的要求。辅助文件通过 `#define main ...`、`#include "layernorm.cu"`、`#undef main` 复用真实函数和 kernel，再提供自己的 main。它们不执行原来的 main，所以改原 main 的打印不会影响辅助文件；修改算法则会在重新编译后生效。

原 sum.cu 主要打印单个巨大输入下的结果和耗时，不能替代多输入自动校验。项目本来就已添加 compare_v3_v4.cu 来补充更严格的测试和计时。

## 修改代码后的最短操作

仓库根目录 PowerShell：

```powershell
# 直接编译运行 layernorm.cu 的 main：当前 shape、grid/block、CPU/GPU 时间、PASS 和简易加速比
.\layernorm\run.cmd -Configuration Release

# 正式加速比，同时检查每轮输出
.\layernorm\run.cmd -Configuration Release -Benchmark

# 需要完整边界测试时再运行
.\layernorm\run.cmd -Configuration Release -Test
```

每次都会重新编译。benchmark 第一组跟随源码中的 BATCH_SIZE / HIDDEN_SIZE；如果宽度不是 2048，还测试同 batch 的 2048 列。BLOCK_SIZE 的修改会作用于所有 GPU 入口；正确性测试仍使用固定边界输入。

简易计时与正式 benchmark 的输入、预热和统计次数不同，因此其加速比会不同；正式比较看 `MEDIAN`，不从一次 main 输出判断微小优化。
