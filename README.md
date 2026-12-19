# CUDA LayerNorm 实验室

**[2026-12-19 实操课与三版重测](reports/2026-12-19-round/README.md)** · [复现命令](reports/2026-12-19-round/REPRODUCE.md) · [整段 Event 数据](reports/2026-12-19-round/rounds-summary.csv)。v1 的 A/B/C 在同一流连续完成，只在每轮前驱逐缓存。旧的逐核冷测只用于诊断。

FP32 行归一化，输出 y、每行均值和总体方差，epsilon=1e-5。入口是 [layernorm.cu](layernorm.cu) 中的 call_layernorm_best。原工程 CUDA_Kernel_Samples 的 codex/layernorm-methods 分支快照 df22c33 在此对应 146e2be，代码位于仓库根目录。

## 在 Linux 云 GPU 上运行

需要 NVIDIA 驱动、CUDA Toolkit（含 nvcc）、兼容的 C++ 编译器和 CMake 3.18+。以 RTX 3070 Ti 为例：

~~~bash
nvidia-smi
nvcc --version
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build -j 2
(cd build && ctest --output-on-failure)
./build/layernorm
./build/method_benchmark 64 1024
./build/method_benchmark 4096 1024 copy
~~~

A100 将架构参数改为 80；H100 改为 90，并使用支持该架构的 Toolkit。项目原始计时来自 RTX 3070 Ti，请在自己的卡上重新采样。method_benchmark 的普通模式中 path=0 是融合 v2、path=1 是最终实现；copy 模式 path=0 是 float4 复制核。数据常驻 GPU，用 11 轮交替 CUDA Graph replay 测量。要另测含拷贝时间，运行 build/benchmark（在当前目录生成 benchmark.csv）。

## 阅读与复现顺序

1. [数值校验](tests/gpu_reference_test.cu) 对照独立 double 参考，包含边界宽度、不同形状和连续调用。
2. [优化总日志](OPTIMIZATION_LOG.md) 与 [融合实验](FUSION_VALIDATION.md) 记录从 CPU、三 kernel 到融合 v2 的过程。
3. [逐项实验](experiments/README.md) 与子目录中的 CSV 记录线程数、输入驻留、向量读写、循环展开、跨 warp 归约，包括回退结果。
4. [64×1024 分层 Roofline](reports/latest/roofline-details.txt)、[原始指标](reports/latest/metrics-raw.csv) 和 [历史对照](profiling/2026-10-25-v2-fused/) 可用于比较。原始 NCU、NSYS 文件及 evidence.zip 会记录本机路径，现仅在本地保存。旧清单中的哈希对应原件。大尺寸 copy 比例与 DRAM 硬件利用率是不同的测量。
5. 用 git log --reverse --oneline 浏览提取后的实验提交，用 git diff 对比前后版本。独立仓库的提交哈希与原工程不同，历史编号见 [映射表](HISTORY.md)。

## 云端重新采集

~~~bash
ncu --set full --section SpeedOfLight_HierarchicalSingleRooflineChart \
    --kernel-name-base function --kernel-name 'regex:^cached_layernorm' \
    --launch-skip 1 --launch-count 3 --clock-control base --cache-control all \
    -o layernorm-64x1024 ./build/layernorm
~~~

云实例需要允许读取 NVIDIA 性能计数器。对其他形状可将命令末尾换为 ./build/method_benchmark 4096 1024 1，并改成 --launch-skip 0 --launch-count 1，因为该入口只发射一次目标 kernel。为每个 shape 使用独立输出文件名。

来源：[Tongkaio/CUDA_Kernel_Samples](https://github.com/Tongkaio/CUDA_Kernel_Samples/)。项目保留上游 LICENSE。
