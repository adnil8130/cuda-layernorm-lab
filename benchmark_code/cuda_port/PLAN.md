# XPU LayerNorm 到独立 CUDA 的实现与比较计划

用户已确认：移植为独立 CUDA 版本并采集 NCU。原始 XPU 文件保持原样。

目标：在当前 RTX 3070 Ti 上运行 FP32 LayerNorm，并与已有报告比较完整一次 LayerNorm 的隔离 kernel 耗时。

设计：每行一个 CUDA block，256 线程；一次 kernel 完成统计和 affine。原 XPU 的 E[x²]-E[x]² 仅保留作误差诊断。正式路径用平移后的 FP32 parallel Welford，避免旧连续整数输入的消减误差。CUDA 线程和共享内存取代 XPU core/SIMD/LM/SM 指令，性能不能解释为原 XPU 性能。

执行清单：

- [x] 先运行契约测试，确认实现不存在时测试失败。
- [x] 新增 layernorm_cuda.cu：self-test、moments-check、profile、time 四种模式；检查 CUDA 错误。
- [x] Release 编译：CUDA 12.6，sm_86，-O3，-lineinfo，无 fast-math；输出到 layernorm/build 下的新目录。
- [x] 正确性：10 种 shape/数据/affine/统计输出情况，对 CPU double 参考检查输出、均值、方差；检查原矩公式在旧输入上的误差；Compute Sanitizer memcheck 0 errors。
- [x] NCU：保持 --set full、--clock-control base、--cache-control all；新 fused kernel skip 1 / count 3；旧三 kernel skip 3 / count 9。
- [x] 在新目录保留新旧报告、日志、命令、哈希、CSV 和比较说明。旧报告和旧 EXE 不覆盖。
- [x] 核验记录数量、顺序、输入、单位；按每次完整 LayerNorm 求时长后取中位数。明确冷缓存与融合的不同边界，以及时长不含调用间隙。

测试入口：python test_cuda_port.py --exe <新构建目录>/layernorm_cuda.exe。验收包括稳定路径正确、原公式误差可复现、profile 恰好四次完整调用、非法参数拒绝。性能由 NCU 实测，不把 Estimated Speedup 当作收益。
