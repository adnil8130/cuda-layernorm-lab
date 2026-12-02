# LN02 线程块扫描
父版本 2b785d9，方法依据《算子开发》p.10。唯一 kernel 变量为每行 CTA 线程数。四种配置各运行既有三输出 double 参考套件，再与 v2 在相同进程中交替计时。命令 powershell -ExecutionPolicy Bypass -File layernorm/experiments/run.ps1。各子目录含正确性日志、五轮 event 原样本、含拷贝时间与哈希。主 shape 64×1024，另测 64×2048。五轮中位数比值见 timing 文件。
128/256/512/1024 在主 shape 的 v2/候选分别为 0.746/1.005/1.150/0.745。1024 的同 kernel 对照偏差超过候选收益（启动包装额外解析环境变量，WDDM 提交也有影响），不能据此接受 512。阶段结论：正确性通过；改进测量。
LN02b：改用 CUDA Graph，各 11 轮，交替排序，每轮 8 次 replay × 64 个完整 LN。同核校准 4.914/4.918 us。主 shape 512 线程 3.474 us，v2 4.918；4096×1024 选 256 线程，71.102 对 188.662 us。Graph 结果只代表 resident 批量回放。
LN03：固定选出的线程数，针对已知宽度用定长线程私有数组保存 X；此版同时使循环上界编译期可知，不能把全部收益归因于寄存器。依据 PDF p.2/10 存储层次、仓库 sgemm/src/kernel6.cu。64×1024 3.770→3.302 us，64×2048 4.282→3.558，4096×1024 71.200→66.732。large case 与既有双精度参考均通过。NCU full + hierarchical single roofline 对 4096×1024 返回 ERR_NVGPUCTRPERM，主机及沙箱结果一致。硬件计数、spill 和 DRAM 验收未测。
LN04 输入 float4，依据 PDF p.9 和 reduce/sum v5，固定 4 元素/线程，其他 shape 回退。与 LN03 对比，2048 列由 3.558 变慢到 5.068 us，大 shape 67.270/67.286 us 基本持平。采用连续四列使标量 affine 跨线程变为步长四，不能预期只改输入就获益。未选。
LN04b：保持输入打包，唯一改变 affine 访存粒度，16B 对齐的 gamma/beta/y 每线程四项。2048 列 5.046→3.532 us，几乎恢复 LN03 的 3.558；大 shape 66.354→65.962 us。相对标量驻留收益有限。
LN05：只给定长方差循环加 pragma unroll，与 LN03 比三个 shape 中位数分别 3.326/3.320、3.540/3.542、67.402/67.450 us。无稳定收益，回退。依据 p.10 手动展开。
LN06：按真实 warp 数缩短第二级 shuffle，屏障不变。依据 PDF p.8/10，reduce/sum v4。对比 LN03，64×1024 3.302→2.910 us，64×2048 3.556→3.140 us，大 shape 65.894→65.558 us。当前小 shape 推荐此版。

## 交付与验收（2026-12-03）

RTX 3070 Ti，CUDA 12.6，sm_86，Release -O3 -lineinfo /O2，FP32 连续行，eps=1e-5。输出 y、mean、总体方差；仿射 gamma/beta 按列。默认 demo 调用 call_layernorm_best。64×1024/2048 用每行 512 线程，4096×1024 用 256；其余沿用通用 v2。使用 layernorm/run.ps1 -Configuration Release。历史版本按对应提交检出后执行 experiments/run.ps1，可复现该轮候选；历史采样目录应保留，重跑用不同 -Round。

| shape | 融合 v2 / µs | 最终 / µs | 完整算子加速 |
|---|---:|---:|---:|
| 64×1024 | 5.344 | 2.910 | 1.84× |
| 64×2048 | 6.166 | 3.138 | 1.96× |
| 4096×1024 | 188.212 | 66.933 | 2.81× |

final/graph-best*.csv 是同次运行中两条路径的原样本，path 0 为父版，1 为候选。每种预热一个 graph，11 轮交替，计时不含分配/传输/建图。独立普通调用对三 kernel v1，64×1024 和 64×2048 分别为 3.113×/3.111× resident，1.107×/1.080× 含拷贝，详见 final/with-copies.csv。真实应用占比未测。

带宽校准见 final/copy.csv，同机同尺寸连续 float4 copy，按 X+Y 的 33,554,432 B 计算（忽略小统计量与可缓存 affine 参数，十进制 GB/s）。copy 和 LN 中位数 63.574、63.798 µs，分别 527.8、526.0 GB/s，即实测 copy 的 99.65%。这份额外 A/B 的时钟、后台负载可能与上表不同。达到同尺寸自写 copy 的可达带宽参照。不是 NCU 的 DRAM SOL 百分比，也不等于超过所有复制实现或所有 LayerNorm 实现。不同 cache 容量、shape、GPU 不可直接外推。理论与可达带宽之分见笔记 p.1–2。

正确性：每个候选运行独立 double 参考；误差界 1e-4 + 1e-4×abs(ref)，覆盖输出与统计量、常数、边界列数、连续大偏移整数、脏输出重复调用与大矩阵随机输入。最终 Release、Debug、memcheck、synccheck 均通过，日志在 final。未测生产模型墙钟。NCU 完整分层 roofline 的普通采集因 ERR_NVGPUCTRPERM 失败，需有权进程完成，未由 event 推断计数器。

| 方法和原文依据 | 在本算子中的判断 |
|---|---|
| p.3–8 全局归约、静态/动态 shared、atomic、warp shuffle | 每行一个 block，只有一个统计量写者，无需跨块 atomic。已有 warp shuffle + 静态 shared，只存 warp 小计。动态声明同样大小不会减少字节。LN06 实测缩短最终归约。 |
| p.9 float4，仓库 reduce/sum/sum.cu v5 | LN04 和 LN04b 分开测输入和仿射，未进入默认路径。线程只持有两项时四宽加载不适用。 |
| p.10 线程切分、shape 路由 | LN02 与 LN02b。宽度不足或未验证形状走通用路径。 |
| p.10 手工展开、分支、复杂函数 | LN05 无收益。固定宽度特化消除尾部检查。每行一次 rsqrtf 已由 v2 共享。 |
| p.2/10 缓存、shared、bank conflict | LN03 优先使用线程私有数据；历史报告无 shared 冲突，未新增 padding。实际 L1/L2 命中率待 NCU。 |
| p.10 融合、ping-pong | LN01 已融合。三个目标行可一次驻留，输出依赖全行统计。当前没有跨 tile 传输与计算流水，故未实施双缓冲；超宽行需另评估。 |

资料为用户提供的《算子开发》p.1–10 及 [CUDA_Kernel_Samples](https://github.com/Tongkaio/CUDA_Kernel_Samples/) 的 reduce/sum、sgemm 示例。笔记未给出数值型 DRAM SOL 停止阈值；历史记录中的大尺寸 85% 和行业对照门槛不能由 copy 校准直接验收。未核验飞书/语雀原件。
