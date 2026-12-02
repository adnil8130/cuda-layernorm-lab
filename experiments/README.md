# LN02 线程块扫描
父版本 2b785d9，方法依据《算子开发》p.10。唯一 kernel 变量为每行 CTA 线程数。四种配置各运行既有三输出 double 参考套件，再与 v2 在相同进程中交替计时。命令 powershell -ExecutionPolicy Bypass -File layernorm/experiments/run.ps1。各子目录含正确性日志、五轮 event 原样本、含拷贝时间与哈希。主 shape 64×1024，另测 64×2048。五轮中位数比值见 timing 文件。
128/256/512/1024 在主 shape 的 v2/候选分别为 0.746/1.005/1.150/0.745。1024 的同 kernel 对照偏差超过候选收益（启动包装额外解析环境变量，WDDM 提交也有影响），不能据此接受 512。阶段结论：正确性通过；改进测量。
LN02b：改用 CUDA Graph，各 11 轮，交替排序，每轮 8 次 replay × 64 个完整 LN。同核校准 4.914/4.918 us。主 shape 512 线程 3.474 us，v2 4.918；4096×1024 选 256 线程，71.102 对 188.662 us。Graph 结果只代表 resident 批量回放。
LN03：固定选出的线程数，针对已知宽度用定长线程私有数组保存 X；此版同时使循环上界编译期可知，不能把全部收益归因于寄存器。依据 PDF p.2/10 存储层次、仓库 sgemm/src/kernel6.cu。64×1024 3.770→3.302 us，64×2048 4.282→3.558，4096×1024 71.200→66.732。large case 与既有双精度参考均通过。NCU full + hierarchical single roofline 对 4096×1024 返回 ERR_NVGPUCTRPERM，主机及沙箱结果一致。硬件计数、spill 和 DRAM 验收未测。
LN04 输入 float4，依据 PDF p.9 和 reduce/sum v5，固定 4 元素/线程，其他 shape 回退。与 LN03 对比，2048 列由 3.558 变慢到 5.068 us，大 shape 67.270/67.286 us 基本持平。采用连续四列使标量 affine 跨线程变为步长四，不能预期只改输入就获益。未选。
LN04b：保持输入打包，唯一改变 affine 访存粒度，16B 对齐的 gamma/beta/y 每线程四项。2048 列 5.046→3.532 us，几乎恢复 LN03 的 3.558；大 shape 66.354→65.962 us。相对标量驻留收益有限。
LN05：只给定长方差循环加 pragma unroll，与 LN03 比三个 shape 中位数分别 3.326/3.320、3.540/3.542、67.402/67.450 us。无稳定收益，回退。依据 p.10 手动展开。
LN06：按真实 warp 数缩短第二级 shuffle，屏障不变。依据 PDF p.8/10，reduce/sum v4。对比 LN03，64×1024 3.302→2.910 us，64×2048 3.556→3.140 us，大 shape 65.894→65.558 us。当前小 shape 推荐此版。
