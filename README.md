# LayerNorm 开发入口

按你的要求，此处不提供算子实现。创建 `layernorm.cu`，包含 CUDA kernel、CPU 参考实现和 `main()`，即可使用现有任务编译运行。

建议先实现二维输入 `[M, N]` 的逐行 LayerNorm：
`y = (x - mean) / sqrt(variance + 1e-5) * gamma + beta`，方差分母为 N。

可从一行一个 block、共享内存归约开始，再尝试 warp shuffle 与向量化访存。
测试宽度可包含 1、31、32、33、128、1024、1025，并覆盖常数输入。
通过 CPU 参考值检查误差和非有限值，失败时返回非零退出码。

当前脚本编译单个 `layernorm.cu`；拆分多个 `.cu` 后，在 `scripts/dev.ps1` 的 layernorm sources 数组加入文件。
