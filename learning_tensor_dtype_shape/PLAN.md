# 教学小实验设计与执行计划

日期：2026-10-06。起点：codex/layernorm-cpu，33c6061。

本目录落实已给定的教学设计。使用 brainstorming 梳理边界，writing-plans 组织步骤，verification-before-completion 核验结果。用户已要求直接制作并展示独立 HTML；在本会话内执行，不另开分支。

**目标：** 能解释硬件、数据类型和形状三个不同概念，并通过数值与线程分工实验验证理解。

**设计：** 一个无外部依赖的 HTML。三个视图逐层展开：矩阵乘加、精度、线程映射。标准库 Python 输出数值实验，浏览器模型只模拟数值。保留原 CUDA 文件。真实 GPU 检查复用既有测试入口，避免本会话运行性能测量。

**取舍：** 独立 HTML 易重放和暂停，优先采用；视频方便观看但不易改变输入；完整 CUDA dtype 扩展需要接口检查、构建和测试，留待主线 Python 接入后。

**文件：** index.html 为自包含页面；precision_lab.py 为 CPU 数值模型；test_models.py 与 test_page.cjs 核对舍入、溢出、统计量和线程覆盖；README.md 为步骤、资料和边界；RESULTS.md 记录实测结果。

- [x] 写数值验收测试。验证缺失模型会失败。
- [x] 实现 FP32、FP16、BF16 舍入和混合精度 LayerNorm 模型。
- [x] 运行 `python -m unittest discover -s layernorm/learning_tensor_dtype_shape -p test_models.py -v`。
- [x] 实现三个视图。公式连接实际数值。线程映射支持四种指定 shape。
- [x] 运行 `node layernorm/learning_tensor_dtype_shape/test_page.cjs`。
- [x] 运行 `python layernorm/learning_tensor_dtype_shape/precision_lab.py`。
- [x] 检查页面在浏览器中的交互和窄屏排版。
- [x] 写下命令、结果和未执行事项。

收尾：浏览器已展示页面。只提交本目录文件；提交结果以 Git 历史为准。

验收：FP16 最大有限值与 BF16 舍入符合已知值；常数行在 eps>0 时输出零；低精度存储丢失的差值不能靠 FP32 累加恢复；极端有限输入明确报告非有限统计量；线程模型覆盖每列且不越界；页面无需网络可打开。模拟不证明 CUDA 性能或 CUDA 的逐位结果。
