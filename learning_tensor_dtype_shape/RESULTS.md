# 本轮验证记录

日期：2026-10-06（Asia/Shanghai）。开始时嵌套仓库分支为 `codex/layernorm-cpu`，HEAD 为 `33c6061`，工作区干净。新增内容仅在本目录。

## 环境检查

- 系统 Python：`C:\Python313\python.exe`，3.13.3。
- `importlib.util.find_spec('torch')` 与 `find_spec('numpy')` 均为 None。
- `py -0p` 只列出该系统 Python；两个项目根目录的 `.venv` 未发现。没有安装依赖。
- `nvidia-smi --query-gpu=name,compute_cap --format=csv`：RTX 3070 Ti，8.6。没有执行 GPU 性能测量。

## 实际执行

从 `CUDA_Kernel_Samples` 根目录执行：

```powershell
python -B -m unittest discover -s layernorm/learning_tensor_dtype_shape -p test_models.py -v
node layernorm/learning_tensor_dtype_shape/test_page.cjs
python -B layernorm/learning_tensor_dtype_shape/precision_lab.py
git diff --check
```

结果：Python 4/4 测试通过；Node 检查通过；数值脚本正常完成 50 条模拟路径；差异空白检查通过。

Node 使用页面内嵌的实际数值代码。它检查手算、常数、eps=0、信息丢失与统计量溢出；通过 Python `struct` 的 binary16 转换对照 6096 个值，包括精确中点和两侧相邻 binary64 值。另检查 1、31、32、33、1024、1025、2048、4096 的列宽，分别配 32、128、256、1024 线程模型：每列恰好访问一次，不越界。

测试先于对应模型实现运行，初次按预期发现模型文件缺失。Python 舍入测试随后发现整数 65520 在 `struct.pack('e', ...)` 中触发不同的异常类型。将模型输入先规范为 Python float 后，溢出按约定返回 Infinity；没有放宽断言。

完整数值输出见 [precision_results.txt](precision_results.txt)。其中 FINITE 仅是有限性观察。低精度反例可能有较大误差或非有限统计量；脚本不把这些结果当作正确性 PASS。

| 模拟输入 / 路径 | 观察 |
|---|---|
| 相近值；BF16 存储 + FP32 统计量 | 输入都变成 1000，方差 0，输出全 0；对原 FP32 输入的输出参考误差约 1.34105 |
| ±60000；FP16 存储 + FP16 算术 | 方差为 Inf；输出虽为 0，统计量不通过有限性检查 |
| ±60000；FP16 存储 + FP32 算术 | 方差约 3.6e9；输出约 ±1 |
| 4096 列；FP16 存储 + FP32 算术 | 对存储后输入的最大输出误差约 0.00027072 |
| 4096 列；FP16 存储 + FP16 算术 | 同一指标约 0.0331114；仅是本次顺序累加模型的观测值 |
| 约 ±3e38；FP32 算术 | 输入有限，平方差方差仍溢出 |

## 浏览器检查

用本机 `127.0.0.1:8768` 预览自包含页面。页面不需要服务器 API 或外部资源，也可独立打开 HTML 文件。

- 两项矩阵乘加得到 `D[0,0]=1*5+2*7=19`。
- BF16 相近值显示存储值 1000、输出 0、同输入误差 0、原输入误差约 1.34105。
- FP16 算术的 ±60000 显示 `variance=Infinity` 和非有限结果提示。
- [3,33] 配 32 线程模型：第二轮仅一个线程读取；其余线程贡献 0。
- 正常窗口下核对矩阵、精度和线程视图。
- 设置宽度 320 的窄屏检查；实际内容可用宽度 305（扣除滚动条），没有横向溢出。线程格改为 4 列，以容纳 tid=1023 等长标签。核对精度视图无横向溢出。检查后恢复窗口尺寸。

## 没有执行的部分

没有运行真实 PyTorch dtype 实验；当前检查的解释器没有 torch。没有重跑原 CUDA 21 组测试，也没有执行新的 [2,4096] GPU case。本页及脚本均不证明 CUDA 的逐位结果或性能。

README 给出了真实 FP32 测试命令、后续 dtype 实验步骤和支持边界。原 LayerNorm、ROADMAP、构建入口与环境均未修改。
