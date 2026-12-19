# 复现 2026-12-19 的 LayerNorm 对照

[返回实操课](README.md) · Windows / RTX 3070 Ti 8 GB / 驱动 610.60 / CUDA 12.6 / MSVC x64 / NCU 2024.3.2 / NSYS 2024.5.1。Release 使用 `-arch=sm_86 -std=c++14 -O3 -lineinfo -Xcompiler /O2`。Graph 另用 `--default-stream per-thread`。NCU 申请 base 时钟，Event 使用正常动态时钟。测试机同时承担桌面显示，没有隔离其他进程。

## 1　从仓库根目录运行

PowerShell 7.4+，输出目录换成新名字。示例使用独立的 round_study 和 method_benchmark 目标。运行前先检查系统可用的 NVIDIA 工具路径。

~~~powershell
$run = 'my-round-01'
$d = "reports/$run"
New-Item -ItemType Directory $d -ErrorAction Stop
.\run.cmd -Study -Configuration Release -BuildOnly
.\run.cmd -Methods -Configuration Release -BuildOnly
.\run.cmd -Test -Configuration Release
$ln = '.\build\Release\round_study.exe'
& $ln bench > "$d/rounds.csv" 2> "$d/validation.txt"
& $ln probe > "$d/probe.csv" 2> "$d/probe-validation.txt"
compute-sanitizer --tool memcheck --error-exitcode 3 $ln check
compute-sanitizer --tool synccheck --error-exitcode 3 $ln check
$nsys = Join-Path $env:ProgramFiles 'NVIDIA Corporation\Nsight Systems 2024.5.1\target-windows-x64\nsys.exe'
& $nsys profile --trace=cuda --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop --export=sqlite -o "$d/trace-v1" $ln trace v1 64 1024
python analyze_round.py $d
python check_graph.py $d
~~~

Linux 下可用根目录 README 的 CMake Release 构建，执行 `./build/round_study bench > rounds.csv`，或 `./build/round_study profile v1 64 1024`。按本机替换 NCU 和可执行文件路径。`check_graph.py` 当前按 Windows Release 输出目录查找 EXE。`analyze_round.py` 中的 608 只适用于这次参考卡。云端未实测。

## 2　NCU 三种采集各解决一个问题

下列命令任选单条练习，使用有性能计数器权限的终端。`profile` 先校验、预热 30 次并在范围前驱逐和同步，再用 cudaProfilerStart/Stop 包住一次 LN 及末尾同步。逐核与整段报告分开看。NCU 2024.3.2 的 range 模式不接受 `--profile-from-start off`，按默认 profiler API 标记识别范围。

~~~powershell
$metrics = 'gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum'
ncu --replay-mode range --cache-control all --clock-control base --metrics $metrics -o "$d/practice-range" $ln profile v1 64 1024
ncu --profile-from-start off --cache-control all --clock-control base --set full --section SpeedOfLight_HierarchicalSingleRooflineChart --import-source yes -o "$d/practice-full" $ln profile final 64 1024
ncu --profile-from-start off --graph-profiling graph --cache-control all --clock-control base --metrics $metrics -o "$d/practice-graph" .\build\Release\method_benchmark.exe 64 1024 single v1
~~~

一键生成四条路径 × 三形状 × 三种采集。使用本次编译所得的哈希，并在采集前核对。`-Run` 目录不能有同名日志或报告。

~~~powershell
$h = (Get-FileHash $ln).Hash
.\profile_round.ps1 -ExpectedHash $h -Run $run
$g = (Get-FileHash .\build\Release\method_benchmark.exe).Hash
.\profile_graph.ps1 -ExpectedHash $g -Run $run
python read_profiles.py $d
~~~

[NCU 命令行选项](https://docs.nvidia.com/nsight-compute/2024.3/NsightComputeCli/index.html) · [NVIDIA 对 Range、Graph 与缓存的说明](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#graph-profiling)。本机首轮只成功采集 Full，随后用 `-RangeOnly` 补齐 Range，现脚本已将选项分开。`read_profiles.py` 核验 12 个整段、12 个图、18 个 kernel，并逐份检查 FP32 分层 Roofline 标题及 L1、L2、DRAM。每种 NCU 配置只取一次报告，多次 replay 是为收集计数器，不能当成独立样本。

## 3　什么数据可以一起比

| 档案 | 工具、输入与用途 |
|---|---|
| [rounds.csv](rounds.csv) / [摘要](rounds-summary.csv) | FP32 连续行，cudaMalloc，mt19937 种子 20261219，x 为有界离散小数，γ、β 按列周期变化。9 条路径含 copy 与 4 个固定线程数，每批每路径各预热 30 次冷和暖，每轮随机排列路径，交替先冷或先暖。3×301×3 形状×9 路径×2 条件共 48,762 行数据。 |
| [probe.csv](probe.csv) / [摘要](probe-summary.csv) | 同上，增加驱逐缓冲区到 64 MiB，只记冷测，共 24,381 行。 |
| [validation.txt](validation.txt) / [probe-validation.txt](probe-validation.txt) | 计时前用 NaN 填输出，逐项校验 CPU double 参考的 y、μ、v。容差 `1e-4 + 1e-4 × abs(ref)`。另跑既有 GPU 回归套件。early 只在指定三形状验证。 |
| [memcheck](memcheck.txt) / [synccheck](synccheck.txt) | 对 `round_study check` 运行，含各形状及候选，均 0 errors。该模式只校验计算路径。 |
| [时间线](trace-v1.csv) / [Range](range.csv) / [逐核](full.csv) | 同一 round_study 输入。时间线为五轮，CSV 单位 ns。逐核列与原生指标的映射见 [read_profiles.py](../../read_profiles.py)。 |
| [整图计数](graph.csv) | method_benchmark 用周期输入，x 为 `(i%251−125)×0.125`，γ 取第一行，β=0，图内只含一次 LN。v1 三个节点，其余各一个。计数器使用 NCU cache-control all。输入和提交方式与普通调用不同，仅作交叉检查。 |
| [批量回放样本](graph-batches.csv) / [中位数](graph-medians.txt) | 同一 method_benchmark 周期输入。每图 64 次 LN，预热一图，8 次回放计时再除以 512。3 批各 11 轮交替。path 0/1 在 same 中均为 final，在 early 中为 final/early，在 copy 中为 copy/final。无轮间驱逐。 |
| [SASS](sass.txt) / [哈希](sha256.txt) | `cuobjdump -sass` 摘出固定宽度 LDG、BAR.SYNC 与本地读写指令，哈希取实际编译时文件，跨平台换行也会改变源码哈希。 |

本地报告的文件名为 `版本-M-x-N-类型.ncu-rep`，例如 `v1-64-x-1024-range.ncu-rep`。类型为 `range`、`full` 或 `graph`。原始报告、SQLite、含路径日志只留本地。公开 CSV 允许直接复算结论。

采集后仅去掉了 round_study.cu 末尾的一个空行。按 LF 检出时公开源码 SHA256 为 `154a9506819660187eee9316737207eab637199d6c3b844a50d01a935fa1d21a`，在末尾追加两个字节 0D 0A 可还原采集时该文件的哈希。已单独重新编译，check 输出与 validation.txt 一致。
