# LN02 线程块扫描
父版本 2b785d9，方法依据《算子开发》p.10。唯一 kernel 变量为每行 CTA 线程数。四种配置各运行既有三输出 double 参考套件，再与 v2 在相同进程中交替计时。命令 powershell -ExecutionPolicy Bypass -File layernorm/experiments/run.ps1。各子目录含正确性日志、五轮 event 原样本、含拷贝时间与哈希。主 shape 64×1024，另测 64×2048。五轮中位数比值见 timing 文件。
128/256/512/1024 在主 shape 的 v2/候选分别为 0.746/1.005/1.150/0.745。1024 的同 kernel 对照偏差超过候选收益（启动包装额外解析环境变量，WDDM 提交也有影响），不能据此接受 512。阶段结论：正确性通过；改进测量。
