# LayerNorm 提交映射

| 原仓库 | 本仓库 | 内容 |
|---|---|---|
| f971e96 | 8cb6f9f | Add Windows CUDA development tooling and hello_cuda thread inspection |
| 8a34171 | 1218b26 | Save initial LayerNorm CPU reference draft |
| 789126f | 41cc616 | Fix LayerNorm CPU reference and add reproducible run and checks |
| 1c90a5e | 465d8a0 | Increase LayerNorm CPU example to 64x2048 and disable matrix dumps |
| f292d66 | 8df2474 | Save first LayerNorm GPU draft for later debugging |
| 5fb1c00 | f46c5de | Correct LayerNorm GPU v1 and add numerical checks and Release benchmarks |
| 33c6061 | ea5bee8 | Measure 1024-thread LayerNorm and clarify benchmark scope and run workflow |
| 188493e | 0bd0453 | Add interactive LayerNorm tensor dtype and shape learning lab |
| 07f11d7 | 6ba49d7 | Correct recorded low precision simulation error |
| cc43fe2 | eb07331 | Save LayerNorm CUDA port and reproducible NCU comparison |
| 2b785d9 | b1f5cb0 | Preserve existing fused LayerNorm baseline and validation harness |
| 0d1359d | 53b7845 | LN02: isolate block size and archive paired GPU measurements |
| 0da2adb | 3ac6d32 | LN02b: calibrate with graph replay and measure shape dependent block sizes |
| b7be513 | 2319d75 | LN03: keep row inputs per thread in fixed-width fast paths |
| bf02a6b | 77dd9e1 | LN04: evaluate aligned four-wide input loads |
| 526b3b7 | b23ded6 | LN04b: measure packed affine access |
| c065389 | 7018e70 | LN05: record isolated variance-loop unrolling |
| 168a3ca | b65f70d | LN06: shorten the cross-warp reduction for fixed blocks |
| df22c33 | 146e2be | Route validated shapes to faster LayerNorm and publish local experiment results |
