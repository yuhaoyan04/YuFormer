# 半日预训练运行检查

时间：2026-12-01T12:46:31.094903+00:00，同attempt c5bc01ad619700958f8fdac0967605f2/sourceAF54。正式训练与后台控制器运行中。

最新128660步/539,639,152,640labels，phase stable，train loss2.26639，TPS48502每卡，CUDA峰值67.46GiB。最新原生游标映射到stable.tokens.bin，数据reader和冻结配方未改。

514份250..128500原生结构/完整控制状态验收独立重读：六计数、164Adam计数/LR、8rank RNG一致，所有source pins及最新metadata SHA通过。实际12868个LR标量匹配；本项不是重复全浮点finite扫描，首250全数值扫描及归档另有证据。

| 域 | 124000 | 126000 | 128000 |
|---|---:|---:|---:|
| academic | 2.276653 | 2.273396 | 2.273433 |
| books | 2.550963 | 2.551353 | 2.554885 |
| chinese | 2.824847 | 2.828780 | 2.828704 |
| code | 1.069083 | 1.066082 | 1.069236 |
| encyclopedia | 2.293876 | 2.294728 | 2.293768 |
| math | 1.822640 | 1.818476 | 1.816258 |
| multilingual | 2.443056 | 2.434158 | 2.442561 |
| qa | 2.262260 | 2.256948 | 2.256920 |
| web | 2.627305 | 2.624438 | 2.624716 |
| aggregate | 2.241187 | 2.238707 | 2.240054 |

固定heldout事件prefix逐一SHA及TensorBoard重读通过。最新相对首列aggregate变化-0.05%；域回退观测：{"validation_metrics/domain/books/loss": 0.15375463280344892, "validation_metrics/domain/chinese/loss": 0.13656006710180968, "validation_metrics/domain/code/loss": 0.014361989255928798}。这是早期点估计进展，不代表最终能力。

八卡util范围99–100%，温度60–74°C，ECC0，memory.failcnt历史4未增。全链路966254395392labels包含4K WSD/16K/64K，90%duty预测总工期31.068天，剩余14.970天，预计2026-12-16T12:02:55.222215+00:00。长阶段等待真实完整4K。

机器证据 `data/health/assistant-half-day-pretrain-review-20261201T1246.json`，SHA256 `c1de0f7d93693e2c7d2c754c549780844685bfc65d2f2c8e66c5a9ac70bb80b3`。下一检查2026-12-02T00:46:12.619001+00:00，期间无对话轮询。
