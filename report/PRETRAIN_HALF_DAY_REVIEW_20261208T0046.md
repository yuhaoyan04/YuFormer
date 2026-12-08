# 半日预训练运行检查

时间：2026-12-08T00:46:51.743502+00:00，同attempt c5bc01ad619700958f8fdac0967605f2/sourceAF54。正式训练与后台控制器运行中。

最新180580步/757,407,416,320labels，phase stable，train loss2.2225，TPS48360每卡，CUDA峰值67.46GiB。最新原生游标映射到stable.tokens.bin，数据reader和冻结配方未改。

722份250..180500原生结构/完整控制状态验收独立重读：六计数、164Adam计数/LR、8rank RNG一致，所有source pins及最新metadata SHA通过。实际18060个LR标量匹配；本项不是重复全浮点finite扫描，首250全数值扫描及归档另有证据。

| 域 | 176000 | 178000 | 180000 |
|---|---:|---:|---:|
| academic | 2.255564 | 2.254484 | 2.255451 |
| books | 2.529546 | 2.528529 | 2.531016 |
| chinese | 2.800576 | 2.797373 | 2.798057 |
| code | 1.052004 | 1.053725 | 1.050352 |
| encyclopedia | 2.277953 | 2.272475 | 2.270239 |
| math | 1.802156 | 1.798405 | 1.799569 |
| multilingual | 2.401052 | 2.400924 | 2.400057 |
| qa | 2.237532 | 2.236560 | 2.237551 |
| web | 2.605122 | 2.603951 | 2.605179 |
| aggregate | 2.217945 | 2.216269 | 2.216386 |

固定heldout事件prefix逐一SHA及TensorBoard重读通过。最新相对首列aggregate变化-0.07%；域回退观测：{"validation_metrics/domain/books/loss": 0.0580978551108835, "validation_metrics/domain/qa/loss": 0.0008417786463210675, "validation_metrics/domain/web/loss": 0.002169004035446065}。这是早期点估计进展，不代表最终能力。

八卡util范围99–100%，温度60–74°C，ECC0，memory.failcnt历史4未增。全链路966254395392labels包含4K WSD/16K/64K，90%duty预测总工期30.351天，剩余7.752天，预计2026-12-15T18:49:42.016893+00:00。长阶段等待真实完整4K。

机器证据 `data/health/assistant-half-day-pretrain-review-20261208T0046.json`，SHA256 `da3b47088e0e601dfe50eb3fafba8cba5ad5d6be59b2a688c023caa7bbb7d898`。下一检查2026-12-08T12:46:12.619001+00:00，期间无对话轮询。
