# 半日预训练运行检查

时间：2026-12-08T12:46:34.771025+00:00，同attempt c5bc01ad619700958f8fdac0967605f2/sourceAF54。正式训练与后台控制器运行中。

最新184560步/774,100,746,240labels，phase decay，train loss2.13692，TPS47912每卡，CUDA峰值67.46GiB。最新原生游标映射到anneal.tokens.bin，数据reader和冻结配方未改。

738份250..184500原生结构/完整控制状态验收独立重读：六计数、164Adam计数/LR、8rank RNG一致，所有source pins及最新metadata SHA通过。实际18458个LR标量匹配；本项不是重复全浮点finite扫描，首250全数值扫描及归档另有证据。

| 域 | 180000 | 182000 | 184000 |
|---|---:|---:|---:|
| academic | 2.255451 | 2.255162 | 2.240139 |
| books | 2.531016 | 2.527090 | 2.498046 |
| chinese | 2.798057 | 2.795218 | 2.789244 |
| code | 1.050352 | 1.052014 | 1.058820 |
| encyclopedia | 2.270239 | 2.270362 | 2.271342 |
| math | 1.799569 | 1.798743 | 1.788304 |
| multilingual | 2.400057 | 2.400635 | 2.426648 |
| qa | 2.237551 | 2.236287 | 2.216382 |
| web | 2.605179 | 2.604550 | 2.641130 |
| aggregate | 2.216386 | 2.215562 | 2.214450 |

固定heldout事件prefix逐一SHA及TensorBoard重读通过。最新相对首列aggregate变化-0.09%；域回退观测：{"validation_metrics/domain/code/loss": 0.8062887846730371, "validation_metrics/domain/encyclopedia/loss": 0.04856085434337132, "validation_metrics/domain/multilingual/loss": 1.107914612425076, "validation_metrics/domain/web/loss": 1.3800149008260432}。这是早期点估计进展，不代表最终能力。

八卡util范围98–100%，温度60–75°C，ECC0，memory.failcnt历史4未增。全链路966254395392labels包含4K WSD/16K/64K，90%duty预测总工期30.335天，剩余7.236天，预计2026-12-15T18:26:09.682210+00:00。长阶段等待真实完整4K。

机器证据 `data/health/assistant-half-day-pretrain-review-20261208T1246.json`，SHA256 `dd4861f408729e8055af633e8d805dd5a85038fc77ca6f24809f18825e91b14f`。下一检查2026-12-09T00:46:12.619001+00:00，期间无对话轮询。
