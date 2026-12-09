# 半日预训练运行检查

时间：2026-12-09T12:46:12.833018+00:00，同attempt c5bc01ad619700958f8fdac0967605f2/sourceAF54。正式训练与后台控制器运行中。

最新192520步/807,487,406,080labels，phase decay，train loss2.10143，TPS48450每卡，CUDA峰值67.46GiB。最新原生游标映射到anneal.tokens.bin，数据reader和冻结配方未改。

770份250..192500原生结构/完整控制状态验收独立重读：六计数、164Adam计数/LR、8rank RNG一致，所有source pins及最新metadata SHA通过。实际19254个LR标量匹配；本项不是重复全浮点finite扫描，首250全数值扫描及归档另有证据。

| 域 | 188000 | 190000 | 192000 |
|---|---:|---:|---:|
| academic | 2.224785 | 2.218766 | 2.213387 |
| books | 2.475933 | 2.472572 | 2.465784 |
| chinese | 2.781506 | 2.775990 | 2.770914 |
| code | 1.062101 | 1.061351 | 1.062978 |
| encyclopedia | 2.269728 | 2.264438 | 2.264238 |
| math | 1.782517 | 1.777932 | 1.774999 |
| multilingual | 2.460196 | 2.466740 | 2.463904 |
| qa | 2.206756 | 2.203075 | 2.198919 |
| web | 2.670948 | 2.676049 | 2.677999 |
| aggregate | 2.214941 | 2.212991 | 2.210347 |

固定heldout事件prefix逐一SHA及TensorBoard重读通过。最新相对首列aggregate变化-0.21%；域回退观测：{"validation_metrics/domain/code/loss": 0.08264169689453649, "validation_metrics/domain/multilingual/loss": 0.15073445007074415, "validation_metrics/domain/web/loss": 0.26399727852948196}。这是早期点估计进展，不代表最终能力。

八卡util范围100–100%，温度60–74°C，ECC0，memory.failcnt历史4未增。全链路966254395392labels包含4K WSD/16K/64K，90%duty预测总工期30.177天，剩余6.079天，预计2026-12-15T14:39:40.683488+00:00。长阶段等待真实完整4K。

机器证据 `data/health/assistant-half-day-pretrain-review-20261209T1246.json`，SHA256 `3ac41d34ba817c1e65523f9d2804d8f0f675fdb81998e3e61931ea497b682b79`。下一检查2026-12-10T00:46:12.619001+00:00，期间无对话轮询。
