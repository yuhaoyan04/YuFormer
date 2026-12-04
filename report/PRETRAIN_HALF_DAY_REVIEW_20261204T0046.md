# 半日预训练运行检查

时间：2026-12-04T00:46:39.544154+00:00，同attempt c5bc01ad619700958f8fdac0967605f2/sourceAF54。正式训练与后台控制器运行中。

最新148640步/623,441,346,560labels，phase stable，train loss2.24875，TPS47639每卡，CUDA峰值67.46GiB。最新原生游标映射到stable.tokens.bin，数据reader和冻结配方未改。

594份250..148500原生结构/完整控制状态验收独立重读：六计数、164Adam计数/LR、8rank RNG一致，所有source pins及最新metadata SHA通过。实际14866个LR标量匹配；本项不是重复全浮点finite扫描，首250全数值扫描及归档另有证据。

| 域 | 144000 | 146000 | 148000 |
|---|---:|---:|---:|
| academic | 2.267757 | 2.266114 | 2.266643 |
| books | 2.541973 | 2.544555 | 2.542573 |
| chinese | 2.814293 | 2.814513 | 2.812620 |
| code | 1.059831 | 1.059847 | 1.061350 |
| encyclopedia | 2.286542 | 2.284505 | 2.287240 |
| math | 1.810018 | 1.809646 | 1.809820 |
| multilingual | 2.431441 | 2.418074 | 2.421378 |
| qa | 2.248765 | 2.247806 | 2.245948 |
| web | 2.617199 | 2.617481 | 2.614981 |
| aggregate | 2.230869 | 2.229171 | 2.229173 |

固定heldout事件prefix逐一SHA及TensorBoard重读通过。最新相对首列aggregate变化-0.08%；域回退观测：{"validation_metrics/domain/books/loss": 0.02360763048889769, "validation_metrics/domain/code/loss": 0.14333262583727802, "validation_metrics/domain/encyclopedia/loss": 0.030509510917742233}。这是早期点估计进展，不代表最终能力。

八卡util范围98–100%，温度61–75°C，ECC0，memory.failcnt历史4未增。全链路966254395392labels包含4K WSD/16K/64K，90%duty预测总工期30.789天，剩余12.190天，预计2026-12-16T05:19:57.900804+00:00。长阶段等待真实完整4K。

机器证据 `data/health/assistant-half-day-pretrain-review-20261204T0046.json`，SHA256 `dc7b60afc76259affe55fc0de2b9b866b16b5a4e4eb59ae5416f63dafabf5689`。下一检查2026-12-04T12:46:12.619001+00:00，期间无对话轮询。
