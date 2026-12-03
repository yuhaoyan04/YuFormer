# 半日预训练运行检查

时间：2026-12-03T12:46:41.519398+00:00，同attempt c5bc01ad619700958f8fdac0967605f2/sourceAF54。正式训练与后台控制器运行中。

最新144640步/606,664,130,560labels，phase stable，train loss2.24023，TPS48442每卡，CUDA峰值67.46GiB。最新原生游标映射到stable.tokens.bin，数据reader和冻结配方未改。

578份250..144500原生结构/完整控制状态验收独立重读：六计数、164Adam计数/LR、8rank RNG一致，所有source pins及最新metadata SHA通过。实际14466个LR标量匹配；本项不是重复全浮点finite扫描，首250全数值扫描及归档另有证据。

| 域 | 140000 | 142000 | 144000 |
|---|---:|---:|---:|
| academic | 2.267802 | 2.269621 | 2.267757 |
| books | 2.540835 | 2.542022 | 2.541973 |
| chinese | 2.819522 | 2.818137 | 2.814293 |
| code | 1.059543 | 1.060456 | 1.059831 |
| encyclopedia | 2.285414 | 2.287597 | 2.286542 |
| math | 1.811543 | 1.810005 | 1.810018 |
| multilingual | 2.422599 | 2.426549 | 2.431441 |
| qa | 2.250244 | 2.249152 | 2.248765 |
| web | 2.617483 | 2.617108 | 2.617199 |
| aggregate | 2.230554 | 2.231183 | 2.230869 |

固定heldout事件prefix逐一SHA及TensorBoard重读通过。最新相对首列aggregate变化+0.01%；域回退观测：{"validation_metrics/domain/books/loss": 0.04478732074983949, "validation_metrics/domain/code/loss": 0.027171179782747856, "validation_metrics/domain/encyclopedia/loss": 0.04935465991551258, "validation_metrics/domain/multilingual/loss": 0.3650091549992407}。这是早期点估计进展，不代表最终能力。

八卡util范围100–100%，温度60–74°C，ECC0，memory.failcnt历史4未增。全链路966254395392labels包含4K WSD/16K/64K，90%duty预测总工期30.858天，剩余12.759天，预计2026-12-16T06:59:30.122231+00:00。长阶段等待真实完整4K。

机器证据 `data/health/assistant-half-day-pretrain-review-20261203T1246.json`，SHA256 `b0a3cf0b62cbaa1ffd8af622c997776f0cba5f6d4befca58e91f6814d4d52776`。下一检查2026-12-04T00:46:12.619001+00:00，期间无对话轮询。
