# 半日预训练运行检查

时间：2026-12-04T12:46:41.290133+00:00，同attempt c5bc01ad619700958f8fdac0967605f2/sourceAF54。正式训练与后台控制器运行中。

最新152620步/640,134,676,480labels，phase stable，train loss2.28495，TPS48483每卡，CUDA峰值67.46GiB。最新原生游标映射到stable.tokens.bin，数据reader和冻结配方未改。

610份250..152500原生结构/完整控制状态验收独立重读：六计数、164Adam计数/LR、8rank RNG一致，所有source pins及最新metadata SHA通过。实际15264个LR标量匹配；本项不是重复全浮点finite扫描，首250全数值扫描及归档另有证据。

| 域 | 148000 | 150000 | 152000 |
|---|---:|---:|---:|
| academic | 2.266643 | 2.263155 | 2.263586 |
| books | 2.542573 | 2.538244 | 2.541286 |
| chinese | 2.812620 | 2.812442 | 2.809429 |
| code | 1.061350 | 1.060874 | 1.057605 |
| encyclopedia | 2.287240 | 2.283500 | 2.282513 |
| math | 1.809820 | 1.810071 | 1.805972 |
| multilingual | 2.421378 | 2.435774 | 2.422115 |
| qa | 2.245948 | 2.245729 | 2.245984 |
| web | 2.614981 | 2.612938 | 2.614940 |
| aggregate | 2.229173 | 2.229192 | 2.227048 |

固定heldout事件prefix逐一SHA及TensorBoard重读通过。最新相对首列aggregate变化-0.10%；域回退观测：{"validation_metrics/domain/multilingual/loss": 0.03044507209781777, "validation_metrics/domain/qa/loss": 0.0016029400680794836}。这是早期点估计进展，不代表最终能力。

八卡util范围99–100%，温度58–74°C，ECC0，memory.failcnt历史4未增。全链路966254395392labels包含4K WSD/16K/64K，90%duty预测总工期30.739天，剩余11.641天，预计2026-12-16T04:08:53.562428+00:00。长阶段等待真实完整4K。

机器证据 `data/health/assistant-half-day-pretrain-review-20261204T1246.json`，SHA256 `ad567b1a5b5ad8efabfd68fca48473aedda8e0f8cea986616f641c2cbbecfa1f`。下一检查2026-12-05T00:46:12.619001+00:00，期间无对话轮询。
