# 半日预训练运行检查

时间：2026-12-07T12:46:42.425683+00:00，同attempt c5bc01ad619700958f8fdac0967605f2/sourceAF54。正式训练与后台控制器运行中。

最新176580步/740,630,200,320labels，phase stable，train loss2.27519，TPS48454每卡，CUDA峰值67.46GiB。最新原生游标映射到stable.tokens.bin，数据reader和冻结配方未改。

706份250..176500原生结构/完整控制状态验收独立重读：六计数、164Adam计数/LR、8rank RNG一致，所有source pins及最新metadata SHA通过。实际17660个LR标量匹配；本项不是重复全浮点finite扫描，首250全数值扫描及归档另有证据。

| 域 | 172000 | 174000 | 176000 |
|---|---:|---:|---:|
| academic | 2.257755 | 2.257558 | 2.255564 |
| books | 2.529922 | 2.531894 | 2.529546 |
| chinese | 2.798665 | 2.798530 | 2.800576 |
| code | 1.055309 | 1.051224 | 1.052004 |
| encyclopedia | 2.275886 | 2.273940 | 2.277953 |
| math | 1.802244 | 1.800859 | 1.802156 |
| multilingual | 2.439335 | 2.405722 | 2.401052 |
| qa | 2.238919 | 2.237215 | 2.237532 |
| web | 2.606206 | 2.606586 | 2.605122 |
| aggregate | 2.222693 | 2.218170 | 2.217945 |

固定heldout事件prefix逐一SHA及TensorBoard重读通过。最新相对首列aggregate变化-0.21%；域回退观测：{"validation_metrics/domain/chinese/loss": 0.06829691583667419, "validation_metrics/domain/encyclopedia/loss": 0.09082570306637727}。这是早期点估计进展，不代表最终能力。

八卡util范围99–100%，温度55–69°C，ECC0，memory.failcnt历史4未增。全链路966254395392labels包含4K WSD/16K/64K，90%duty预测总工期30.402天，剩余8.304天，预计2026-12-15T20:03:22.439292+00:00。长阶段等待真实完整4K。

机器证据 `data/health/assistant-half-day-pretrain-review-20261207T1246.json`，SHA256 `33f3c18a42b8720e29705041d17204d3193e165f0b32f365a2ece13bbb33550e`。下一检查2026-12-08T00:46:12.619001+00:00，期间无对话轮询。
