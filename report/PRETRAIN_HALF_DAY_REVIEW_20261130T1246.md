# 半日预训练运行检查

时间：2026-11-30T12:46:27.623783+00:00，同attempt c5bc01ad619700958f8fdac0967605f2/sourceAF54。正式训练与后台控制器运行中。

最新120680步/506,168,606,720labels，phase stable，train loss2.28172，TPS48506每卡，CUDA峰值67.46GiB。最新原生游标映射到stable.tokens.bin，数据reader和冻结配方未改。

482份250..120500原生结构/完整控制状态验收独立重读：六计数、164Adam计数/LR、8rank RNG一致，所有source pins及最新metadata SHA通过。实际12070个LR标量匹配；本项不是重复全浮点finite扫描，首250全数值扫描及归档另有证据。

| 域 | 116000 | 118000 | 120000 |
|---|---:|---:|---:|
| academic | 2.278306 | 2.277471 | 2.279289 |
| books | 2.562141 | 2.557254 | 2.556929 |
| chinese | 2.831576 | 2.831032 | 2.829997 |
| code | 1.068438 | 1.070368 | 1.068588 |
| encyclopedia | 2.299613 | 2.300866 | 2.296604 |
| math | 1.820159 | 1.819445 | 1.816120 |
| multilingual | 2.440313 | 2.447594 | 2.445572 |
| qa | 2.263348 | 2.264691 | 2.260882 |
| web | 2.631493 | 2.630300 | 2.630142 |
| aggregate | 2.243932 | 2.244336 | 2.242681 |

固定heldout事件prefix逐一SHA及TensorBoard重读通过。最新相对首列aggregate变化-0.06%；域回退观测：{"validation_metrics/domain/academic/loss": 0.04316702152573626, "validation_metrics/domain/code/loss": 0.014047092235180969, "validation_metrics/domain/multilingual/loss": 0.21548708914225223}。这是早期点估计进展，不代表最终能力。

八卡util范围98–100%，温度61–73°C，ECC0，memory.failcnt历史4未增。全链路966254395392labels包含4K WSD/16K/64K，90%duty预测总工期31.192天，剩余16.093天，预计2026-12-16T15:00:05.513224+00:00。长阶段等待真实完整4K。

机器证据 `data/health/assistant-half-day-pretrain-review-20261130T1246.json`，SHA256 `c22ee1c94a76837266d1428a859c2038761ae1dcdc0228ad94869cf67d78d0fc`。下一检查2026-12-01T00:46:12.619001+00:00，期间无对话轮询。
