# 半日预训练运行检查

时间：2026-12-06T00:47:01.164876+00:00，同attempt c5bc01ad619700958f8fdac0967605f2/sourceAF54。正式训练与后台控制器运行中。

最新164600步/690,382,438,400labels，phase stable，train loss2.26936，TPS48427每卡，CUDA峰值67.46GiB。最新原生游标映射到stable.tokens.bin，数据reader和冻结配方未改。

658份250..164500原生结构/完整控制状态验收独立重读：六计数、164Adam计数/LR、8rank RNG一致，所有source pins及最新metadata SHA通过。实际16462个LR标量匹配；本项不是重复全浮点finite扫描，首250全数值扫描及归档另有证据。

| 域 | 160000 | 162000 | 164000 |
|---|---:|---:|---:|
| academic | 2.259590 | 2.259015 | 2.260557 |
| books | 2.541522 | 2.534477 | 2.532018 |
| chinese | 2.807494 | 2.806342 | 2.805279 |
| code | 1.057278 | 1.054978 | 1.053539 |
| encyclopedia | 2.282016 | 2.280781 | 2.278625 |
| math | 1.807459 | 1.804841 | 1.805780 |
| multilingual | 2.407049 | 2.410502 | 2.412942 |
| qa | 2.243222 | 2.243105 | 2.241463 |
| web | 2.611336 | 2.610694 | 2.611284 |
| aggregate | 2.224107 | 2.222748 | 2.222388 |

固定heldout事件prefix逐一SHA及TensorBoard重读通过。最新相对首列aggregate变化-0.08%；域回退观测：{"validation_metrics/domain/academic/loss": 0.042796511451226316, "validation_metrics/domain/multilingual/loss": 0.24483220604336609}。这是早期点估计进展，不代表最终能力。

八卡util范围100–100%，温度61–76°C，ECC0，memory.failcnt历史4未增。全链路966254395392labels包含4K WSD/16K/64K，90%duty预测总工期30.597天，剩余9.998天，预计2026-12-16T00:43:29.081507+00:00。长阶段等待真实完整4K。

机器证据 `data/health/assistant-half-day-pretrain-review-20261206T0046.json`，SHA256 `4560648cdcf6cd9135c7f42ec99768f04051f67bce08221af2e5ec80b6b6f758`。下一检查2026-12-06T12:46:12.619001+00:00，期间无对话轮询。
