# 半日预训练运行检查

时间：2026-12-01T00:47:22.110502+00:00，同attempt c5bc01ad619700958f8fdac0967605f2/sourceAF54。正式训练与后台控制器运行中。

最新124680步/522,945,822,720labels，phase stable，train loss2.26879，TPS47867每卡，CUDA峰值67.46GiB。最新原生游标映射到stable.tokens.bin，数据reader和冻结配方未改。

498份250..124500原生结构/完整控制状态验收独立重读：六计数、164Adam计数/LR、8rank RNG一致，所有source pins及最新metadata SHA通过。实际12470个LR标量匹配；本项不是重复全浮点finite扫描，首250全数值扫描及归档另有证据。

| 域 | 120000 | 122000 | 124000 |
|---|---:|---:|---:|
| academic | 2.279289 | 2.276597 | 2.276653 |
| books | 2.556929 | 2.554000 | 2.550963 |
| chinese | 2.829997 | 2.828326 | 2.824847 |
| code | 1.068588 | 1.067865 | 1.069083 |
| encyclopedia | 2.296604 | 2.297325 | 2.293876 |
| math | 1.816120 | 1.818130 | 1.822640 |
| multilingual | 2.445572 | 2.446101 | 2.443056 |
| qa | 2.260882 | 2.259223 | 2.262260 |
| web | 2.630142 | 2.625965 | 2.627305 |
| aggregate | 2.242681 | 2.241504 | 2.241187 |

固定heldout事件prefix逐一SHA及TensorBoard重读通过。最新相对首列aggregate变化-0.07%；域回退观测：{"validation_metrics/domain/code/loss": 0.046285305793158926, "validation_metrics/domain/math/loss": 0.35898915648082674, "validation_metrics/domain/qa/loss": 0.06093119699430716}。这是早期点估计进展，不代表最终能力。

八卡util范围99–100%，温度60–74°C，ECC0，memory.failcnt历史4未增。全链路966254395392labels包含4K WSD/16K/64K，90%duty预测总工期31.118天，剩余15.519天，预计2026-12-16T13:14:14.312694+00:00。长阶段等待真实完整4K。

机器证据 `data/health/assistant-half-day-pretrain-review-20261201T0046.json`，SHA256 `381b0135a514b30e324bbdc774b4e391ef996b63fb0c9f688b1cb22700d5995d`。下一检查2026-12-01T12:46:12.619001+00:00，期间无对话轮询。
