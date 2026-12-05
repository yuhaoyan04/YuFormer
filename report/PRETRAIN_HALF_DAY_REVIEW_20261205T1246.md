# 半日预训练运行检查

时间：2026-12-05T12:46:45.960533+00:00，同attempt c5bc01ad619700958f8fdac0967605f2/sourceAF54。正式训练与后台控制器运行中。

最新160600步/673,605,222,400labels，phase stable，train loss2.28182，TPS48451每卡，CUDA峰值67.46GiB。最新原生游标映射到stable.tokens.bin，数据reader和冻结配方未改。

642份250..160500原生结构/完整控制状态验收独立重读：六计数、164Adam计数/LR、8rank RNG一致，所有source pins及最新metadata SHA通过。实际16062个LR标量匹配；本项不是重复全浮点finite扫描，首250全数值扫描及归档另有证据。

| 域 | 156000 | 158000 | 160000 |
|---|---:|---:|---:|
| academic | 2.261606 | 2.259333 | 2.259590 |
| books | 2.535577 | 2.535483 | 2.541522 |
| chinese | 2.805207 | 2.805187 | 2.807494 |
| code | 1.056576 | 1.054909 | 1.057278 |
| encyclopedia | 2.280814 | 2.281082 | 2.282016 |
| math | 1.806514 | 1.806375 | 1.807459 |
| multilingual | 2.406204 | 2.407398 | 2.407049 |
| qa | 2.245041 | 2.241630 | 2.243222 |
| web | 2.614001 | 2.612943 | 2.611336 |
| aggregate | 2.223505 | 2.222704 | 2.224107 |

固定heldout事件prefix逐一SHA及TensorBoard重读通过。最新相对首列aggregate变化+0.03%；域回退观测：{"validation_metrics/domain/books/loss": 0.2344526770237998, "validation_metrics/domain/chinese/loss": 0.081515274701216, "validation_metrics/domain/code/loss": 0.06646585126497406, "validation_metrics/domain/encyclopedia/loss": 0.05269469991251441, "validation_metrics/domain/math/loss": 0.05233555065993212, "validation_metrics/domain/multilingual/loss": 0.03510579447743023}。这是早期点估计进展，不代表最终能力。

八卡util范围100–100%，温度60–74°C，ECC0，memory.failcnt历史4未增。全链路966254395392labels包含4K WSD/16K/64K，90%duty预测总工期30.628天，剩余10.529天，预计2026-12-16T01:28:05.988599+00:00。长阶段等待真实完整4K。

机器证据 `data/health/assistant-half-day-pretrain-review-20261205T1246.json`，SHA256 `2a89930dd3fd17966343b0e36bffdd96c1fcd9ec20cbca5547ff573d64aaf6a9`。下一检查2026-12-06T00:46:12.619001+00:00，期间无对话轮询。
