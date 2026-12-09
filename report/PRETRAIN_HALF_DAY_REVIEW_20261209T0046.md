# 半日预训练运行检查

时间：2026-12-09T00:47:05.098359+00:00，同attempt c5bc01ad619700958f8fdac0967605f2/sourceAF54。正式训练与后台控制器运行中。

最新188540步/790,794,076,160labels，phase decay，train loss2.12634，TPS47031每卡，CUDA峰值67.46GiB。最新原生游标映射到anneal.tokens.bin，数据reader和冻结配方未改。

754份250..188500原生结构/完整控制状态验收独立重读：六计数、164Adam计数/LR、8rank RNG一致，所有source pins及最新metadata SHA通过。实际18856个LR标量匹配；本项不是重复全浮点finite扫描，首250全数值扫描及归档另有证据。

| 域 | 184000 | 186000 | 188000 |
|---|---:|---:|---:|
| academic | 2.240139 | 2.230177 | 2.224785 |
| books | 2.498046 | 2.487156 | 2.475933 |
| chinese | 2.789244 | 2.784442 | 2.781506 |
| code | 1.058820 | 1.062231 | 1.062101 |
| encyclopedia | 2.271342 | 2.270491 | 2.269728 |
| math | 1.788304 | 1.785346 | 1.782517 |
| multilingual | 2.426648 | 2.449655 | 2.460196 |
| qa | 2.216382 | 2.211087 | 2.206756 |
| web | 2.641130 | 2.662402 | 2.670948 |
| aggregate | 2.214450 | 2.215887 | 2.214941 |

固定heldout事件prefix逐一SHA及TensorBoard重读通过。最新相对首列aggregate变化+0.02%；域回退观测：{"validation_metrics/domain/code/loss": 0.3098053383973509, "validation_metrics/domain/multilingual/loss": 1.3824782014794756, "validation_metrics/domain/web/loss": 1.1289613804448928}。这是早期点估计进展，不代表最终能力。

八卡util范围100–100%，温度60–74°C，ECC0，memory.failcnt历史4未增。全链路966254395392labels包含4K WSD/16K/64K，90%duty预测总工期30.269天，剩余6.670天，预计2026-12-15T16:51:28.970639+00:00。长阶段等待真实完整4K。

机器证据 `data/health/assistant-half-day-pretrain-review-20261209T0046.json`，SHA256 `a7a3f05cac5092d6f124cc2da783bfd6fff952de17aa8df33b6c7060f30f7765`。下一检查2026-12-09T12:46:12.619001+00:00，期间无对话轮询。
