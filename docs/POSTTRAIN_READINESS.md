# 后训练就绪状态

2026-12-15当前快照。八卡用于独立后训练诊断。正式PT链仍在16K step7152能力门禁停止，64K未启动；正式数据release与全量后训练未放行。

| 环节 | 已执行结果 | 尚未完成 |
|---|---|---|
| Main CPU | V80完整1105项／66子测试，A648/50、B457/16；425计划、428运行时、427共同pins一致 | CPU结构资格不能替代实际总体数据质量和GPU能力 |
| 完整基模SFT | 1.5166B、8 H800、HSDP2×4、4K Flex；真实2042条子集完成96更新，48/96全态保存，新进程恢复96/游标768/调度器96 | 完整总体语义release、正式配方与更长持续负载 |
| 保存内存 | 同步逐item文件；真实pilot训练PSS16.23GB、恢复评测13.33GB | pinned异步全尺寸保存与长期文件数量负担 |
| 数据 | 90文件／1,626,453行历史机械审计；24条有偏语义诊断发现11个须隔离family；隔离后重新编码并完整pack记账 | 八项质量release，包括答案正确性、指令遵循及全部历史assistant监督回合；未知不能算PASS |
| RL | 10.75M tiny模型实际八卡构造和一次train_step通过，32全局action tokens；no-grad后FSDP reshard修复 | 实际Trainer.train、两版本online rollout/权重ACK/DCP恢复组合、完整1.52B及吞吐 |
| 效果 | 固定507条heldout PPL3.4708→2.7303、四域NLL下降；64条程序生成题聊天协议有效0→54 | 指定格式仍0/64，并发现算术错误；须修复指令/答案质量，再做正式生成能力与保留能力对照 |

真实pilot用33份逐文件字节等同Git `6b665f2`的冻结SFT源码，不替当前Main语义门禁签发资格。报告、逐域结果和96步曲线见[GPU验收](../report/POSTTRAIN_GPU_QUALIFICATION_20261215.md)；当前CPU范围见[V80机器摘要](../report/metrics/posttrain_cpu_qualification_20261215_v80.json)。

全量数据仍须按当前源码重新绑定raw→global→reservation→curation→audit→pack身份；训练按有效assistant targets核验来源、任务、语言与长度配比。qualification子集不能变成正式质量release，最终答案匹配也不能证明全部推理和历史回答正确。候选评估框架[草稿PR #1](https://github.com/yuhaoyan04/YuFormer/pull/1)尚未合入Main。

原PT停止原因见[长阶段诊断](PRETRAIN_STAGE_DIAGNOSIS_20261214.md)。旧工作记录保留于[历史快照](https://github.com/yuhaoyan04/YuFormer/blob/6b665f2039d614b511d12c6702ff331ab39c0bcb/docs/POSTTRAIN_READINESS.md)，不作为当前训练状态。
