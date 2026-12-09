# 后训练准备状态：SFT 全空目标更新修复与真实 TT 方法体资格

当前完整 SFT/RL CPU suite：**479 passed、7 subtests，96.36 秒**，实际检查于 2026-12-09T12:49:49.630505+00:00。其中 SFT 全局目标守卫定向 8 项与 full 重叠，不相加；新双 CPU rank 的 native-v10 是该 full-suite 实际 artifact，保留原测量日期。完整套件还包含独立的真实 TT 方法体补测之外的常规 CPU controls；两种证据分别绑定，不能据此宣称生产构造/FSDP2/NCCL 或 GPU 资格。

新增真实 TT 方法体补测暴露并修复了全局0 targets边界：原 SFT adapter 委托的 stock TT step 在两rank都全ignore时仍无异常、改参数、scheduler0→1。canonical packer原本阻止整批全padding，但运行时也需独立拦截。SFT adapter现在每update重置守卫，在首个forward/backward前检查 TT 已SUM-reduce的全局assistant targets，只做一次scalar同步；实际GPU性能影响待canary测量，未改活跃PT源码。guard的8项unit控制与full有重叠，其中reset控制是生命周期fixture，不冒充数值训练资格。

单独的真实方法体CPU canary已actual0：调用SFT adapter→真正TT train_step/forward body、真实tiny模型/ChunkedCE/GuardedAdamW/scheduler；使用DDP no_sync本地累计并在真正TT clip边界显式SUM，仅建模FSDP的SUM算术，不验证实际FSDP collective。两个rank的全局分母均6，preclip对serial最大差2.98e-8、参数差7.45e-9，clip一次、Adam step1。全空批次在body前拒绝，两个rank参数和scheduler都不变。手工属性与no-op checkpoint wait明确不覆盖生产构造、dataloader/release、checkpoint恢复、FSDP2/NCCL或GPU。

初始canary的scheduler class/module误接、DDP对chunked/tied head重复ready，以及helper过宽v4→v5替换误改baseline v40→v50均保留失败；未通过放宽数值/结束条件掩盖问题。真实全空更新反例另有两个rank原始scalar回执；修复后使用新目录重新运行。

SFT packer 现在仅接受 canonical schema 的四种训练 use，并独立拒绝 review_only、未知用途、显式隔离审核 metadata 与 reference-only 标记，即使 quality.decision 被改成 candidate。四种正常用途及十一种拒绝反例均实际执行。当前 ToolACE/UltraIF 原本就为 review，未进入正式训练；新门禁加固误改标签边界。独立 sidecar blocker registry 仍未接入 release API，不能用此补丁宣称整池质量已过关。[生产静态审计](../sft/docs/PRODUCTION_TRAIN_STEP_STATIC_AUDIT_20261209.md)还明确区分实际 Trainer 接线与未执行的 GPU 路径。

RL streaming outcome/分布统计保持 v39 通过的实现；本轮完整 CPU suite 已在当前 SFT/RL source 下重新运行。v39 的 native/durable 各 8 updates/4 SIGKILL、zero-infra 另 2 SIGKILL、五个 prefill CPU case及 driver21 仅重新核各自依赖 pin，保留原日期，**没有在本轮重跑这些实验**。budget outcome 仍 reward0，eligibility/replacement/optimizer/journal schema 不变；raw 统计指完整可评分组，不等于全部失败尝试总成本。严格 lag0、ACK、journal、KV provenance 是当前 CPU correctness reference；[bounded async 设计](../rl/docs/BOUNDED_STALENESS_ASYNC_DESIGN_20261209.md)尚未实施，不能称 GPU continuous batching 已通过。

数据复用原 v37 转换日期及 own-source/file identity。192,438 条新候选 shadow identity 有38组完全相同会话、52 excess rows；同一 first-user family 的不同约束/context/target 变体保留。两条选定 UltraIF 完整上下文确认数学/代码问题并记录 positive-supervision blocker，选定反例不能估计全池错误率。当前 packer 监督所有 assistant 轮，历史 assistant mask 政策、teacher 真值、语义质量、最终配方仍待定；整个新源保持 review-only。

Multi-IF 参考资产已 pin：4,501 行、4,445 完整三轮、Chinese454 三轮均完整。对新两源 shadow index 的 first-user family hash 零命中仅是窄检查，不代表 V5 或语义去污染。32,070个kwargs已静态匹配25个checker签名；缺zh code的checker在Chinese实际出现0次，不能推断已发生中文失败。中文/异常执行语义仍待runtime qualification；未执行 grader、生成模型或能力评测，不将 schema 通过当能力分数。

**正式 SFT/RL 尚未启动。** 八卡继续留给 PT/context 链。完整交接后，才执行全尺寸真实 Trainer/FSDP2 及 rollout GPU canary；还需冻结 C0→C1→C2 paired 协议、预算、效应与保留门槛并实测。当前工程资格不能保证 STEM、指令遵循或 agentic 能力增益，也不声称复现未公开的前沿实验室配方。

机器证据：[当前组件快照](metrics/posttrain_parallel_integration_20261209_v41.json)。本快照区分 fresh v41 CPU、原日期 v39 RL 与 v37 数据/32报告工具控制，不将其伪装成重新转换整池数据的运行。
