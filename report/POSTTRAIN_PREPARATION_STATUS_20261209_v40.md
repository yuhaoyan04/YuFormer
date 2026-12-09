# 后训练准备状态：SFT 打包隔离与当前 CPU 资格

当前完整 SFT/RL CPU suite：**471 passed、7 subtests，93.61 秒**，实际检查于 2026-12-09T12:23:22.067560+00:00。其中 SFT pack 定向 19 项与 full 重叠，不相加；新双 CPU rank 的 native-v9 是该 full-suite 实际 artifact，保留原测量日期。这证明 Gloo/DDP/真实 TT loss 与 optimizer 的 CPU kernel，尚未验证完整 Trainer 构造、FSDP2/NCCL 或 GPU 训练。

SFT packer 现在仅接受 canonical schema 的四种训练 use，并独立拒绝 review_only、未知用途、显式隔离审核 metadata 与 reference-only 标记，即使 quality.decision 被改成 candidate。四种正常用途及十一种拒绝反例均实际执行。当前 ToolACE/UltraIF 原本就为 review，未进入正式训练；新门禁加固误改标签边界。独立 sidecar blocker registry 仍未接入 release API，不能用此补丁宣称整池质量已过关。[生产静态审计](../sft/docs/PRODUCTION_TRAIN_STEP_STATIC_AUDIT_20261209.md)还明确区分实际 Trainer 接线与未执行的 GPU 路径。

RL streaming outcome/分布统计保持 v39 通过的实现；本轮完整 CPU suite 已在当前 SFT/RL source 下重新运行。v39 的 native/durable 各 8 updates/4 SIGKILL、zero-infra 另 2 SIGKILL、五个 prefill CPU case及 driver21 仅重新核各自依赖 pin，保留原日期，**没有在本轮重跑这些实验**。budget outcome 仍 reward0，eligibility/replacement/optimizer/journal schema 不变；raw 统计指完整可评分组，不等于全部失败尝试总成本。严格 lag0、ACK、journal、KV provenance 是当前 CPU correctness reference；[bounded async 设计](../rl/docs/BOUNDED_STALENESS_ASYNC_DESIGN_20261209.md)尚未实施，不能称 GPU continuous batching 已通过。

数据复用原 v37 转换日期及 own-source/file identity。192,438 条新候选 shadow identity 有38组完全相同会话、52 excess rows；同一 first-user family 的不同约束/context/target 变体保留。两条选定 UltraIF 完整上下文确认数学/代码问题并记录 positive-supervision blocker，选定反例不能估计全池错误率。当前 packer 监督所有 assistant 轮，历史 assistant mask 政策、teacher 真值、语义质量、最终配方仍待定；整个新源保持 review-only。

Multi-IF 参考资产已 pin：4,501 行、4,445 完整三轮、Chinese454 三轮均完整。对新两源 shadow index 的 first-user family hash 零命中仅是窄检查，不代表 V5 或语义去污染。官方 grader AST/kwargs/中文错误路径仍在静态审核；未执行 grader、生成模型或能力评测，不将 schema 通过当能力分数。

**正式 SFT/RL 尚未启动。** 八卡继续留给 PT/context 链。完整交接后，才执行全尺寸真实 Trainer/FSDP2 及 rollout GPU canary；还需冻结 C0→C1→C2 paired 协议、预算、效应与保留门槛并实测。当前工程资格不能保证 STEM、指令遵循或 agentic 能力增益，也不声称复现未公开的前沿实验室配方。

机器证据：[当前组件快照](metrics/posttrain_parallel_integration_20261209_v40.json)。本快照区分 fresh v40 CPU、原日期 v39 RL 与 v37 数据/32报告工具控制，不将其伪装成重新转换整池数据的运行。
