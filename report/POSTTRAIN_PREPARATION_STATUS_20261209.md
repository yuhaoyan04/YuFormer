后训练数据最新[V57](POSTTRAIN_DATA_EVIDENCE_20261210_v57.md)：161万条hash-only抽样框和来源/use聚合候选已实测，尚无正式质量release；Main运行时资格仍680/21。

最新后训练（2026-12-12）：[V67](POSTTRAIN_DISTRIBUTED_BOUNDARIES_20261212_v67.md) Main782/32、294仓库源码pins通过。RL同步rank-local失败汇合、SFT空target指标与独立后端准备/加载路径已修复。76条真实源精确机械抽取已完成，内容抽审/root裁定尚未执行；完整Trainer/GPU、来源/teacher/语义/去污染配方和能力门禁仍开放。

最新后训练状态（2026-12-10）：[V55](POSTTRAIN_FRAMEWORK_QUALIFICATION_20261210_v55.md) Main 680/21及五类CPU控制通过；[V56](POSTTRAIN_PACK_ACCOUNTING_20261210_v56.md)六scope全量数组机械审计通过。来源/use、语义/去污染、完整异步rollout与生产GPU/能力门禁仍开放；历史V53/V54是当时快照。此次未新增完整PT review。

# 后训练准备入口

最新SFT核对见[V54](POSTTRAIN_SELECTED_SCOPE_AUDIT_20261210_v54.md)：160.85万条机械审核完成，数组/mask/语义/使用权与六类release仍OPEN。原[V52](POSTTRAIN_DATA_IDENTITY_20261210_v52.md)的90源/9scope身份事实保留；RL质量不由本次SFT核对替代。

Main框架已更新至 [V53](POSTTRAIN_PREPARATION_STATUS_20261210_v53.md)：651项/14子测试及五类fresh controls实际通过；完整recipe/tokenizer/callback绑定和tiny真实GRPO/非恒定LR/nativeDCP恢复联合测试已验。[组件证据](metrics/posttrain_parallel_integration_20261210_v53.json)。生产完整Trainer、rollout服务、分片GPU及数据release仍OPEN。

[构建入口边界](POSTTRAIN_BUILDER_CONTRACT_20261210.md)、[V50 数据准备](DATA_PREPARATION_20261210_v50.md)、[V51 数据附页](DATA_PREPARATION_ADDENDUM_20261210_v51.md)。历史报告保留原时间与范围。
