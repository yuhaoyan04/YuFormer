# 项目报告索引

当前后训练：[V74来源闭包与数据边界](POSTTRAIN_SOURCE_LINEAGE_20261213_v74.md)，Main984/56、393计划/396运行时pins、339公开源码pins；真实数据重建、release和GPU/能力资格仍待完成。

当前主报告为 [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md)，机器快照和曲线数据在 [metrics](metrics/README.md)。真实问题、修复和迁移经验统一收录 [工程案例库](../docs/engineering/INCIDENTS.md)。

当前运行复核见 `PRETRAIN_HALF_DAY_REVIEW_*.md`，按UTC文件时间选择最近一份；每份保留其实际状态和单域观察。[外围恢复](PRETRAIN_OUTER_SUPERVISOR_RECOVERY_20261118.md) 和 [仓库维护](REPOSITORY_MAINTENANCE_20261123.md) 记录对应事件。

其余带日期的研究、审计、提案和执行日志表示当时的事实，可能包含已被后续实验替代的候选、未启动状态或失败。它们是研究证据，不能覆盖当前主报告或被当作当前生产启动说明。重量级历史文件已由.gitignore隔离；完成本次清理的原文件尺寸和metadata SHA见 `metrics/cleanup_20261123.json`。

最新后训练数据诊断：[V61 真实 mask / 语义抽审](POSTTRAIN_SELECTED_MASK_AND_SEMANTICS_20261210_v61.md)，19 条真实 mask 匹配；质量门禁仍开放。

## 训练效果专项审计（2026-11-30）

[工业实践与训练效果对照](INDUSTRY_TRAINING_QUALITY_COMPARISON_20261130.md)：实际CE/PPL、日志尖峰与缺失的公开下游证据；包括独立曲线、指标CSV和待执行补测规范。

## 后训练并行准备（2026-12-04）

[动态准备状态](POSTTRAIN_PREPARATION_STATUS_20261204.md)、[SFT数据/框架](../sft/docs/PREPARATION_20261204.md)、[工业RL方案与限制](../rl/docs/INDUSTRIAL_PLAN_20261204.md)。CPU闭环与候选数据治理已有实际证据，正式GPU后训练仍待资格。


历史框架修复：[V62 工具 JSON 契约](POSTTRAIN_TOOL_JSON_CONTRACT_20261210_v62.md)，Main709/21；明确 RL 64MiB/CPU/DP1 可达性阻塞。

历史后训练：[V63 shadow DCP / 标注绑定](POSTTRAIN_SHADOW_DCP_AND_REVIEW_BINDING_20261210_v63.md)，主线739/25，保留逐轮失败与数据资产重复下载更正。

历史后训练：[V64 生命周期/资产合同](POSTTRAIN_BOOTSTRAP_AND_ASSET_REUSE_20261210_v64.md)，Main755/29；[GPU设计](../rl/docs/GPU_HANDOFF_DESIGN_20261210.md)仅作后续资格提案。

最新PT：[2026-12-11 00:46UTC](PRETRAIN_HALF_DAY_REVIEW_20261211T0046.md)，204500步/88.7691%，运行健康、九域改善，最终能力仍待验。

最新PT：[2026-12-11 12:46UTC](PRETRAIN_HALF_DAY_REVIEW_20261211T1246.md)，208500步/90.5054%，运行健康、九域改善，最终能力仍待验。

最新PT：[2026-12-12 00:46 UTC](PRETRAIN_HALF_DAY_REVIEW_20261212T0046.md)，212520步/92.2504%，运行健康、九域改善，最终能力待验。

历史后训练：[V65审核工具与长阶段观察器准备](POSTTRAIN_REVIEW_TOOLING_20261212_v65.md)，Core755/29保持，隔离工具28/14/11；三候选review、正式数据/GPU/能力及长阶段观察器适配仍待完成。

最新PT：[2026-12-12 12:46 UTC](PRETRAIN_HALF_DAY_REVIEW_20261212T1246.md)，216520步/93.9867%，运行健康、九域改善，最终能力待验。
