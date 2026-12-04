# 轻量实验数据

- [当前运行快照](latest_pretrain_status.json)：最近完整半日复核的观测，保留逐域回升和未完成项。
- [逐域验证 CSV](pretrain_validation.csv)：每个实际验证 step 的九域 loss、宏平均、训练 labels 和原验收记录 SHA。
- [最初规模筛查](model_size_initial_screen.csv)：旧后端24步筛查，不能当作当前后端生产资格。
- [生产阶段吞吐](qualified_stage_throughput.json)：实际 canary 与长阶段系统资格的预算预测，不代表最终能力。
- [来源清单](provenance.json)：每份本地机器证据和导出文件的 SHA256、字节数。

在有完整本地证据的工作区运行 `python tools/export_pretrain_report.py` 更新；只读取证据并写 README、技术报告及本目录，不加载权重、不启动训练、不更改冻结输入。曲线由 `tools/plot_pretrain_metrics.py` 输出独立 SVG。

`data/` 路径指外部资产，Git 不包含语料、权重、DCP shard 或 TensorBoard 事件。当前快照并非远端服务，不随后台训练实时变化。冻结 JSON 的准备时点标记保留原样，当前运行状态看本目录的 `reviewed_at`。所有质量结论的范围遵循技术报告。

新增[独立全选中候选契约审计](posttrain_candidate_contract_audit_20261204_v1.json)覆盖1018347条，仍非语义/任意改写无污染证明或训练release。

P032：[短中文长度过滤回放](posttrain_short_prompt_length_fix_20261204_v1.json)、[历史1932条重建](posttrain_short_prompt_review_recovery_20261204_v1.json)。它们仅证明按证据恢复为待审，不是质量通过率或训练数据自动准入。


新增[141项CPU资格](posttrain_cpu_qualification_20261204_v11.json)、[全pack计数/边界/ID审计](posttrain_packed_full_accounting_20261204_v1.json)、[在线RL静止边界恢复/真实CPU子进程SIGKILL](online_rl_durable_cpu_20261204_v2.json)、[当前源码在线控制v4](online_grpo_cpu_20261204_v4.json)及[可学习正对照v4](online_grpo_positive_control_cpu_20261204_v4.json)。它们不覆盖正式GPU后训练或下游能力。前轮[140pass/1fail记录](posttrain_cpu_failure_20261204_v10.json)保留，重测通过不等于偶发校准根因已修复。


最新[145项SFT/RL CPU检查](posttrain_cpu_qualification_20261204_v12.json)与[候选DAG 6项CPU反例](candidate_controller_cpu_qualification_20261204_v1.json)分开计数。[新增MMLU/MMLU-Pro全池扫描](posttrain_additional_benchmark_audit_20261204_v1.json)发现11506条声明策略命中，保留[独立题目文本确认](expanded_benchmark_overlap_confirmation_20261204_v1.json)和[训练数据阻塞项](posttrain_expanded_heldout_blocker_20261204_v1.json)，不把每条规则命中都称为语义污染。[Core/Gen全量metadata](infinity_core_gen_metadata_inventory_20261204_v1.json)为上游行标签，不能替代实际监督token配比。


[独立辅助工具22项CPU资格](posttrain_auxiliary_cpu_qualification_20261204_v1.json)含16项近重复审查和6项既有候选DAG反例，与145项SFT/RL分开统计。[固定参考文本1000对检索控制](posttrain_lexical_near_retrieval_control_20261204_v2.json)1000/1000配对检回，只是声明扰动/seed下的词面检索，不代表模型准确率或语义近重证明。全V2候选池图仍未运行。[v4缓存操作回执](posttrain_completed_cache_advice_20261204_v4.json)保留旧独立候选文件resident/字节/stat证据，v3仍为SKIPPED。
