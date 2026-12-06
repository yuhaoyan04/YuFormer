# 全量题族待审ledger

科学源全15类参考审查于2026-12-06T03:40:02UTC实际完成1599056条/6文件，111094条待审匹配、budget0。原candidate110487/review607；train109968/validation582/test544。引用来源重建自相同固定原始资产：记录命中MMLU109694、MMLU-Pro34735、ARC3353、HLE12，各来源可重叠。294个不同记录引用ID；这是文本规则的保守review，不是111094个真实污染样本或科学错误，不能把仅GPQA/HLE的历史12条当最新全范围结果。见[完整审查与出处](../../report/metrics/science_all_benchmark_source_full_20261206_v3.json)。

新增`tools/build_posttrain_family_review_ledger.py`仅接受source/canonical/all15/curated/audit/component完整终态，绑定全部父SHA及实际controller结果SHA。所有raw canonical参考hold保留；111094条all15 overlay按稳定sample ID查询完整原参考索引；91922个组件成员逐条在实际已独立审计的V3全1558716条/所有cohort中绑定原canonical family。缺行、重复、未知ID、错cohort、错source、未完成父任务或SHA变化均拒绝。

实际依赖控制器先等待all15父PASS，再沿用原raw16/effective32GiB守卫、nice15/CUDA隐藏启动。全量ledger于03:45:47UTC完成：203262个不同held families、203275个family/reason行。按原因计canonical参考分歧283族、all15基准111070族、原V3组件91922族，原因可重叠。新本地SQLite401068032 bytes、SHA1a172940261d804daa40f87bc2bb1c62d715578e59b83415fdd450da22ac874d，闭合后全SHA核验。见[完整结果](../../report/metrics/posttrain_family_review_ledger_full_20261206_v1.json)。

23项专项CPU控制0.74秒通过，独立于308主项、63项全参考工具和20项原始参考索引控制。包括真实微型父链全流程、匹配与budget并计、组件完整绑定、整池/SHA/sidecar/父终态/查询索引拒绝边界。见[资格](../../report/metrics/posttrain_family_review_ledger_cpu_20261206_v1.json)。

ledger不改原记录质量标记、不自动drop/promote或发补集release。普通坏teacher不全族传播；基准/预算、原始参考分歧和已有近重组件是不同的显式待审原因。新curation仍须消费ledger并复用完整原global pool的held-out/RL题集隔离、源跨分支/参考风险及代码奖励变体契约；不能只拿旧选中V3加科学源拼接，遗漏旧源未选中的held-out或RL任务。

之后还要对实际新选中集独立做完整all15/契约/跨源near与组件、实际assistant目标token语言/任务/长度配方、32K短replay/reencoding/pack，并等待真实pretrain完整链路/能力/资源交接及GPU资格。当前没有正式SFT/RL训练或数据release。
