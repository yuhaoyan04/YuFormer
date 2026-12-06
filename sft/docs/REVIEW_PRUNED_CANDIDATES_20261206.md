# V5候选：完整review剪除与独立字节包含证明

V4实际6683957完整输入、1600812原始science参考与1634598选中集的独立来源/消息/split/family审计通过，全15类参考规则扫描matched/review/budget均0。新近重组件仍发现4461个review组件、8145成员，包括85个跨split组件和12个SFT/RL组件；理由可重叠，不相加解释为不同组件。

[`posttrain_v4_review_pruned_subset_v1.json`](../configs/posttrain_v4_review_pruned_subset_v1.json)明确排除**全部**listed review成员，包含仅在train内部的关系和检索预算未决成员，不只删除跨split一端。旧池及所有review证据保留，不refill原source cap，不提升review，也不改消息、许可、split或顺序。剩余补集仍为candidate，不因此获得语义正确性或训练release。

[`refine_curated_candidates.py`](../../tools/refine_curated_candidates.py)提供两个独立执行入口：

- `materialize`直接复制完整原始JSONL行，只做显式review成员排除；新manifest保留原输入普查、tokenizer/roster与来源版本，并新增独立derivation。父source pins记录其历史执行版本，不宣称所有ETL源码仍是当前工作树版本。
- `audit`重新扫描完整父池到独立SQLite索引，逐个验证新输出原始行摘要、同ID/路径/相对顺序，集合必须恰好等于父池减去**全部**review成员。新文件SHA重新绑定不能掩盖回答/许可/token元数据改写、重复、漏删、额外删除或顺序变化；输入普查、继承manifest字段和监督总计另行对账。

父契约、完整family与all15证据只通过实际字节包含关系继承原声明范围。不能把旧失败family前缀、未重跑的新代码版本、词面图或未标记补集当成新的语义/科学真理证明。V5仍另跑新鲜原契约（SFT分层抽样计数、完整RL prompt）、重新监督盘点及同几何的完整近重复扫；最终pack再全部编码。

22项CPU控制0.83秒通过；实际V5于17:00物化、17:05独立字节审计通过：1634598→1626453，完整排除8145成员。SFT train1597636、validation5451、test5455；RL train17571、validation132、test208。SFT train目标元数据总计2169058854，最终新语言/任务权重以V5完整reprofile为准。

两条实际CPU流水线各最多一名worker，合计最多两名：`v5-review-pruned-pipeline-20261206-v1`依次物化/独立字节审计/新契约/重盘点；`v5-near-component-recheck-20261206-v1`复扫near并等待前线完整结束再做组件，最终严格要求零review关系/零未决成员，否则保留overlay并阻塞。nice15/CUDA隐藏/OMP1/OPENBLAS1、原raw16GiB/effective32GiB准入；新子集工具独立RSS1GiB，本地SQLite/8MiB行/最多200万条，失败attempt不覆盖。

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  "$YUFORMER_POSTTRAIN_CPU_PYTHON" tools/refine_curated_candidates.py materialize \
  --config sft/configs/posttrain_v4_review_pruned_subset_v1.json \
  --out data/posttrain/curated-20261206-v5 \
  --scratch "$YUFORMER_POSTTRAIN_SCRATCH/v5-producer-NEW-ATTEMPT"
```

当前实际V5目录已存在，示例不能覆盖；新运行须使用新output/scratch并绑定对应实际父证明。正式SFT/RL尚未开始，token配方、32K短回放、全量重新编码/pack和GPU资格仍独立。

证据：[V4完整review组件](../../report/metrics/posttrain_v4_component_review_full_20261206_v2.json)、[子集22项](../../report/metrics/posttrain_review_pruned_subset_cpu_20261206_v1.json)、[V5实际完整字节子集](../../report/metrics/posttrain_v5_review_pruned_subset_full_20261206_v1.json)。


17:39实际终态：新契约17:27、重盘点17:30、完整同几何near17:38及component17:39全部通过；V5真实1626453行、2277512候选pair复核，review_edges/review_member_rows/unresolved_reason_rows及组件数全0，两父实际exit0。P058修复覆盖真实全量零关系成功分支。结果是声明的词面规则与严格子集范围，不扩大为语义/改写穷尽或最终release。证据：[完整V5检查](../../report/metrics/posttrain_v5_complete_candidate_checks_20261206_v1.json)。
