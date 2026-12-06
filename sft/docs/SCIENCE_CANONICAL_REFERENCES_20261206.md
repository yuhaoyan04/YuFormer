# 科学源完整原始参考与canonical题族

原源已对1600812行原始参考建账，包括1756条被丢弃的teacher；此前完整cross-source审查基于严格的NFKC/空白prompt哈希，重建92个严格参考冲突族。正式curation还使用另一层现有canonical任务身份：`sha256(normalized_question(task_body(record)).encode())`。它包含casefold、空白与部分LaTeX分隔符处理，因此严格题族没有冲突不等于canonical题族没有冲突。

新增`tools/index_science_canonical_references.py`独立重读完整原Parquet，仅投影`input/expected_answer`，不解码teacher长回答；关闭pre_buffer/memory_map、1MiB buffer、batch4、逐row-group关闭。原始资产及已发布闭合SQLite完整SHA/字节绑定，按`source_row INTEGER PRIMARY KEY`顺序逐行验证旧reference contract，原strict冲突集合也须逐项相同。所有原始行参与规范题族重建，不能以保留输出1599056条代替完整1600812行。

新本地SQLite保留raw行号、稳定sample ID、严格group hash、typed expected contract hash、canonical family hash及状态，不含题面/参考原文或teacher。按sample ID/family查找有独立索引。canonical参考分歧与未解析参考形成review-only族；短/无效题面显式unreservable。普通坏teacher不对其他好回答施加全族禁用，保留P043边界。case/Unicode/公式归一化可能合并语义不同题目，结果只作保守审查证据，不判断科学答案或推理真伪。

20项独立CPU控制1.18秒通过，覆盖掉落teacher参考冲突、同题好坏回答分离、现有curation身份一致、投影/跨row-group完整顺序、源与锁/SHA/sidecar/缺行/多行/错参考/错冲突拒绝、路径隔离及RSS失败终态。见[资格回执](../../report/metrics/science_canonical_reference_cpu_20261206_v1.json)。它们独立于308项核心与63项全参考控制，不累加为训练能力。

2026-12-06T02:32UTC启动真实完整索引。实际状态以`data/posttrain/science-canonical-references-20261206-v1/reference_index_status.json`及父controller为准，终态必须`CANONICAL_RAW_SCIENCE_REFERENCE_INDEX_COMPUTED_NOT_TRAINING_RELEASE`及父PASS，闭合新SQLite的SHA/字节必须一致。资格与源码从启动至真实终态冻结。沿用nice15/CUDA隐藏、原始raw16/effective32GiB准入和3GiB RSS守卫，不占训练GPU。

全量索引完成后仍须把完整all15基准overlay、原始参考冲突、组件待审、RL完整保留题集及held-out隔离明确送入新的curation，重做实际选中输出独立all15审计及目标token配方/reencoding/pack。不存在自动补集release，旧源质量标记与生产pretrain均不回写。

真实完整索引于02:37:27UTC结束：1600812原始行、1599739 canonical族、599 alias族，283冲突族/578行，原strict92族逐项复现；无unreservable/未解析reference。源最终records中candidate383/review195，189个冲突族仍含candidate；393行位于原strict冲突之外，185行原已隔离。新curation消费前继续阻塞，见[整源与最终决定对账](../../report/metrics/science_canonical_reference_full_20261206_v1.json)。
