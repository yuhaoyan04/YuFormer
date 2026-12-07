# 完整记录监督混合候选

连续供给LP允许拆开一条回答，不能直接执行。2026-12-06已实际建立全部1,597,636条SFT训练记录的只读编码位置索引，并从原始完整记录选出三套约2.5亿assistant目标的实验候选；三项child及外层owner均实际exit0。它们用于之后的配方消融，没有训练模型或冻结正式权重。

## 实际完整样本供给

[索引工具](../../tools/index_sft_candidate_encodings.py)逐条对齐原train metadata、已独立审计pack的ID/order/边界与全部profile九维分组。1,597,636条、2,169,058,854监督目标、2,462,384,492序列token；SQLite为916,201,472bytes，峰值RSS125,825,024bytes。此步骤不加载大token/label数组，不冒充重新扫描二进制。15项索引控制通过。

[选择工具](../../tools/select_sft_pilot_records.py)使用单独的BLAKE2b哈希域和显式seed选择，训练顺序仍用原独立shuffle键。先分配长阶段，再从剩余容量分配短阶段；完整对话不截断，跨阶段不重复sample。连续解只作组内目标配额，实际完整记录结果另查预算、阶段比例、语言/任务下限与来源上限；不达标就拒绝，不放松门槛。当前19项选择控制通过，旧版本不累加。

| 候选 | 总监督目标 | 8K记录/目标 | 32K记录/目标 |
|---|---:|---:|---:|
| natural_control_250m | 249925062 | 209389 / 199988435 | 15999 / 49936627 |
| balanced_code15_250m | 249905930 | 214467 / 199990755 | 24965 / 49915175 |
| balanced_code20_250m | 249907891 | 228056 / 199995781 | 31038 / 49912110 |

三者约80/20阶段目标比例，32K阶段约25%目标来自原8K短记录。这里是不同的短样本分配到后期，并未重复前期样本；若之后实验需要真正重放已训练ID，必须另设重复次数和预算，不能继承这份不重复证明。

| 候选 | 8K zh标签目标 | 32K zh标签目标 | 8K code标签目标 | 32K code标签目标 |
|---|---:|---:|---:|---:|
| 自然池内比例 | 6.0022% | 1.9685% | 10.3565% | 3.2586% |
| code15约束 | 10.4966% | 10.4101% | 15.4999% | 15.4861% |
| code20约束 | 10.4990% | 10.4201% | 20.4995% | 20.4987% |

约束候选每阶段同时要求zh标签≥10%、code≥15%或20%、math≥20%、reasoning≥20%、instruction≥15%、science≥3%，每source≤35%；内部供给计划保留小幅余量，最终仍按原实际门槛验收。自然对照采用原长度桶内来源/任务/语言比例，但阶段和短样本比例与另外两者一致；不是原池总体分布的逐token克隆。这些参数是待比较的实验假设，没有行业最优或能力收益结论。

语言与任务权重均将整条记录的assistant目标归入metadata标签。中文prompt可能配英文回答或推理，不能将表格解读为精确中文或代码token占比。科学正确性、人工偏好、任务质量和模型能力尚须独立评估。[实际选择证明](../../report/metrics/posttrain_v5_whole_record_pilot_selection_20261206_v1.json)保留每阶段完整计数、来源/任务分布、数据库SHA与执行终态。

## 重新编码与独立复核

[打包与审计工具](../../tools/materialize_pilot_record_packs.py)复用冻结的原tokenizer/assistant-only打包器，重新编码选中完整对话。8K/32K分别按128-pack对齐，准备8卡×每卡microbatch1×累积16的完整更新；尾部用无目标dummy pack补齐，不丢弃真实样本。128是本候选实验几何，不代表已经通过GPU资格。

32K来源同时包含原8K和32K记录，必须按原shuffle键全局归并。记录的原selected_curriculum等metadata保持不变；phase单独记录。独立审计先重算全部二进制及辅助文件SHA/几何，再从完整原始curated源逐条重新编码，核对IDs、全span input/labels、对话边界、EOS/padding和source窗口。双方共用冻结chat定义，并非第二套独立tokenizer实现。

另按1,048,576个监督目标生成source/task/metadata-language/原长度桶窗口；审计端从原样本重新生成并逐文件比对。窗口用于观察顺序偏差，阶段全局下限不强加给每个短窗口，末尾partial窗口单独标记。重编码和审计由[配置](../configs/posttrain_pilot_packing_20261206_v1.json)声明，最多两个不同候选CPU worker；同一候选数据库的两个phase不并行。保留原raw16GiB/effective32GiB准入、3GiB/worker RSS预算、nice15、隐藏CUDA和单线程设置。

新工具首次14项控制中有2项失败：真实审计异常触发后，挂起的SQLite游标仍保留FD，使关闭检查掩盖原身份/顺序异常；另一个fixture直接替换未出现在JSON转义字节中的中文，实际上未修改文件。已显式关闭包装generator、底层游标和归并流，并让fixture先确认字节变化。修复后的14项全部通过（17.72秒），原失败回执保留。详见[P063](../../docs/engineering/INCIDENTS.md#p063-异常路径挂起游标掩盖原始审计错误)。

原队列已完成两套8K producer与全部来源审计、两套32K producer，随后32K审计在原main内存preflight拒绝并退出1；外层失败保留。父准入与child导入/并发cgroup有时差，拒绝时没有具体child headroom，不称OOM或唯一归因。恢复采用[单任务配置](../configs/posttrain_pilot_packing_recovery_20261206_v2.json)，父准入额外留1GiB启动余量，child仍执行原16/32GiB守卫；真实PASS通过完整源/产物SHA绑定复用，只对尚无新输出的精确preflight拒绝等待新attempt，不自动重试数据错误。[P065依据](../../report/metrics/posttrain_p065_parent_child_memory_refusal_20261206_v1.json)与[原失败](../../report/metrics/posttrain_p065_original_pack_queue_failure_20261206_v1.json)并列。

实际进度以恢复controller的各child退出和独立审计终态为准；[报告快照](../../report/metrics/posttrain_v5_whole_record_pilot_pack_lane_20261206_v1.json)有明确观测时间，非实时服务。选样PASS不等于pack完成。正式SFT/RL仍等待最终数据/配方/能力审查、完整pretrain各context阶段与GPU资源交接，以及完整模型的GPU数值、吞吐和恢复资格。

## 已完成候选的窗口观察（23:17后）

自然与code15两套候选的两个phase均已实际通过全部来源审计；code20仍有阶段未结束。对这四组1,048,576目标窗口重新核验source/task/语言标签/原长度桶四维总数，并排除terminal partial窗口计算分布。code15的zh标签份额：8K完整窗口范围7.275%–13.615%，32K为5.781%–14.943%；code标签分别12.377%–20.417%和9.493%–22.341%。阶段整体仍分别通过zh≥10%、code≥15%。长阶段某个完整窗口单source最高约48.030%，阶段整体source cap仍≤35%。这些是独立shuffle后实际局部波动，不能将全阶段约束误报为每窗口保证，也没有据此变更阈值或宣布模型质量合格。原自然对照32K zh窗口约0.860%–4.670%，code约1.689%–7.316%；后续能力消融需要同时观察长短任务与这些顺序分布。

局部份额是否需要进一步约束仍是待检验的配方设计选择；当前没有工业界统一窗口阈值或能力增益结论。实际优化器update的监督目标数会随packing变化，固定目标窗口也不等同于每个update。局部统计只读取已完成独立审计的metadata窗口，不读取活跃SQLite、大二进制、原题或GPU。

## 三套候选全部完成（23:52实测）

串行recovery于2026-12-06T23:52:54.853099UTC全部结束，外层真实exit0。六个phase的producer与独立来源审计均完整通过，最大实际worker RSS834,981,888bytes；原outer1及两个main内存preflight exit1保留，没有把原失败改为PASS。完整窗口诊断现也覆盖code20；[完整机器证明](../../report/metrics/posttrain_v5_whole_record_pilot_packs_full_20261206_v1.json)保存每个来源审计SHA、计数、窗口与恢复来源。

| 候选 | 8K packs/更新数 | 32K packs/更新数 | 一遍padding后输入位置 |
|---|---:|---:|---:|
| natural | 34304 / 268 | 2048 / 16 | 348127232 |
| code15 | 34560 / 270 | 2048 / 16 | 350224384 |
| code20 | 34816 / 272 | 2048 / 16 | 352321536 |

更新数仅按本实验声明的128 packs/update计算，未执行模型更新。相近2.5亿assistant目标不等于完全相同的输入token、FLOPs、优化器更新数或实测工期；实际长注意力成本仍须GPU实测。80/20目标比例也不代表80/20更新比例：本几何下长阶段仅16次更新，不能未经计划就套用阶段warmup/decay或宣称长度课程已经训练验证。128对齐目前是实验资产几何；正式各阶段global batch、累计目标/LR视界、是否恒定输入token/update及尾部处理须在GPU资格后明确冻结。改变拓扑/累积更新几何时重新审核padding与完整更新边界，不能沿用旧运行门禁。

code20完整目标窗口zh标签份额8K约8.399%–13.345%、32K约7.683%–13.200%；code标签约16.900%–24.272%和13.726%–29.297%。32K某窗口单source最高约51.306%，全阶段单source仍≤35%。这是数据顺序的实测诊断，不是窗口质量阈值或模型收益证明。source、task、language标签统计仍有原适用边界；后续应按真实模型能力选择生产配方。
