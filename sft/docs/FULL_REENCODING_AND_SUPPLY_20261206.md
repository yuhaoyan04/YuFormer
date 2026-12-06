# V5 全量编码与联合监督供给

V5真实候选检查结束后，2026-12-06T18:26:00UTC启动六个SFT stage/split的全部重新编码。当前状态由[机器快照](../../report/metrics/posttrain_v5_full_reencoding_baselines_20261206_v1.json)给出；RUNNING不代表已完成，最终各阶段必须实际exit0、manifest完整且逐条编码与源计数对账。

[CPU监督器](../scripts/encode_candidate_baselines.py)及[配置](../configs/v5_full_reencoding_baselines_20261206_v1.json)绑定V5完整证明、实际profile、最终tokenizer和既有308项CPU资格中的真实materializer/reader/packing源码。顺序为32K train、8K train、8K validation、32K validation、8K test、32K test；只开一个CPU child，nice15、CUDA隐藏、OMP/OpenBLAS各1。每次新任务保留原raw16GiB/effective32GiB准入，不改生产环境或PT。30秒采样子进程RSS，超过3GiB则停止自有child并记录失败；这不是操作系统强制的内存峰值隔离。

每条完整对话由最终tokenizer实际重算input与assistant目标数，和metadata逐条核对；不截断超长对话，任一overlength阻塞。EOS=0、assistant-only、S+1单次shift、跨对话边界及position reset沿用原已测试packer。目标计数采用Python整数、offsets为u64，总训练监督目标2169058854超过有符号32位上限，不能在后续索引或外部接口中窄化。

输出位于声明的本机scratch：`${YUFORMER_POSTTRAIN_SCRATCH}/v5-full-reencoding-baselines-20261206-v1`。SQLite拒绝NFS/CIFS；输出和controller attempt不可覆盖。tokens.u32/targets.i32/boundaries.u32/offsets.u64、pack_records与窗口统计均在最终manifest绑定SHA。8-pack对齐只用于基线资产；正式global update可能需要重新对齐。**自然32K只含原32K样本，不包含短回放，不是最终训练配方。** 后续复用编码时仍须独立验证audit_files、完整记录边界/IDs/来源/监督目标与窗口，不因文件已生成便签发release。

启动方式（已有attempt不可重跑覆盖）：

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
TOKENIZERS_PARALLELISM=false \
PYTHONPATH="${YUFORMER_POSTTRAIN_DATA_DEPS}:sft/src:rl/src" \
nice -n 15 "${YUFORMER_DATA_PYTHON}" sft/scripts/encode_candidate_baselines.py \
  --config sft/configs/v5_full_reencoding_baselines_20261206_v1.json \
  --state data/posttrain/v5-full-reencoding-baselines-20261206-v1
```

监督器新增9项隔离CPU控制通过，覆盖真实终态路径的64位计数、计数不符、超长、非零退出、活跃源码变化、RSS超限、上游pin变化和不可覆盖attempt；全部使用明确合成回执，不冒充实际数据通过。核心308项源码未变，不重复累计或更改原资格时间。

## 联合供给诊断

过去独立的中文或代码上界不能证明两者、来源、任务和长度同时可行。[新工具](../../tools/plan_supervision_token_budget.py)只读取已经通过契约/保真/隔离审计的V5 train profile，按原stage/source/task/language聚合，排除RL及所有heldout。8K组可分给8K或32K阶段，32K组只能给32K；同一组的两个分配共享一次总容量。因而不会把一份短数据同时计作两个不重复供给。变量是assistant目标数，不是条数、输入token或pack数。

[SciPy linprog](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linprog.html)用于连续线性约束优化；本机隔离CPU测试环境实际SciPy1.18.1，highs-ds、显式threads=1、30秒solver限时，并独立重算供给/份额/等式约束残差。已有环境不变。14项CPU控制通过，包括分别有供给但联合类别份额只能支持零预算、跨阶段共享容量、长样本不进入短阶段、逐阶段语言下限、坏参数及超过2^31目标。

以下均为[配置中的假设情景](../configs/v5_supervision_supply_scenarios_20261206_v1.json)，结果见[实际联合上界](../../report/metrics/posttrain_v5_joint_token_supply_bounds_20261206_v1.json)。没有选择最终配方。

| 连续分配假设 | 最大总assistant目标上界 |
|---|---:|
| 保持自然两个长度池份额、不回放短样本 | 2169058854 |
| 阶段目标80/20，长阶段25%短样本目标，仅供给约束 | 1737797669.412 |
| 同上；每阶段zh标签≥10%、code≥15%、math≥20%、reasoning≥20%、instruction≥15%、science≥3%；单source≤35% | 934975910 |
| 同上，code下限提高到20% | 638009750 |

这些是**连续数学上界**：可以拆分一条对话，不保证完整记录选择能达到，不能向上取整当可执行预算。任务、语言均按整条记录metadata标签，非精确中文/代码/thinking-token归属，也未衡量科学正确率或这些份额的模型质量收益。阶段80/20、25%短目标及各下限只是同时约束供给的诊断，不是行业统一阈值、推荐权重或已批准生产参数。这里“不重复”还要求短记录在两阶段不重复；若之后选择真正重复既用短样本的replay，必须另冻重复上限、样本身份与总训练token预算，不能继承该容量证明。

自然stage真实全编码与独立原始来源pack审计已完整通过；下一步制定稳定哈希选择的完整记录pilot、审计实际监督token窗口与短样本份额，再依据真实base/SFT能力消融裁定质量和配方。GPU SFT/RL仍等待完整pretrain WSD/16K/64K、能力与资源交接，以及自身GPU/恢复/rollout资格。


完整实测更新：19:38六stage/split全编码完成、20:29全部原始来源到pack独立审计完成，1608542 SFT records/全split2198454191实际目标/train2169058854，均真实exit0且overlength0。元数据供给数值已由实际全编码核对，但连续LP仍可拆对话，未成为完整记录配方。自然baseline只按8-pack对齐，正式global update128及32K短目标混合必须另行物化与审计。[六阶段实证](../../report/metrics/posttrain_v5_all_sft_encoding_origin_full_20261206_v1.json)。
