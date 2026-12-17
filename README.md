# YuFormer

从零复现完整LLM训练流程：数据下载与治理、自训tokenizer、模型实现、八卡分布式预训练、长上下文、SFT、RL与统一评测。源码、实验结果和可复用排障经验一起维护。

[项目目录](docs/PROJECT_LAYOUT.md) · [后训练接力](docs/POSTTRAIN_READINESS.md) · [技术报告](report/TECHNICAL_REPORT.md) · [轻量指标](report/metrics/README.md) · [工程手册](docs/engineering/PLAYBOOK.md)

## 当前状态

2026-12-17新增八卡 **HSDP 2×4 的真实全局 token 梯度对照**：两轮累积、跨 rank 不同 target 数与局部零 target，生产 loss／FSDP 归约后的 SGD 更新与拼接批次 oracle 一致；全局零 target 被 SFT guard 拒绝。这只验收选定的数值接缝，未执行完整 Trainer 分母组装。基模全部 165 个 state tensor 的名称／形状／dtype 与配置、实际 tokenizer SHA／词表／EOS／往返编码已核对；实际权重行为评测及正式 64K、SFT／RL 仍待放行。

正式模型为 **1,516,600,064 参数**：18L/H2560/FFN6912、40Q/10KV、tied embedding、滑窗/全局混合注意力、partial RoPE与65536词表BBPE。预训练使用锁定的TorchTitan v0.3.0、FSDP2、AdamW/BF16、确定性Flash全局attention与编译Flex滑窗，每次更新4,194,304 labels。

总预算 **966,254,395,392 labels**，包含4K WSD与16K/64K扩展；原启动工期约束33天。4K为218453 updates，warmup/stable/decay为11921/170770/35762；16K/64K分别7152/4768 updates，阶段间weight-only加载并重置优化器，保留25%短样本replay。预算真源见[冻结预算](experiments/e4_curriculum/results/effective_total_training_budget.json)。

**2026-12-14核查：16K完成7152/7152，但阶段链因能力门禁失败停止，64K尚未启动。** RULER与长BPB改善；RepoQA零分和academic/chinese短CE小幅回退正在诊断，见[实际结果与停止原因](report/PRETRAIN_STAGE_DIAGNOSIS_20261214.md)。2026-12-13T12:46半日报告是历史快照，不能当作实时健康；原剩余一天预测需重新计算。GPU与冻结训练环境保留至阶段验收与交接。

2026-12-16 的合并基线在同一份 504 项绑定源码快照下通过完整 CPU **1517 项／74 子测试**：数据/SFT/tools 861／50、RL 656／24。完整 **1.5166B 八卡原生 RL** 已实测“更新1→新进程恢复并更新2→第三组进程零更新/零采样恢复”，状态、ACK和版本时钟通过；使用合成任务、KL=0，仍需真实奖励与高效GPU rollout验收。见[最新诊断与边界](report/PRETRAIN_POSTTRAIN_DIAGNOSTICS.md)及[轻量结果](report/metrics/pretrain_posttrain_diagnostics.json)。

独立 **4K 注意力诊断臂已完成 256 步**，消费 1,073,741,824 labels；最后 240→256 的八卡原生保存、全 rank 取样前状态及原始 accounting 已独立核验。19 段状态链及后 15 段真实关闭事件已完成结果汇总；验证 PPL（step64→256）7.69527→7.69339，基本持平。legacy对照也已完成256步；17帧真实全态链、136份关闭记录和后15段真实事件已通过原数值producer与独立复核，原 short_core／RepoQA FAIL 保留，正式 64K 尚未开始。OpenCoder 四片已完成结构合并与独立输出对账，但固定 24 条诊断已落地私有题族 hold：10 BLOCK／6 REVIEW／8条仅样本级静态接受，未知项为0；这不能估计全库错误率或放行。数学十片已完成源侧处理及元数据复核，14份真实数据处理元数据已通过版本化消费验证和三项拒绝测试；过滤沿用源布尔标记，未在本地重跑 MathVerify，详见[最新诊断](report/PRETRAIN_POSTTRAIN_DIAGNOSTICS.md)。

合并候选改变了原生SFT身份源码中的三份，旧版完整SFT99步GPU证据不自动转移；新身份资格仍待完成。当前2037 train／507 validation retained流尚待当前源码重建、重打包和质量release。正式后训练继续等待64K基模及数据放行，CPU/合成RL诊断不代表正式能力增益。旧[V85资格](report/metrics/posttrain_cpu_qualification_20261215_v85.json)、[SFT父模型冷校验](report/metrics/native_sft_parent_integrity_20261215.json)保留历史源码范围。

## 入口

| 流程 | 目录 |
|---|---|
| 下载、清洗、去重与数据配比 | [data-process](data-process/README.md) |
| BBPE与聊天模板 | [tokenizer](tokenizer/README.md) |
| 原生模型 | [model](model/README.md) |
| 分布式预训练与恢复 | [pretrain](pretrain/README.md) |
| 长上下文 | [midtrain](midtrain/README.md) |
| 指令数据与监督微调 | [sft](sft/README.md) |
| 问题集、verifier、rollout与GRPO/DAPO | [rl](rl/README.md) |
| 冻结基准与结果审计 | [eval](eval/README.md) |
| 配方、实际结果与限制 | [report](report/README.md) |

生产依赖见[后端锁](pretrain/backends/torchtitan/backend.lock.json)。各阶段README说明入口，外部资产经环境变量和manifest声明。克隆仓库不自动获得语料/权重，也不构成启动重复正式训练的指令。RL环境与PT隔离，不原地混装依赖。

## 研究与工程记录

[轻量指标](report/metrics/README.md)保存曲线、规模实测与来源身份；[异常索引](docs/engineering/INCIDENTS.md)和完整机器记录保留44条历史、268条近期案例。[历史索引](docs/engineering/HISTORY_INDEX.md)指向移出当前目录的117份旧报告与107份原始日志，Git历史中的原件不改写。原始语料、权重、DCP、运行日志和可再生缓存不继续堆进源码仓库。

E1 scaling NRMSE 3.663%超过预注册3%门槛，保留FAIL和用户豁免。短时筛查、系统资格、训练验证和最终能力使用不同结果口径。参考工程：[ZGCM-1](https://github.com/zgcagi/ZGCM-1)。

当前集成代码修复了checkpoint工厂忽略YAML async_mode的问题，4组真实工厂测试通过；旧1517项完整回归保留原源码范围。代码四片＋数学十片的全量合并与约6.83 GB独立完整性审计已通过，得到457,264条训练候选／约6.04亿serialized tokens；新抽样确认错误，题族隔离、去污染和语义放行仍在推进，正式SFT／RL未启动。
