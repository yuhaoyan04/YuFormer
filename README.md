# YuFormer

从零复现完整LLM训练流程：数据下载与治理、自训tokenizer、模型实现、八卡分布式预训练、长上下文、SFT、RL与统一评测。源码、实验结果和可复用排障经验一起维护。

[项目目录](docs/PROJECT_LAYOUT.md) · [后训练接力](docs/POSTTRAIN_READINESS.md) · [技术报告](report/TECHNICAL_REPORT.md) · [轻量指标](report/metrics/README.md) · [工程手册](docs/engineering/PLAYBOOK.md)

## 当前状态

正式模型为 **1,516,600,064 参数**：18L/H2560/FFN6912、40Q/10KV、tied embedding、滑窗/全局混合注意力、partial RoPE与65536词表BBPE。预训练使用锁定的TorchTitan v0.3.0、FSDP2、AdamW/BF16、确定性Flash全局attention与编译Flex滑窗，每次更新4,194,304 labels。

总预算 **966,254,395,392 labels**，包含4K WSD与16K/64K扩展；原启动工期约束33天。4K为218453 updates，warmup/stable/decay为11921/170770/35762；16K/64K分别7152/4768 updates，阶段间weight-only加载并重置优化器，保留25%短样本replay。预算真源见[冻结预算](experiments/e4_curriculum/results/effective_total_training_budget.json)。

**2026-12-14核查：16K完成7152/7152，但阶段链因能力门禁失败停止，64K尚未启动。** RULER与长BPB改善；RepoQA零分和academic/chinese短CE小幅回退正在诊断，见[实际结果与停止原因](report/PRETRAIN_STAGE_DIAGNOSIS_20261214.md)。2026-12-13T12:46半日报告是历史快照，不能当作实时健康；原剩余一天预测需重新计算。GPU与冻结训练环境保留至阶段验收与交接。

后训练[V84](report/metrics/posttrain_cpu_qualification_20261215_v84.json)通过完整 CPU **1217 项／74 子测试**，456 个共同源码 pin 与当前三轮八卡原生续训逐项一致。完整1.5166B八卡SFT99更新及严格完整恢复已通过；新增[原生SFT父模型冷校验](report/metrics/native_sft_parent_integrity_20261215.json)保留4119个原文件，逐参数验证FP32权重与实际训练时钟，不构造完整CPU模型。

tiny八卡RL已通过“更新一步退出→全新八进程恢复并再更新一步→第三组八进程零更新恢复”，新[同步逐item writer](report/metrics/native_rl_sync_writer_20261215.json)与实际Adam／scheduler／journal／ACK均核验。完整模型另完成actor加载、logprob对拍与反传，完整1.52B原生RL optimizer／HSDP保存恢复和GPU rollout仍在建设。已重新排除5个已知错误family，retained候选为2037train／507val；尚待重打包、完整数据质量和独立能力验收，见[剩余条件](report/POSTTRAIN_ONLINE_FORMAT_QUALIFICATION_20261215.md)。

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
