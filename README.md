# YuFormer

从数据治理、自训 tokenizer、模型实现，到八卡预训练、长上下文和后训练的可审计 LLM 工程项目。

**2026-12-10：1.5166B 正式预训练在八张 H800 上运行。** 最近实际复核为 00:46 UTC：196520 updates、824.264622B labels（85.3051%），4K decay；该时点预测全链路约 30.12 天、剩余约 5.52 天，含未执行长阶段。最新验证宏 CE 2.202177286；web 相对 192k 端点回升约 0.04487%，保持观察。该快照不是实时状态，最终能力仍待验。

| 入口 | 内容 |
|---|---|
| [技术报告](report/TECHNICAL_REPORT.md) | 当前架构、数据、选型、预算、结果与限制 |
| [实验数据](report/metrics/README.md) | 验证曲线、规模实测、机器快照与来源哈希 |
| [工程经验手册](docs/engineering/PLAYBOOK.md) | 数据、内存、训练、恢复、评测与后训练排障 |
| [异常案例库](docs/engineering/INCIDENTS.md) | 症状、根因、修复、验证及可迁移规则 |
| [维护规范](docs/engineering/REPOSITORY_MAINTENANCE.md) | 发布、清理、证据保留与训练冻结边界 |

[V52 后训练数据身份实测](report/POSTTRAIN_DATA_IDENTITY_20261210_v52.md)：90 源与六份 roster 一次核对完成；质量/使用权 release 未签发；[V53 Main CPU 资格](report/POSTTRAIN_PREPARATION_STATUS_20261210_v53.md)为651项/14子测试，五类fresh controls已复验。

## 当前训练

- 模型：1,516,600,064 参数，18L/H2560/FFN6912，40 Q / 10 KV heads，混合滑窗与全局注意力，自训 65536 词表 BBPE。
- 后端：锁定 TorchTitan v0.3.0、FSDP2、AdamW，确定性 Flash 全局 attention 与编译 Flex 滑窗。每次更新 4,194,304 labels。
- 总预算：**966,254,395,392 labels（约 0.966T），包含 4K WSD、16K 和 64K**；启动工期上限 33 天。
- 4K：218453 updates，warmup/stable/decay 为 11921/170770/35762，peak LR 1e-4、末端比例 0.1。
- 16K/64K：7152/4768 updates，各自 warmup 与 cosine decay，25% 短样本 replay。阶段间只加载权重，同阶段恢复完整状态。
- 长阶段系统与数据资格通过；正式长阶段和长短能力验收等待真实父阶段完成。

预算真源：[effective_total_training_budget.json](experiments/e4_curriculum/results/effective_total_training_budget.json)。其中启动标记属于冻结前快照，不能随运行状态修改；当前状态见带时间的 [metrics](report/metrics/README.md)。

## 目录与完成边界

| 目录 | 作用与状态 |
|---|---|
| `data-process/`、`tokenizer/` | 正式三阶段数据和 64K tokenizer 已准备并验收 |
| `model/`、`pretrain/` | 生产 1.5166B 已过八卡资格，正式 4K 运行中 |
| `midtrain/`、`eval/` | 长阶段数据和八卡系统/恢复已通过；最终能力待测 |
| `sft/` | release gate、optimizer/RNG/DCP恢复与预更新窗口准入已接线，当前 V53 SFT/RL CPU suite 651 项及 14 个 subtests 实测通过；全量真实数据 release、正式 GPU 训练与能力验收仍待完成 |
| `rl/` | 原生 CPU GRPO、actor/journal 恢复已有实测；GPU与实际在线采样接线待验，外部verl/SGLang环境仍BLOCKED |

E1 scaling NRMSE 3.663% 超过预注册 3% 门槛，保留 FAIL 和用户豁免。短时筛查、系统资格、训练期验证及最终能力分别报告。

## 环境与复现

生产依赖见 [backend.lock.json](pretrain/backends/torchtitan/backend.lock.json)，各目录 README 和 `docs/` 说明入口。RL 使用独立环境。源码、配置、测试、正式 tokenizer 和轻量指标进入 Git；大型语料、权重与运行归档通过外部资产和哈希管理。克隆源码不自动获得全部训练资产，也不构成启动重复正式训练的指令。

参考工程：[ZGCM-1](https://github.com/zgcagi/ZGCM-1)。历史材料的日期表示当时事实，当前状态以上述快照为准。

[V54 SFT全量机械审核](report/POSTTRAIN_SELECTED_SCOPE_AUDIT_20261210_v54.md)：160.85万条/6scope已核对，修复逐字节readline后383.58秒完成；数组/mask、语义、工具数据混合与正式release仍待完成。Main框架保持651/14。
