# YuFormer

最新后训练：[V71真实训练循环与数据证据链](report/POSTTRAIN_FULL_LOOP_AND_DATA_EVIDENCE_20261213_v71.md)，Main完整CPU918项/54子检查、326仓库源码pins通过。真实tiny loader/DCP manager构造接口已修复；真实Trainer.train的CPU/Gloo method-shell、journal/DCP/ACK及非空blocker物化回归已测。独立native预算快照33/9、真实audit/reservation CLI合同8/2通过。完整Trainer构造、实际数据release、1.52B/GPU及能力仍待验。

从数据治理、自训 tokenizer、模型实现，到八卡预训练、长上下文和后训练的可审计 LLM 工程项目。

**2026-12-13：1.5166B 正式训练已进入 16K。** 4K 已完成218453步/916.258291712B labels，16K 当前1710/7152步；累计923.430551552B/966.254395392B（95.5681%）。16K宏CE1408→1536→1664为2.054538753→2.054113434→2.053354290，九域均较1408步改善；每域64样本/1048576目标tokens，无逐文档CI。第1710步loss1.70444；第1700步grad0.1834、每卡TPS40540、MFU43.73%、allocated峰值68.96GiB；八卡100%、58–71°C、ECC0、无观察器告警。342个LR观测匹配，root复算最新余弦值和第1664步六native计数/164Adam控制数量；八rank初始化weight-only/reset一致。非全张量finite/RNG engine/origin/capability资格，P201仍OPEN。训练更新预计余2.196天、UTC12月15日05:34左右；最终能力评测另计，整链路完成时间UNKNOWN。见[半日报告](report/PRETRAIN_HALF_DAY_REVIEW_20261213T0046.md)与[机器快照](report/metrics/pretrain_halfday_status_20261213T0046.json)。

| 入口 | 内容 |
|---|---|
| [技术报告](report/TECHNICAL_REPORT.md) | 当前架构、数据、选型、预算、结果与限制 |
| [实验数据](report/metrics/README.md) | 验证曲线、规模实测、机器快照与来源哈希 |
| [工程经验手册](docs/engineering/PLAYBOOK.md) | 数据、内存、训练、恢复、评测与后训练排障 |
| [异常案例库](docs/engineering/INCIDENTS.md) | 症状、根因、修复、验证及可迁移规则 |
| [维护规范](docs/engineering/REPOSITORY_MAINTENANCE.md) | 发布、清理、证据保留与训练冻结边界 |

[V66 长阶段诊断准备](report/LONG_CONTEXT_CPU_READINESS_20261212_v66.md)：阶段合同38项合成测试；实际production RoPE的4K/16K/64K CPU观测完成。完整阶段collector仍OPEN，非GPU或能力放行。

[V65 审核工具与监测准备](report/POSTTRAIN_REVIEW_TOOLING_20261212_v65.md)：隔离工具28/14/11项通过，三候选均保留review；长阶段观察器适配仍OPEN。运行时代码仍V64的755/29，未新增GPU或正式数据资格。

[V64 运行时代码CPU资格](report/POSTTRAIN_BOOTSTRAP_AND_ASSET_REUSE_20261210_v64.md)：755项/29子检查，临时模型生命周期和资产复用合同通过；1.52B/GPU/fullconstructor/正式数据与能力仍待验。

历史[V63 shadow DCP / 标注绑定](report/POSTTRAIN_SHADOW_DCP_AND_REVIEW_BINDING_20261210_v63.md)：主线完整CPU739项/25子检查；真实tiny独立worker的GRPO/DCP/实际权重ACK、加载失败保旧head和双向IPC边界通过。1.52B/GPU、fullconstructor、数据release和最终能力仍开放。

历史[V62 Main CPU 资格](report/POSTTRAIN_TOOL_JSON_CONTRACT_20261210_v62.md)：709 项/21 子检查通过，含严格工具 JSON 校验；V60 五类独立控制保留原范围。[V56 全量数组审计](report/POSTTRAIN_PACK_ACCOUNTING_20261210_v56.md)：160.85 万条、六 scope、24.313 GB 机械检查完成。正式后训练的数据质量/使用权、完整异步 rollout 和 GPU 门禁仍待验收。

[V61 真实样本核验](report/POSTTRAIN_SELECTED_MASK_AND_SEMANTICS_20261210_v61.md)：8K/32K 共 19 条源记录与打包 mask 一致；私有语义抽审发现内容问题及审核误报，仍在复核，未签发正式后训练放行。

## 当前训练

- 模型：1,516,600,064 参数，18L/H2560/FFN6912，40 Q / 10 KV heads，混合滑窗与全局注意力，自训 65536 词表 BBPE。
- 后端：锁定 TorchTitan v0.3.0、FSDP2、AdamW，确定性 Flash 全局 attention 与编译 Flex 滑窗。每次更新 4,194,304 labels。
- 总预算：**966,254,395,392 labels（约 0.966T），包含 4K WSD、16K 和 64K**；启动工期上限 33 天。
- 4K：218453 updates，warmup/stable/decay 为 11921/170770/35762，peak LR 1e-4、末端比例 0.1。
- 16K/64K：7152/4768 updates，各自 warmup 与 cosine decay，25% 短样本 replay。阶段间只加载权重，同阶段恢复完整状态。
- 4K实际完成；16K运行中，64K等待阶段与能力门禁。最终长短能力仍待验。

预算真源：[effective_total_training_budget.json](experiments/e4_curriculum/results/effective_total_training_budget.json)。其中启动标记属于冻结前快照，不能随运行状态修改；当前状态见带时间的 [metrics](report/metrics/README.md)。

## 目录与完成边界

| 目录 | 作用与状态 |
|---|---|
| `data-process/`、`tokenizer/` | 正式三阶段数据和 64K tokenizer 已准备并验收 |
| `model/`、`pretrain/` | 生产1.5166B已过八卡资格，4K完成、16K运行中 |
| `midtrain/`、`eval/` | 长阶段数据和八卡系统/恢复已通过；最终能力待测 |
| `sft/` | release gate、optimizer/RNG/DCP恢复与预更新窗口准入已接线，当前V71 SFT/RL完整CPU suite918项/54子检查通过；全量真实数据 release、正式 GPU 训练与能力验收仍待完成 |
| `rl/` | 原生 CPU GRPO、actor/journal 恢复已有实测；tiny CPU独立缓存采样→GRPO→DCP/ACK及同次运行恢复、并发一致性已联合验证；1.52B/GPU与高吞吐异步rollout待验，外部verl/SGLang环境仍BLOCKED |

E1 scaling NRMSE 3.663% 超过预注册 3% 门槛，保留 FAIL 和用户豁免。短时筛查、系统资格、训练期验证及最终能力分别报告。

## 环境与复现

生产依赖见 [backend.lock.json](pretrain/backends/torchtitan/backend.lock.json)，各目录 README 和 `docs/` 说明入口。RL 使用独立环境。源码、配置、测试、正式 tokenizer 和轻量指标进入 Git；大型语料、权重与运行归档通过外部资产和哈希管理。克隆源码不自动获得全部训练资产，也不构成启动重复正式训练的指令。

参考工程：[ZGCM-1](https://github.com/zgcagi/ZGCM-1)。历史材料的日期表示当时事实，当前状态以上述快照为准。

[V54 来源与划分审核](report/POSTTRAIN_SELECTED_SCOPE_AUDIT_20261210_v54.md)保留完整来源/roster证据；V56补齐数组机械核对。答案语义、逐样本掩码保真、工具数据混合及正式release仍待完成。

[V57 数据证据](report/POSTTRAIN_DATA_EVIDENCE_20261210_v57.md)：全量hash-only抽样框和来源/use聚合候选已构建并核验；逐row归因、语义/teacher、使用权与正式release仍待完成。

[V59 实际分层抽样](report/POSTTRAIN_PILOT_FRAME_AUDIT_20261210_v59.md)：147条定位通过，实际读1.028GB hash-only数据、RSS约40MiB；原始回答语义与实际mask审核尚待完成。
