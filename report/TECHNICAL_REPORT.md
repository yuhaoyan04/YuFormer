后训练数据最新[V57](POSTTRAIN_DATA_EVIDENCE_20261210_v57.md)：161万条hash-only抽样框和来源/use聚合候选已实测，尚无正式质量release；Main运行时资格仍680/21。

最新PT完整复核（2026-12-10 12:46UTC）：200520 updates /87.0415%，20万步九域宏CE2.191683292，九域较19.6万步均改善；八卡98–99%利用率，无监督告警。预测PT及16K/64K余4.97天，长阶段尚未启动，不是最终能力验收。见[半日报告](PRETRAIN_HALF_DAY_REVIEW_20261210T1246.md)/[指标](metrics/pretrain_halfday_status_20261210T1246.json)。

最新后训练状态（2026-12-10）：[V55](POSTTRAIN_FRAMEWORK_QUALIFICATION_20261210_v55.md) Main 680/21及五类CPU控制通过；[V56](POSTTRAIN_PACK_ACCOUNTING_20261210_v56.md)六scope全量数组机械审计通过。来源/use、语义/去污染、完整异步rollout与生产GPU/能力门禁仍开放；历史V53/V54是当时快照。此次未新增完整PT review。

# YuFormer 阶段性技术报告

数据更新（V54）：160.85万条SFT机械审核完成，逐字节readline缺陷已修。未读最终数组、未签数据release；工具专项和正式长SFT配比仍待准入。见[V54报告](POSTTRAIN_SELECTED_SCOPE_AUDIT_20261210_v54.md)。

后训练更新（2026-12-10）：Main完整CPU回归651项/14子测试、124.32秒、394 pins，五项fresh controls均完成；tiny真实GRPO/Adam/非恒定LR与nativeDCP/journal恢复联合通过。完整Trainer、GPU、正式数据release和下游能力仍OPEN。见[V53](POSTTRAIN_PREPARATION_STATUS_20261210_v53.md)。

以下预训练曲线与表格保留原始复核时间；本次后训练发布没有新增PT观测。最新已发布PT观测为2026-12-10 00:46 UTC，见[当前运行快照](metrics/latest_pretrain_status.json)。

更新依据：2026-12-09T12:46:12.833018+00:00 的完整半日复核。原始复核状态 **HALF_DAY_REVIEW_DOMAIN_REGRESSION_REQUIRES_ATTENTION**。

**2026-12-09：1.5166B 正式预训练正在八张 H800 上运行。** 最近半日复核为第 192520 步，已消费 807.487B training labels，处于 decay 阶段；全链路预计 30.18 天，剩余约 6.08 天。这是运行时预测，最终能力尚未完成。最新验证聚合 loss 2.210347，逐域回升观察为 `{"validation_metrics/domain/code/loss": 0.08264169689453649, "validation_metrics/domain/multilingual/loss": 0.15073445007074415, "validation_metrics/domain/web/loss": 0.26399727852948196}`。

## 数据与架构

正式三阶段数据在完整流、实际消费前缀配比、重叠、顺序和 tokenizer 绑定审计后冻结。统计使用最终 tokenizer 的 training labels；参考 token 用于选取和容量估算，不能替代训练预算。当前独特源集合约 821.290B reference tokens，不能称为 966B 独特训练 tokens。

模型为 1,516,600,064 参数、18L/H2560/FFN6912、40Q/10KV、head dim 64，SwiGLU、RMSNorm、QK normalization、tied embedding，每六层设置全局 attention，其余滑窗。最终 64K BBPE tokenizer 固定 SHA `5dd6bb3f9f587c301e2bb6bb8c987b725fa04d5c49230849038c7d7ec8c5cf9e`，EOS=0。配置见 [生产模型](../model/configs/pretrain_final_model_configs.yaml)。

## 规模实验与选型

八卡初筛比较 1B–5B，并保留实际 OOM、分配器抖动和短时测量限制。下表来自初始后端、24 updates、16 个稳态点，预算为单独 1T；它不能与后来确定性 Flash/Flex 生产结果混成同一后端的加速比。

| case / batch | 参数量 | P10 tokens/s/卡 | 1T 天数，duty .9 | 观测状态 |
|---|---:|---:|---:|---|
| baseline_053b_b8 | 530107904 | 74767.578125 | 21.500098416700503 | PASS_SCREENING |
| size_15b_b8 | 1516600064 | 35592.67578125 | 45.16407527058334 | PASS_SCREENING |
| size_1b_deep_b8 | 1002005248 | 44472.4921875 | 36.146170565131285 | PASS_SCREENING |
| size_1b_wide_b8 | 994652416 | 48307.8203125 | 33.27639867969552 | PASS_SCREENING |
| size_2b_b4 | 1966208512 | 26065.544921875 | 61.671846603781226 | PASS_SCREENING |
| size_2b_b8 | 1966208512 | — | — | OOM |
| size_3b_b4 | 2985462016 | 18603.8515625 | 86.40739164497101 | PASS_SCREENING |
| size_3b_b8 | 2985462016 | — | — | OOM |
| size_4b_b4 | 4009568256 | 9388.0361328125 | 171.22966564299537 | PASS_SCREENING |
| size_4b_b8 | 4009568256 | — | — | OOM |
| size_5b_b2 | 4956593664 | 11261.8603515625 | 142.73931995994013 | PASS_SCREENING |
| size_5b_b4 | 4956593664 | — | — | OOM |
| size_5b_b8 | 4956593664 | — | — | OOM |

4.010B microbatch4 虽完成，但预热后出现16301条分配器重试警告，不能作为可选生产结果；后续microbatch2对照约13386.6 tokens/s/卡、120.08天。详细失败与复测见 [规模实验流水账](GPU_MODEL_SIZE_SWEEP_20261114.md)。表内PASS_SCREENING只表示短测完成，不代表显存稳定、质量或生产准入。

宽深、LR、batch、attention backend 与显存策略继续独立优化。最终生产 200 步 canary P10 为 48648.06/卡，4K/16K/64K 整套初始预测 32.745 天。最终同后端、同实际 warmup 样本的 0.530B/1.5166B 对照及扩大开发验证通过逐域门禁；短学习曲线仍不能预测最终能力。证据见 [生产选型](../experiments/e2_architecture/results/model-scale-production-selection.json) 和 [选型分析](../experiments/e2_architecture/results/model-scale-scientific-assessment.json)，其中 preparation 标记属于发布时点。

1.5166B 是在用户优先较大模型、总工期不超过33天的约束下选取的生产候选；它不是最高tokens/s配置，也没有证明扩大模型不会延长训练。不能跨后端或数据口径对比来宣称算力收益。

E1 24 点 × 3 seeds 拟合 NRMSE 3.663% > 3%，保留 FAIL。用户显式豁免 E1 后采用独立系统、数据、数值和恢复门禁启动生产；不能说 E1 已证明最终模型最优。

## 冻结预算与课程

| 阶段 | labels | updates |
|---|---:|---:|
| 4k-pretrain | 916,258,291,712 | 218,453 |
| 16k-midtrain | 29,997,662,208 | 7,152 |
| 64k-midtrain | 19,998,441,472 | 4,768 |

总计 **966,254,395,392 labels**，相对名义 1T 减少约 3.3746%，减少部分来自 stable，已明确预算口径。4K warmup/stable/decay 为 11921/170770/35762 updates，分别消费 50,000,297,984 / 716,261,294,080 / 149,996,699,648 labels。4K world=8、microbatch=8、grad_accum=16；global batch=4,194,304 labels。AdamW、clip=1，peak LR=1e-4，WSD 末端比例 0.1。

实际 warmup→stable 边界已检查；训练数据使用独立 B8 block permutation，按 global sample cursor 恢复。全阶段总配比通过并不能排除时间漂移，因此另行验证实际消费切片、独立校准和恢复后的下一样本。

16K 为 microbatch2/accum16，64K 为 microbatch1/accum8，均 HSDP 2×4、同一 global batch。peak LR=2e-5、warmup72/48、cosine 到 2e-6；25% 短样本 replay。64K 使用 MLP 重计算、32 路 loss chunk 和已资格验证的分配器/保存策略。跨阶段 weight-only，同阶段 full-state resume。

## 正式训练进展与可靠性

正式训练于 2026-11-15 启动。最近复核：第 192520 步，807,487,406,080 labels，phase=decay，训练 loss=2.10143，每卡 TPS=48450，CUDA 峰值 67.46 GiB。共 770 份周期检查点历史验收记录、19254 个实际 LR 标量重新核对。结构/控制状态检查不等于每次都重扫全部浮点；首250步完整有限性扫描及独立保存另有证据。

实际故障资格包含八卡 SIGKILL 后完整优化器、调度器、数据游标与全 rank RNG 恢复，已测路径逐步 loss 差为0。2026-11-18 外围进程遭 SIGKILL，发送来源未知，cgroup OOM kill=0；原八卡训练存活，通过显式原 generation/token 接管恢复守护，训练未重启。不能仅凭旧 RUNNING、PID 存在或显存高判断健康。

![训练期验证曲线](figures/pretrain_validation.svg)

最新固定九域验证第 192000 步，聚合 loss=2.210346937；逐域短窗回升 `{"validation_metrics/domain/code/loss": 0.08264169689453649, "validation_metrics/domain/multilingual/loss": 0.15073445007074415, "validation_metrics/domain/web/loss": 0.26399727852948196}`。每域固定64样本、262144目标 tokens，聚合为等域宏平均。这是早期点估计，无此处置信区间，不代表公开 benchmark 或最终能力。2026-11-23 books +0.1208% 观察的跟进记录保留，未修改原复核状态或配方。

参考窗口为第 188000–192000 步。最新聚合 loss 相对前一次第 190000 步变化 -0.119458%；短窗回退标记使用窗口首点作参照，两种口径不能混用。

| 域 | 188000 | 190000 | 192000 |
|---|---:|---:|---:|
| academic | 2.224784613 | 2.218766212 | 2.213387012 |
| books | 2.475932598 | 2.472571850 | 2.465783834 |
| chinese | 2.781506300 | 2.775989771 | 2.770913601 |
| code | 1.062100649 | 1.061350942 | 1.062978387 |
| encyclopedia | 2.269728184 | 2.264437914 | 2.264237881 |
| math | 1.782517076 | 1.777932167 | 1.774999142 |
| multilingual | 2.460195780 | 2.466740131 | 2.463904142 |
| qa | 2.206755877 | 2.203074932 | 2.198918581 |
| web | 2.670947790 | 2.676049471 | 2.677999020 |
| aggregate | 2.214941025 | 2.212990522 | 2.210346937 |



## 长阶段与后训练边界

4K 完成后控制器必须核对真实 terminal、完整计数和 native checkpoint，再运行 16K。实际 baseline/candidate 的 RULER、长文 BPB、固定短能力与 RepoQA 四组规则重新计算通过后，才准入64K。系统 smoke 和 gold 自测不能充当最终质量；RepoQA 公共代码有污染风险，报告 no-context control，不能称为无污染公开成绩。

长数据与八卡 4K→16K→64K 系统切换、两阶段完整恢复已过资格；真实生产长阶段和最终能力尚未完成。SFT已有assistant-only packing、原生候选adapter及双CPU rank恢复控制；RL已有原生缓存生成、真实CPU GRPO及持久任务/actor事务恢复，并新增[原生actor双CPU rank全局目标与同步DCP候选验证](../rl/docs/NATIVE_ACTOR_20261205.md)。外部verl/SGLang组合仍BLOCKED，新增[原生actor与journaled rollout CPU整合](../rl/docs/NATIVE_ONLINE_20261205.md)已实际8更新/4次自有子进程强杀，仍是CPU reference容器、非GPU/DCP。持续runner、数据全池审查和最新实测见[动态后训练状态](POSTTRAIN_PREPARATION_STATUS_20261209.md)。正式GPU后训练、长负载与能力验收仍未完成。

## 后训练恢复门禁与 V49 CPU 资格

历史V51 Main完整CPU资格595项/14子测试、132.47秒，338源码/证据pins稳定，实际outer/controller/child0。SFT已验async Future共同拒绝与真实CPU ASYNC DCP连续性；schema4 K=1真实tiny DCP/journal/installer恢复通过，使用Trainer state/load方法壳与合成梯度，未执行生产policy-gradient train_step。五类当前源码控制已重跑。CUDA pinned/PROCESS独立CPU尝试因无可用accelerator失败，GPU/full-size/data release/能力仍OPEN。六份V5自然候选pack在scratch存在，但不是release。见[当前报告](POSTTRAIN_PREPARATION_STATUS_20261210_v51.md)和[机器证据](metrics/posttrain_parallel_integration_20261210_v51.json)。

完整套件同次收集双CPU rank SFT/native DCP和RL actor报告；另测native CPU driver的8次durable更新/4个SIGKILL边界、driver21控制。旧durable/zero/prefill按自身runtime pins及日志复核原日期复用，不重复计数。CPU method fixture用Trainer方法壳，没有生产constructor或FSDP/NCCL/GPU资格。V47 SFT typed release gate保持，实际数据六类签发证据、内容质量、许可、完整分片checkpoint/在线权重同步与最终能力仍OPEN。

xLAM60000行typed review转换完成，后续分类真实执行在索引发布处失败，具体OSError原因UNKNOWN。已生成部分产物正在准备独立、有预算的本地索引恢复；原失败不回写为PASS，不以反复读整份145MB数据补证。逐行tool/call count未存入partial索引，后续只能明确限定字段绑定范围。失败和边界见[异常案例库](../docs/engineering/INCIDENTS.md)。


V52 已完成真实 V5 90 源/6 roster/9 scope 一次身份核对，14,665,544,115 bytes、163.71 秒，采样任务树最大约 77.26 MiB；未读旧 SQLite 或数组。数据质量与正式 release 仍 OPEN。隔离 RL 613/14 回归通过，但 tokenizer/loader 源绑定待闭合，该V52时点 Main 保持595/14；随后已升级V53资格。见 [数据实测](POSTTRAIN_DATA_IDENTITY_20261210_v52.md)。

## 复用经验与证据

[工程经验手册](../docs/engineering/PLAYBOOK.md) 和 [异常案例库](../docs/engineering/INCIDENTS.md) 覆盖预处理内存、缓存失效、顺序/配比、LR 边界、CUDA context、保存、恢复、评测和运维。新项目复用规则和反例，重新绑定自身数据、模型、依赖和硬件，不继承旧 PASS。

公开轻量数据见 [metrics](metrics/README.md)：CSV、当前机器快照和来源 SHA。原始语料、权重、事件前缀和完整运行证据属于外部资产，未随 Git 打包。报告以实际测量为依据，未把预测工期、未执行的后训练或准备标记写成已完成结果。

## 并行后训练准备

公开后训练数据治理、SFT/RL CPU实现及待完成资格见[动态后训练状态](POSTTRAIN_PREPARATION_STATUS_20261209.md)。CPU机制通过不等于正式1.52B后训练或GPU吞吐通过；正式训练完成标记继续保留为false。
