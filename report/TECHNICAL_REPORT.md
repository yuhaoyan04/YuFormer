# YuFormer 阶段性技术报告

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

## SFT release-evidence gate 与 V47 CPU 资格

2026-12-09 的 V47 全量 SFT/RL CPU 套件实际通过 512 项及 14 个 subtests，用时 83.84 秒；代码与证据闭包共 252 项。V47 在 V46 的 214 个 baseline pins 上仅允许三项既有 SFT 文件变更和三项新文件。主套件在隔离的 CPU 环境执行，采样到的 owned-descendant RSS 峰值为 3,258,503,168 bytes（190 次采样），不是连续内核峰值。资格状态和源绑定见[当前 V47 controller receipt](metrics/sft_release_execution_20261209_v47.json)与[CPU suite receipt](metrics/posttrain_cpu_qualification_20261209_v47.json)。

V47 将 SFT release gate 接入实际 packer 和 production-mode loader：packer 可消费带 SHA 绑定的 blocker registry；release validator 检查 pack manifest、split/input identity、完整 record roster 及 release 声明；`qualification_only=False` 的 loader 会在加载前拒绝缺失或不匹配的 release。Release 需要六类 typed evidence：review、quarantine、teacher、history supervision、split contamination 和 use rights。每类证据绑定所选 population、方法、coverage、unresolved accounting 和来源回执。Validator 检查契约与身份，不独立判断答案是否正确、人工审查是否充分或许可是否有效；这些判断仍由签发证据的一方负责。

当前两行 UltraIF registry 仅包含两个已知 sample-ID hash，并绑定冻结的 normalized asset SHA；packer 和 loader 按这两个 ID hash 阻挡已知反例。当前实现不逐条重验 registry 中的 normalized line bytes。它没有估计全池错误率，也不证明其他样本正确。V47 五项 targeted CPU 测试通过，其中包括合成语料上的实际 packer、typed release 和 production-mode loader；因此只能证明接线和拒绝/加载路径，不能视为真实数据 release。ToolACE 仍为 review-only，xLAM 60,000 行 typed review 转换已完成，工具执行、语义和训练 release 仍未验证。

Full suite 同一次运行收集到双 rank Gloo SFT/native DCP CPU resume 与双 rank native RL actor CPU 报告，原始 v12 artifact identity 保持不变；它们不是额外重复实验。V46.1 的五项 RL measurement 经自身 source pins、receipt 和 log hash 复核后按原日期复用，没有重跑。另行报告的 RL bounded protocol（20 项）与 tiny CPU sampler（16 项）仍属于隔离候选，尚未 main-merge，也没有 GPU 资格。

以上结果不构成真实 SFT 数据 release、生产 recipe、模型训练、八卡/FSDP2、吞吐、收敛或能力资格。当前 release gate 仍等待六类实际选中集证据以及全量资产身份和质量审查。

## 复用经验与证据

[工程经验手册](../docs/engineering/PLAYBOOK.md) 和 [异常案例库](../docs/engineering/INCIDENTS.md) 覆盖预处理内存、缓存失效、顺序/配比、LR 边界、CUDA context、保存、恢复、评测和运维。新项目复用规则和反例，重新绑定自身数据、模型、依赖和硬件，不继承旧 PASS。

公开轻量数据见 [metrics](metrics/README.md)：CSV、当前机器快照和来源 SHA。原始语料、权重、事件前缀和完整运行证据属于外部资产，未随 Git 打包。报告以实际测量为依据，未把预测工期、未执行的后训练或准备标记写成已完成结果。

## 并行后训练准备

公开后训练数据治理、SFT/RL CPU实现及待完成资格见[动态后训练状态](POSTTRAIN_PREPARATION_STATUS_20261209.md)。CPU机制通过不等于正式1.52B后训练或GPU吞吐通过；正式训练完成标记继续保留为false。
