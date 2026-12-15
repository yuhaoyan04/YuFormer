> 2026-12-14状态更正：16K已完成7152个更新，但实际长短能力门禁未通过，阶段链已停止、64K尚未启动。详见[停止原因与已测结果](PRETRAIN_STAGE_DIAGNOSIS_20261214.md)。本文旧日期的运行状态保留其历史范围，不能当作实时健康或最终放行。

# YuFormer 阶段性技术报告

2026-12-15 Main V82同源完整CPU1152项/68子测试通过。完整1.5166B／8 H800／HSDP2×4先完成真实子集96次SFT更新，固定507条heldout总体NLL1.24438→1.00439、PPL3.4708→2.7303，四域均改善；后完成8192条自有格式课程99更新、50/99完整DCP保存和新进程恢复。512条独立程序验证PPL8.44688→1.21260，同一64题严格格式0→64/64、合规答案0→33/64（减21/21、加8/22、乘4/21）。该课程修复了格式失败，仍未证明广泛数学推理或旧域保持。

1,263,104参数模型已实际八卡完成两次原生online更新，三代真实actor权重摘要不同且安装ACK完整；全新八进程恢复step2，零更新/零采样，checkpoint manifest和权重一致而恢复epoch正确推进。运行代码已整合Main，CPU rollout单worker仍非高效GPU backend，完整1.52B online及总体数据/能力release继续开放。SFT显式完整resume与基模fallback边界正在补强。详见[最新实测](POSTTRAIN_ONLINE_FORMAT_QUALIFICATION_20261215.md)，96步历史范围见[GPU pilot报告](POSTTRAIN_GPU_QUALIFICATION_20261215.md)。

24条有偏语义诊断发现5个明确错误及6个待审family，11个family隔离后重新编码成2042train/507val子集。少量抽检不能推断总体错误率；当前Main质量release已增加答案正确性与指令遵循，覆盖全部受监督assistant回合。当前[V80完整CPU回归](metrics/posttrain_cpu_qualification_20261215_v80.json)1105项/66子测试通过，A648/50、B457/16，427共同运行时pins一致。独立29项语义门禁、55项typed-config/packer及15项容量定向结果不重复计入。正式数据质量、PT64K完成/能力准入、正式SFT/RL及能力增益仍开放。

此前完整 Main 后训练框架资格为 [V79](metrics/posttrain_cpu_qualification_20261215_v79.json)：CPU 1073 项／62 子测试，A616/46与B457/16在同一424共同运行时pins上完整通过。SFT 独立候选两组回归共 1080 项／70 子测试，已发布[草稿 PR #1](https://github.com/yuhaoyan04/YuFormer/pull/1)，尚未合入 Main。恢复与数据诊断按版本分别记账。真实 1.52B／16K 八卡 full-S 恢复已完成 256 步，原生进程正常退出；六项实际标量确认 step／scheduler=256、labels=1,073,741,824、样本／游标=65,536、长度=16,384。这是系统恢复结果，尚非能力门禁通过。实际配方 save_every=256，末步保存走同步路径；之前关于待验 step128 异步保存的表述已更正，另建零训练 token 的异步全状态保存／恢复诊断；worker 8 项、启动器 10 项合成合同分别通过，真实签名封装与八卡实机仍待验。本轮冻结的 90 文件／1,626,453 行已完成全局机械审计及只读接收验收，数据库身份未变，无重扫语料或重复 SQL。接收端四字段 counts 与旧回执空值的兼容问题已修复，旧 FAIL 保留；六项语义质量 release 仍未完成。第二臂、原能力门禁、64K 与正式 SFT／RL 仍待完成，尚无有效新完工 ETA。详见[独立诊断](POSTCACHE_CPU_DIAGNOSTICS_20261214.md)。

预训练4K已完成218453更新、916.258291712B labels；16K已完成7152更新、29.997662208B labels。累计946.255953920B，原配方剩64K的19.998441472B。阶段链于2026-12-13 21:39 UTC在进入64K的能力门禁停止。RULER宏分数.082131→.389103、长文BPB .722405→.665304通过；短域宏CE改善，但academic/chinese分别回退约.13063%/.08116%，未满足逐域零回退规则；RepoQA官方pass@.8两端均0。保留原FAIL，64K未开始；等待诊断的时间使此前“约12月15日结束”的ETA失效。详见[原始停止原因与测量范围](PRETRAIN_STAGE_DIAGNOSIS_20261214.md)及[replay语义复核](SHORT_REPLAY_SEMANTICS_DIAGNOSIS_20261214.md)。

数据历史审核见[V54](https://github.com/yuhaoyan04/YuFormer/blob/018d19ddd64cd200913f1fe2684526b237e473c2/report/POSTTRAIN_SELECTED_SCOPE_AUDIT_20261210_v54.md)/[V56](https://github.com/yuhaoyan04/YuFormer/blob/018d19ddd64cd200913f1fe2684526b237e473c2/report/POSTTRAIN_PACK_ACCOUNTING_20261210_v56.md)/[V61](https://github.com/yuhaoyan04/YuFormer/blob/018d19ddd64cd200913f1fe2684526b237e473c2/report/POSTTRAIN_SELECTED_MASK_AND_SEMANTICS_20261210_v61.md)，保留各自输入与版本范围，不套用于新DAG。2026-12-14另对历史候选的8个分片前缀作一次轻量只读检查：读取442375B、解析13条完整记录，均可解析；抽样有偏、未重算全文件hash/tokenizer或认证答案正确性，不能推断全池错误率。12条SFT包含40个assistant回合，当前encoder会监督全部历史；1条RL是question-only、assistant targets为0，符合问题集语义。使用条件、teacher、历史回答质量和去污染仍须独立验收。

正式SFT配方尚未冻结。[curation配置](../sft/configs/posttrain_curation_v4.json)明确source row caps只是候选筛选；实际训练须按有效assistant targets审核来源/任务/语言配比。现有curator区分8K/32K桶，前缀中两条reported长度超过8192不因此直接判坏，也不能混入8K pack而静默截断。最终重编码、完整pack记账和各阶段loader身份仍需通过[后训练接力验收](../docs/POSTTRAIN_READINESS.md)。此前12月13日12:46的训练标量与GPU快照保留在[历史半日报告](PRETRAIN_HALF_DAY_REVIEW_20261213T1246.md)，不作为实时健康结论。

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

4.010B microbatch4 虽完成，但预热后出现16301条分配器重试警告，不能作为可选生产结果；后续microbatch2对照约13386.6 tokens/s/卡、120.08天。详细失败与复测见 [规模实验流水账](https://github.com/yuhaoyan04/YuFormer/blob/018d19ddd64cd200913f1fe2684526b237e473c2/report/GPU_MODEL_SIZE_SWEEP_20261114.md)。表内PASS_SCREENING只表示短测完成，不代表显存稳定、质量或生产准入。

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

16K 为 microbatch2/accum16，64K 为 microbatch1/accum8，均 HSDP 2×4、同一 global batch。peak LR=2e-5、warmup72/48、cosine 到 2e-6；25% 短来源窗口/labels replay，仍使用完整长attention；不等同于25%独立短上下文。64K 使用 MLP 重计算、32 路 loss chunk 和已资格验证的分配器/保存策略。跨阶段 weight-only，同阶段 full-state resume。

## 正式训练进展与可靠性

正式训练于 2026-11-15 启动。2026-12-09 12:46 UTC历史复核：第 192520 步，807,487,406,080 labels，phase=decay，训练 loss=2.10143，每卡 TPS=48450，CUDA 峰值 67.46 GiB。共 770 份周期检查点历史验收记录、19254 个实际 LR 标量重新核对。结构/控制状态检查不等于每次都重扫全部浮点；首250步完整有限性扫描及独立保存另有证据。

实际故障资格包含八卡 SIGKILL 后完整优化器、调度器、数据游标与全 rank RNG 恢复，已测路径逐步 loss 差为0。2026-11-18 外围进程遭 SIGKILL，发送来源未知，cgroup OOM kill=0；原八卡训练存活，通过显式原 generation/token 接管恢复守护，训练未重启。不能仅凭旧 RUNNING、PID 存在或显存高判断健康。

![训练期验证曲线](figures/pretrain_validation.svg)

该历史快照固定九域验证第 192000 步，聚合 loss=2.210346937；逐域短窗回升 `{"validation_metrics/domain/code/loss": 0.08264169689453649, "validation_metrics/domain/multilingual/loss": 0.15073445007074415, "validation_metrics/domain/web/loss": 0.26399727852948196}`。每域固定64样本、262144目标 tokens，聚合为等域宏平均。这是早期点估计，无此处置信区间，不代表公开 benchmark 或最终能力。2026-11-23 books +0.1208% 观察的跟进记录保留，未修改原复核状态或配方。

该历史参考窗口为第 188000–192000 步。当时聚合 loss 相对前一次第 190000 步变化 -0.119458%；短窗回退标记使用窗口首点作参照，两种口径不能混用。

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

长数据与八卡 4K→16K→64K 系统切换、两阶段完整恢复已过资格；真实生产长阶段和最终能力尚未完成。SFT已有assistant-only packing、原生候选adapter及双CPU rank恢复控制；RL已有原生缓存生成、真实CPU GRPO及持久任务/actor事务恢复，并新增[原生actor双CPU rank全局目标与同步DCP候选验证](../rl/docs/NATIVE_ACTOR_20261205.md)。外部verl/SGLang组合仍BLOCKED，新增[原生actor与journaled rollout CPU整合](../rl/docs/NATIVE_ONLINE_20261205.md)已实际8更新/4次自有子进程强杀，仍是CPU reference容器、非GPU/DCP。持续runner、数据全池审查和最新实测见[动态后训练状态](https://github.com/yuhaoyan04/YuFormer/blob/018d19ddd64cd200913f1fe2684526b237e473c2/report/POSTTRAIN_PREPARATION_STATUS_20261209.md)。正式GPU后训练、长负载与能力验收仍未完成。

## 后训练恢复门禁与 V49 CPU 资格

历史V51 Main完整CPU资格595项/14子测试、132.47秒，338源码/证据pins稳定，实际outer/controller/child0。SFT已验async Future共同拒绝与真实CPU ASYNC DCP连续性；schema4 K=1真实tiny DCP/journal/installer恢复通过，使用Trainer state/load方法壳与合成梯度，未执行生产policy-gradient train_step。五类当前源码控制已重跑。CUDA pinned/PROCESS独立CPU尝试因无可用accelerator失败，GPU/full-size/data release/能力仍OPEN。六份V5自然候选pack在scratch存在，但不是release。见[当前报告](https://github.com/yuhaoyan04/YuFormer/blob/018d19ddd64cd200913f1fe2684526b237e473c2/report/POSTTRAIN_PREPARATION_STATUS_20261210_v51.md)和[机器证据](metrics/posttrain_parallel_integration_20261210_v51.json)。

完整套件同次收集双CPU rank SFT/native DCP和RL actor报告；另测native CPU driver的8次durable更新/4个SIGKILL边界、driver21控制。旧durable/zero/prefill按自身runtime pins及日志复核原日期复用，不重复计数。CPU method fixture用Trainer方法壳，没有生产constructor或FSDP/NCCL/GPU资格。V47 SFT typed release gate保持，实际数据六类签发证据、内容质量、许可、完整分片checkpoint/在线权重同步与最终能力仍OPEN。

xLAM60000行typed review转换完成；旧分类发布失败原因UNKNOWN保留，随后V50已完成有界本地恢复和18行seek，逐行tool/call count仍UNBOUND。V63纠正遗漏历史资产导致的重复下载并删除新副本，未重新转换全量；源review与语义/执行/release门禁保持。失败和边界见[异常案例库](../docs/engineering/INCIDENTS.md)。


V52 已完成真实 V5 90 源/6 roster/9 scope 一次身份核对，14,665,544,115 bytes、163.71 秒，采样任务树最大约 77.26 MiB；未读旧 SQLite 或数组。数据质量与正式 release 仍 OPEN。隔离 RL 613/14 回归通过，但 tokenizer/loader 源绑定待闭合，该V52时点 Main 保持595/14；随后已升级V53资格。见 [数据实测](https://github.com/yuhaoyan04/YuFormer/blob/018d19ddd64cd200913f1fe2684526b237e473c2/report/POSTTRAIN_DATA_IDENTITY_20261210_v52.md)。

## 复用经验与证据

[工程经验手册](../docs/engineering/PLAYBOOK.md) 和 [异常案例库](../docs/engineering/INCIDENTS.md) 覆盖预处理内存、缓存失效、顺序/配比、LR 边界、CUDA context、保存、恢复、评测和运维。新项目复用规则和反例，重新绑定自身数据、模型、依赖和硬件，不继承旧 PASS。

公开轻量数据见 [metrics](metrics/README.md)：CSV、当前机器快照和来源 SHA。原始语料、权重、事件前缀和完整运行证据属于外部资产，未随 Git 打包。报告以实际测量为依据，未把预测工期、未执行的后训练或准备标记写成已完成结果。

## 并行后训练准备

公开后训练数据治理、SFT/RL CPU实现及待完成资格见[动态后训练状态](https://github.com/yuhaoyan04/YuFormer/blob/018d19ddd64cd200913f1fe2684526b237e473c2/report/POSTTRAIN_PREPARATION_STATUS_20261209.md)。CPU机制通过不等于正式1.52B后训练或GPU吞吐通过；正式训练完成标记继续保留为false。
