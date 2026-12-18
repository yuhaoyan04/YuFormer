> 2026-12-14状态更正：16K已完成7152个更新，但实际长短能力门禁未通过，阶段链已停止、64K尚未启动。详见[停止原因与已测结果](PRETRAIN_STAGE_DIAGNOSIS_20261214.md)。本文旧日期的运行状态保留其历史范围，不能当作实时健康或最终放行。

2026-12-18：更新[基模系统诊断](BASE_MODEL_DIAGNOSTICS.md)：独立compiled协议完成C-Eval每组1346题，0-shot为25.71%／25.56%、5-shot为26.67%／24.59%（4K／16K）；首240题eager答案正文诊断字符归一化为36.67%／35.00%。发现明显字母选项偏好，不能把低字母分数直接归因于知识消失或上下文扩展崩溃。已审阅两阶段各12组BF16正文续写及各4组eager配对：基础知识与简单代码可读，但两阶段均存在算术错误、逻辑解释错误及复读。跨后端数值FAIL保留，基模能力尚未验收；64K和正式SFT／RL保持停止。组件测试分别记录，不与历史1517／74相加。

2026-12-17补充：真实八卡HSDP2×4全局有效token梯度oracle通过，覆盖两轮累积、跨rank目标数不均、local-zero与global-zero拒绝，SGD更新与单体拼接oracle一致。该接缝资格不覆盖完整Trainer分母组装或当前基模／数据训练。旧203,262隔离题族的完整导出已独立核对；继承和数据语义仍未放行。基模结构与tokenizer检查通过，实际权重生成／知识／推理评测仍OPEN，使用匹配原训练源码身份的实现；正式64K和后训练未启动。见[最新分板块验收](PRETRAIN_POSTTRAIN_DIAGNOSTICS.md)。

# YuFormer 阶段性技术报告

2026-12-16 合并基线的完整CPU回归为 **1517项／74子测试**，A861／50、B656／24，同504项源码绑定。完整1.5166B八卡原生RL更新1、新进程更新2及第三组进程零更新/零采样恢复全部通过。它使用合成奖励、KL=0，不代表高效rollout或正式能力release。三份SFT身份源码变化需独立原生资格；实际数据DAG与64K仍未放行。详见[当前诊断](PRETRAIN_POSTTRAIN_DIAGNOSTICS.md)和[轻量结果](metrics/pretrain_posttrain_diagnostics.json)。以下V85结果保留历史版本范围。

最新独立 4K 注意力诊断已完成 256 步、1,073,741,824 labels；最后 240→256 八 H800／完整 1.5166B 原生保存、八 rank 取样前全态与原始七字段 accounting 均独立复核通过。19 段状态链及后 15 段真实关闭事件已通过原数值 producer 与新显式闭合链 origin 汇总；legacy对照也已完成256步及17帧全态／原计数／15事件完整复核，原 short_core／RepoQA FAIL 不变，正式 64K 尚未开始；正式 PT 累计仍为 946,255,953,920 labels。最终 reviewer 源闭包接线修复的 64 项独立 owned CPU 资格、V1／V2 accounting 边界修复的 71 项组件资格均不与公开 1517／74 累加。V1 无 accounting 键、V2 必须有，未知协议不得以默认值兼容。最终帧 RSS 21,254,017,024 字节、PSS 16,405,021,696 字节；19 段实际 JSON 全态链 0→256 已完成最终核验；事件指标只覆盖 16→256，早期四段不补造指标，最后实际 train log 在 step250。step64→256 总体验证 NLL 2.040606→2.040362、PPL 7.69527→7.69339，基本持平，不证明能力提升；原始完成标记未伪造，能力放行仍开放。

OpenCoder 四片 400,404 raw→398,874 global 的六 JSONL 全哈希／行数和新恢复副本计数已对账。原 2 GiB 主库与 822,080,112 字节 WAL 均保留，新副本 TRUNCATE／quick_check／封存后 2,347,085,824 字节、无 sidecar；原文件前后不变。这是结构完整性，不是语义通过：私有固定24现已落地局部 hold：10 BLOCK／6 REVIEW／8条仅样本级静态接受，未知项为0，16 个旧 manual pairs 保留，partial canonical pairs32、global pairs16；完整继承原203,262个 benchmark／component held families 的门槛仍在，不外推总体错误率或放行。数学十片源侧完成并独立复核元数据：93,733 raw、64,913 candidate、28,619 drop、201条 adapter 异常未入候选，DB总1,406,398,464字节。过滤依据源携带的 correctness_math_verify／reasoning_complete 布尔，未本地重跑 MathVerify；global／benchmark／本地独立解题／pack／quality仍未放行。14份真实数据处理元数据的版本化验证与三项拒绝测试已通过，完整4 GiB consumer与独立全量文件审计已通过，语义及隔离传承仍待验收。隔离RL边界14项、EOS修复候选17项、SQLite／objective9项已通过，均不转移为正式tool／GPU／reference资格，也不与公开1517／74累加。新consumer合并后共463,787条记录，独立完整性审计重新核完约6.83 GB主DB及六JSONL；457,264条训练候选约6.04亿serialized tokens尚未语义放行。checkpoint配置工厂修复另有4项真实测试，新64K13／9项仅组件资格。详细边界与复用经验统一维护在[诊断报告](PRETRAIN_POSTTRAIN_DIAGNOSTICS.md)与[工程手册](../docs/engineering/PLAYBOOK.md)，不另增运行报告。

历史：2026-12-15 Main V85通过完整CPU **1221项／74子测试**：SFT/tools686／50、RL535／24；459计划源码、396公开源码映射与三轮当前Main八卡续训逐项一致。新增原生SFT父模型reader实测完整1.52B逐参数冷校验，保留4119原文件，核对FP32主权重、identity、step99、scheduler99、cursor792及60843累计targets；CPU峰值约1.67GiB，没有完整CPU模型。见[CPU资格](metrics/posttrain_cpu_qualification_20261215_v85.json)、[parent完整性](metrics/native_sft_parent_integrity_20261215.json)及[已有完整SFT恢复](metrics/sft_required_resume_gpu_20261215.json)。

原生SFT parent verifier现已按精确源码与八个依赖selector注册；[完整性资格](metrics/native_sft_parent_verifier_qualification_20261215.json)只证明原生checkpoint读取与权重身份。新增四项真实tiny接力测试覆盖正向来源、未知receipt、依赖/descriptor/proof篡改及删除旧parent后续跑的来源元信息校验，不签发模型、数据或完整RL训练release。

V85历史范围：1,263,104参数模型在新RL同步逐item writer下通过八卡“fresh更新1→新八进程恢复并更新2→第三组八进程零更新／零采样恢复”。DCP0／1／2三份不同实际权重及安装ACK、Adam／scheduler／游标均核验，CPU tiny还与连续训练逐位一致。完整1.52B另完成actor桥接与反传，尚未完成原生RL optimizer更新／HSDP保存恢复或高效GPU rollout；小NCCL摘要与沙箱证据保留原范围。见[writer范围](metrics/native_rl_sync_writer_20261215.json)和[最新实测](POSTTRAIN_ONLINE_FORMAT_QUALIFICATION_20261215.md)。

历史24条有偏诊断发现11个应隔离family，得到2042train／507val候选；其96更新后PPL3.4708→2.7303属于历史诊断结果。新固定32条、45个assistant回合审核又由Root确认5个错误family，已补私有隔离清单，retained流已实际排除这5条，保留2037train／507val，尚待重打包；旧包不得直接复用。审计中的跨case多计一条HTML回答已核回45回合，含糊代词判据的BLOCK已撤为REVIEW；其余LLM PASS仍不代表独立总体准入。见[质量范围](metrics/posttrain_retained_sample_quality_20261215.json)。程序格式课程的512条heldout PPL8.44688→1.21260、同64题格式0→64／64与答案0→33／64仍只证明相应诊断改善，未证明广泛推理或旧域保持。

V79／V80／V82／V83、V84的1217／74和各独立候选保留各自时间与源码范围，不叠加到当前1221项。资源与历史GPU pilot见[历史诊断](POSTCACHE_CPU_DIAGNOSTICS_20261214.md)及[96步范围](POSTTRAIN_GPU_QUALIFICATION_20261215.md)。正式数据质量、PT64K／能力、完整1.52B原生online与正式后训练能力增益仍OPEN，诊断不生成生产PASS。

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
