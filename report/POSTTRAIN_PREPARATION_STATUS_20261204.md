# 后训练并行准备进度

采样时间：2026-12-07T01:40:06.178232+00:00。正式pretrain继续运行；未启动正式SFT/RL，所有准备worker隐藏CUDA。

当前候选为V5：1626453条，完整原字节子集/契约/来源题族与15类参考、剪除后零词面关系检查已完成；最终配方、数据release及GPU SFT/RL尚未准入。
全SFT编码：PASS_FULL_SFT_REENCODING_NATURAL_BASELINES_NOT_RECIPE_OR_TRAINING_RELEASE，当前32k_test；独立原始来源pack审计已完成6/6。下面旧attempt及历史控制保留原执行范围，不能覆盖本次实际进度。


逐attempt已校验下载 **265/272** 个资产，约 **35.245 GB**（含重复来源说明文件，不作为全局唯一语料量）。Infinity原attempt的7个401错误保留；新授权attempt已完成7分片+来源说明文件，不回写原INCOMPLETE。

按repo/revision/file去重的资产覆盖：259/259，尚未验证0。这仅去掉重复文件清单，不代表内容/行级去重；历史失败分片由独立授权attempt补齐。

**369项CPU测试通过**（87.73秒）。真实tiny SFT20更新/精确恢复、tiny GRPO80更新的早期结果继续有效；新增全局切分/污染扫描、真实下载代码gold和三类负对照、二进制打包游标与TorchTitan SFT候选adapter对拍。

## 数据处理快照

| 来源尝试 | 状态 | 实际源行数 |
|---|---|---:|
| alpaca_zh | STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE | 48818 |
| belle_zh | STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE | 917424 |
| codeforces | STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE | 10024 |
| coig-review | STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE | 44694 |
| dapo_math | STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE | 1791700 |
| opencoder | STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE | 400404 |
| openr1_math | STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE | 93733 |
| openthoughts-v2 | STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE | 113957 |
| smoltalk | STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE | 624906 |
| ultrachat | STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE | 230975 |

代码奖励补充源实际处理5464行，局部gold/负对照通过候选701条，其余review。这是代码执行校准，尚未完成全局污染与题族切分；不是模型代码能力成绩。

初始global-20261204-v1归并：GLOBAL_STRUCTURAL_POOL_PREPARED_NOT_TRAINING_RELEASE；已输入2464780条源内唯一记录。
基准参考题数：{"apps_eval": 5000, "arc_eval": 4417, "ceval_eval": 13688, "cmmlu_eval": 11917, "gsm8k_eval": 1319, "hellaswag_eval": 10042, "humaneval_eval": 164, "ifeval_eval": 541, "math500_eval": 500, "mbpp_eval": 500}。参考数据从不进入训练集。

RL题目保留索引已完成：58282条源记录、52063道canonical题、6218个别名；1条无法可靠保留的题显式review，禁止进入RL训练。基线全SFT池匹配和独立审计已完成；新增补充源仍需重新全局治理。

CPU流水线：PASS_CPU_CANDIDATE_PREPARATION_NOT_TRAINING_RELEASE。依赖按顺序为完整global池→curation→独立契约审计→8K train/validation/test打包；最多2个CPU worker。V2内存守卫同时要求raw≥16GiB、effective≥32GiB；仅信用clean inactive file的1/4、上限16GiB，不主动回收生产训练缓存。旧V1因raw-only守卫等待被停止，未启动子任务，源码/配置/失败证据已保留。该流水线不签发训练release。

已正常退出的curator临时SQLite（18,463,838,208字节）单独fsync并发送POSIX_FADV_DONTNEED，文件保留、stat几何不变；cgroup usage观测1,937,853,763,584→1,918,987,018,240，包含并发影响，不将全部差额归因本次操作。未写系统drop_caches、未触及pretrain数据；原门槛下审计随后启动。

初始curated-20261204-v1：CURATED_CANDIDATE_POOL_NOT_TRAINING_RELEASE；计数{"decision_candidate": 2370881, "decision_review": 99363, "family_risk_quarantined": 29, "heldout_bounded_subsample": 69570, "processed": 2470244, "same_canonical_question_variants": 64868, "selected_rl_test": 193, "selected_rl_train": 16940, "selected_rl_validation": 107, "selected_sft_test": 3057, "selected_sft_train": 995000, "selected_sft_validation": 3050, "unselected_by_source_cap": 1218067}。P035扩展基准后不得继承为正式训练准入。

SFT训练候选共1,668,155,548个序列token、1,466,407,054个assistant目标token；8K pack已全量重编码及独立二进制审计，32K尚未物化。两份主要中文来源仅占8K目标token的1.41%、全部候选的0.95%；这不是精确中文token份额。中文token配比、32K短样本replay及实际质量消融未冻结，不能按99.5万条等同均衡混合。

8K train/validation/test独立全量扫描：PASS_FULL_PACK_ACCOUNTING_NOT_TRAINING_RELEASE。训练171,392 packs、956,513条记录、989,018,729个实际assistant目标；序列占用84.42%、loss目标密度70.44%。覆盖全文件SHA、标签/EOS/对话边界、全样本ID集合相等与944个目标token混合窗口；没有签发理想混合或语义质量PASS。

独立候选契约审计：PASS_CANDIDATE_CONTRACT_AUDIT_NOT_TRAINING_RELEASE。

LongWriter独立源处理：STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE，已对账6000行；目的标签显式映射统一schema，超32K保留review且不截断，尚未全局治理/合入。

HF官方隔离OAuth登录与固定revision文件访问：HF_ACCOUNT_AND_PINNED_INFINITY_FILE_ACCESS_VERIFIED。未导出任何凭据。

Infinity补充源：STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE，已处理659,808/659,808行。独立包装器复用现有adapter，sole-length drop保留review，终态前全量schema/输出计数复核；CC-BY-SA-4.0来源许可独立保留，尚未全局合入。

新增infinity_core全量metadata：1,483,097行，上游中文标签89,233行（6.02%）；不是独立语言验证或assistant token比例。

新增infinity_gen全量metadata：1,456,927行，上游中文标签306,149行（21.01%）；不是独立语言验证或assistant token比例。

0625实际中文上游标签仅8077/659808（1.224%），不能把目录级中英标签当成中文补充已达标。7M_core原始子来源19个，保留逐记录来源元数据并待许可/质量复核；Gen原始source=Subjective。

7M_core结构处理：STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE，已处理1,483,097/1,483,097行；独立source_id，不与0625混为一份来源配额。

Gen结构处理：STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE，已处理1,456,927/1,456,927行；独立source_id，不与0625混为一份来源配额。

新增MMLU/MMLU-Pro全池扫描：ADDITIONAL_BENCHMARK_OVERLAPS_REQUIRE_RECURATION_NOT_TRAINING_RELEASE，当前计数{"files": 49, "records": 1018347, "review_required": 11506}。已实证存在旧候选训练题与heldout完整正文重叠，旧候选被阻塞；新V3修复状态见后文，旧packing计数PASS不等于数据可训练。非终态计数只是已扫描前缀。

扩展候选流水线：PASS_EXPANDED_CANDIDATE_PREPARATION_NOT_TRAINING_RELEASE；依次等待全部补充源→全局归并→加入TACO及13类基准的curation→独立契约审计。全部源码/config按SHA冻结、父进程start ticks核验、raw/effective内存准入守卫；不会自动pack或启动GPU/签发release。新增行数caps只是候选筛选上限，正式目标token配方仍未冻结。

当前global-20261204-v2：GLOBAL_STRUCTURAL_POOL_PREPARED_NOT_TRAINING_RELEASE；当前输入5,767,685条源内保留记录。14个源的已完成输出总数为5,767,685；扫描终态前不将前缀计数当成全局唯一或最终训练数量。

当前curated-20261204-v2：CURATED_CANDIDATE_POOL_NOT_TRAINING_RELEASE；当前计数{"decision_candidate": 4885954, "decision_review": 198947, "family_risk_quarantined": 419, "heldout_bounded_subsample": 89092, "processed": 5084901, "same_canonical_question_variants": 223203, "selected_rl_test": 227, "selected_rl_train": 19252, "selected_rl_validation": 146, "selected_sft_test": 4622, "selected_sft_train": 1529958, "selected_sft_validation": 4617, "unselected_by_source_cap": 3014418}。

扩展V2独立契约审计：PASS_CANDIDATE_CONTRACT_AUDIT_NOT_TRAINING_RELEASE。该审计不代替语义质量、token配方与GPU门禁。

独立近重/候选DAG辅助工具27项CPU控制通过；按P058变化后的完整来源闭包重新资格，历史版本不重复累计。与369项SFT/RL检查分别统计，不从缺省subtotal字段推测子项数量。

监督权重盘点工具：21项CPU合成控制通过；源码SHA绑定回执，分别对账curation和独立契约审计。真实修复版全池结果见后文；它们与369项SFT/RL及22项既有辅助检查分别统计。

**P038历史阻塞：** TACO raw25443→SQLite唯一24835，608条差额；440组有效测试不同、44组candidate/review判定不同。V2选中影响RL train 90条、validation 3条，未正式训练。不同测试不等于已证实语义矛盾，仍需保留来源并先隔离；原V2契约审计不能代替此门禁。

奖励变体工具14项CPU控制通过；对应的14项SFT source/selected/cross-source反例已计入369，不能再加一次。同prompt的有效测试/判定/split不同则review，完整保留来源；stdio和MBPP assertions/setup分别定义有效契约，不拼接未校准tests或自动promote。最终准入须真实重建及新curation的完整终态证据。

TACO奖励变体重建：STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE；计数{"candidate_to_review": 99, "conflict_groups": 440, "duplicate_groups": 534, "duplicate_rows": 608, "emitted_candidate": 3122, "emitted_review": 21713, "raw_input_rows": 25443, "source_rows": 25443, "unique_dialogues": 24835}。旧source及失败attempt保留。

APPS/MBPP奖励源重建：STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE；计数{"conflict_groups": 0, "duplicate_groups": 0, "duplicate_rows": 0, "emitted_candidate": 701, "emitted_review": 4763, "raw_input_rows": 5464, "source_rows": 5464, "unique_dialogues": 5464}。原raw结构完成状态本身不能绕过新consumer的变体门禁。

完整修复源canonical代码题族25517个，452个在源内或跨源契约规则下需隔离；不将不同tests都称为语义矛盾。curation和独立审计均使用冻结raw任务正文映射，避免starter code差异改变比较键。

修复版V3候选流水线：PASS_EXPANDED_CANDIDATE_PREPARATION_NOT_TRAINING_RELEASE；全量新筛选→独立审计，绑定启动时163项CPU资格及两份重建源；该执行身份不回写为后续184项。不会自动pack或启动GPU。

修复版curated-20261205-v3：CURATED_CANDIDATE_POOL_NOT_TRAINING_RELEASE；当前计数{"code_reward_conflict_families": 452, "decision_candidate": 4885861, "decision_review": 199040, "family_risk_quarantined": 432, "heldout_bounded_subsample": 89092, "processed": 5084901, "same_canonical_question_variants": 223203, "selected_rl_test": 226, "selected_rl_train": 19150, "selected_rl_validation": 143, "selected_sft_test": 4622, "selected_sft_train": 1529958, "selected_sft_validation": 4617, "unselected_by_source_cap": 3014418}。

修复版V3独立审计：PASS_CANDIDATE_CONTRACT_AUDIT_NOT_TRAINING_RELEASE；仍需全池词面/语义/关系组件、监督配方及GPU门禁。

P035/P038具体修复复核：V3新筛选及独立13类声明基准契约审计已完成；全部19519条选中RL重读，原93条受影响ID及受阻代码族剩余命中0。只对新V3候选契约关闭这两个具体阻塞；旧V1/V2和旧pack始终未获准入，更广语义质量与最终release仍OPEN。

真实全池监督盘点：PROFILED_RECORD_CONDITIONED_SUPERVISION_NOT_TRAINING_RELEASE，已扫描1,558,716条并与完整curation/独立审计对账。8K训练1,490,432条、1,262,794,705个assistant目标；中文标签记录目标约6.82%，显式reasoning记录约34.01%。32K训练39,526条、487,412,175个目标；相应约0.97%/98.35%。只是记录条件的目标权重，非精确中文/thinking token；正式配方与短replay仍待冻结。

真实全V3池词面关系审查快照：LEXICAL_REVIEW_GRAPH_COMPUTED_NOT_TRAINING_RELEASE；计数{"BODY_BYTE_BUDGET_REVIEW": 36, "HOT_BUCKET_REVIEW": 32073, "candidate_pairs_checked": 3705379, "cross_branch_edges": 470, "cross_split_edges": 1440, "records": 1558716, "review_edges": 48310}，时间2026-12-05T08:47:34.775055+00:00。非终态只报前缀，所有边和预算未覆盖成员均review，不自动删除/合并/签发训练release。

新增词面组件审查工具：24项CPU反例通过，与369主检查及近重/候选DAG辅助分别计数，原22组件项已包含在当前24中；覆盖传递组件、切分伪造、缺失ID/源变化和资源预算。不会按相似度自动删题或移动heldout。

真实全池关系组件：COMPONENT_REVIEW_FENCES_COMPUTED_NOT_TRAINING_RELEASE；当前计数{"components": 64859, "components.CROSS_SPLIT_FENCE_REVIEW": 336, "components.LEXICAL_COMPONENT_REVIEW": 20340, "components.RETRIEVAL_UNRESOLVED_REVIEW": 44861, "components.SFT_RL_FENCE_REVIEW": 421, "cross_branch_edges": 470, "cross_split_edges": 1440, "review_edges": 48310, "review_member_rows": 91922, "rows_scanned": 1558716, "unresolved_reason_rows": 77828}。跨split/branch传递组件及检索未解决成员一并review；未标记补集也不是可训练release，仍需语义/内容/许可判断、新候选物化和独立审计。

科学推理补充候选OpenScienceReasoning-2：VERIFIED_ALL_DOWNLOADS，已验证2/2资产，revision174b02c9cdf231f220765b2a1d5ece4550921894、CC-BY-4.0。声明1600812行的三列input/output/expected_answer；完整字节已验证，整源处理/学科与reasoning正确性不等于通过，不自动合入V3。见[源审查](../sft/docs/SCIENCE_SOURCE_REVIEW_20261205.md)。

科学源47项适配/ledger/参考一致性反例在当前369主套件中重新通过，不再额外累加。旧专项/8行校准回执保留其原源码身份；读取修复后的当前资格见主套件与完整读取/持久前缀回执。所有raw参考在teacher格式/大小检查前记账；同prompt参考差异或exact-dialogue判定差异先review，完整variants和source failures分别对账。实际零记录Counter缺键失败保留后补明确零值，不改测试弱化断言。

真实已验证科学源前8行已完成正式tokenizer/shifted targets/schema及ledger校准，非全量质量证明。独立内容review ledger已绑定一个观察到teacher自述其它可能选项的记录，raw行SHA不符即拒绝，未判断科学选项真伪。

原科学源v1失败证据：FAIL_SCIENCE_SOURCE_PREPARATION_NO_RELEASE，2026-12-05T13:01:09.005539+00:00，MemoryError；观测800400行不是提交游标，旧attempt/SQLite/log均保留，下游旧控制器正确拒绝。

修复读取器实际完整扫描1600812行，逐条核验800000条已提交raw SHA，峰值RSS241987584 bytes；这不是完整编码/最终数据release。

持久前缀资格：PASS_ACTUAL_DURABLE_PREFIX_QUALIFIED_NOT_TRAINING_RELEASE，时间2026-12-05T17:04:52.287241+00:00；durable=800000，须重放未提交行=400。

新科学源v3控制器：PASS_FULL_STRUCTURAL_SCIENCE_SOURCE_PREPARATION_NOT_TRAINING_RELEASE，时间2026-12-05T22:10:00.710543+00:00。

整科学源实际完成：2026-12-05T22:10:00.585777+00:00，1600812 raw行，1599056条保留输出全部schema核验；最终输出判定{"candidate": 1585753, "review": 13303}，raw decision计数在题族重整前，不能混作最终候选数。全部1600812参考/variants保留，92参考冲突族的185条原候选转review；从durable800000克隆并重放400尾行后完成。独立跨源/基准及全局混合/内容/组件/final pack门禁仍另行执行，不自动合入V3或发训练release。

GPQA/HLE现有账号实际访问已获授权，两个固定revision一字节探测均206；用户本人完成访问条件，历史403回执保留。7/7资产已校验，只作隔离参考/评测，原始题目/答案/专家信息不入Git或训练。候选与科学输出的覆盖分别由下方实际终态证明。

新增参考目录：PREPARED_SCIENCE_BENCHMARK_REFERENCE_CATALOG_NEVER_TRAIN，3692个试题文件原始行（GPQA子集重叠不当成独立问题）、3614个题面/修订/canary文本引用、8622条文件/行/字段来源。GPQA546个upstream ID；HLE2500条中2158纯文本/342有图像，仅提供文本引用，不宣称完整多模态评测或像素去污染。独立25项catalog/17项audit/6项wrapper CPU控制与369主项、跨源25项和辅助27项分别统计。

V3新增GPQA/HLE实际全池文本审计：SCIENCE_BENCHMARK_REVIEW_COMPUTED_NOT_TRAINING_RELEASE，2026-12-05T16:15:18.824013+00:00，计数{"budget_review_records": 0, "files": 83, "matched_records": 0, "records": 1558716, "review_required": 0}。零命中限于冻结的文本策略，非语义/图像/pretrain无污染证明。旧整体控制器因科学源失败而拒绝第二阶段，第一阶段有效结果保留。

GPQA/HLE全池审查调度：PASS_EXPANDED_CANDIDATE_PREPARATION_NOT_TRAINING_RELEASE，阶段science_source_gpqa_hle；新v2仅在科学源及跨来源review实际完成后扫描全部科学输出，复用已完成V3全池审计，不重复运行。只生成review overlay，不自动改数据/pack或发release。

文本近重复可控检索：1000/1000组局部字符扰动检回各自原题（固定MMLU/MMLU-Pro各500），完整资格3.401秒，其中索引/检索1.184秒；不代表语义/真实改写召回或百万级性能。全修复版池review图实际进度见上方快照；边、超预算及Unicode/数值歧义都保留review，人工/语义判断及split关系隔离另做。

旧源length-only drop重建：SHORT_PROMPT_REVIEW_POOL_RECONSTRUCTED_NOT_TRAINING_RELEASE，计数{"alpaca_zh": 1374, "belle_zh": 555, "opencoder": 3}；仅review，不自动进入训练。LongWriter新attempt已把6条有效短中文请求从drop保留为review，既有candidate输出SHA不变。V2 owner确认退出后共享quality已迁移sole-length→review，未知许可理由保留，其它无效文本/空回答等仍drop；完整CPU回归覆盖。

TACO gold校准：STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE，已处理25443/25443行、3316条局部候选；全部测试与负对照校准完成后才能合入新的RL候选池。

真实2个CPU进程通过Gloo/DDP全局assistant-token目标对拍及原生同步DCP恢复。模型+AdamW+实际TorchTitan LR scheduler+游标+逐rank Torch/Python/NumPy RNG恢复后，下一次更新参数最大差异0.0；对独立串行目标差异4.66e-10。这不覆盖FSDP/NCCL、GPU异步保存或SIGKILL。

在线GRPO实际CPU闭环：60次AdamW更新、2个独立原生KV rollout worker、G8、每更新2组，策略版本60均获worker确认。版本预算+批事务将旧实现292组过期浪费降至0组；用时14.275秒。合成16题训练任务准确率25.00%→25.00%，接近随机，不能声称能力提升。

独立可学习正对照：固定提示的奖励类别概率0.240243→0.648941，60次更新、0过期组。只证明优化/同步机制可学习，不是数学、自然语言或held-out成绩。

在线RL静止边界CPU恢复：PASS_CPU_QUIESCENT_ONLINE_RL_RESTORE_AND_SIGKILL_PUBLICATION。actor/Adam/冻结reference/采样器与prompt游标/全部Torch-Python-NumPy RNG精确恢复；控制下一批及下一更新最大差异0.0。两次真实自有CPU子进程SIGKILL验证：未发布完成marker的保存被拒绝，完整checkpoint恢复后实际继续至版本6。仅固定LR/lag0/无在途队列的CPU协议资格，GPU/native分片与跨设备传输仍未测。

新增持久投递/actor事务CPU实测：PASS_CPU_DURABLE_DELIVERY_AND_ACTOR_TRANSACTION_CONTROLS_NOT_GPU_RELEASE，用时28.816秒，两种actor故障边界共6次真实自有子进程SIGKILL。checkpoint前故障先实际恢复再重放一次更新；完成marker后故障恢复新checkpoint并补记消费、不再step。两种恢复均参数最大差0、Adam状态精确相同。首次诊断脚本重复resume被框架拒绝，失败保留后修正调用并重测；其中18项journal与3项checkpoint新增已计入主套件；52项目标是历史主套件子集，不额外累加。长期online producer集成、GPU/native DCP/非零lag/断电尚未合格；详见[持久事务说明](../rl/docs/DURABLE_DELIVERY_20261205.md)。

多轮journaled online runner：PASS_MULTISTEP_CPU_JOURNALED_ONLINE_RESTART_CONTROLS_NOT_GPU_RELEASE，每种实际连续8次持久更新，共4次自有CPU子进程SIGKILL；普通重启及各边界与不中断控制逐参数/Adam/采样计数对拍。本次prefill_compute_reuse=True；开关和policy源码纳入run/checkpoint，切换后恢复拒绝。独立task seed是实际采样RNG，原native worker Generator保持未使用状态。当前实测回执绑定当前源码，旧版本次数不重复累加；非GPU/长期负载/能力资格。

持续runner专项21项CPU检查通过（7.0秒），包含可选prefill真实前向工作量、配置冻结、显式sampling_seed及切换后恢复拒绝；与369主检查、14项独立prefill policy控制分别统计。

P042已修复：显式sampling_seed=20261205仅与逻辑任务上下文派生采样，task ID仍绑定run。真实两份无关Python/NumPy RNG不同的base容器，actor相同而run SHA不同，8更新后参数/Adam/采样计数仍精确一致；这不声称故意不同的全局RNG状态也相同。当前实测绑定版本替代历史证明，旧次数不累加。

重复prompt prefill计算复用实测：820480参数FP32/单CPU线程，5组，prefill中位耗时比旧/复用约2.53–12.61，含32输出token生成约1.09–3.50。真实hook核对prompt前向token从G×S降为S，KV保持每回答私有；没有paged KV或跨请求缓存。实测CPU值不外推1.52B/H800，MEASURED不改为生产PASS。见[实验与接入边界](../rl/docs/GROUP_PREFILL_REUSE_20261205.md)。

定向零方差/verifier基础设施边界：PASS_CPU_DIRECTED_ZERO_VARIANCE_RECOVERY_AND_VERIFIER_INFRA_CONTROLS_NOT_GPU_RELEASE，实际4次持久更新中补采样11组零方差；另2次自有CPU子进程强杀恢复后模型/Adam/采样计数与不中断控制精确相同。补采样预算1耗尽、verifier连续3次失败两个真实负对照均停止且不step，任务分别保留READY或FAILED，未将基础设施失败写reward=0。旧v1普通8更新轨迹零方差为0；当前普通轨迹实际触发2组，定向控制另外覆盖密集补采样和预期失败边界。仍非GPU/RPC/长期负载或能力资格。

## 已实现与实际边界

- SFT使用独立TorchTitan候选adapter，保持原生参数名/权重绑定，支持segment block-causal、位置重置、assistant token归一化、分块CE和有身份的pack游标。CPU前向/SDPA梯度/分块loss对拍通过；Flex CPU只测前向，GPU反向、编译和性能未测。
- 原生KVcache、GRPO目标、严格版本队列及代码执行隔离已做CPU机制测试；完整GPU异步采样/权重传输/断点闭环尚未合格。旧verl/SGLang环境锁保持BLOCKED，未修改活跃环境。
- 首个全局池仍是结构候选。包装剥离、保留问题全文核验与短中文基准匹配已在全量curation和独立契约审计执行；宽泛语义/改写近重与内容质量仍OPEN。低频64字符anchor仅加速检索，命中后仍核验完整题目，避免只凭boilerplate误杀。
- V2 metadata保留逐源许可与转换记录，重新计算变更消息的token；source cap的选择哈希与最终全局shuffle哈希独立，K路归并避免按源拼接和早期配比偏移。整数final匹配/Python AST仅是局部检查，不证明推理正确或代码可执行。
- [监督权重盘点工具](../sft/docs/SUPERVISION_PROFILE_20261205.md)按任务/语言标签/显式reasoning字段/回答基本汉字band汇总实际记录目标数。真实全池扫描已完成；记录标签与字符占比不能替代精确中文或thinking token份额。
- Codeforces不完整official tests、只有样例的APPS题、未知许可、疑似污染与隐私信息均需review。Infinity已由用户官方网页授权并完成固定revision补充下载；新attempt独立保留原401历史。LongWriter已独立处理但尚未全局治理合入；LongAlign数据card许可不明，未从代码仓Apache推断数据可直接训练。
- 全部GPU训练入口须等待4K WSD→16K→64K完整链路与能力门禁结束；短暂空闲不等于释放资源。

[完整机器快照](metrics/posttrain_preparation_20261204.json)、[SFT准备说明](../sft/docs/PREPARATION_20261204.md)、[工业RL方案](../rl/docs/INDUSTRIAL_PLAN_20261204.md)。原始数据、权重与重型运行证据留在外部data/posttrain，不入Git。

原生RL actor双CPU rank候选：PASS_NATIVE_RL_ACTOR_TWO_RANK_CPU_ONLY。全局动作token目标与串行最大参数差3.72529e-09，梯度累积划分差4.60306e-07；同步原生DCP恢复后下一步参数差0.0、Adam精确一致。22项专项已计入主套件；target别名、DDP mean/FSDP sum及全局零不step边界见[原生actor说明](../rl/docs/NATIVE_ACTOR_20261205.md)。GPU与长期RPC rollout资格仍未通过。

原生core.* actor已接入cached rollout及strict-lag0持久journal：PASS_NATIVE_KEY_CPU_JOURNALED_ONLINE_RESTART_NOT_GPU_RELEASE，实际8次连续durable更新、4次自有CPU子进程SIGKILL，37.443秒；正常/fresh-RNG/强杀场景参数差0、Adam和采样计数精确一致。CPU reference torch.save保存原生权重键，不是DCP/GPU/FSDP或长期RPC资格。见[原生在线接口](../rl/docs/NATIVE_ONLINE_20261205.md)。

科学源跨来源review工具：25项合成CPU控制（1.08秒）独立于369主项；真实已关闭8行prefix重新绑定raw/record SHA、题族及system变化匹配。只接受完整终态源DB，实际全池结果见下方；未完成的扫描不继承工具PASS，不自动合入curation/pack或发release。见[跨来源说明](../sft/docs/SCIENCE_CROSS_SOURCE_REVIEW_20261205.md)。

真实跨来源全池审查：SCIENCE_CROSS_SOURCE_REVIEW_COMPUTED_NOT_TRAINING_RELEASE，2026-12-05T22:20:15.277189+00:00，计数{"review_rows": 0, "rows_scanned": 1558716, "source_conflict_families": 92, "source_reference_rows": 1600812, "source_review_teachers": 13303, "source_unreservable_rows": 0}。覆盖原始1600812参考和13303待审teacher对，扫描冻结V3全1558716条，review overlay为0；仅声明完整prompt/参考族/exact teacher策略，不是改写/语义或科学真伪认证。

科学源GPQA/HLE扫描当前状态：SCIENCE_BENCHMARK_REVIEW_COMPUTED_NOT_TRAINING_RELEASE，2026-12-05T23:43:29.088761+00:00，计数{"budget_review_records": 0, "files": 6, "matched_records": 12, "records": 1599056, "review_required": 12}；完整终态仅证明此扫描范围，matched项仍需新curation隔离及独立重审，未发release。

新增基准worker曾被原内存守卫拒绝。已确认原source退出、local clone无fd/maps/sidecar且非保护inode，完整SHA匹配后仅对该本地副本发送缓存建议：44436283392→0驻留bytes，所有文件/stat保留；published NFS为不同inode且是审查输入。原门槛重新准入后实际启动扫描，未改生产缓存或放宽守卫。

完整参考扩展工具当前63项/2.89秒（独立369核心，含18 science审查/19组合元数据/26stream；旧17/37/38是历史或子集）。修复已命中后budget漏计，legacy reference-only枚举及大JSONL整行边界均保留失败。原raw16/effective32GiB与3GiB RSS不变，流式题干读取不保留巨大无关测试字段，见[全参考审查](../sft/docs/ALL_REFERENCE_REVIEW_20261206.md)。

实际全15类科学源审查：PASS_ALL15_REFERENCE_SCIENCE_REVIEW_NOT_TRAINING_RELEASE，2026-12-06T03:40:04.008429+00:00，计数{"budget_review_records": 0, "files": 6, "matched_records": 111094, "records": 1599056, "review_required": 111094}。运行期计数仅前缀，须真正all_reference_status及父终态；startup receipt不是健康。与旧仅GPQA/HLE的12条终态结果分开，新curation仍须消费所有overlay并独立重审后才可准入。

全原始科学参考canonical索引：20项CPU控制/1.18秒，独立核心及全参考审查控制。仅投影input/expected_answer，逐行对齐已关闭source_reference_contracts，覆盖丢弃/失败teacher；原严格题族与已有curation规范题族同时保留。不同参考/未解析参考产生review证据，普通坏teacher不连带隔离同题好回答，不证明科学真伪。见[原始参考题族索引](../sft/docs/SCIENCE_CANONICAL_REFERENCES_20261206.md)。

原始参考索引实际控制器：PASS_COMPLETE_CANONICAL_RAW_SCIENCE_REFERENCE_INDEX_NOT_TRAINING_RELEASE，2026-12-06T02:37:27.634351+00:00，计数{"canonical_alias_families": 599, "canonical_conflict_families": 283, "canonical_conflict_raw_rows": 578, "canonical_families": 1599739, "canonical_held_families": 283, "canonical_unreservable_rows": 0, "raw_rows": 1600812, "raw_unreservable_rows": 0, "strict_conflict_families": 92, "unresolved_reference_rows": 0}。只有完整终态和闭合SQLite身份可供后续新curation消费，运行前缀及工具控制不代表全量完成或数据release。

题族隔离ledger工具23项/0.74秒独立CPU控制，覆盖父终态/source/SHA/全15类清单、未知/重复ID、组件全成员与实际cohort绑定、matched与budget重叠计数。普通teacher质量不作全族传播，未命中补集不自动release。

题族隔离ledger实际状态：COMPLETE_FAMILY_REVIEW_LEDGER_NOT_SELECTED_DATA_OR_TRAINING_RELEASE，2026-12-06T03:45:47.193588+00:00，计数{"benchmark_budget_rows": 0, "benchmark_matched_rows": 111094, "benchmark_overlay_rows": 111094, "component_members": 91922, "component_members_bound": 91922, "curated_records": 1558716, "held_families": 203262, "hold_reason_rows": 203275}，原因对应题族数{"CANONICAL_REFERENCE_DISAGREEMENT_REVIEW": 283, "DECLARED_ALL15_BENCHMARK_FAMILY_REVIEW": 111070, "V3_COMPONENT_FAMILY_REVIEW": 91922}。完整父输入/闭合SQLite绑定；它只是新curation的待审政策输入，仍须保留原完整pool的held-out/RL保留题约束，重新对实际选中集做all15/schema/near/目标token审计与pack，不能视为最终数据发布。见[题族隔离ledger](../sft/docs/FAMILY_REVIEW_LEDGER_20261206.md)。

新完整池selector当前21项/2.09秒CPU控制，含18政策消费/原始split子集及3完整联合流程，不重复累加为core或独立18项。验证选样前消费ledger、RL保留题、被drop的teacher原始held-out别名、实际schema/重编码与配置变化失败终态。v1 importlib收集失败保留，v2/v3通过；新science100000行是筛选cap，不是目标token训练配方或release。见[新筛选闭包](../sft/docs/FAMILY_POLICY_CURATION_20261206.md)。

真实新筛选接口canary：PASS_REAL_EIGHT_SOURCE_RECORD_FAMILY_CURATION_SCHEMA_REENCODING_CANARY_NOT_FULL_CURATION，2026-12-06T04:18:09.432006+00:00，{"curated_candidate": 7, "curated_review": 1, "family_held": 0, "original_candidate": 7, "original_review": 1, "records": 8}，完整重编码/schema/raw canonical身份对齐；仅8条接口，不继承为整池筛选或最终质量。

实际新V4全池筛选：PASS_FULL_FAMILY_CURATION_CANDIDATE_NOT_TRAINING_RELEASE，2026-12-06T13:23:36.611356+00:00，计数{"code_reward_conflict_families": 452, "decision_candidate": 6254567, "decision_review": 429390, "family_risk_quarantined": 432, "heldout_bounded_subsample": 101689, "processed": 6683957, "same_canonical_question_variants": 209735, "selected_rl_test": 208, "selected_rl_train": 17583, "selected_rl_validation": 132, "selected_sft_test": 5504, "selected_sft_train": 1605665, "selected_sft_validation": 5506, "unselected_by_source_cap": 4308113}。运行前缀不代表终态，完成仍须独立实际选中all15/contract/near/目标token审计与pack，未开始GPU SFT/RL。

V4已实际完整处理6683957输入、输出1634598条/90分片；全raw参考split={"raw_reference_rows": 1600812, "unreservable_rows": 0}，政策消费={"candidate_to_review": 106515, "held_rows": 218257, "rows": 6683957}。这是筛选终态，不继承为独立契约/来源消息/全15/near/配方/pack或GPU PASS。

新独立审计控制分别30项/36.51秒（源哈希+规范消息/不可变归属、全输入split/族隔离）、12项/0.11秒（全15入口及严格零review）、15项/0.8秒（隔离调度/owner/源/零计数）。不累加为core能力，旧29/10项已包含在当前30/12项中；关闭SQLite reader22另计。P055原回答/许可漏检与P057实际空WAL误拒均保留。原契约和全15已实际结束，新family-only完整重审在独立新attempt运行；最多两项重CPU任务，CPU/nice15/CUDA隐藏及原内存门槛。见[独立审计链](../sft/docs/SELECTED_AUDIT_CHAIN_20261206.md)。

P057：原family实际在5054602输入后拒绝有空WAL/SHM的代码源，两后续队列依赖失败退出；失败attempt保留。新reader22项/7.87秒单独通过，实际两代码源总30299行只读count接口通过且原文件/stat保留。集成后family30含旧29与真实checkpointed空WAL输入路线，22未重复计入30。旧all15闭包实际exit0后才编辑，原完整契约/all15保留各自实际执行源码版本与SHA；P058共享模块仅review零计数变化、IO函数AST未变，不把历史整文件pin写成当前匹配，也未重跑已有全池；工具/接口PASS不代替下面的整池真实结果。

当前独立family实测：PASS_SELECTED_PAYLOAD_IDENTITY_ALL_INPUT_SPLIT_AND_FAMILY_HOLD_AUDIT_NOT_RELEASE，2026-12-06T16:20:35.281925+00:00，{"input_records": 6683957, "input_unreservable_records": 2973, "raw_reference_rows": 1600812, "raw_unreservable_rows": 0, "selected_records": 1634598}；完整源payload/批准消息/不可变归属、原始split及held族逐选中核对，不调用selector.policy.apply。该范围不证明科学语义真伪或最终配方/pack/GPU。

V4剪除前完整监督盘点：PROFILED_RECORD_CONDITIONED_SUPERVISION_NOT_TRAINING_RELEASE，2026-12-06T16:23:21.177689+00:00，扫描1634598条；精确加总已审计token元数据并对账source/stage，不是再次全量分词。

新near组件剪除前基线：SFT train1605665行/2193792033assistant targets；按zh记录标签条件目标全池4.274799%、8K5.982116%、32K0.678118%，非精确中文token。science100k行占26.520582%目标，code任务7.286452%。自然两stage混合要达到假设长阶段5% zh标签目标需81.48348% short-target replay，10%不可达；不是已选训练配方。隔离近重后需重盘点，详见[目标权重与供给诊断](../sft/docs/SUPERVISION_TARGET_MIXTURE_20261206.md)。

V4新near完整组件实测：COMPONENT_REVIEW_FENCES_COMPUTED_NOT_TRAINING_RELEASE，2026-12-06T16:49:48.424031+00:00，{"components": 4461, "components.CROSS_SPLIT_FENCE_REVIEW": 85, "components.LEXICAL_COMPONENT_REVIEW": 3334, "components.RETRIEVAL_UNRESOLVED_REVIEW": 1132, "components.SFT_RL_FENCE_REVIEW": 12, "cross_branch_edges": 12, "cross_split_edges": 216, "review_edges": 6559, "review_member_rows": 8145, "rows_scanned": 1634598, "unresolved_reason_rows": 1708}。全部listed review成员进入独立候选剪除，不只剪跨split边，也不自动admit其补集。

严格字节不变候选剪除/独立exact-subset工具22项/0.83秒通过；全部review成员排除，不refill、不改消息/许可/split；绑定已通过父契约/family/all15及完整组件。独立审计重新读父池，验证新记录集合恰为parent-minus-review，文件SHA重新绑定也不能掩盖回答/归属/顺序/成员变化。

V5候选物化→独立字节子集→新契约→新监督盘点：PASS_REVIEW_EXCLUDED_CANDIDATE_SUBSET_AUDIT_AND_PROFILE_NOT_TRAINING_RELEASE，2026-12-06T17:30:12.485041+00:00，当前reprofile。已完成阶段{"byte_subset": "PASS_CANDIDATE_STAGE", "fresh_contract": "PASS_CANDIDATE_STAGE", "materialize": "PASS_CANDIDATE_STAGE", "reprofile": "PASS_CANDIDATE_STAGE"}；非最终配方/pack或GPUrelease。

V5独立字节子集实测：PASS_EXACT_BYTE_SUBSET_AND_WHOLE_REVIEW_EXCLUSION_NOT_TRAINING_RELEASE，parent=1634598，kept=1626453，excluded=8145；继承父证明只基于实际字节包含，不等于剩余记录语义全部合格。

P058主动反例：真实near→component在零关系、零关系但含一个unresolved成员两场景均KeyError review_edges；Counter JSON不保存零键，旧消费者直接索引。原setup目录错误与2个真实失败均保留；修复后component24含旧22+两新整链路例，IO/hash/path/RSS函数AST未变，变化闭包逐项重验，无累加历史次数。

V5剪除后的独立near/组件复扫：PASS_V5_ZERO_REVIEW_GRAPH_RECHECK_NOT_TRAINING_RELEASE，2026-12-06T17:39:46.400808+00:00；最终要求零review关系及零unresolved成员，不满足保留新overlay并阻塞，不放松预算。仍非穷尽语义/改写召回或最终训练release。

V5候选完整实测汇总：ACTUAL_COMPLETE_V5_BYTE_SUBSET_CONTRACT_PROFILE_AND_ZERO_LEXICAL_CHECKS_NOT_RECIPE_PACK_GPU_RELEASE，2026-12-06T17:46:02.214287+00:00，1626453条/完整剪除8145review成员；独立字节子集、新鲜契约、重盘点、1626453条实际零关系/零未决图均完整结束，两外层进程exit0。配方、全量编码/pack和GPU仍未准入。

V5当前SFT train1597636行/2169058854assistant目标元数据；zh标签条件4.310514%（8K6.005502%/32K0.692068%）、code标签7.346618%。只是按整条记录标签条件加总，非精确中文/代码token；5%/10%情景不当冻结配方或质量收益。

V5全部SFT重新编码/自然stage基线：PASS_FULL_SFT_REENCODING_NATURAL_BASELINES_NOT_RECIPE_OR_TRAINING_RELEASE，观测2026-12-06T19:38:51.595888+00:00、当前32k_test。一个CPU worker，nice15/CUDA隐藏/OMP1、原内存守卫及3GiB RSS上限；真实逐条校验token和assistant目标，六个stage/split顺序执行。已结束阶段{"32k_test": "PASS_FULL_REENCODING_CANDIDATE_NOT_RELEASE", "32k_train": "PASS_FULL_REENCODING_CANDIDATE_NOT_RELEASE", "32k_validation": "PASS_FULL_REENCODING_CANDIDATE_NOT_RELEASE", "8k_test": "PASS_FULL_REENCODING_CANDIDATE_NOT_RELEASE", "8k_train": "PASS_FULL_REENCODING_CANDIDATE_NOT_RELEASE", "8k_validation": "PASS_FULL_REENCODING_CANDIDATE_NOT_RELEASE"}。8对齐仅为候选资产，不是正式训练batch配方；自然32K未混短回放。

V5联合监督供给诊断：{"natural_pools_no_replay_diagnostic": 2169058854.0, "phase80_20_short25_supply_only_diagnostic": 1737797669.412, "zh10_code15_task_floors_source35_diagnostic": 934975910.0, "zh10_code20_task_floors_source35_diagnostic": 638009750.0}。使用实际train元数据分组、短样本跨两阶段共享不重复供给、每阶段语言/任务及source约束。连续LP可拆开一条对话，故只给数学上界，不证明完整记录可行、科学真伪、精确中文token或质量收益；80/20、25%及各下限均是假设情景，未冻结。见[编码与联合供给](../sft/docs/FULL_REENCODING_AND_SUPPLY_20261206.md)。

V5原始对话→pack全span独立审计：PASS_ALL_SIX_FULL_PACK_AND_EVERY_SOURCE_REENCODING_NOT_RECIPE_OR_RELEASE，2026-12-06T20:29:54.166933+00:00、当前32k_test；实际完成6/6。内部SHA/自有ID数据库一致之外，从原始完整对话重新编码，核对所有ID/顺序/token/labels/边界及每个source目标窗口。新增14项CPU控制2.68秒含两个自洽重绑反例，原13项不累加；读者自身只读mmap页表驻留释放，无全局文件缓存回收请求。见[来源审计](../sft/docs/PACK_ORIGIN_AUDIT_20261206.md)。

v16闭合私有审计索引缓存维护：三个实际exit0的family/near producer、旧临时SQLite不在当前encoder/原始来源审计活跃及排队输入中，无FD/maps/sidecar/别名/391保护inode。完整维护SHA后逐文件fsync+DONTNEED，驻留8176881664→0bytes，字节/stat保留；原raw16GiB/effective32GiB准入未变。维护前守卫计算admitted=False、raw/effective=16482611200/33662480384bytes，under_oom=False；未启动未准入新heavy child。维护后原准入恢复；维护稳定身份不等于私有DB内容语义资格，cgroup变化含并发。

P059历史源码实证：从Git a4e9374读取原内部pack审计精确SHA f735b00c615be2fb43c91f78b45efadcd3ad2ce7f1b03a0cdf1d7f97e7d75d11，实际执行两个自洽重绑小样本均通过，当前原始来源检查均拒绝；所有fixture字节核验未变。初次辅助helper把pytest numbered目录和current软链重复匹配，在任何fixture哈希/审计前预检失败；原helper/失败保留，v2显式拒绝软链且唯一匹配后成功。不冒称实际候选遭改写或额外单测数量。

P055负对照：EXPECTED_SELECTED_FIDELITY_COUNTEREXAMPLES_REPRODUCED，旧checker在两条合成反例中未拒绝被改写回答/许可（fresh旧schema/完整token契约仍PASS）；原source/code/log与旧队列配置保留。当前checker独立核对允许的SFT canonical messages或完全不变RL messages及source/revision/license/upstream/reward等归属，另查license cohort一致。不是实际数据已被篡改或新全池审计通过的证明。

后续只读诊断调度16项/0.7秒通过；两路都等待契约→family及全15审计父实际完整PASS与同一选中集的独立结果，才启动新近重→组件和监督盘点。旧near/controller27、component22、profile21源码逐项仍匹配原资格，不重复宣称已重跑。近重保守review及按记录标签加总已审计assistant目标不产生语义真伪、精确中文token、混合配方或训练补集release。见[新选中集诊断](../sft/docs/V4_POSTAUDIT_REVIEWS_20261206.md)。

V4新诊断队列：near/component=PASS_EXPANDED_CANDIDATE_PREPARATION_NOT_TRAINING_RELEASE（2026-12-06T16:49:48.781154+00:00）；supervision=PASS_EXPANDED_CANDIDATE_PREPARATION_NOT_TRAINING_RELEASE（2026-12-06T16:23:21.555942+00:00）。两旧审计lane全部结束后，两新lane合计最多两个重CPU worker；等待不是实际数据扫描PASS。

当前family-only完整重审控制器：PASS_EXPANDED_CANDIDATE_PREPARATION_NOT_TRAINING_RELEASE，2026-12-06T16:20:35.585835+00:00，当前v4_family_payload_splits_reaudit；真实阶段记录{"v4_family_payload_splits_reaudit": {"artifact_sha256": "050b58e54ad442ddd13aa5ae0ba93de1bfd013ac783c99943dd809a96d6361c7", "command": ["/opt/yuformer-torchtitan/bin/python", "/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer/tools/audit_selected_family_policy.py", "--corpus", "/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer/data/posttrain/curated-20261206-v4", "--contract", "/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer/data/posttrain/curated-20261206-v4.contract-audit.json", "--config", "/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer/sft/configs/posttrain_curation_v4.json", "--out", "/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer/data/posttrain/curated-v4-family-audit-20261206-v2", "--scratch", "/opt/yuformer-posttrain-scratch/v4-selected-audits-20261206-v3/family"], "completed_at": "2026-12-06T16:20:35.585812+00:00", "dependency_sha256": {"/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer/data/posttrain/curated-20261206-v4.contract-audit.json": "cd9e714fee3b10e3f73dc0fe57c93b705f90ccf830862660d7e71247430627ec", "/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer/data/posttrain/curated-20261206-v4.controller.json": "4467198809bd462d45404513d3f737b1df540b9b4b291f444cb72e96d0c126bb", "/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer/data/posttrain/curated-20261206-v4/curation_status.json": "6752844854414156d28194a5ed099819cdf811ec2f4252fc39a077dafd80da02", "/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer/data/posttrain/curated-v4-all15-audit-20261206-v1/all_reference_selected_status.json": "bc5cfda83ff887b3fc6b13401199a042cc824ea02e5f26d6ad92281baa458ad3", "/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer/data/posttrain/qualifications/all-reference-audit-controls-20261206-v4.json": "fa3f8ef7960317f70719e6e5833542627061625d1a0381ae73119ece6a763d4f", "/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer/data/posttrain/qualifications/closed-sqlite-input-controls-20261206-v1.json": "cb33ebfd644fb4d3962552d6ecca08456206b869379cf798b2e668c403f975e4", "/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer/data/posttrain/qualifications/posttrain-curated-all15-wrapper-controls-20261206-v4.json": "dcefaacbbb3ef97f58a2df235fb9f10d807225ee7546b7acf24e7fe600a90f9d", "/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer/data/posttrain/qualifications/posttrain-family-curation-controls-20261206-v3.json": "3bf6561047c1640f7f77f7a566527cecf877b7cabbf04acbfd77fa2f67277dec", "/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer/data/posttrain/qualifications/posttrain-review-stage-controls-20261206-v1.json": "897e28bb7d693cfdba7d4d2b49fdee470338753214ea567857edb5a224a34372", "/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer/data/posttrain/qualifications/posttrain-selected-audit-stage-controls-20261206-v3.json": "2d1cf246a583e198842205e84b88f92ec0bfb774a36b9850de0602cefebfa931", "/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer/data/posttrain/qualifications/posttrain-selected-family-audit-controls-20261206-v3.json": "951431e604f73129bb90c278cf47f53ba54d3f6829b904d38439137b30834a51", "/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer/data/posttrain/v4-all15-selected-audit-20261206-v2/controller_status.json": "0dd3b4395f253068181a44000cb5f65935f55f4d0899640f134c1fc0d7663347"}, "log": "data/posttrain/v4-family-reaudit-20261206-v3/v4_family_payload_splits_reaudit.log", "pid": 847107, "process_start_ticks": 1178164397, "returncode": 0, "started_at": "2026-12-06T15:44:48.958363+00:00", "status": "PASS_CANDIDATE_STAGE"}}。等待依赖不是实际审计完成，只有实际退出/结果与源码SHA绑定才可准入。

选中集全15独立审计控制器：PASS_EXPANDED_CANDIDATE_PREPARATION_NOT_TRAINING_RELEASE，2026-12-06T15:30:55.895253+00:00；入口和控制器双重要求review/matched/budget全0。计算完成但仍有review的overlay保留并阻塞，未发布数据或GPU。

一次新测试入口在原内存门槛前拒绝，未启动pytest。真实SQL canary退出后，科学源已发布DB不在活跃/排队SQL输入集、无FD/maps/sidecar/保护inode，完整SHA核验后只对该闭合文件fsync+DONTNEED：驻留44436283392→0 bytes，文件/stat保留。原准入恢复；此处不同于旧local clone操作，未触及正在读取的source JSONL或pretrain缓存，cgroup变化含并发影响。

V4筛选实际退出后，下一契约worker被原内存守卫暂缓；确认独立审计从完整源及选中JSONL重建、不读selector私有SQLite后，仅对该已闭合文件完整SHA及单文件缓存建议，驻留74512543744→0 bytes，stat与文件保留。其SHA是维护时稳定身份，原producer没有该私有scratch的manifest摘要；不称原数据语义/内容已独立合格。原门槛不变，不触及生产或活跃输入缓存。

P056：首次缓存维护helper假设终态controller含command，实际argv在独立launch receipt，KeyError在目标哈希/fsync/缓存建议前退出。保留失败helper与回执，新v15绑定launch PID/ticks、资格、launcher及终态result SHA后才使用路径。无训练/文件内容修改，不隐藏辅助脚本失败。

跨来源全池review控制器：PASS_EXPANDED_CANDIDATE_PREPARATION_NOT_TRAINING_RELEASE，CPU/nice15/CUDA隐藏；仅当科学源及其控制器真实终态、资格和独立curation审计全部对齐且原内存门槛准入后启动。该阶段不合并新训练集、物化pack或发布GPU。

完整自然stage编码与原始来源审计：1608542 SFT records、全部split 2198454191目标、train 2169058854目标，六项producer及独立auditor真实exit0；共享冻结chat定义，所有原始ID/顺序/input/labels/边界/source窗口精确一致。P059完整实际验证通过，最终混合/短回放与GPU仍需单独准入。

P061异常证据传递：21项定向通过，新增11项已包含在当前369主套件内；stdio/callable失败保留有界退出码/耗时/stderr摘要和SHA，校准review保留实际负对照结果，分类/奖励/成功结果/预算不变。原Git三条合成故障旧丢失/新传递已复现，P034历史主机原因仍未知。见[诊断与复验](../rl/docs/VERIFIER_FAILURE_EVIDENCE_20261206.md)。

P062恢复汇总：原生在线/持久在线/零方差与infra/专项unit都已实际PASS，prefill子进程exit0并生成--out目录下benchmark_status.json，其状态为MEASURED。原collector把目录当文件，实际IsADirectoryError且外层exit1保留；新15项显式文件/目录/终态/退出码/来源合同控制后只收集已完成原产物，不重复实验、不改写原失败，也不把MEASURED升级为生产PASS。

完整记录混合候选已实际选出：全部1597636条训练记录编码位置索引完成，15项索引控制及19项完整记录选择控制通过；三套候选均真实exit0。选择哈希和原训练shuffle独立，8K与32K阶段使用不同sample，无跨阶段重复；32K约25%监督目标来自原短桶。以下均按整条记录metadata加总目标，不是精确中文/代码token，也未衡量能力收益。

| 实验候选 | 总assistant目标 | 8K zh/code目标 | 32K zh/code目标 |
|---|---:|---:|---:|
| balanced_code15_250m | 249905930 | 10.4966%/15.4999% | 10.4101%/15.4861% |
| balanced_code20_250m | 249907891 | 10.4990%/20.4995% | 10.4201%/20.4987% |
| natural_control_250m | 249925062 | 6.0022%/10.3565% | 1.9685%/3.2586% |

语言/任务/来源门槛是待比较的实验假设；不能据供给通过直接签正式配方。见[完整记录实验](../sft/docs/WHOLE_RECORD_PILOTS_20261206.md)。

实验混合pack与独立来源审计：PASS_THREE_EXPERIMENTAL_PACK_VARIANTS_AND_ALL_SIX_SOURCE_AUDITS_AFTER_SERIAL_RECOVERY_NOT_RELEASE，观测2026-12-06T23:52:54.853099+00:00，实际已结束独立phase审计6/6。冻结原tokenizer/packer重新编码、全局原shuffle归并、128-pack更新对齐与实际source/task/语言标签/短桶目标窗口；最多两个CPU worker，原内存准入不变，不占GPU。新增14项17.72秒控制通过；首次2失败/12通过及P063修复保留，不改写旧失败。完整实际完成只按各child退出及审计终态判断，当前snapshot不证明最终recipe、语义质量或GPU资格。

v18缓存维护：仅对已退出且被新审计替代的旧失败private scratch索引核验完整维护SHA后逐文件fsync/DONTNEED，驻留3736985600→0bytes，stat/原文件/失败状态保留；无FD/maps/sidecar/别名/391保护inode，当前及排队输入排除。旧child marker仍RUNNING且无structured returncode，outer error记录code1，不修写为PASS。原内存门槛不变，维护身份非语义资格，内存变化含并发；预检误用PASS前缀的失败也单独保留，修复为精确实际ACTUAL终态后才执行建议。

P064报告资格纠正：pilot-report-controls-v1直接运行一个缺少unittest.main的文件，实际只执行7项却硬填10项，该旧回执无效并保留。当前报告资格以显式unittest loader真实运行两模块并核验实际执行计数的新回执为准，不从进程exit0推断测试已发现或已通过；该错误未改变当时core319或pack14项的实际执行，当前源码资格另由最新主套件给出。

P065原队列外层exit1及两个32K审计main内存preflight exit1保留；两套8K审计和32K producer原实际PASS不重写。父检查通过不保证导入后的子检查通过，拒绝时无具体子headroom，不称OOM或唯一归因。新串行恢复仅复用hash/source匹配的实际结果，父准入增加1GiB导入余量，child原16/32GiB门槛不变；只有精确原preflight且尚无新输出才可新attempt等待重试，实际数据错误立即停止。

v19最后SQL消费者完成后重新审定registry缓存资格：三个selector实际exit0，当前及排队pack仅读index_status身份、所选数据库和原V5 source，registry大DB不再打开。对这一个闭合本机文件完整核验producer SHA后fsync/DONTNEED，驻留916201472→0bytes，stat/文件保留；所选DB、source/pack/PT输入继续排除，无后置重hash。str传Path-only SHA函数的预检失败保留，未触及目标后才修复。

三套实验候选的两个phase pack及全部六项独立原始来源审计已实际完成；原队列失败与恢复证据并列。完整记录与目标窗口可行性不等于模型收益、正式配方或GPU资格，正式release仍独立阻塞。

当前SFT启动/实际LR修复：54项定向包含于完整369项，不额外相加。真实natural32K从128-pack对齐改global32时原builder虽可整除却产生最后2个全padding更新，实际native CPU loss NaN；新门禁按真实计数/类型、padding<globalbatch提前拒绝，不丢尾或跳步。optimizer数值也在参数更新前验证有限性。原三候选global128仍安全，冻结编码依赖未变。

SFT现在显式选择sft-actual-update-warmup-cosine-v1：真实warmup末更新到peak、真实最后更新到min；checkpoint绑定策略/horizon/warmup/min与counter，恢复实际optimizer group LR。stock虚拟末步是上游有意语义，16更新/warmup1原末LR约2.19667e-6、下一未使用值才2e-6；新政策的16次原生标量AdamW示范更新首2e-5/末2e-6，未执行LLM训练。模板warmup20用于16updates仍拒绝，不替用户自动缩短；这不是已批准生产超参。见[SFT启动几何与LR](../sft/docs/UPDATE_GEOMETRY_AND_LR_20261207.md)。

当前native SFT和RL actor双CPU-rank恢复来自本次实际完整369套件，原生DCP下一更新delta0，非另外重复实验。其余五份native在线/持久化/zero-infra/unit/prefill实验依赖SHA未变，只重验后复用原测量与时间；新closure收集和旧P062恢复/失败并列，不把全树源码变更误当旧actor证明仍覆盖当前builder，也不把CPU机制升级成GPU/完整模型/能力PASS。
