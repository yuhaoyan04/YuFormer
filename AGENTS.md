# YuFormer 开发指南 (AGENTS.md)

## 当前事实与操作约束（PT复核2026-12-08T00:46；独立解读/census完成，SFT当前369）

**会话与调度。** 用户要求持续推进、会话不结束，使用可被新消息唤醒的低token等待，禁止空转。完整pretrain复核每12小时；下一次2026-12-08T12:46:12.619001UTC，之前不轮询训练/GPU。新用户回合或声称CPU任务继续时先读轻量marker并核对实际PID/ticks/退出，startup或旧快照不算当前健康。活跃CPU数据任务15–30分钟轻量检查，无任务则等待下一真实工作节点。不得启用子代理，除非用户另行明确授权。


**当前SFT新增修复已完成CPU资格（01:24）。** 前次半日发布e3f74b2057978c939101268e722c065d1ed5dad3（00:55 ATTENTION/new census）；本次实际发布状态以data/health/repository-publication-20261123.json及sft-geometry-lr-publication-20261207-v1.json为准；下次PT12:46，禁止中间PT/GPU轮询。P066真实negative：natural32K原128对齐/2048pack/80pad改global32，原builder接受64更新、最后2全padding、实际尾mask0目标/native紧凑CPU loss NaN；无真实LLM/optimizer/PT修改。新SFT config只在启动前检查整数geometry/real+padding与padding<globalbatch，合法overalignment仍接受，不隐式丢尾。P067 stock虚拟last step实测16更新/warmup1末次用factor.10983358，下一未使用值才.1（上游有意政策，不称generic bug）；新独立backend lr.py选择sft-actual-update-warmup-cosine-v1，真实warmup末peak/真实最后min、严格有限整数/horizon/optimizer数值与checkpoint策略身份、恢复实际optimizer LR。模板与fixture显式schedule；W20>=T16仍前置拒绝，不自动缩短、不批准最终生产参数。

**实际新资格。** 定向v1 40项属加数值守卫前版本；当前v2 54项16.77秒wall通过，包含在完整当前369项/3subtests/87.73秒（原319+新增50，不相加54）；完整exec17830已取回0，own pytest树sampled max2378936320bytes<8GiB，原16/32GiB准入/nice15/CUDA隐藏/OMP1，所有重CPU worker已退出。data/posttrain/qualifications/posttrain-cpu-tests-20261207-v27.json，controller core-sft-geometry-lr-20261207-v27；includes新lr.py/模板源闭包。真实old-negative metadata被新builder按正确原因拒绝，global128/T16/假设W1标量native首2e-5末2e-6；sft-fixed-real-geometry-lr-replay-20261207-v1.json。新native SFT与RL actor两CPU-rank proof均从该次369真实report提取，非额外重跑：sft-native-distributed-cpu-20261207-v3.json、native-rl-actor-two-rank-20261207-v3.json。其余五份RL durable/online/unit/prefill实际code依赖SHA未变，只重验并复用原实验/原时间，rl-current-closure-after-sft-geometry-lr-20261207-v3.json；原P062失败与P034 unknown保留。6个数据pack/origin审计依赖5个冻结SFT/BPE文件没改，数据资格仍有原范围。旧core319/native actor v2不是当前builder资格。report generator已优先current369/native新receipt，当前10项报告控制补齐两个exporter/maintainer/audit实施源码pin并通过；双实际导出通过，391于01:40:28 unchanged，发布保持staged/source审计和远端SHA核验；正式GPU/模型能力/生产recipe仍OPEN。入口sft/docs/UPDATE_GEOMETRY_AND_LR_20261207.md。

**最新PT复核、独立解读及新窗口census完成（12-08T0046）。** 半日独立解读（2026-12-08T00:46:51.743502+00:00）：运行控制通过，验证质量继续ATTENTION。180580步/757407416320labels（78.385922%），同c5bc attempt/sourceAF54，4K stable/LR1e-4。722份原生结构/完整控制、18060实际LR标量及六计数/164Adam/8rank RNG/source/cursor一致，非新全浮点扫描。九域宏CE176k→178k→180k=2.217945099→2.216269493→2.216385603，相对176k-0.070313%，相对178k+0.005239%，不能称持续单调下降。相对176k回升域%={"books": 0.0580978551108835, "qa": 0.0008417786463210675, "web": 0.002169004035446065}。中文/百科/代码本窗口端点降低，原回升历史与未知因果保留；相对178k仍回升%={"validation_metrics/domain/academic/loss": 0.042925172298202696, "validation_metrics/domain/books/loss": 0.09833650168153962, "validation_metrics/domain/chinese/loss": 0.024435284550894387, "validation_metrics/domain/math/loss": 0.0647350229001864, "validation_metrics/domain/qa/loss": 0.04431386110286262, "validation_metrics/domain/web/loss": 0.04716272835147972, "validation_metrics/loss": 0.0052389769558125465}，不能混用参照。exp宏CE=9.174111986仅为域PPL几何均值，非corpus PPL；固定64/域，无逐文档CI或新公开能力成绩，P019继续OPEN。本次额外census在原raw16/effective32GiB guard未准入时只排队，不启动NumPy child；准入后才运行一个低优先级单线程CPU child，未降阈值或回收训练/当前/计划输入cache。新实际176000–178000及178000–180000各8388608000labels，重新绑定实际permutation/count矩阵与warmup/sourceoffset；3项offset/bounds控制复用未改source的12-07T0046实际执行，此次只重验SHA、不声称新测试。books目标份额0.390152%→0.389867%，QA0.100071%→0.099128%，web73.958467%→74.070728%；九域对全stable参考最大绝对差0.064617个百分点。小绝对差不能掩盖小域相对变化；粗域计数不证明域内语言/质量正常或解释验证因果，不事后签混合PASS。P018根因UNKNOWN_OPEN，配方/LR/门槛未改。八卡99–100%/60–74C/ECC0，CUDA峰67.46GiB、历史failcnt4及GPU0 NVML差3700MiB未增。90%duty预测总30.350952天、余7.752112天、ETA2026-12-15T18:49:42.016893+00:00，含尚未完成16K/64K，非保证。SFT三套250M完整记录数据/六phase来源审计及当前369 CPU检查已完成，最终配方/模型能力/完整1.52B GPU资格与PT全链交接仍OPEN；GPU后训练未开始。下一完整复核2026-12-08T12:46:12.619001+00:00，之前不轮询PT/GPU。机器证据SHA da3b47088e0e601dfe50eb3fafba8cba5ad5d6be59b2a688c023caa7bbb7d898。 主review exec97366与census exec11553均actual0（census外层结果以真实取回为准）；两个census进程均已退出，未反复PT/GPU采样。本轮发布及391/staged审计以data/health/half-day-publication-20261208T0046.json和canonical repository-publication为准，不从本指南推断发布成功。以下12-07记录保留当时执行/资格范围。

**活跃pretrain保护。** 1.516600064B/18L/H2560/FFN6912/40Q10KV/tied，8×H800，自11-15同attempt c5bc01ad619700958f8fdac0967605f2/source AF54，总966254395392 labels含4K WSD→16K→64K、用户33天。禁止修改活跃源码/config/环境/驱动/数据/generation/租约、重启或占GPU；阶段间空闲不算释放。正式GPU后训练等待真实完整context链、能力和资源交接PASS。保护基线data/repository_maintenance/20261123-protected-before-cleanup.json共391（389SHA+2stat），发布前完整核验。tokenizer65536/EOS0契约不变，0不能当无效目标丢弃。

**最近PT实际观测（12:46:42），独立解读与新窗口census完成。** 176580步/740630200320labels76.649607%，4K stable/LR1e-4；batchloss2.27519/gradnorm.2917，每卡TPS48454/MFU46.72%/CUDA峰67.46GiB。706份原生结构/完整控制、17660实际LR标量、六计数/164Adam/8rank RNG/source/cursor通过，非新全浮点扫描。八卡99–100%/55–69C/ECC0，历史failcnt4/GPU0 NVML差额3700MiB未增。质量仍ATTENTION：宏CE172k→174k→176k=2.222693443→2.218169689→2.217945099（vs172k-.213630%）；multilingual2.439335108→2.405721903→2.401052475，vs172k-1.569388%，但仍略高于168k2.398107767，不能称旧回升已因果修复。Chinese vs172k+.068297%、encyclopedia+.090826%；code/math/qa等相对174k也回升，不能只拿较早参照掩盖最近上升。P018根因UNKNOWN_OPEN，不称噪声或热改LR/配方；exp宏CE9.188430138仅域PPL几何均值，固定64/域无逐文档CI/新公开或最终能力P019 OPEN。90%duty预测总30.402115天、余8.303524天、ETA12-15T20:03:22.439292UTC（本时点，含未执行长阶段，非保证）。review data/health/assistant-half-day-pretrain-review-20261207T1246.json已actual0，exec11392已取回；下次12-08T00:46:12.619001UTC，之前不再PT/GPU轮询。

**本次额外census实际完成。** 原准入拒绝后轻量排队；只有原raw16/effective32GiB admitted才启动一个nice15/hiddenCUDA/OMP1/RSS3GiB child，actual exit0，owner/child退出。实际172000–174000/174000–176000各8388608000labels，完整重新绑定permutation/count矩阵与warmup/sourceoffset。中文3.507169%→3.501380%，百科0.501242%→0.500931%；全域对stable参考最大绝对差0.023402个百分点，非域内质量或因果证明，不事后设混合PASS。3项offset/bounds控制仅复用00:46实际执行的未改source SHA，不假称新测试。证据report/metrics/live_domain_window_census_20261207T1246.json；独立解读half-day-independent-interpretation-20261207T1246.json和P018跟进已完成，未降低门槛、回收输入cache或改活跃训练。本轮发布结果与391/staged审计以data/health/half-day-publication-20261207T1246.json及canonical repository-publication为准，不能从本指南推断发布成功。

**CPU与文件。** 仅nice15/CUDA隐藏、OMP1/OPENBLAS1，最多两个重CPU worker；双rank完整CPU测试只能等其他重worker退出。保留raw≥16GiB/effective≥32GiB，clean inactive信用至多1/4且上限16GiB，排除active/shmem/dirty/writeback，不降低门槛，每任务RSS预算。数据Python /opt/yuformer-torchtitan/bin/python；pytest /opt/yuformer-cpu-tests/bin/python；依赖/opt/yuformer-posttrain-data-deps，scratch /opt/yuformer-posttrain-scratch。禁止混装生产环境。缓存建议仅确认producer/consumer退出、不在活跃/排队输入、无FD/maps/sidecar/别名/391 inode的自有闭合文件，完整SHA→fsync+DONTNEED→stat/驻留证据，字节保留；无producer digest时维护SHA不当语义资格。v13/v15/v16/v17已冷却的DB禁止为核验再次读热；不碰PT/当前候选pack或仍需读取的输入，不系统drop_caches。删除用tools/clean_stale_artifacts.py先plan后apply，故障及未被新门禁替代的数据保留。

**数据完整候选事实。** 259/259唯一repo/revision/file资产验证（265/272是含旧7个401的attempt计数）。HF账号Yuhao04凭据隔离HF_HOME=/opt/yuformer-build/huggingface-posttrain-auth（700/600），不打印token、重登或代接受条件。GPQA/HLE仅隔离参考/评测，HLE文本匹配不当像素/全多模态证明。science raw1600812→1599056输出、283 raw参考分歧族578行与全部raw split先保留；完整V4重筛6683957输入/1634598选中，新原始来源保真/全15/完整split/family审计真实PASS。新near组件8145成员全部排除且无refill/promote/消息/归属/split/顺序改变，V5独立字节exact-subset、fresh契约/profile及1626453条零词面review/未决复扫PASS，不等于科学真伪或穷尽语义资格。V5 SFT train1597636/val5451/test5455，RL train17571/val132/test208。见sft/docs/REVIEW_PRUNED_CANDIDATES_20261206.md、SELECTED_AUDIT_CHAIN_20261206.md；历史旧V3/V4门禁不覆盖最新最终recipe。

**全量编码与pack实际完成。** 自然8K/32K各train/val/test六项19:38 producer、20:29独立origin auditor全结束，外层exec97148/99515实际exit0，该轮数据重worker已全部退出。共1608542 SFT rows、全部split2198454191监督目标，train2169058854（超过2^31）；逐条最终tokenizer重算，与完整pack原始ID/顺序/input/labels/边界/EOS/padding及source目标窗口精确一致，所有artifact SHA/源stat/计数核验，overlength全0。共享冻结chat定义，非第二套独立tokenizer。合并证据qualifications/v5-complete-source-encoding-pack-audits-20261206-v1.json；资产/opt/yuformer-posttrain-scratch/v5-full-reencoding-baselines-20261206-v1。自然基线8-pack对齐，不是正式global update128对齐或short replay；最终混合仍须重新物化/独立审计。producer原core308保持其执行版本，后来RL诊断改动不改变其5个冻结SFT/BPE依赖。P059完整实际修复已验证，原历史Git两自洽重绑反例保留。

**目标混合仍未冻结。** V5 train元数据标签条件目标：zh4.310514%（8K6.005502%/32K.692068%）、code7.346618%、math30.670710%、reasoning28.367484%、science4.665508%、instruction28.949679%；不是精确中文/代码token，reasoning字段整条60.700333%非thinking tokens。连续LP四假设上界2169058854/1737797669.412/934975910/638009750，短记录跨两阶段共享供给且不重复；可拆对话，非完整记录可行/质量收益或推荐参数。80/20阶段、25%短目标、zh10%/code15或20%均仅诊断。下一步完整记录pilot/实际target窗口/明确重复上限及32K短回放，不能按行cap或连续解直接签生产recipe。见sft/docs/FULL_REENCODING_AND_SUPPLY_20261206.md、SUPERVISION_TARGET_MIXTURE_20261206.md。

**当前SFT/RL代码与CPU证据。** 当前core369/3subtests87.73秒，含50项新SFT geometry/actualLR/optimizer检查及原11项P061，不相加54定向或旧319。source绑定posttrain-cpu-tests-20261207-v27.json；原生SFT双Gloo/DDP/native同步DCP optimizer/实际LR/data/RNG与RL actor双rank结果来自本次实际main，source当前、delta0。P061 sandbox失败证据/negative controls分类未变，P034历史主机失败根因仍OPEN。此前native8 durable更新/4SIGKILL37.443秒、research online4SIGKILL31.514秒、zero/infra2SIGKILL13.080秒、runner21项7秒、prefill实测的各自依赖SHA仍匹配，此次只复用，不伪刷新实验时间；新closure receipt将fresh actor与旧5份有效deps组合。原生CPU reference torch.save不是DCP；GPU/BF16/完整1.52B/FSDP2/NCCL/RPC/非零lag/断电/长期能力仍未合格。verl/SGLang现锁Torch/cu130与R535不兼容仍BLOCKED，禁止改驱动/生产环境。

**最后汇总故障与恢复。** aux外层exec81052实际exit1，四项实验PASS后把prefill --out目录当文件；prefill child实际exit0，真实状态MEASURED，原失败/code/log保留。新tools/collect_cpu_stage_result.py显式输出目录/direct filename/exact status/actual exit0/source/stat/4MiB合同，15项.37s通过后只收集原benchmark_status.json，不重跑、不覆盖原FAIL、不把MEASURED升级生产PASS。恢复qualifications/rl-current-closure-collection-recovery-20261206-v2.json，六份当前证据完整；RSS守卫exec40124结束0，观测自有树732811264，非独立连续峰值。prefill820480参数FP32单线程5组，比2.53–12.61/完整32输出生成比1.09–3.50不外推GPU。P062修复收集完成；P060双exporter compile已补。该轮所有data/core/aux worker均结束；任何新代码变化须新资格，原实测不伪刷新时间。

**完整记录实验与当前CPU任务（22:15终态）。** 全train registry1597636rows/2169058854目标/2462384492序列tokens，916201472bytes/SHA666b2d0d6fced9ef5469feaeabd33afe2f0771169f5a371ddf55de9ca1921ec1，索引15项2.54秒及实际外层exec51610 exit0。三个250M目标完整记录选样22:15全部实际exit0（外层35113也已取回0），总目标natural249925062/code15 249905930/code20 249907891；每阶段原样本无重复，长阶段25%目标来自不同的原短样本，不是重复前期ID。原source/stage/shuffle/metadata保留；zh10/code15或20/task/source下限仅实验假设/整条标签条件目标，非精确中文token或能力收益。配置sft/configs/posttrain_pilot_record_selection_20261206_v1.json，19项.78秒；合并证明qualifications/v5-pilot-whole-record-selection-20261206-v1.json。所选数据库仍为当前计划输入，不回收cache；registry在三个最后SQL consumer实际退出后的v19例外见下文。

**三套实验pack及全部六phase独立来源审计完成（23:52）。** 原queue exec32470仍actual1/two32K audit main preflight各1，marker FAIL与旧stage的RUNNING+returncode1原样保留；父/子导入/并发余量时差，拒绝具体child headroom未记，不能称唯一根因或OOM。新serial recovery /opt/yuformer-build/resume_sft_pilot_record_packs_20261206_v2.py于23:52:54全部PASS，exec60603已取回actual0，owner/child均退出；marker data/posttrain/v5-pilot-record-packs-recovery-20261206-v2/controller_status.json，配置sft/configs/posttrain_pilot_packing_recovery_20261206_v2.json。每次一个child、父原准入加1GiB raw导入余量、child原16/32GiB/RSS3GiB/nice15/隐藏CUDA/单线程不变。复用6个真实旧PASS、新跑6个任务后全部六producer+六audit actual0/overlength0，最大worker实测RSS834981888bytes。tools/materialize_pilot_record_packs.py及14项17.72秒/core319源仍未改。合并证据qualifications/v5-pilot-packs-complete-20261206-v1.json；完整窗口诊断qualifications/v5-pilot-target-window-diagnostics-full-20261206-v1.json。选择不重复、原source/stage/shuffle完整保留；shared frozen encoder并非第二套独立tokenizer。

**实验几何仍非生产recipe。** 各候选8K packs34304/34560/34816，即global128时268/270/272次更新；32K均2048packs/16次更新。80/20目标比例不等于更新比例，约250M目标不等于相同输入计算量；总padded input positions348127232/350224384/352321536，不能冒充GPU工期/FLOPs。最终batch/累计目标LR/warmup/decay/恒定token-update/尾部仍待正式协议和GPU资格。metadata完整1Mi-target窗口有局部波动：code15长窗口source max48.03%，code20约51.306%，全阶段source cap≤35%并实际通过；不能误报每窗口floor/cap或精确中文/代码/thinking token。模型质量与最终配方、PT全context/能力/资源交接及GPU SFT/RL仍OPEN。入口sft/docs/WHOLE_RECORD_PILOTS_20261206.md。

**已闭合缓存维护v18/v19/v20。** v18旧失败v4-selected-audits-v2/family private index3736985600→0bytes，原字节/stat/FAIL及child旧RUNNING无structured returncode保留，outer明确code1；v19全部三个selector最后SQL consumer实际exit0后，现pack只使用index_status身份/所选DB/新鲜原V5 source，registry不再被当前或排队任务打开，因此仅对该确切file重新审定旧planned exclusion，完整producer SHA匹配后916201472→0bytes。无FD/maps/sidecar/别名/391保护inode，当前所选DB、sourceJSONL、baseline及候选pack继续排除；禁止重hash已冷却DB。v20 raw canonical reference DB的producer/family/candidate最终消费者均actual退出且新pack不读取，producer完整SHA匹配后1162608640→0bytes，原文件/stat/科学参考hold保留。raw/effective门槛和新增导入余量不变，维护身份非新增语义资格，内存变化含并发。v18误假设替代proof以PASS开头、v19 str传Path-only sha均在目标hash/建议前失败，原代码/回执保留后分别用精确ACTUAL状态/双owner exit0/行数/V5SHA及Path修复。P062/P065跟进，入口sft/docs/WHOLE_RECORD_PILOTS_20261206.md。

**本地/发布当前待办。** 前次半日远端main e3f74b2057978c939101268e722c065d1ed5dad3于00:55:38核验（最新PT attention+census），此前122e645已发布全部3套pack/6来源审计。新SFT更新的完整369/54定向/真实replay/new native/新closure与P066/P067报告已生成；本轮发布由sft-geometry-lr-publication-20261207-v1.json记录实际SHA，保持staged size/secret/link/source审计及fast-forward远端核验，不从此文件推断提交结果。current10资格是qualifications/sft-update-report-controls-20261207-v1.json显式unittest loader（Ran10/OK/.415秒，双exporter/maintainer/audit实施源码pin），旧版本不累加；P064误填v1实际7/声明10无效保留。export_posttrain_progress.py必须--cpu-qualification data/posttrain/qualifications/posttrain-cpu-tests-20261207-v27.json，不能用旧v26冒称当前builder。391于01:40:28完整PASS，当前PT/GPU无需且禁止提前复查。模型质量、最终SFT课程/batch/LR生产参数、GPU完整形状/原生异步恢复、RL实际online GPU与完整PT交接均OPEN。故障索引44历史+67近期。

**维护授权。** 用户明确授权维护、提交/推送git@github.com:yuhaoyan04/YuFormer.git及清理确认过期产物，覆盖下文早期“不主动commit”。GitHub CLI yuhaoyan04隔离GH_CONFIG_DIR=/opt/yuformer-build/github-auth-yuhaoyan04，CLI /opt/yuformer-build/github-cli-2.105.0/gh，已配置HTTPS push，不强推未知远端、不重复确认；actual远端SHA以data/health/repository-publication-20261123.json为准。源码/config/轻量指标/最新报告入Git，语料/权重/凭据不入。先读PLAYBOOK/相关INCIDENTS，记录症状→证据→根因或未知→修复→实际范围；source pins绑定执行版本，历史证明不冒称当前源。发布前完整391、source/evidence与staged size/secret/link审计。无发送外部消息授权。

> 本文件是 YuFormer 项目的开发宪法，指导 AI 协作者与人类开发者统一思路。
> 调研基线见 [`docs/research/ZGCM-1-认知框架.md`](docs/research/ZGCM-1-认知框架.md)。
> 当前事实与门禁见 [`report/TECHNICAL_REPORT.md`](report/TECHNICAL_REPORT.md) 和最新运行交接。

---

## 0. 项目定位

**YuFormer 不是 ZGCM-1 的复现，而是站在其肩膀上的全链路 LLM 工程 + 创新项目。**

- **复用其骨架，不照搬其血肉**：ZGCM-1 的代码组织（运行闭包式阶段目录、自包含配置、env→CLI 翻译、确定主义、三态审计）是我们理想的工程范式，整体继承；具体实现按 YuFormer 的规模、数据与目标重写。
- **全链路闭环**：数据收集 → 数据处理 → 数据配比 → Tokenizer → 模型架构 → Pretrain → Midtrain → SFT → RL → 评测 → 技术报告，每一环都要真正跑通、可回溯、可写进简历。
- **创新是第一公民**：每个模块必须明确"参考做法"与"YuFormer 创新空间"，纯搬运不可接受——要么在方法上改进，要么在工程上更优，要么做出有报告价值的研究结论。
- **配套技术报告**：`report/` 与代码同步生长，最终形成可发表/可展示的技术报告，作为项目产出的佐证。

---

## 1. 工程宪法（不可妥协原则）

以下八条从 ZGCM-1 提炼，是 YuFormer 所有模块的硬约束：

1. **运行闭包式阶段目录**：每个一级目录（data-process/、pretrain/、midtrain/、sft/、rl/ 等）自带 code+configs+docs+launcher，目录间零耦合，可整体拷贝改造。外部依赖一律经环境变量声明，不在代码里硬编码路径。
2. **自包含配置 = 单一真源**：每个训练阶段用一个配置文件（`.env`/`.yaml`）声明全部超参/路径/拓扑，launcher 只做"配置→CLI"的机械翻译。diff 两个配置即得阶段差异，禁止隐藏默认值链。
3. **外部资产经环境路径声明**：tokenizer、数据集、checkpoint、预构建 venv 等不在仓库内，统一经 `YUFORMER_ROOT`/`SHARED_STORAGE_ROOT` 等环境变量定位，仓库只存代码与配置。
4. **确定主义贯穿**：所有随机性用稳定哈希（blake2b）+ 显式 seed 驱动；数据顺序在离线物化时确定，运行时保序消费 + 样本级断点续训；输出 JSON `sort_keys` 序列化。任意断点重启结果可复现。
5. **三态决策 + 全程审计**：数据处理用 keep/review/drop 三态（可疑打标待审而非静默丢弃）；每条输出携带 reasons/flags/metrics 与稳定哈希（record_sha256），manifest 从序列化输出重建，可抽样复核、可做 release 审计。
6. **元数据驱动 + fail-fast**：训练迭代数从数据集元数据（token 数/记录数）推导，配置里的期望值只做身份守卫；跨阶段续训用 marker 校验（RESUME_ITER）拦截"跑错 checkpoint"类灾难；启动前做存在性/import 自检，失败即退出。
7. **对上游最小侵入 / 可 diff**：若 fork 第三方框架（如 Megatron-LM），自定义改动以独立文件 + 运行时注入（patch-on-import）或最小内联 diff 形式收敛，上游树保持可 diff、可升级。改动清单写入各目录 `docs/SOURCE_PROVENANCE.md`。
8. **文档即代码**：每个目录配 `README.md` + `docs/`；训练阶段配阶段说明文档（PHASES/STAGES）+ 框架来源文档（SOURCE_PROVENANCE）；关键决策与实验结论写进文档而非口头记忆。

---

## 2. 仓库布局

```
YuFormer/
├── AGENTS.md                # 本文件（开发宪法 + 模块蓝图）
├── README.md                # 项目门面
├── .gitignore
├── data-process/            # 数据治理流水线（收集/清洗/去重/打分/配比）
├── tokenizer/               # 分词器训练、评估与词表研究
├── model/                   # 模型架构定义（从零实现，非 vendored）
├── pretrain/                # 预训练
├── midtrain/                # 长上下文中期训练
├── sft/                     # 监督微调（通用 + Agentic）
├── rl/                      # 强化学习（GRPO + 可验证奖励）
├── eval/                    # 评测框架与 benchmark 对接
├── experiments/             # 研究实验（按问题组织：e0_tokenizer/e1_scaling/e2_architecture/e3_data_mix/e4_curriculum，每实验=运行闭包）
├── report/                  # 技术报告（LaTeX/Markdown，与代码同步）
└── docs/
    └── research/            # 调研文档（ZGCM-1 认知框架、规模核算、实验设计等）
```

每个阶段目录内部统一遵循：`README.md` + `docs/` + `configs/` + `scripts/` + 源码 + `tests/`。

---

## 3. 模块开发蓝图

> 每个模块按统一结构陈述：**核心思想 / ZGCM-1 参考 / YuFormer 思路 / 创新空间 / 待决问题**。
> 待决问题在逐模块迭代时锁定。

### 3.1 data-process：数据治理流水线

- **核心思想**：数据是模型的天花板。治理流水线锁死输入 schema、输出契约、决策状态与审计字段；数据集专属规则以"adapter/profile 插件"形式挂载，主干保持小而稳定。大规模抽取/分片/token 化/indexed 写入由训练环境侧补齐，本模块是"契约层 + 参考实现"。
- **ZGCM-1 参考**：零依赖纯标准库；三态决策（keep/review/drop）+ Step/Pipeline 流式引擎（DROP 短路）；共享前缀（NFKC 归一/完整性/来源脱敏）+ 类别专属步骤 + 共享后缀（质量→去重→计长分桶）；SimHash 带状索引近重、最大余数法配额、互斥前缀嵌套的课程式长度混合（mix16⊂mix64⊂mix256）。
- **YuFormer 思路**：继承三层抽象（Sample/Decision → Step/Pipeline → Adapter/Profile）与共享前后缀管线骨架；输出治理后 parquet + summary + manifest 契约。当前正式源范围的治理池为 2.447T reference tokens，主候选为约 1T 的 50B warmup + 800B stable + 150B anneal；最终预算仍须由 E1 scaling 裁定。只有 release gate 全部 PASS 后生成的 content-addressed dataset id 才能进入正式训练。配比必须有 source floor/cap，并用 proxy-model mixture ablation 验证；不能把跨源不可比的 upstream score 直接称作 lexical complexity。
- **创新空间**：① 数据质量分类器自研（轻量 fasttext/规则 + 可选 LLM 打分），而非只消费上游分数；② 配比做课程式 + 在线自适应混合的对比研究（产出报告结论）；③ 引入主动学习式数据筛选（按 loss/困惑度挑样本）；④ 多语言数据治理扩展。
- **待决问题**：质量打分器选型与训练方案（fasttext 二分类 vs 回归打分，正样本用 fineweb-edu 高分段）；top-k 选取的排序键（单分 vs 多目标）；跨源近重去重的规模方案（MinHash LSH 外部内存）；课程式配比的具体权重与排序键。

### 3.2 tokenizer：分词器

- **核心思想**：tokenizer 决定信息密度与训练效率上限，是数据与模型之间的契约锚点。词表大小、压缩率、特殊 token 设计（thinking/工具调用边界）需与下游训练目标协同。
- **ZGCM-1 参考**：直接用 GLM-5.1 tokenizer（HF 格式，词表 154,880，untie embedding），不自训；data-process 与训练侧均以"可注入接口"对待 tokenizer，不绑定实现。
- **YuFormer 思路**：**自训 BPE tokenizer**（这是创新点之一，ZGCM-1 直接复用现成的）。用 YuFormer 自有语料训练 byte-level BPE，研究词表大小（32k/64k/128k）对压缩率与训练效率的影响；正式控制 token 已统一为 `<|think_start|>/<|think_end|>` 与 `<|tool_call_start|>/<|tool_call_end|>`，保存时绑定 chat template hash；产出 tokenizer 评估报告（BPB、压缩率、吞吐、各语言覆盖）。
- **创新空间**：① 词表大小消融实验（报告核心卖点）；② 针对代码/数学的子词优化（LaTeX、代码缩进保留）；③ thinking 专用 token 体系设计；④ 与 chat_template.jinja 的协同设计（`enable_thinking` 参数化，复用 ZGCM-1 的前缀差分定位 assistant span 思路）。
- **待决问题**：训练语料覆盖范围；词表大小初选；是否多语言；特殊 token 集合最终定义。

### 3.3 model：模型架构

- **核心思想**：架构是效率与能力的根。ZGCM-1 用"门控滑窗 + 全局混合注意力"把 256K 训练吞吐提到全注意力的 3.94×。YuFormer 应理解并可选实现该高效架构，同时做架构层面的研究性创新。
- **ZGCM-1 参考**：32 层 / hidden 4096 / GQA 32Q+8KV；27 层 128-token 门控滑窗 + 5 层全局（每 6 层一个全局）；门控 `x*sigmoid(gate)` 仅作用于滑窗层，gate 融合在 QKV 投影（QGKV 布局）；RMSNorm + QK-LN；RoPE rotary_percent 0.334；无独立模型文件，=Megatron-Core GPTModel + 两个自定义开关。
- **YuFormer 思路**：**从零实现模型架构**（PyTorch，非 vendored Megatron），这是"从零做 LLM"的核心学习价值。先实现标准 dense Transformer（GQA + SwiGLU + RMSNorm + RoPE）跑通；再作为研究模块实现混合注意力（滑窗+全局）与门控变体，做消融对比。架构定义集中在 `model/`，训练框架侧通过配置选用。
- **创新空间**：① 混合注意力的层间分布研究（全局层位置/比例对长上下文的影响，报告结论）；② 门控机制的变体（如门控施加范围、激活函数选择）；③ 与其他高效注意力（如线性注意力、稀疏注意力）的对比研究；④ 极小规模下验证架构可扩展性（缩放律初步验证）。
- **待决问题**：模型规模（当前正式`pretrain-final`为1.516600064B/18L/H2560/FFN6912/40Q10KV/tied embedding；历史`pretrain-0.5b`预设仅供研究消融）；门控+滑窗（✅ 已实现并按 ZGCM 官方规格对齐：1-indexed 层分布、QGKV 融合门控仅滑窗层、QK-RMSNorm、rot_dim 截断、depth 缩放初始化，全部开关化可消融）；E3 架构消融（固定 ~0.5B 总参数变 depth/width/MLP 比例，见规模核算文档）；训练框架（pretrain/ 阶段实现 FSDP 训练循环）。

### 3.4 pretrain：预训练

- **核心思想**：预训练结论必须同时绑定数据、代码、模型、优化器和运行环境身份；数据顺序、恢复语义与评测口径都要可复现。
- **ZGCM-1 参考**：4.19T tokens 两阶段（0.99T 课程式 + 3.20T 全局打乱），恒 16K；TP2/PP1/CP2；Muon（5 步 Newton-Schulz）+ Adam 标量参数；恒定 LR 2e-4 无 decay；FP8 hybrid；离线物化数据顺序 + 样本级断点续训 + fail-fast marker 校验跨阶段衔接。
- **YuFormer 思路**：正式后端锁定 TorchTitan v0.3.0 + PyTorch 2.14 + FSDP2/DTensor + DCP，默认 AdamW/BF16 与 token-based WSD；Muon、FP8 是匹配数据与 FLOPs的独立消融。训练 run identity 必须绑定 Git/source tree、完整配置、模型配置、tokenizer、PASS data release 与后端版本；checkpoint 必须覆盖逐 rank RNG、数据游标、scheduler，并通过异步分片保存、SIGKILL 恢复与 2↔4 卡 reshard canary。现有 FSDP1 trainer 只作为兼容与数值对拍后端。
- **创新空间**：① 课程学习排序键研究（词汇复杂度 vs 困惑度 vs 教育等级，报告对比）；② Muon 优化器在小规模的可复现性验证（vs AdamW，报告结论）；③ **数据配比响应实验**（固定小模型算力，扫描领域配比，产出 mixture response 曲线与最优配比表——支撑最终 pretrain 配比决策）；④ **缩放律实验**（isoflop 等算力点拟合 L(N,D)，外推 45 天预算的最优 (N*,D*)——支撑最终规模决策）；⑤ 训练动力学监控与异常检测工程化。
- **待决问题**：WSD stable/decay token 比例、Muon 匹配 FLOPs 的矩阵、FP8 数值门禁，以及 4K→16K→64K 各阶段 token 预算；详细裁定见 [`docs/research/训练栈选型与迁移.md`](docs/research/训练栈选型与迁移.md)。

### 3.5 midtrain：长上下文中期训练

- **核心思想**：长上下文靠"渐进扩展 + 恒定 tokens-per-step"而非一步到位。ZGCM-1 用 16K→64K→256K 三阶段、gbs 768→192→48 补偿 seq 变长保持每步 ~12.6M tokens，仅末阶段提高 RoPE base（5M→10M），不用插值，并有实验支撑"渐进优于直达"。
- **ZGCM-1 参考**：600.51B tokens；每阶段 `--pretrained-checkpoint` 载权重重置优化器（与 pretrain 的 `--load` 续训语义区分）；cosine LR 2e-5→2e-6；重计算从无→selective→full；768 前缀加权 blend（`--data-args-path` 文件传递）；保留大量短样本于后期阶段。
- **YuFormer 思路**：正式阶梯锁定为 4K→16K→64K；机器契约强制恒定 tokens/update、25% 短样本 replay、阶段间 weight-only 加载并重置优化器、FlashAttention 2/3，以及逐阶段长能力与短能力双门禁。base checkpoint 与长文本 dataset identity 未锁定时配置返回 `BLOCKED`。
- **创新空间**：① RoPE base vs RoPE scaling（NTK/线性插值）的对比研究（报告结论）；② 扩展阶梯数与各阶段 token 量的消融；③ 长上下文评测体系的建立（needle-in-haystack、长文档 QA）；④ 重计算策略的成本-收益量化。
- **待决问题**：16K/64K 各阶段 token budget 的 pilot 修正；RoPE base vs YaRN/DCA 消融；长数据配比；是否引入 agentic MDP 轨迹数据。

### 3.6 sft：监督微调

- **核心思想**：通用+Agentic 联合训练，thinking/direct 双模式混合；模板、assistant-only loss mask、变长打包全部离线完成，训练期零开销。
- **ZGCM-1 参考**：19.46B tokens；THD 变长 FA3 打包（每条 ~255K tokens，cu_seqlens 边界拼接、position_ids 逐对话重置）；glm51 模板"前缀差分"定位 assistant span 做 token 级 `IGNORE_INDEX=-100` 掩码；thinking 判定（含 `reasoning_content` 或 `</think>`）；配置三分（runtime.env 机器契约 / zgcm.conf 实验契约 / launch.sh 推导校验）；迭代数从数据元数据推导，smoke 不破坏 LR 视界。
- **YuFormer 思路**：SFT 数据契约、规范化工具轨迹渲染与 `tokens/targets/cu_seqlens` 三路对齐打包器已经落地；assistant-only 掩码直接由规范渲染分段产生，避免字符到 token 的前缀差分歧义。下一步接 TorchTitan block-causal THD、配置与 release manifest；先跑通通用指令，再扩充 Agentic 数据。
- **创新空间**：① 打包效率与变长注意力实现的研究（自研 vs 框架自带）；② thinking/direct 混合比例对推理能力的影响（报告）；③ 多轮工具调用轨迹的格式设计与 loss 策略（工具观察是否参与 loss）；④ 数据质量过滤与去重的 SFT 专用版。
- **待决问题**：SFT 数据来源与规模；是否做 Agentic 工具调用（初期可仅通用指令）；序列长度；打包粒度；thinking 模式是否启用。

### 3.7 rl：强化学习

- **核心思想**：用可验证奖励的 GRPO 让模型从"会答"到"答对"。数学用二元答案正确性、代码用测试通过比例；组内标准化优势 + 动态采样（零方差组替换）+ 参考策略 KL 正则。
- **ZGCM-1 参考**：Megatron-RL（fork 附带）；GRPO + DAPO 式非对称裁剪 + 重要性采样修正；五步协议（难度预筛→分组采样→域奖励→零方差替换→组相对优势更新）；actor LR 2e-6；生成 65,536/上下文 98,304；`rl/` 一级目录是纯文档，实际代码在 sft/ 内。
- **YuFormer 思路**：候选生产路线为verl + SGLang，但当前锁与宿主依赖不兼容，保持BLOCKED；已有原生KV/GRPO/DAPO CPU参考闭环；版本 pin 与 DAPO 复现 pin 分开记录。rollout 更新前门禁已覆盖完整分组、零方差组、reward/长度、KL、importance ratio、clip 与截断统计。下一步接模型 adapter、隔离 verifier 与动态采样，再扩展到代码执行奖励。
- **创新空间**：① 奖励 shaping 的消融（纯 0/1 vs 阶梯式 partial/format/negative）；② KL 系数与长度惩罚的影响；③ 动态采样策略的改进；④ GRPO vs 其他 RL 算法（PPO/ReMax）的对比（报告）；⑤ 代码执行沙箱的工程化（安全性、超时、资源限制）。
- **待决问题**：首轮 group size、生成长度、难度预筛阈值，以及数学 verifier 数据与 held-out 评测的隔离方案。

### 3.8 eval：评测

- **核心思想**：无评测则无改进。建立覆盖能力维（数学/代码/知识/指令遵循）与上下文维度（needle、长文档）的评测体系，与训练阶段对齐，支撑报告中的所有结论。
- **ZGCM-1 参考**：14 项推理基准（MATH-500、AIME、HMMT 等）+ Agentic Search（WebWalkerQA、BrowseComp、GAIA）+ Binary Function Search；thinking/direct 双模式评测；温度 1.0、top-p 1.0、mean pass@1 over 32 runs。
- **YuFormer 思路**：正式通用评测锁定 lm-evaluation-harness v0.4.13；发布门禁绑定 backend/model/tokenizer/chat-template、dataset revision、task/prompt、seed、逐样本输出与去污染报告，禁止把 `limit` smoke 分数写入正式表格。长上下文、代码执行和训练期逐域 BPB 使用隔离 runner，但统一结果契约；agentic 评测作为进阶。
- **创新空间**：① 评测自动化的工程化（一键跑全基准、结果聚合报告）；② 训练过程中的动态评测（checkpoint 采样评测，画能力曲线）；③ 评测去污染与数据集重叠检测（与 data-process 的去污染联动）。
- **待决问题**：冻结 benchmark suite 与逐任务 dataset revision；采样参数；评测频率。

### 3.9 report：技术报告

- **核心思想**：报告与代码同步生长，是项目产出的佐证，也是创新的载体。每个模块的研究结论（消融、对比、缩放）都沉淀进报告。
- **ZGCM-1 参考**：arXiv 技术报告，含架构、训练配方、评测结果、资格实验（direct vs staged 长上下文对比）、效率分析。
- **YuFormer 思路**：`report/` 用 Markdown（或 LaTeX）组织，分章节对应模块；每个模块的消融实验与结论直接写入；最终整合成可展示的技术报告。
- **创新空间**：① 报告即项目叙事——把"从零做 LLM"的全过程决策与教训写成有教学价值的文档；② 所有创新点（词表消融、课程排序、架构变体、RL 奖励 shaping）都有报告章节支撑。
- **待决问题**：报告语言（中文/英文）；格式（Markdown vs LaTeX）；发布渠道。

---

## 4. 开发顺序与依赖

模块间依赖（箭头表示"被依赖方需先有雏形"）：

```
data-process ──┐
               ├─→ tokenizer ──┐
model ─────────┤               ├─→ pretrain ──→ midtrain ──→ sft ──→ rl
               │               │                  │          │       │
               └───────────────┴──────────────────┴──────────┴───────→ eval
                                                                        │
                                                                        └─→ report
```

**建议推进顺序**（每步先出可审核的设计，锁定后再实现）：

1. **规模与目标**：1.516600064B 模型 / 总966.254B训练labels / 单机8×H800 / 4K WSD + 16K→64K；已按实际吞吐、质量和恢复资格启动，后续能力门禁仍按冻结协议执行。
2. `data-process` 骨架（Sample/Decision/Pipeline + 共享前后缀 + JSONL/manifest 契约）
3. `tokenizer`（自训 BPE + 评估报告 + 特殊 token 设计）
4. `model`（标准 dense Transformer 跑通，再叠混合注意力/门控研究）
5. `pretrain`（课程式配比 + 配置驱动 launcher + 断点协议）
6. `eval`（早建，每个 checkpoint 可评测）
7. `midtrain`（长上下文阶梯）
8. `sft`（打包器 + assistant-only mask + 通用指令先跑通）
9. `rl`（GRPO + 数学可验证奖励起步）
10. `report` 整合收尾

---

## 5. 工程约定

- **代码风格**：Python，类型注解，无注释除非复杂逻辑（遵循 opencode 约定）；模块用 `pyproject.toml` 声明元数据与依赖。
- **测试**：每个模块配 `tests/`，核心算法（去重、配比、打包、掩码）单测，断言确定性；提供 `scripts/smoke_test.py` 端到端冒烟。
- **配置**：训练阶段用自包含 env/yaml，launcher 机械翻译到 CLI；配置里写 seed 并溯源。
- **提交**：提交信息简明、匹配仓库风格；不提交数据/checkpoint/secrets（`.gitignore` 已覆盖）；不主动 push/commit 除非明确要求。
- **环境**：正式预训练/SFT 环境锁定 Python 3.12、PyTorch 2.14、CUDA 12.6、TorchTitan v0.3.0（并对齐 torchvision 0.29.0 / torchao 0.18.0 / Triton 3.8.0），以兼容本节点 R535；RL 使用独立的 verl 环境，禁止原地混装并须另行通过相同宿主机的 GPU qualification。当前 Python 3.10/PyTorch 2.2 alpha 环境只用于数据处理和兼容测试。依赖按模块 lock/container 固化，运行时版本写入 attempt provenance 与 `docs/SOURCE_PROVENANCE.md`。
- **文档**：目录配 README + docs；阶段配 PHASES/STAGES 文档；框架来源与改动配 SOURCE_PROVENANCE。

---

## 6. 迭代协议

1. **审核本文件**：逐模块审视"核心思想 / YuFormer 思路 / 创新空间 / 待决问题"，标记同意/修改/补充。
2. **逐模块对话**：按 §4 顺序，一次一个模块深入对话，锁定待决问题（规模、选型、参数），形成该模块的详细设计（落到目录结构与接口签名）。
3. **实现**：设计锁定后再动手写代码，每个模块实现后跑 smoke test + 单测，再进入下一模块。
4. **回溯**：git 支持历史回溯；每模块完成后提交一个里程碑，便于回退。

---

## 附：与 ZGCM-1 的关键差异（YuFormer 立场）

| 维度 | ZGCM-1 | YuFormer |
|---|---|---|
| 定位 | 生产级开源大模型 | 全链路学习 + 创新工程 + 报告 |
| 规模 | 7.39B / 4.19T / 192×H100 | 1.5166B / 总966.254B labels（含16K/64K）/ 8×H800 单机 |
| 模型架构 | vendored Megatron + 2 开关 | **从零实现**（研究导向） |
| Tokenizer | 复用 GLM-5.1 | **自训 BPE + 词表消融** |
| 优化器 | Muon + FP8 | AdamW 起步，Muon 作研究模块 |
| 框架 | Megatron-LM 全套 | 按需自研/轻量接入，优先可读可学 |
| 创新 | 工程效率 + agentic search | 方法消融 + 报告结论（每模块） |
