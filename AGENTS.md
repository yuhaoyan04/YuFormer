# YuFormer 开发指南 (AGENTS.md)

## 当前执行事实（2026-12-09；本地v41已通过，远端v40，继续后训练质量迭代）

**用户授权与会话。** 持续推进pretrain→SFT→RL、维护GitHub与可复用异常经验；用户明确要求会话不结束、低token可中断等待。PT/GPU完整检查每12小时一次，下次2026-12-10T00:46:12.619001UTC；此前不重新轮询。用户明确授权3个gpt-6-luna子代理，可复用luna_posttrain_data/luna_sft_framework/luna_rl_system。不要让同一文件并发写；子代理不commit/push。工作中核自己marker/PID+start ticks/真实exit，旧RUNNING不算健康。详细本轮旧执行状态已正常归档[前次交接](report/operations_archive/AGENTS_OPERATIONS_BEFORE_V37_PUBLICATION_20261209.md)。

**正式PT保护。** 1,516,600,064参数/18L/H2560/FFN6912/40Q10KV/tied、8×H800；同attempt c5bc01ad619700958f8fdac0967605f2/sourceAF54。实际总966254395392labels=4K916258291712＋16K29997662208＋64K19998441472，33天含长阶段预算。禁止改活跃PT/长阶段114文件闭包/config、环境/驱动、数据/generation/租约，禁止重启或借GPU。阶段空闲不算释放；完整PT/context/capability/resource handoff实际通过后才能GPU后训练，不能手写PASS。

**最新完整PT观测是历史缓存。** 2026-12-09T12:46:12.833018+00:00，due-controller exec21226 actual0。192520步/807487406080labels约83.568821%，4K decay；native192500/cursor197120000/phase2 anneal。770结构/完整控制回执及19254实际LR标量、六计数/164Adam/8rank RNG/source/cursor通过，非新全浮点扫描。train loss2.10143/grad.2233/TPS48450每卡/MFU46.72%/CUDA峰67.46GiB，八卡100%/60–74C/ECC0、历史failcnt4/NVML差3700MiB未增。宏CE188k→190k→192k=2.214941025→2.212990522→2.210346937（对188k-.207414%）；code/multilingual/web端点+.082642/+.150734/+.263997%，另6域降低。P018根因UNKNOWN_OPEN/P019逐文档CI及最终公开能力OPEN；exp宏CE9.118879523只为域PPL几何均值，不是corpus PPL。原census仅180k–188k，不外推新窗口。预测余6.079096天/总30.177326天/ETA12-15T14:39:40.683488UTC，含未执行长阶段，不是验收保证。下次12-10T00:46:12.619001UTC，此前不PT/GPU重轮询。

**长阶段/phase诊断。** 180k–188k两个census与phase工具7项已actual0完成并发布，stable→anneal真实边界182691；按segment标签加权reference，不用计划内混合变化解释质量因果，不重跑或外推未测窗口。16K/64K base均5M，head64中rotary20/10频率对，44维未旋转；15SWA128＋3global。恒4194304labels/update，16K micro2accum16、64K micro1accum8、HSDP2×4；25%短来源窗口≠25%短attention序列。跨context weight-only、同context fullstate。执行[midtrain诊断手册](midtrain/docs/LONG_CONTEXT_DIAGNOSTICS_20261208.md)首update/warmup末72或48/128/final gates；真实4K封存才16K，四组能力gate才64K。失败保留parent、隔离修复重资格，不热改运行源或重训4K。

**资源门槛不降低。** nice15/CUDA_VISIBLE_DEVICES=''、OMP/OPENBLAS1；raw≥16GiB/effective≥32GiB，信用只计1/4 clean inactive file、cap16GiB，排除active/shmem/dirty/writeback。新父另留1GiB导入余量→raw≥17GiB。≤2heavy children，完整双rank suite必须独占；full tree RSS8GiB/RL aux4GiB/converter512MiB/report1GiB。记录actual command/exit/log、PID/ticks与采样RSS；采样≠连续峰，短进程0采样不代表真实零内存。memory WAIT不是OOM，不系统drop_caches/不以filecache大为由绕过guard。

**最新本地当前source资格v41。** exec69966 actual0；controller data/posttrain/qualifications/sft-target-guard-20261209-v41/controller_status.json两stage child0，无遗留children。完整479passed/7subtests96.36s、checked_at12:49:49.630505UTC；targeted8为guard unit/lifecycle fixture，与full重叠，不当作真实数值训练。native-v10来自本轮真实full artifact，不算额外实验。另actual Trainer-method canary-v6 exec86725 actual0（/opt/yuformer-build/sft-trainer-method-canary-20261209-v6）：真正SFT adapter→TT train_step/body/ChunkedCE/GuardedAdamW/scheduler，DDP no_sync＋实际clip前显式SUM，手工attrs/no-op checkpoint；非生产constructor/FSDP2/NCCL/GPU资格。preclip对serial2.98e-8/参数7.45e-9、global denom6/6、clip1/Adam1。原全0targets无异常仍改参/LR0→1反例已确认，SFT adapter新增每update一次scalar目标数检查/重置flag，真实v6全空在body前拒、参数/LR不变；GPU性能影响未测。不改PT/TT安装。scheduler class/module、DDP reentrant tiedhead、过宽v4前缀替换v40→v50失败保留P097–99。当前source41冻结供发布，v40旧471不再是当前资格；v39四RL实验/driver own pins未变保留原时间。sidecar registry release接口、真实GPU路径仍OPEN。

**RL本轮新测量与边界。** native-online-v2/durable-online-v2各8updates/4SIGKILL，zero-infra-recovery-v2另2SIGKILL、4positive updates/11zero groups，prefill-reuse-v2五个CPU case均fresh actual0。新增BUDGET_EXHAUSTED outcome仍reward0、strict_integer_final_v2；streaming accumulator只留scalar/短ID，及时释放zero groups payload，记录完整可评分raw/accepted/zero以及prompt/action-token权重、EOS/cap；失败生成尝试总成本不在此raw定义。eligibility/replacement/optimizer/journal schema不变；v38因3-token unfinished fixture配4096cap被生产守卫正确拒绝，保留34pass1fail，test-only改EOS后v39实际通过。strict lag0/version+weight SHA ACK/durable journal仍CPU correctness reference，不是GPU continuous batching/pagedKV/nonzero lag/跨版本partial rollout。agentic mask模块通过真实CPU LP/loss/梯度控制，但online仍单段response，未集成工具runtime。verl/SGLang宿主锁不兼容仍BLOCKED，不改driver/活跃环境、不将自有SWA/gate/QK/partialRoPE架构改名Llama。完整PT/context/capability/resource交接前不GPU后训练。

**原V5数据仍未被新候选替换。** SFTtrain1597636/val5451/test5455，RL17571/132/208；SFT全部1608542行/2198454191targets，train2169058854targets/2462384492serialized positions（>2^31）。六自然split全编码/原source audits、三套约250M targets whole-record pilot×两phase audits均保原日期/源码。EOS0守卫后AST窄桥v3只证明冻结Rust/tokenizer合法控制流兼容，非全量重编码/新冷数组复扫。最终batch/LR/配方、语义质量/release、GPU和能力门禁仍OPEN；自然zh-tag4.31%/code7.35%是标签目标权重，非精确语言token。warmup20对16updates仍拒，不自动改小。

**新增数据已完整review归一，非训练release。** 四个下载资产540821282B（541000000预算）实际核验；ToolACE原repo6bda777...f734/raw37154735B SHAba12c083...537e，v2完整11300review/58782683B SHA47780eb8...ef26；v37只重新全SHA/窄依赖验证既有v2，不重跑旧转换，绑定v34失败parent中成功converter stage/log/receipt/原时间。v2全结构census8501 pending，8462仅末尾pending（8325无tool observation），39非末尾pending、58缺ID、273 unparsed、606严格完成cycle、structured schema字段0；支持call-prefix形状假说，不证明有意/质量/API真值，不能弱化共享validator/packer。census原JSON无时间，不补造；两pass各58782683B合117565366B。VmHWM19.41MB与rusage787080KiB差异保留，不推节点安全/唯一原因。见sft/docs/TOOLACE_V2_CALL_PREFIX_CENSUS_20261209.md。

UltraIF source503664171B/SHAa7995346...cc9d/repo1c14ef5...8d74，完整181147行。v37新目录review/ultraif/attempt-20261209-v37：181138 canonical review/1083397819B/SHA106b66b3...56d8；9 quarantine/5698B/SHA848d67de...3194（ROLE_ORDER2、HISTORY_VALUE_EMPTY_OR_TYPE6、OUTPUT_EMPTY_OR_TYPE1）。严格UTF8/JSON/无NaN/无duplicate keys，明确RowValidationError才隔离；其他资产/IO/未知异常failfast，不重排/补造历史。输出bytes/SHA与真实完整dryrun精确匹配，预算由实测改1.25GiB；原v1/v2失败partial保留。两源各1000/10MiB上限shape audit实际0，不声称全池语义/去污染/答案正确。当前packer监督所有assistant轮，history loss政策仍未决；teacher/checker真值不臆造，GPQA/HLE/IFEval只ref/eval，不进train。

**报告与异常。** 通用schema3由manifest驱动（v31默认/旧v32本地逻辑保留，不按attempt复制生产分支）。report-v11 exec45576已取回actual0：当前32 report/maintenance controls＋真实v37 metadata export child0，report/POSTTRAIN_PREPARATION_STATUS_20261209_v37.md与metrics同版新输出，非fixture冒充realexport。单终态成功controller七fresh stages，实际core/native/driver/RL-EOS/原转换/新SHA/两源review+quarantine绑定，历史source/日期不刷新。data/health/posttrain-next-iteration-working-state-20261209.json只作交接，实际receipt为准。当前99近期＋44历史案例；P081 role边界/P083 mock全局污染/P084 metadata预算/P085 controller名字遮蔽/P086 manifest漏stage均有失败原证据与实际复验；P082 v9 fixture28/4、v10 realexport1保留。原v28 hardlink EPERM/v29 import/v30 391pass26fail/v32 metadatafixture/v33过宽RL依赖/v34 role/v35 capture/v36 budget均不改为PASS。P018/P019/P034根因或能力OPEN。P073 sed无quit读超预算/输出原文与P074资源矛盾保留；后续零数据exec对照只证明counter历史机制，不能倒推旧唯一因果。

**发布v4实际被业务门禁拦截。** exec40224已取回actual1；完整391 actual0，半天PT维护器因同一review已发布而拒绝新后训练变更，未stage/audit/commit/push。保持原门禁，不伪造新PT观测、不删除published_reviews。v5专门后训练发布器保留原半天门禁，复用validate_paths/原staged audit与账号/分支/remote SHA保护；重新完整391、staged审计、正常push与remote核验全部actual0。exec76531已取回outer0，远端9cff18b4d02b2df940f63157374f058751f3a033（P087关闭其发布scope），未新增PT观测。

**发布状态与凭据。** 本轮新提交前最近核验远端c15766a1c05a7a67160f2d8baacede04b9ee1aeb；最新终态以data/health/repository-publication-20261123.json及本次halfday publication receipt为准。历史v5远端9cff18b4d02b2df940f63157374f058751f3a033，v5 publication实际outer0，receipt data/health/parallel-posttrain-publication-20261209-v5.json；完整391、staged审计、正常push与remote SHA实际核验完成，工作树在该时点clean。后续本地质量迭代另批更新。GitHub yuhaoyan04，GH_CONFIG_DIR=/opt/yuformer-build/github-auth-yuhaoyan04，gh=/opt/yuformer-build/github-cli-2.105.0/gh，HTTPS push/SSH fetch；正常发布已授权，不force push/不发外部消息。HF Yuhao04/HF_HOME=/opt/yuformer-build/huggingface-posttrain-auth，不打印token/重登/代接受条件。完整391=389SHA+2stat，baseline data/repository_maintenance/20261123-protected-before-cleanup.json SHAebb30981b3e7fea7f3914559c71dd1fd88f351dfba0a4fcaffd176685e9024d5。只发布轻量metadata、当前code与报告，不发raw/weights/凭据。真实执行源/metadata约249KB已按字节复制ops/posttrain_snapshots/20261209_research_review_v37及report/metrics；复制不是额外实验。archive正常目录report/operations_archive，不放ignored report/history，不全仓force-add。

**缓存/清理/下一步。** 不重hash旧v13/v15–v20冷DB，不碰PT/当前/排队/计划输入cache。仅确实producer/consumer退出且无FD/maps/sidecar/alias/391 inode的精确自有闭合文件才允许SHA→fsync+DONTNEED→stat/fincore；不系统drop_caches。清理用tools/clean_stale_artifacts.py先plan后apply；未替代的故障证据保留。远端v40已发布c15766a（v7完整391/审计/push/remote actual0），本地新v41 guard及12:46半日观测待发布；当前半日维护器可用新review，不重放旧业务事件。shadow identity一次完整192438行：38组exact duplicate/52excess rows，variant全部保留、非release；两条选定UltraIF完整context确认数学/代码问题，metadata blocker尚未接线正式curation，不估计全池错误率。Multi-IF9资产7539726B已pin；4501行/4445完整三轮、Chinese454全完整，0命中新两源的first-user family hash不代表V5/语义去污染。两源原数据不上传、private样本不上传。三个Luna当前仅/opt：data已完成静态grader参数profile：v1/v2 AST失败保留，v3真实code-only预检+3synthetic+4501行/32070约束全相容；累计CSV22,208,976B/code267,150B。map缺zh但Chinese实际该约束0，144次均English/有效code，不推中文实例失败；LangDetect异常某分支True仍需runtime。原source_pins size-only sentinel由root规范投影分开，不伪装文件SHA，SFT查真实Trainer接线与pack release边界，RL做bounded async最小设计与故障计划；不安装/不模型运行。C0→C1→C2 paired能力协议仍draft、效应阈值未冻结、无能力分数或增益保证。当前快照report/POSTTRAIN_PREPARATION_STATUS_20261209_v41.md准确区分fresh v41 CPU与独立actual-method canary、原v39 RL/历史v37数据/32报告工具控制，不能称新整池转换。继续12h cadence和低token等待，不申请PT GPU。repo /opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer；data py /opt/yuformer-torchtitan/bin/python，pytest /opt/yuformer-cpu-tests/bin/python，deps /opt/yuformer-posttrain-data-deps，scratch /opt/yuformer-posttrain-scratch；原TorchTitan/PT安装环境不动。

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
