# YuFormer 开发指南 (AGENTS.md)

## 当前事实与操作约束（2026-12-06 PT复核00:47；后训练04:32）

正式1.516600064B八卡pretrain自2026-11-15同一attempt持续运行，当前4K stable；总966254395392 labels含WSD及16K/64K，上限33天。最新完整复核2026-12-06T00:47:01.164876UTC：164600步/690.3824384B labels（71.449345%），验证宏CE2.222387552；160k→162k→164k聚合2.224107265→2.222748280→2.222387552，窗口内逐次改善，相对160k−0.0773215%/162k−0.0162289%。multilingual2.407048702→2.410502195→2.412941933连续回升，窗口+0.2448322%；academic+0.0427965%。较162k另math/web回升但仍低于160k，不能混用基点。P018未知根因保持OPEN，不称噪声，不改配方或事后门槛。exp宏CE9.229340113为域PPL几何均值，非token加权corpus PPL；64样本/域无逐文档CI，P019公开/最终能力仍OPEN。

658 native控制回执/16462实际LR标量重读通过，LR1e-4、六计数/164 Adam及8rank RNG/source/cursor一致；不是新全浮点扫描。train batch loss2.26936/gradnorm0.258有限，每卡TPS48427/MFU46.69%/CUDA峰值67.46GiB。八卡100%/61–76C/ECC0/failcnt历史4未增，GPU0 NVML74309MiB/其余70609MiB历史差额不变。90%duty预测总30.596636天、剩余9.997571天、ETA2026-12-16T00:43:29.081507UTC，真实长阶段/最终能力未完成。下一完整复核2026-12-06T12:46:12.619001UTC，此前不频繁轮询训练/GPU。用户要求保持会话，使用可被新消息唤醒的低token等待。运行/指标/技术报告入口见report/ACTIVE_PRETRAIN_OPERATIONS.md、report/metrics/latest_pretrain_status.json、report/TECHNICAL_REPORT.md；历史四卡/0.5B/未启动方案不覆盖现状。

本轮另一次只读census覆盖160000–162000/162000–164000各8388608000 labels，重新哈希矩阵/runtime permutation，academic份额3.479684%→3.528775%、multi1.981872%→1.974420%、Chinese3.506819%→3.499963%、math4.002603%→3.927214%。相对全stable最大绝对差0.059577366pp，不据此发事后混合PASS或解释域内质量/验证原因；证据report/metrics/live_domain_window_census_20261206T0046.json，旧窗口历史保留。

**预训练保护：** 不改活跃源码、config、环境、驱动、数据和generation/租约，不重启或占用任一GPU；SFT/RL只能CPU/nice15/CUDA隐藏准备。正式GPU后训练必须等待真实4K WSD→16K→64K完整链路及能力门禁PASS，阶段间短暂空闲不算资源释放。391项受保护输入快照在data/repository_maintenance/20261123-protected-before-cleanup.json，发布前核验。

**后训练当前状态：** 308项SFT/RL CPU测试84.71s通过(v25；含16读取/23恢复/16原生在线接口控制)，含47项科学源与22项新原生RL actor控制，含18项持久journal及3项checkpoint事务绑定；52项目标测试为历史主套件子集，3个subtests亦已包含。另27项辅助（16近重/11DAG，历史6/22已包含）、21项监督盘点、14项奖励重建工具控制分别统计。真实RL持久投递v2通过：两种actor故障边界共6次自有CPU子进程SIGKILL，真实native恢复/重放或补提交后参数差0、Adam状态精确一致；首次资格脚本重复resume被拒绝，修正脚本后重测，P039保留失败。持续CPU runner已集成journal，GPU/FSDP/NCCL/非零lag/断电未合格；独立原生actor同步CPU DCP通过，不代表GPU异步DCP。P034一次grader review根因仍OPEN；verl/SGLang依赖锁BLOCKED，不混装生产环境。
HF官方OAuth已登录Yuhao04并获目标访问；凭据仅在隔离HF_HOME=/opt/yuformer-build/huggingface-posttrain-auth（700/600），不读出或提交token，不再生成登录码。250/250唯一repo/revision/file资产已验证覆盖；逐attempt256/263含原401历史，缺失7片已由独立attempt补齐。0625完成659808行及654486条输出schema校验，但中文上游标签仅1.224%。新增Core/Gen原始1483097/1456927行，中文标签89233/306149；这是行标签，非assistant目标token比例。

**当前数据闭包与源码冻结：** V3 DAG758333于08:03实际完成新筛选及独立契约审计：1558716条选中，SFT train1529958、RL train19150；全部19519条RL再扫，原93条受影响ID和blocked代码族0命中。P035/P038仅对新V3候选契约关闭，旧V1/V2与旧pack未准入。源TACO24835唯一/3122candidate/21713review、APPS/MBPP5464/701/4763；25517个canonical代码题族中452隔离。历史standalone TACO源码09a971在Git b316383。P032共享quality已迁移sole-length→review，旧1932条恢复仍review-only。

全池profile08:19完成；按记录标签计8K中文目标6.82%、显式reasoning记录34.01%，32K为0.97%/98.35%，不是精确中文/thinking token比例。全池near-review766897实际终态1558716条、48310条词面边，其中1440跨split/470跨branch；这不证明语义相同或污染。新组件工具22项CPU反例0.36s通过（独立于当时184主测试和当时22辅助）。组件controller已实际终态，source tool/test/policy及当时全部sft/src/input SHA保留在回执中；没有仍在消费V3语料的组件writer。新SFT变更须新attempt资格，不能回写原候选或继承旧source PASS。

当前持续RL runner v3：显式sampling_seed20261205独立于容器身份，driver/seed/可选prefill开关/source绑定run/native checkpoint且冻结；换seed/开关恢复拒绝。21项专项7.02s通过，与当前308主套件/14项prefill policy独立。开启复用8更新、正常重启、不同无关Python/NumPy RNG容器fresh对照及4次真实CPU自有子进程SIGKILL精确一致（30.5078s），实际2个零方差/18任务DONE。关闭路径定向4更新实际11零方差、2次强杀及预算/verifier预期不step通过（14.0026s）。P042反例旧源码在本地Git c417c62，修复已重测；当前v3替代旧v1/v2作当前证明，不累加。prefill的820480参数FP32/CPU耗时改善不外推GPU。见rl/docs/DURABLE_ONLINE_20261205.md。

原生RL actor候选位于rl/backends/torchtitan，未改rl/src旧checkpoint闭包或冻结SFT依赖。22项专项9.41s已包含当前主308项；真实双CPU rank全局动作token目标与串行最大差3.7253e-9，累积划分差4.6031e-7，同步DCP恢复后下一步参数差0/Adam精确一致。显式区分DDP mean与现有FSDP sum，dummy局部零仍连全参数、全局零不step。S+1 target别名原地填sentinel会改坏input，已独立存储并回归；tiny vocab48和新测试basetemp父目录失败均保留(P044)。概率契约full-softmax/temp1；GPU、FSDP重算collective、rollout/journal整合及完整状态恢复仍OPEN。见rl/docs/NATIVE_ACTOR_20261205.md。

原生在线CPU候选online_cpu.py在原运行闭包外接入既有cache decoder/credits/queue与持久runner，原rl/src/driver/pretrain字节不变。16项专项10.12秒已包含主308项；实际新native core.* actor8次durable更新+bootstrap、正常重启、无关RNG容器fresh对照和4种自有CPU SIGKILL（38.3757秒）全部参数差0、Adam/采样/更新计数精确一致，2个零方差组；开启prefill复用/EOS0。当前CPU reference torch.save含native keys不是DCP，旧独立两rank同步DCP不能继承为分布式在线资格。每个运行边界强制actor/reference/sampler CPU、CUDA隐藏及无process group；模型/config/projection/backend source进入checkpoint契约。≤1M参数tiny/单进程，GPU/NCCL/RPC/非零lag/断电/长期及能力仍OPEN。源码/config/driver与prefill helper从资格至后续复测冻结，见rl/docs/NATIVE_ONLINE_20261205.md。

科学源已完整2/2资产验证，科学源加入时覆盖252/252（新增基准后为259/259）。actual8行tokenizer/schema/ledger已校准，row1 teacher自述其它可行选项先review，配置sft/configs/posttrain_science_content_review_v1.json绑定原始行SHA；不推断科学真伪。47项source控制已在当前308主套件重新通过，零记录Counter缺键合成失败保留后补明确0；所有raw参考在teacher格式/大小检查前进入ledger，同题参考差异或同对话判定差异先review，完整variant/source-failure两账对齐。

**科学源失败与已完成恢复：** 原v1于13:01观测800400行触发8GiB RSS守卫失败，SQLite仅提交800000，400行必须重放；15:58才发现，沿用12:46快照称仍运行不准确已更正。原attempt/DB/code/log保留。native reader定位pre_buffer/跨row-group分配；关闭pre_buffer、1MiB buffer、逐组关闭reader后，实际全1600812行210.357秒/峰值241987584 bytes，800000 raw SHA逐条匹配。首次prefix诊断按无索引source_row反复全扫，停止自有只读798076/无child等待798418，改为先验证稳定id再主键SEARCH；23恢复控制已包含308主项。新prefix v2真实PASS，克隆/400重放后source v3于22:10完整完成1600812行，1599056保留输出全部schema/字节/SHA核验；最终candidate1585753/review13303（raw counter在重整前，不作最终候选数），92参考冲突族185条原candidate转review。source controller801513/child801518均结束，不重启或回写。见sft/docs/SCIENCE_READER_RECOVERY_20261205.md及完整源回执science_source_full_reconciliation_20261205_v3.json。仍未全局合入/final pack/release。

科学源candidate train9015674239 assistant目标，按记录zh标签仅44433005（约0.49284%）；记录标签不等于精确中文token比例。新增源不能按条数直接压入原混合，需实际目标token配额/课程/reencoding与独立新审计。源分类及reference-final一致不是科学/推理正确性证明。

GPQA/HLE访问阻塞已解除：用户本人接受条件后，15:18现有账号两个固定revision探测均206；7/7资产282987670 bytes验证，历史403保留，无重登/代接受。参考目录实际完成3692个源行、3614个题面/修订/canary引用及8622来源项；GPQA546 upstream IDs、HLE2500条（2158文本/342图像），experts.csv人员元数据不当题，不输出gold/人员/原题到Git或训练。text-only覆盖不冒充HLE多模态成绩或pretrain污染认证。新25目录/17审查/6 wrapper控制独立于308主、跨源25和辅助27。详见sft/docs/SCIENCE_BENCHMARKS_20261205.md。

**新增基准/跨源实际状态：** V3新增GPQA/HLE审计16:15实际全1558716条/83文件，matched/budget/review均0，仅声明文本策略。旧benchmark793839/cross787074因原source v1失败而终态拒绝，历史保留。新cross v2（801517）22:20实际终态：全部1600812原参考/92冲突族/13303待审teacher，扫描V3全1558716条，overlay0；不是任意改写/语义/科学真伪认证。工具25控制、真实8行接口与辅助27的旧子集不重复累计。

source-only GPQA/HLE controller801519/child815816在原守卫恢复准入后22:24启动，23:43实际全1599056条/6文件完成。12条train规范题面匹配同一个HLE引用，原candidate4/review8，budget0；该HLE引用contains_image=true，匹配仅文本stem，不证明同图/语义同题/复制来源或pretrain污染。原源候选未回写。P048阻塞新science合入：新curation显式消费12 ID overlay并隔离整个canonical题族，再独立重审全部原13类+GPQA/HLE的实际选中输出。public blocker不含题面/gold。新的科学源与cross/benchmark整链均真实终态；其源/配置/资格作为历史闭包保留，新实现需要新attempt/source资格，不再热改旧attempt。

此前基准worker被原守卫拒绝（raw约5GB）；仅对已退出source的本地44436283392-byte clone完整SHA匹配、无fd/maps/sidecar/保护inode后逐文件fsync+DONTNEED，驻留44436283392→0、stat/字节保留，published NFS是不同inode及后续输入。raw约50.6GB重新准入，原守卫不变。新25目录/17审查/6 wrapper、跨源25与辅助27分别独立于当前主308项。原生产PT保护持续，不因CPU数据controller结束解除。

新global内容risk/参考传播与curation/独立所有参考审计、语义/近重组件split、实际监督token配方/32K短replay/final pack及真实1.52B八卡后训练仍OPEN。已完成的源/跨源工具PASS不把补集自动promote为训练release。

**全参考工具资格与失败历史：** tools/audit_all_posttrain_benchmarks.py与stream_jsonl_questions.py组合原13类与GPQA/HLE；63项2.92秒独立于308 core，含18science+19组合/元数据+26stream，旧17/37/38不累计。P049已命中后budget漏计、P050历史reference-only枚举及P051超过64MiB JSONL整行失败均保留；v3已真实整源终态，详见下方03:40结果。源/配置/资格保留原身份，不热改旧attempt；生产PT保护持续，下一完整复核12:46UTC。

**原始参考canonical全量已完成（02:37）：** 新tools/index_science_canonical_references.py在冻结闭包外，20项独立CPU1.18秒；actual全部1600812原参考只投影input/expected_answer，逐行匹配原source contract及92 strict冲突集合。1599739 canonical族/599 alias族，283参考冲突族578行；终态records按sample ID主键点查candidate383/review195，189族含candidate（非重整前variant计数）。P052仍阻塞新science准入：更宽case/Unicode/LaTeX归一化只作保守review，不判断科学/语义；须新curation消费完整族并独立审计。原源不回写、普通坏teacher不连带好回答，见sft/docs/SCIENCE_CANONICAL_REFERENCES_20261206.md。全15类后续实际终态见下方，原前缀与失败证据仍保留。

**全15类及题族ledger真实终态（03:40/03:45）：** all_reference_status+父PASS，全1599056条/6文件111094规则review、budget0（110487原candidate/607原review），出处294记录引用IDs。MMLU109694/MMLU-Pro34735/ARC3353/HLE12可重叠。P053：96879条只命中8–31规范字符参考，最集中8字符59679条，不能当真实污染率；全部holds保留，不临时放松阈值或恢复。新tools/build_posttrain_family_review_ledger.py23项0.74秒控制通过，实际全V3 1558716/91922组件成员绑定，合并283参考冲突+111070基准族+91922组件族为203262不同held families（203275原因行）。新curation已启动实际消费但未整池终态（见V4）；必须复用完整原global的held-out/RL题集、独立新选中all15/contract/near/目标token/pack，不能只拼V3加science。详见sft/docs/FAMILY_REVIEW_LEDGER_20261206.md。旧活跃任务已终态，全部source/资格作为历史闭包保留，新代码需新attempt资格，生产PT保护持续。

**新V4全池筛选活跃（04:32）：** tools/curate_posttrain_with_family_policy.py与posttrain_family_policy.py、sft/configs/posttrain_curation_v4.json在旧冻结共享闭包外。当前21项2.00秒（18政策子集+3联合；早期18/v2不累加），v1 importlib收集失败P054已修复/保留。actual8条全15参考/RL/ledger/schema/完整重编码/raw身份通过，7candidate/1review未提升，进程HWM1668669440 bytes。完整旧global/code+science预计6683957处理条，子828132/startticks1174128964，父状态data/posttrain/curated-20261206-v4.controller.json；RUNNING前置检查不是完成。包括drop teacher的全部1600812原始参考先保留最大split，选样前消费族holds；science100000行cap是筛选上限，priority25，不是目标token配方。直到真实终态冻结新selector/helper/config、当前21资格/tests及全部其source pins（含旧sft/src/scripts与参考工具），不热改。完成仍独立实际新选中all15/contract/family/raw split/near/目标token/pack；生产SFT/RL未启动。见sft/docs/FAMILY_POLICY_CURATION_20261206.md。

**内存与清理：** 新CPU worker保持raw≥16GiB/effective≥32GiB守卫和独立RSS上限，最多信用clean inactive的1/4且上限16GiB，排除active/shmem/dirty/writeback。只对确认已结束、无fd且非保护inode的自有posttrain文件逐文件fsync+DONTNEED；保留stat/所有文件和fincore前后证据，不触及pretrain mmap或系统drop_caches。清理使用tools/clean_stale_artifacts.py先生成计划再apply，保留故障与来源SHA；旧数据未被新门禁替代时不删除。历史状态由Git和轻量实验回执追溯，避免持续向本指南叠加过期交接段落。自动报告/metrics索引的新增内容修改生成器；export_pretrain_report与export_posttrain_progress复用posttrain_metric_links，避免后一次导出覆盖手工追加内容。

**仓库授权：** 用户明确要求维护并提交/推送git@github.com:yuhaoyan04/YuFormer.git及清理确认过期文件；授权覆盖早期“不主动提交”的限制。GitHub CLI以yuhaoyan04隔离登录，GH_CONFIG_DIR=/opt/yuformer-build/github-auth-yuhaoyan04，推送使用已配置HTTPS凭据，绝不强推未知远端。实际最新远端核验值以data/health/repository-publication-20261123.json为准。每次发布先源码/轻量证据/报告审计，再推送并核对真实远端SHA；语料/权重/凭据不入Git。

先读[经验手册](docs/engineering/PLAYBOOK.md)与相关[案例库](docs/engineering/INCIDENTS.md)。记录症状、证据、已知/未知根因、修复、验证边界及复用规则；不把推测写成故障根因。不使用子代理，除非用户另行明确授权。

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
