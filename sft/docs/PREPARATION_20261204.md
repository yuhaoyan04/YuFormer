# SFT/RL 数据与框架准备

本阶段与八卡pretrain并行，只使用限资源CPU/I/O。大型原始数据、SQLite索引、token产物、测试权重和运行日志留在外部`data/posttrain/`；Git保存代码、源版本清单、轻量指标和报告。当前候选准备不等于正式后训练release。

## 数据来源与可重现下载

入口`configs/posttrain_sources_v1.json`绑定9个公开源及immutable revision，选择67个文件/10.611GB。Infinity-Instruct的7个受限文件返回401，原下载状态保持INCOMPLETE，其余60个文件全部校验；不降低原清单计数制造PASS。中文替代清单`posttrain_chinese_addon_v1.json`的4文件/约0.493GB已完成。没有接受外部账号条款或提交个人信息。

SmolTalk只取其README明确Apache2覆盖的四个新子集，不把混合仓库内全部第三方数据都标Apache。OpenThoughts、OpenR1数学、OpenCoder、UltraChat、DAPO数学和Codeforces分别保留原来源；中文Alpaca与BELLE使用各自许可。COIG-CQIA缺少统一明确许可，进入review，不直接进入可训练集合。保留逐源授权与原始card，不重新给混合数据贴统一开源标签。

下载器固定源revision与文件名单、尺寸、LFS SHA256或Git blob SHA；断点续传校验Range与最终hash，最终文件和receipt只有通过后才发布。两个连接，每连接8MiB/s上限。失败文件和缺分片保留错误；所有完成状态须同时核对文件数量和字节身份。

## Schema与治理

[统一schema](../schemas/posttrain.schema.json)覆盖SFT与RL候选：稳定sample_id、来源/revision/license/split、规范messages、reasoning_content，以及metadata中的源文件/行/字节SHA、first-user题族、任务/语言/长度、上游验证和三态质量决定。SFT保留完整system/user/assistant/tool状态机；RL仅输出prompt，答案/测试留在metadata或外部grader资产，不能拼进模型输入。

当前分类是来源+规则，语言为zh/en_or_other粗分类，不称为已训练质量分类器。后续需细分多语种与题目难度。原始代码/数学空白不被规范化改写；规范化只用于去重/split键。来自同一个first-user问题、不同system或teacher答案的变体共用split。

已修复并测试的边界：OpenThoughts独立system字段和四个thinking/solution标记；OpenR1逐generation的完整/正确性数组必须绑定实际选择的回答；代码题面要保留输入/输出/例子，测试与editorial分离。未知格式明确review，不能把未解析的列静默丢掉。

数据流采用Parquet小批/增量JSON读取、SQLite磁盘索引；source worker的RSS预算8GiB，最多4个并发，nice15、CUDA隐藏、OMP2。每源完整文件清单存在且验证后才开始该源；之后仍必须跨源合并、题族split保护、exact/near去重、benchmark去污染和SFT/RL隔离。源内处理成功不自动给全局release发PASS。

超32K样本review，禁止静默截断推理。控制token注入、空监督、错误/不完整上游选中回答等明确drop或review，并记录源行与原因。上游判对仍标NOT_LOCALLY_VERIFIED，需本地grader/内容质量复核。

## 当前训练实现范围

原有packing仍是模板真源，按完整对话打包。新增`yuformer_sft.training`实现明确一次causal shift、跨对话attention隔离和position reset、全局有效监督token归一化，含DDP平均梯度补偿。参考checkpoint覆盖CPU模型/optimizer/RNG/cursor/identity，明确拒绝冒充GPU或分布式保存。

真实tiny YuFormer在两条实际下载的候选记录上完成20次SFT更新，并做保存/恢复后的下一步逐参数对拍。这是同样本拟合与CPU机制测试，不是正式1.52B SFT或heldout效果。真实父checkpoint加载、TorchTitan/八卡高效packed attention、全规模保存与SIGKILL恢复、长短能力回归仍要单独资格；不能直接把dense测试mask推广到64K生产训练。

## 运行与后续

`download_posttrain_sources.py`处理下载；`prepare_posttrain_corpus.py --source-id ...`仅在该源全清单下载完成后处理；`orchestrate_posttrain_workers.py`管理本次4路队列，并记录源码SHA、PID与结果。活跃worker代码不热改；修复时保存旧源码/失败尝试，停止对应worker并用新attempt重做，不能把部分旧产物当成新结果。

原始来源中的test用于保护，不直接做训练。最终mix配额和训练tokens待实际清洗/长度统计；百万级候选规模不意味着百万条都高质量合格。公开benchmark污染、近重复、答案正确性、敏感字段与人工样本复核仍需完成。参见[RL工业方案](../../rl/docs/INDUSTRIAL_PLAN_20261204.md)及动态[准备进度](../../report/POSTTRAIN_PREPARATION_STATUS_20261204.md)。
# 后续增量：全局治理、代码奖励与SFT候选框架

最新动态状态以`report/POSTTRAIN_PREPARATION_STATUS_20261204.md`为准；早期分源进度为历史快照。
2026-12-04第二轮62项CPU测试通过。10个首批来源已全部完成分源处理，首个全局池正扫描
GSM8K、MATH500、HumanEval+、IFEval、C-Eval、CMMLU、HellaSwag、ARC、APPS和MBPP参考题。
参考切分只用于隔离；全规范化问题匹配及3/4分散anchor触发review，短问题整条匹配。
这不覆盖任意语义改写，不能宣称无污染证明。

APPS5000行和MBPP train/validation464行实做隔离gold及三类负对照，701条局部候选，4763条review。
MBPP上游validation保持heldout。代码、tests和gold作为单独content-addressed verifier asset；
训练prompt不含teacher code/隐藏期望输出。TACO train与test分别下载，test只用于后续污染参考。

已发现DAPO问题前后包装使完整first-user哈希无法保护同题SFT裸问题，列为P026。
首个全局池仍非release；最终curation须补已知包装规范化与RL完整题目保留索引并重扫。
OpenThoughts源system要求旧thinking标记的文本在全局层迁移为一致的普通system，
原system完整留metadata，并重新计算token数。

SFT实现与实际资格见`SOURCE_PROVENANCE.md`。八卡SFT/RL不能在预训练阶段间短暂空闲时抢占资源；
必须等完整4K WSD→16K→64K链路及能力门禁结束。


## 11UTC增量：V2候选、任务保留与实际CPU资格

当前88项CPU测试通过。统一候选使用`posttrain_curated.schema.json` V2，保留V1原始来源契约；所有消息规范化和thinking分离有转换记录，变更后重算最终tokenizer的序列/监督token数。reasoning-only、遗留控制标记、隐私、teacher身份声明等进入review。整数final一致和Python AST仅是局部规则，不证明整条答案质量。

全58282条RL源行完成对账，52063 canonical题及6218别名建立全文保留索引；1条Codeforces正文太短无法可靠保留，明确review并禁止RL训练。DAPO17398道唯一题已核对实际包装；低频64字符anchor只定位候选，最终仍匹配完整正文。扫描包括SFT用户题与teacher回答内嵌题；新增短中文基准及数学分隔符匹配。任意语义改写仍需独立复核，P026待真实全池扫描结束后关闭。严格SFT/RL训练题互斥是本次实验选择，不是产业界所有方案的必要条件；如保留量不足，在冻结前重新做canonical任务分区，不能泄漏heldout。

CPU准备流水线配置`posttrain_cpu_pipeline_v2.json`：等待全局归并后，使用本机scratch做curation/独立契约审计，再物化8K train/validation/test pack。源caps选择与全局shuffle使用独立哈希，所有cohort通过K路归并消费；禁止按源拼接，或以选择哈希作为最终顺序。每个pack阶段完整重编码并核对元数据token数，记录逐1048576个assistant目标token窗口的真实来源混合；32K短样本replay与生产课程仍待冻结/实测。

实际两个Gloo/DDP rank以不等监督mask对拍全局token目标，参数更新与独立串行参考最大差4.6566e-10；原生同步DCP恢复model、AdamW、真实TorchTitan LR scheduler、控制状态、pack游标及逐rank Torch/Python/NumPy RNG后，下一步参数差0。仅覆盖CPU同步路径，不覆盖GPU异步写/FSDP2/NCCL或SIGKILL。正式base admission额外校验RoPE等非持久化模型语义、最终完整pretrain链回执、tokenizer和checkpoint .metadata SHA，避免同形权重被错误解释。

V1 CPU owner因raw-only内存门槛持续等待，未启动子任务，已停止并保留证据。V2仍最多2worker，raw floor16GiB、effective floor32GiB，clean inactive file仅计1/4且最多16GiB，不计active/shmem/dirty，不写内核清缓存接口。原V1配置从当前树移除，旧Git版本及outside-Git SHA快照可追溯。

## 首次真实curation完成与新增长回答来源

全2470244输入完成curation，995000条SFT训练候选、16940条RL训练候选；不是训练release。SFT共1668155548序列token、1466407054监督targets，打包仍要逐条重编码复核。8K部分1185499659序列token/989018729targets；32K部分482655889/477388325。两主要中文来源145000条却只占8K targets1.4143%、全量0.95385%，这是source proxy，不能称精确中文token比例。中文5%/10%的重加权情景需pilot对照；不能未经实测采纳。短pilot应按其完整预算另定warmup，不把全量候选固定20步照搬为大部分训练都在warmup。

[LongWriter-6k原始card](https://huggingface.co/datasets/zai-org/LongWriter-6k)明确Apache2及中英长输出，新增独立下载longwriter-addon-20261204-v1，revision0db15c0624f19d63e2efe1021595af933cc5b6cc、149217838总字节。尚未治理/合入，本机最终tokenizer需重新确认长度，不能用论文word计数作token预算。采集清单的sft_long_bilingual为用途标签，后续adapter必须显式映射统一schema的sft_bilingual并保留来源标签，不直接复制为canonical use。LongAlign数据card未声明license，代码仓Apache不证明全部底层文本授权，因此暂未纳入训练候选。

首次有限人工内容抽检只完整检查5条，2条长记录未审，不提供全池通过率。Astro样例task=reasoning粗分类漏science；小说连贯性存在待复核疑点。完整语义/近重复、中文token配比和32K replay仍未合格。

13:55UTC：100项完整CPU测试通过。候选独立审计1018347条通过，声明的任务保留/题族切分契约下无训练交叉；语义改写近重复不在此证明范围。8K validation/test已物化，train持续重编码。LongWriter独立adapter新增4项反例测试，严格绑定源revision/license、映射用途标签，保留reasoning/extra来源信息，未知message字段进入review。端到端反例验证重复记录、非有限extra metadata和坏字段均完整计数，不能把raw行数或异常计两次。真实源worker PID3629796已启动，8GiB RSS上限、CVD空、nice15，不改活跃pipeline源码。

14:24UTC：101CPU测试通过。实证6条短中文有效请求被旧通用<8字符门槛drop，LongWriter独立source_quality仅将sole-length判定转review，NUL等其它问题仍drop。v1源码/attempt保留，v2重做6000行5971candidate/22drop/7review，原candidate分片SHA保持完全相同。历史7源排查1932个sole-length drop引用（OpenCoder3/Alpaca1374/BELLE555），逐一绑定原audit/raw revision/字节SHA/行号，回放旧判定、重编码与schema验证，全部重建review-only侧池，未自动入训练。数据仍需语义/上下文复核；共享质量函数等TACO等活跃依赖结束后迁移，未热改生产或现行pack代码。


## 16UTC实际完成与新增源

8K train/validation/test全部完成，独立全文件SHA、实际标签、EOS/对话边界、全样本ID集合与token混合窗口扫描通过。训练956513条、171392 packs（9纯padding）、1185499659序列token、989018729监督targets；序列占用84.4244%、目标密度70.4408%。每批128 packs是一轮1339更新，默认warmup20步约1.49%；正式pilot需按各自预算另定。完整轻量回执见[pack审计](../../report/metrics/posttrain_packed_full_accounting_20261204_v1.json)。仅系统/计数契约候选，不是数据release或理想配比证明。

用户官方HF OAuth与目标源访问已通过；Infinity独立补充attempt7分片及README共1235209015bytes全部验证，原401/INCOMPLETE保留。现有adapter已对真实parquet列核对，独立prepare_infinity_addon.py绑定实现闭包与源锁/tokenizer，全659808行CPU处理，sole-length drop改review且终态前全输出schema验证。保留CC-BY-SA-4.0来源和标签；未与LongWriter或基线池自动混合。活动wrapper与TACO仍依赖共享governance/packing/baseprepare，禁止热改。

最新全套141CPU测试/53.82s通过；先前一轮MBPP校准偶发review导致140pass/1fail，保留失败回执并追加断言metadata，原因仍未知，不放宽grader门槛。语义质量/更宽近重复、中文目标token平衡、32K短replay与1.52B八卡训练/恢复资格仍待完成。


全0625七分片的上游metadata实际盘点共659808行：en641610，zh-cn7972+zh-tw105（中文标签8077行，仅1.224%），其余语言10121行；全部source=Subjective。目录级en/zh标签不能证明选中config中文丰富，0625不能被当成中文补充成功。上游标签也不是独立语言验证或assistant token比例；下一步按固定revision另盘点Gen/7M_core实际文件预算与语言/任务分布后再选补充，不修改正在跑的0625attempt。见[实际盘点](../../report/metrics/infinity_upstream_metadata_inventory_20261204_v1.json)。


18:24UTC：Core/Gen全源结构处理及输出逐条schema校验均完成，唯一结构候选分别1193058/1447128。Core有285594条源内规范对话重复，不能把1478651条candidate判定事件当成唯一候选；全局跨来源去重仍另做。14源归并预期输入5767685条保留记录，18:22子进程1053324已在原内存门槛下自然启动；尚无最终新全局唯一/可训练计数。拟额外处理缓存的helper因consumer已启动而提前拒绝，未发任何信号或做cache advice。后续继续等待TACO并完成13基准curation/独立审计，token配方和训练release仍未签发。


新增[文本近重复review工具](LEXICAL_NEAR_REVIEW_20261204.md)及16项针对性反例，与6项候选DAG构成22项辅助CPU测试（不重复相加）。固定MMLU/MMLU-Pro1000对局部字符扰动控制检回1000/1000，完整3.406秒/索引检索1.191秒；只是控制集检索资格。真实V2池图、关系分量的split隔离和语义复核仍待执行，所有高相似/超预算/归一化歧义输出review，保持最终release门禁。
