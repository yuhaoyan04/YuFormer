# LLM 全流程工程经验手册

依据本项目实际故障与验证整理。历史原文见 [工程经验记录](../research/工程经验记录.md)，案例索引见 [异常案例库](INCIDENTS.md)。迁移到新模型、数据和硬件后，必须重新做资格验证。

## 评测精度、Unicode 与诊断归因

“BF16 autocast”不保证参数与训练前向相同。FSDP训练可将FP32主参数转为BF16参与前向，未分片评测若仍保留FP32参数，归一化乘法可能提升dtype。先明确resident参数、autocast和buffer三者，再用同checkpoint、同输入逐选项对拍；不同协议的分数分开保存，不能混拼成一条学习曲线。真实因果suffix测试只排除所测位置的未来泄漏，不能替代过去可见范围、全局层路由或梯度检查。

生成诊断应分别记录首个事实／代码是否正确、后续解释是否矛盾、预算耗尽与内容复读。可读文本不能替代能力验收；同一错误已在短阶段存在时，不能只归因于长上下文扩展。固定权重与提示下重复运行验证确定性，再比较后端的完整token序列；不同提示、精度和协议的历史结果不能拼成精度修复因果证据。

Tree-sitter的byte offset必须在UTF-8字节上切片；Python字符串按字符索引。RepoQA适配器曾因此拒绝合法非ASCII函数。现在先校验字节边界及行区间，再仅为上游字符串构造器转换一份metadata副本，原始参考和scorer不变。当前10项合成回归覆盖Unicode、CRLF、截断码点、越界、metadata保真与ASCII兼容；这不证明旧实际样本受影响，也不抹去旧RepoQA失败。

比较不同上下文的数据重复率，应先按相同token窗口长度计算；均值、分位数和尾部一起报告。嵌套子窗口不能当作独立样本，跨阶段回放重叠也不等于同阶段重复。质量筛查需辨别模板生成物与合法代码/公式，不能简单删除所有高重复内容。阶段计划语言占比须与实际消耗token分开记录。见[基模系统诊断](../../report/BASE_MODEL_DIAGNOSTICS.md)。

## 全局目标归一化与基模验收

有效 assistant target 数跨 rank／累积组不均时，使用各组 CE sum 除以同一个全局有效 target 数，并确保 FSDP 做梯度求和而非再次平均。只看 Adam 参数增量可能掩盖常数尺度错误；用真实 HSDP reducer 和 SGD 更新对照拼接 oracle 更直接。本项目八卡 2×4／两轮累积／四个有效 target 的数值对照已通过；局部零 target 允许，全局零 target 在模型计算和优化器前拒绝。该实验没有执行完整 Trainer 分母组装，后者保留独立门禁。测试源码位于 tools/diagnostics，不改变冻结 SFT 训练根的 checkpoint 身份。

评测历史 checkpoint 先核完整训练源码身份，再核模型／tokenizer／权重。后续诊断分支即使 state dict 名称和形状相同，forward 语义也可能变化，不能直接替代原版用于判定基模退化。metadata／dtype／词表／EOS／编码往返通过后仍要实际加载权重，检查生成、复读、数值、知识与基础推理，base completion 和 instruction prompt 分开解释。

逐 tensor 字节摘要需先将零维 tensor reshape(-1)，再 view(uint8)；直接对标量整型做 dtype-view 会在真实 DCP 测试中报错。修复摘要工具不代表模型权重损坏或恢复正常。外层结果 writer 也必须创建其精确输出目录：目标数值断言通过但结果写入失败时，整轮仍记 FAIL，修复后新进程重跑，不改写旧 receipt。

版本化来源重放应比较稳定语义字段，并分别验证原运行和本次重放的读账本与各自 binding hash。只替换读账本后仍要求两个 hash 相等，会拒绝合法的重放；也不能为兼容旧下游补造 classic lineage。

资源遥测必须区分宿主机与容器：宿主机MemFree充足，不代表当前cgroup的limit减usage充足。文件缓存占配额与under_oom也不是一回事；复合准入断言失败时分别记录raw/effective、OOM与进程巡检，未采集到失败瞬间的分量就保持原因未定，不统一写成OOM。小型公开参考数据准备与全模型评测分别声明范围，不冒充另一项资源或能力资格。

父进程低soft AS与子进程较高的授权AS可以共存，但继承hard AS必须预先容纳子上限，且不能提高既有hard限制。否则Popen会在preexec阶段失败，尚未执行worker；不能误判为数据或模型错误。源码迁入仓库后也要重新核对测试相对路径及basename解析，保留setup失败，再用新收据重跑实际正分支。

## 数据治理与预处理

先对账来源、分片、成功/失败和实际字节，再看总 token。任务尝试数不能充当成功数，上游缺分片时拒绝聚合。`sampled=0`、空文件和缺域必须有明确语义。幂等 skip 绑定输入、模型与策略指纹。

读批、编码、缓存、写批和归并逐层设置字节预算。用最肥的 books/code 分片压测，按实测 RSS × 并发核算 cgroup；区分匿名内存、共享内存和可回收文件缓存，`memory.failcnt` 不能单独证明 OOM kill。

均匀随机点查不依赖 FIFO 缓存。先按物理 file/row-group 扫描，再按冻结逻辑顺序重放；候选集使用外部分桶、块归并与有界句柄。prefix-only 相似度可能误判 boilerplate；HTML 清洗不能破坏 code/math；质量分类器须核对语言结构。

Parquet小输出batch不等于小内存。用真实最大row group及完整文件验证底层pre_buffer/列块分配和跨组reader生命周期；只读native IO可先剥离tokenizer/SQLite定位。记录Arrow live bytes与RSS，关闭reader后检查跨组是否累积，不靠提高内存上限掩盖。恢复游标从闭合数据库已提交连续前缀取值，遥测尾部必须重放；原转换/策略/输入契约与全前缀raw SHA共同绑定，再克隆到新attempt。逐记录SQL先看EXPLAIN，未索引字段在百万行上会把审计变成平方级扫描；稳定主键必须先验证再复用。参见[真实故障和恢复](../../sft/docs/SCIENCE_READER_RECOVERY_20261205.md)。

原始参考冲突必须覆盖每一层实际使用的identity。严格prompt、global family、canonical task、RL reservation可能采用不同归一化，较窄identity的零冲突不覆盖较宽题族。原始teacher丢弃/格式失败前先保留参考，再逐行对账与传播；按重整后records计选中影响，不能把重整前variant决定当最终candidate。case/Unicode/公式别名只作保守review证据，普通坏teacher不连带否定同题好回答。见[完整canonical案例](../../sft/docs/SCIENCE_CANONICAL_REFERENCES_20261206.md)。

新用户回合或对外声称后台任务继续时，先读轻量终态marker；半日一次的完整pretrain复核不意味着可把数小时前的数据任务快照当实时状态。明确观测时间、已处理/已提交和完整终态，依赖失败不能称排队健康。

基准规则命中不等于真实污染。独立检查短题/通用题干、选择项是否分列、主索引与fallback的匹配语义；按引用hash统计集中度/规范长度/状态，不打印题面或gold。短题包装检索若使用子串召回，不能继承另一层整消息规则的特异性。保持保守隔离；若要恢复数据，先补完整题干/选项/上下文资格再重审，不为降低命中数临时放松规则。

完整SHA诊断会重新温热已关闭的大文件。缓存是否可建议回收须按当前实际及排队读取图、FD/maps和完整身份重新确认；producer退出不足以说明无consumer，过去“下游输入”的状态也可能在最终consumer结束后改变。仅对明确不再被活跃/排队任务读取、非保护inode的自有文件做有界校验与逐文件建议，保留字节/stat，不改新worker的原准入；记录并发影响，不把门槛拒绝当OOM或唯一泄漏根因。

来源哈希回指存在、schema通过、token数重编码一致，仍可能掩盖选中回答或许可被改写。独立重建允许转换后的消息负载哈希与不可变归属投影，再检查实际输出；SFT canonical转换与RL原样prompt契约分别声明。变形反例须重跑上级真实契约，才能证明新检查补到了原链路缺口。见[保真反例](../../sft/docs/SELECTED_AUDIT_CHAIN_20261206.md)。

## Tokenizer 与数据加载

用最终 tokenizer 重算实际消费前缀，reference-token 估算不能代替训练 labels。EOS=0、特殊控制 token、chat template 和 tokenizer SHA 都是契约，不能随意把 0 当 padding 丢弃。

物理文件清单、某阶段活跃源和实际消费前缀分开核验。注册文件可在某阶段不被引用；前缀应覆盖已规定的活跃源、混合比例和预算，而不是强制覆盖所有物理文件。增加全索引检查时同步计入逻辑扫描字节，不为通过断言重新采样或改顺序。

检查 S+1 causal shift、阶段首末样本、global sample cursor、rank 分片、block permutation 和 resume 后下一批。按实际消费集合审计课程配比，同时约束重复与 held-out 重叠；抽样点查不能冒充全流审计。

后训练行数占比不能替代监督目标权重。先用已审计元数据计算语言/任务/来源/长度联合供给，再全部重新编码对账；一个短样本跨两阶段分配时共享容量，不重复预算和真正重复replay分别声明。连续LP可诊断上界或供给矛盾，但可拆分一条回答，不能当完整记录可行或质量最优证明。完整记录选择与pack后仍需按实际assistant目标窗口重审；超过2^31的计数和游标不能用有符号32位保存。见[实际V5编码与供给](../../sft/docs/FULL_REENCODING_AND_SUPPLY_20261206.md)。

完整记录分配必须保留原stage、source、许可与身份，把训练phase另行表达；混合原长短桶时按独立训练shuffle全局归并，不按选择优先级或先短后长拼接。对齐global update时用无目标dummy补齐并记录，不静默舍弃尾部。负对照先断言实际字节已变，JSON转义可能使字符替换无效；审计异常后按包装generator→底层游标→connection显式关闭，避免挂起游标FD掩盖原始错误。见[完整记录实验与P063](../../sft/docs/WHOLE_RECORD_PILOTS_20261206.md)。

Pack的文件SHA、token/label/EOS一致及自有ID数据库集合一致，不能证明与原始选中记录相等。用同时重绑合法payload+labels、mapping+自有SQLite的变形反例验证，再从原始记录顺序重新编码，逐span核对输入/监督、ID、边界与source窗口。大只读mmap还需约束读者自身页表驻留；MADV_DONTNEED只针对当前读者映射，与向文件发送POSIX_FADV_DONTNEED回收请求分别记录，保留字节与实际VmHWM验证。见[pack来源审计](../../sft/docs/PACK_ORIGIN_AUDIT_20261206.md)。

## 模型、吞吐与八卡训练

规模筛查先统一 global batch、真实数据、步骤与评测口径，再比较稳态 P10、显存、重试和质量。GPU utilization 不等于有效 MFU，短时峰值不能替代持续 canary。

锁定依赖后先做数值/梯度对拍，再跑八卡持续测试。核对 rank 到物理 UUID 的映射；CPU checkpoint writer 也可能因反序列化 CUDA tensor 在错误 GPU 建 context。长序列必须实际测 16K/64K，不能从 4K 显存线性外推。

总工期包含 WSD、长阶段、验证、保存与 duty factor。模型增大是否更充分利用算力，由实际每卡 labels/s 与同口径质量共同决定。

## 学习率、课程与恢复

分别对账已完成 step、下一次 optimizer LR 和日志时机。检查 warmup 最后一步、stable 首步、decay 首末步和非 log 对齐的终点；类似余弦公式可能遗漏上游虚拟终点。

同阶段恢复对齐六计数、Adam step/LR、全 rank RNG 和游标，并比较逐步 loss。跨 context 只加载权重并重置状态。保存成功还要验证 shard、控制状态及必要的全浮点有限性。

不只看 RUNNING 或 `kill(pid,0)`：核对 worker 启动时间、父子关系、日志进展、GPU 活动和 zombie。外围 owner 已死但训练存活时，经证据确认后显式接管原 generation/token 的续租；创建新 generation 会 fence 活 worker。接管必须保留原证据与独立验收。

## 验证与阶段准入

预先冻结 held-out 位置、样本数、目标 token 与计分规则。保存逐样本输出和可重读事件前缀。逐域短窗回升保留观察，不能未经证据称为噪声，也不能改配方后抹掉记录。

域 loss 连续回升时，把质量观测和输入计数分别核对。先验证同 attempt、LR、阶段与游标，再用真实 runtime permutation 对相邻已消费区间计数。全局 sample cursor 先扣除前序阶段样本数；物理 block id 再扣除已选择 source window 的 offset，最后索引经 SHA 绑定的域计数矩阵。直接把物理 id 当矩阵下标会数错数据。`tools/audit_live_domain_windows.py` 提供只读实现和边界反例；缓存矩阵必须重新绑定实际数据、顺序和几何，不能继承旧配方 PASS。份额接近全阶段均值只能说明粗域输入未明显失衡，不能证明域内语言/质量分布或验证波动的根因；不临时改阈值签发混合门禁。

区分 smoke、系统资格、训练期验证和最终能力。子集评测明确案例数与污染边界；gold 自测失败不能签发可靠分数。长文 BPB 以真实 UTF-8 字节为分母，EOD 不虚增目标。准入由实际 baseline/candidate 与冻结规则重算，拒绝手填 PASS。

## SFT / RL：待实际训练验证的迁移要求

SFT 检查对话状态机、tool-call id、arguments JSON、reasoning/content 分离、assistant-only loss、packed 对话 attention 隔离和 position reset。存在 packing 模块不代表训练闭环完成。

RL 使用独立环境验证模型/推理 adapter。更新前对账每题 G 个 rollout、重复 ID、reward 有限性、零方差组、截断、KL、importance ratio 和 clip。verifier 与 held-out evaluator 隔离；代码奖励使用受限执行环境与对抗测试排查 reward hacking。当前已有契约，尚无正式 SFT/RL 训练结论。

持久分阶段审计要分别记录数据 COMMIT、控制回执和最终质量放行。遥测计数每行递增不意味着每行都应写文件；发布频率须有字节上限，commit、终点与异常保持真实计数／保守读取计费。最终检查完成前不设置成功状态，except 必须返回失败；外层核对 error、完整字段和累计计数，不能只识别成功字符串。

## 事故结束条件

基准授权成功不等于全部资产可用或已有去污染覆盖。固定revision并逐文件校验；GPQA人员资质表不能按CSV后缀当试题，正式/修订前/额外修订题面及canary分别记账。HLE区分文本与有图像项，不把文本匹配或文本模型子集评测称作完整多模态结果；后训练隔离也不能倒推出pretrain无污染。输出仅review ID/哈希，原题/gold/人员留在私有参考目录。扩展已有控制器时可用独立module实例和最小allowlist包装，原活跃进程及字节保持原绑定，wrapper自身需独立资格并加入source pins。

参考冲突传播不能只读成功teacher：先对账全部raw参考、变体和失败行，从完整ledger重算冲突族，再校验源内部candidate/review一致。跨来源的system变换与已知wrapper不能绕回同一个待审teacher；按完整prompt及reasoning/final pair匹配，普通不同回答不连坐。源仍BUILDING时不读取活跃SQLite做“最终审计”；终态、闭合writer、无sidecar、全量SHA及独立curation/audit计数共同绑定。工具/真实前缀控制通过不等于全池执行，更不证明科学正确或未命中部分可训练。

移位target与input可能是同一token tensor的重叠view；loss侧原地填ignore sentinel前必须独立存储并测试输入未变。RL多rank按整个累积更新的动作token总数归一化，显式区分DDP均值与关闭梯度除法的FSDP求和。零局部token要保持全参数图与collective，全局零token则不做含weight decay的optimizer step。分块projection只控制每次logits宽度；需验证重算、梯度、所有rank的调用几何及GPU实际峰值，不能只循环分块却保留全部计算图后宣称节省显存。

记录“症状 → 证据 → 根因或未知项 → 最小修复 → 实际验证 → 复用规则”。保留失败与范围，添加能阻止同族回归的测试或审计。清理重型产物时保留来源清单，避免后续项目重复猜测。

## 语言建模指标不能替代能力测量

PPL=exp(自然对数CE)。exp(等域宏平均CE)是域PPL的几何平均；跨tokenizer或文本/上下文协议不可直接比较。BPB需要真实UTF8字节分母，不能以token数代替。周期固定窗口的相关token不是独立样本；置信区间应在文档/题目单位保留逐样本测量并做paired比较。训练混合与验证配比不同则loss gap不能直接用于过拟合判断。同时报告逐域趋势、公开任务准确率/EM/pass@1和系统指标；缺失任务成绩必须标为未测。稀疏日志的滚动尖峰筛查只覆盖被记录点，梯度裁剪前norm大于阈值不代表裁剪失败；检查源码调用顺序及后续趋势，记录未知根因。

## 后训练迁移新增反例

同题保留索引先剥离已知真实提示包装，再核验完整规范正文；anchor用于检索，不能单独当污染证据。短题、teacher回答内嵌题、无法解析题和所有raw来源计数都要覆盖。不能为避免少数坏题把其余全池伪造为成功，也不能因预留RL题而误杀独立RL候选。SFT/RL训练题互斥属于实验选择，heldout隔离才是不可放松的评测约束。

source cap选择键与最终shuffle键必须使用独立哈希域；重度下采样后沿选择键排序会导致前期混合偏移（复用P001）。多源cohort分片要全局K路归并；按实际assistant目标token窗口重新统计混合，而不是仅看候选条数。消息清洗后必须重算token数；局部整数答案/Python AST只能声明其检查边界。

严格online策略要给每版本可生成group数量发预算；仅限制队列长度仍可能在actor更新期间生成大量必丢弃的旧样本。credit归还、整batch领取、全部worker权重SHA ACK和线程取消等待组成同一个事务。将协议PASS、可学习正对照、多任务训练效果及heldout能力分别报告；吞吐提高不意味着能力提高。

权重形状相同不代表可直接交接。RoPE base/比例、局部窗口与全局层分布、norm等非持久化语义及tokenizer身份必须绑定已完成训练链回执。恢复验证同时检查实际optimizer LR和scheduler、所有rank RNG/游标，与下一次真实参数更新对拍。CPU同步DCP不能替代GPU异步保存和强杀恢复。

CPU数据后台任务的准入不能仅用cgroup limit−usage；近TB的file cache可让新任务一直等待。保留独立raw余量，只为部分clean inactive file提供有上限的信用，扣除shmem/dirty/writeback，不把active file或全部cache当空闲；OOM状态不明则暂停。此策略不保证所有候选cache都能低成本回收，必须保持每worker RSS约束并保留证据，不主动清除生产训练缓存。

长文本处理完成后，即使进程RSS释放，关闭的scratch文件仍可留下数十GB page cache。保留raw floor，先核实产物完成、writer退出和文件归属，再对不再使用的本机scratch逐文件fsync+POSIX_FADV_DONTNEED；不要系统drop_caches或触及活跃训练mmap。提示是best effort，usage差额包含并发影响，文件与失败证据仍保留。监督混合需同时报告序列token与assistant目标token；少量长英文推理可压过大量短中文样本，不能凭行数配额判断语言平衡。

短中文请求可少于8个字符而语义完整，sole-length触发不能直接判劣质。先保留review再结合上下文判断；NUL/控制token等其它问题仍遵守原安全/格式规则。重建历史被丢记录要绑定原决策audit SHA、raw来源revision/字节SHA和行号，回放原判定、全量schema验证并对账请求/重建数；不能仅凭短长度批量自动加入训练。

在线RL定期保存先停止generation credit，排空lease/update并完成全部worker权重ACK，再把actor/optimizer/reference、全部RNG、prompt游标和策略身份一起保存。完成marker最后fsync发布，实际强杀验证其前后行为；加载部分失败必须fence引擎。reward函数默认参数/闭包和非持久化RoPE等语义也属于身份。静止CPU测试不覆盖GPU在途事务。

整套测试出现一次grader review即保留失败，不以随后单项通过删除异常；断言输出gold/负对照的底层状态。并发负载不等于已证实根因，也不据此放宽超时或把基础设施错误当成答错。

去污染PASS只对冻结基准清单成立。增加MMLU/MMLU-Pro等评测任务后，先回查全部已选训练/验证/测试候选和teacher消息；完整问题命中即新建curation并重审，不能把旧packing PASS继承为数据可训练。目录级语言标签不等于所选config比例，先全量盘点行标签，再算assistant目标token。

MinHash/LSH只负责近邻候选检索，碰撞后复核完整shingle的Jaccard，仍须独立语义判断。数学题的数字/运算符改动和NFKC兼容表示可能改变题意，即使相似度1也不自动证明同题。热门bucket预算触顶要追溯此前成员，未充分比较的关系保留unresolved；不把检索控制1000/1000当成真实改写或语义召回保证。只读review图与最终删除/合并/训练release解耦。

自动生成报告/索引不手工追加长期内容；把新增模块入口纳入唯一生成函数，让不同导出入口复用。版本链接按实际回执时间选，避免v9按字典序排到v12之后；连续执行两类导出检查入口保留、无重复与源快照时间未伪刷新。

双语/推理混合需区分行标签、回答字符占比和实际loss目标。中文prompt可对应长英文推理；有reasoning字段的记录全部目标也包含final与控制token。按记录标签加总assistant目标只能称record-conditioned权重，不能当精确中文或thinking token占比。先绑定完整curation和独立审计，扫描时再对账stage/source两种聚合及文件SHA；basic-CJK字符band明确排除扩展字和工具参数，最终pack另行全量重编码。新工具见[监督盘点](../../sft/docs/SUPERVISION_PROFILE_20261205.md)。

代码RL去重时同prompt可绑定不同有效tests或candidate/review结果，首条INSERT OR IGNORE不足以治理奖励定义。保留所有原始变体的完整file/revision/row与record/asset SHA；测试/判定/split差异先review，不把未重新校准的测试拼接为新reward。独立核对raw事件、SQLite唯一记录、最终选中影响三个计数，跨分片row不是全局主键。见[P038](INCIDENTS.md#p038-代码奖励源按prompt去重遗漏测试及判定变体)。

JSONL记录与外部verifier测试包分开设置字节预算。真实TACO存在49MB测试asset，8MiB行限制不能复用于外部资产；按实测最大值和解析放大核算RSS，保留原总内存门槛、源SHA及执行限制。空WAL不代表仍有未checkpoint数据，非空WAL仍要拒绝；允许空WAL必须核验关闭writer、stat与数据库完整SHA，不能删原WAL或修改原数据。

有效代码奖励契约按grader区分：stdio绑定tests，literal-call绑定assertions与setup；参考解不影响实际测试指纹。跨源canonical题族也要保留/隔离冲突，不能在单源review后通过另一源重新选入。来源决策与后续privacy/benchmark决策分层使用：题族奖励风险依据原始来源证据，最终记录另受质量门禁；独立审计再从完整来源重建索引。canonical匹配共同绑定冻结raw任务正文，避免starter code或包装差异使两次检查比较不同的题。

持久任务日志与optimizer不共享普通数据库事务。先持久PREPARED task/result绑定，执行更新，再让完整checkpoint覆盖该绑定，最后记消费。故障后必须实际恢复旧checkpoint再重放，或实际恢复已完成的新checkpoint只补消费；独立SQLite测试不能证明actor恢复。恢复与权重ACK由唯一所有者消费，避免辅助函数重复resume。单机WAL拒绝NFS并绑定已验证SQLite版本；代码重启资格不代替GPU/多节点/断电资格。


组内重复prompt可先复用prefill计算，再提升为每回答私有KV；原生全局decoder会原地写未来token，zero-stride expand会使回答别名，不能将计算复用等同于paged/shared KV。只复制已初始化prefix，SWA历史独立clone；用不同decode token、窗口1/多分块和权重变更反例验证。先做固定seed/logprob与实际forward-token工作量，再测端到端生成，不把prefill倍数当全部生成加速。采样后端开关/source及driver参数必须纳入run/native checkpoint身份并冻结，切换后拒绝旧resume。

随机多轮测试没有触发零方差时，不把该分支记为已覆盖；用固定静态reward夹具真实触发补采样，保存这些未参与优化的任务与游标并做故障恢复对拍。另做预算耗尽与verifier不可评分的定向反例，确认Adam和采样计数不变，infra失败不自动成为reward=0。当前测试计数按主套件/工具控制/真实故障实验分别报告，不累加旧版本。


显式sampling_seed应控制随机流，run/source/字节身份负责隔离任务；不要将无关checkpoint容器元数据混入采样seed。用实际fresh-run对照改变未使用的Python/NumPy RNG，保持actor/prompt/采样上下文一致，验证模型/Adam轨迹，而不仅比较恢复后的一个seed数值。

source适配先为每个raw行保留最小prompt/reference契约，再检查teacher格式/大小；失败行也可能揭示同题gold冲突。不能只把成功teacher放入风险索引。变体/失败/原始行分账，exact内容的review传播到重复项；不同回答的一般质量差异分开处置。空集合显式返回0，避免处理完才发现汇总缺键。人工或启发式内容review绑定完整源SHA/row，最小参考匹配不冒充领域真理。

新后端接旧rollout框架时，可用只读属性暴露native core供decoder使用，避免重复注册module/改变权重键。动作评分继续原native forward内分块，先与完整head的概率/梯度及实际Adam更新对拍；版本/SHA/整组和reference/source配置同时绑定。构造时CPU隔离检查不够，运行边界也须验证actor/reference/所有sampler设备、CUDA可见性与process group。既有研究模型强杀PASS不能继承到新adapter，须用新actor重新完成journal→参数更新→checkpoint→恢复实测。

参考数据的新旧用途枚举应显式映射为reference-only，不能为通过新适配器改写冻结旧锁。匹配已保留IDs不代表检索预算完整，matched/budget可重叠。大JSONL的未使用测试字符串不应整行读入；流式校验全对象、只保留题干，坏尾部或重复键不能部分成功，保持实际RSS/总索引和来源SHA预算。启动回执不当健康，预检无marker也须父进程记录非零退出；参见P049–P051。

launch/progress/terminal回执不共享默认schema。消费启动argv时先绑定独立launch child PID/ticks、资格/launcher与终态结果SHA，再提取scratch；KeyError等预检失败发生在副作用前也保留。完整筛选退出后，独立审计若从原输入与选中JSONL重建，selector私有SQLite可在排除全部活跃/排队读取、FD/maps/sidecar/别名/保护inode后建立维护SHA并建议单文件缓存回收；没有producer manifest时不能把维护摘要称为原数据正确性证明。见P056/P031 v15。

独立只读SQLite输入审计应支持真实checkpointed空WAL/SHM边界，但同时拒绝非空WAL/journal、活跃FD/映射、主路径/sidecar别名及SHA/stat变化；不删除sidecar、不把空WAL当退出证明。在成功marker之前显式关闭并验证源连接。新reader修复必须经过真实持久化形态的完整流程用例；若另一live闭包绑定该文件，先等实际终态并核对源码，再改动/重资格/新attempt。完整契约与独立all15若输入及实际代码/config未变，可保留各自已完成证明，失败family前缀不得继承。见P057。

近重图成功路径必须覆盖零关系以及零关系+未决单点；Counter变成dict/JSON后缺省键可能消失，消费者取0仍须验证真实文件行数/哈希和总计。剪除review可直接保留每条原JSONL字节，独立验证parent-minus-ALL-review集合及来源/split/顺序不变，避免重筛/refill引入新的未选中风险；继承的是父证明的原scope，不是补集语义资格。剪除后重新盘点目标、同几何复扫和全量编码/pack，行数配额不当监督权重。


CLI结果汇总先核对producer实际mkdir/write及精确终态；*.json可能是目录，MEASURED不等于PASS。明确output_root、direct filename、actual exit0与source SHA/stat。实验exit0后的collector失败保留两种状态，从原产物和stdout恢复收集，不重复已过实验、不覆盖原失败。tools/collect_cpu_stage_result.py的15项控制覆盖这些边界；文档索引同样先校验旧记录完整schema，再生成/原子写入，避免字段缺失导致多文件部分更新。

实际测试资格必须使用明确runner入口并保存非零发现计数、逐case/最终状态；直接python运行没有unittest.main的文件可静默exit0，不能证明任何case执行。新资格明确废止误报版本并保留原声明/实际差异，不用硬填预期case数生成PASS。见[P064](INCIDENTS.md#p064-直接运行无unittestmain的文件导致误填通过计数)。

监督目标预算相同不保证输入计算量、optimizer更新数或长阶段更新粒度相同。由实际pack数和每阶段global batch推导更新数后，再冻结warmup/decay及课程阶段；128 packs/update下50M长目标可能只有16次更新，80/20目标比例不能当作80/20更新比例。几何改变时复查dummy padding与全局零目标更新，不以旧对齐资产签发新运行门禁。

实际pack数整除global batch仍可能在缩小batch后留下整次纯padding更新，产生全局零目标分母；前置要求dummy尾部小于一个实际更新，不静默跳step。短阶段LR要明确最后一次真实optimizer更新与stock virtual末步的区别，并在恢复时验证策略身份/实际group LR。禁止用当前CPU端点与同步恢复通过替代GPU/FSDP2/异步或模型能力。见[SFT启动与LR](../../sft/docs/UPDATE_GEOMETRY_AND_LR_20261207.md)。


多轮生成评测需要同时绑定run、实际生成前文、exact response与独立grader结果。哈希可以重算，先拥有canonical副本再冻结，不能让调用方可变对象改变磁盘已写身份。一次run验证与逐case检查分层后，数值/拒绝语义应做等价对照；metadata耗时不能称生成或GPU加速。见P100–P101。

输入读取身份明确排除atime，保留dev/inode/size/mtime/ctime与完整流SHA；不重写原whole-stat误报。HTTP本地代理依赖错误与真实403分开记录，跨origin重定向移除Authorization。工具schema必须进入模型可见上下文，metadata里的schema或mask字段本身不会改变packer目标；模拟观测和schema匹配也不证明工具执行/答案真值。见P102–P103及[APIGen来源审核](../../sft/docs/APIGEN_MT_SOURCE_REVIEW_20261209.md)。

有限状态协议要在所有副作用前预留event/task/result预算，拒绝必须保持状态；源码修改后重新执行资格，事后重建旧字节要显式标记。CPU串行协议与小规模持久化结果不继承为大模型异步GPU系统资格。严格JSON同时拒重复键、NaN/Infinity和浮点溢出；资产异常不降级为普通行review。见P104–P105。


流式解析的decoded object、原始行范围、record SHA分别对账；buffer compaction后的pos/start必须同步，单行或首行通过不能覆盖后续行。一次有界共享输入可让旧/新解析器与独立byte oracle对比，按真实source读次数计账；源身份修复会使派生ID与索引过期，旧资产保为隔离历史，不重标PASS。见[P106](INCIDENTS.md#p106-json跨块压缩后行起点未同步导致来源哈希截短)。

样本审核预算应约束实际发出的相同序列化字节；完整解析成功不证明内容已送达审阅模型，更不证明语义正确。transport失败、未保存的outer exit_code分别保留UNREVIEWED/unknown；不凭源码或status补造工具层退出证据，也不为修报告重复读取大源。辅助入口用真实temp IO/CLI验证，防止只编译后在大流末端才NameError。见P107–P108。

## 2026-12-09 接线、来源与监督器规则

- fresh child 在 import 前绑定正确 HF_HOME，安全保存异常类型/status/errno，不输出凭据；下载、发布和独立资产复核分别记录，不因后续恢复追认旧成功。
- 使用真实执行解释器确认 pytest/import；同名 package attribute 可能使 dotted import 绑定函数，用 importlib 获得真正 module。静态 compile/lint、fixture、方法体与实际 constructor/GPU 资格分开。
- optimizer container state_dict 可能虚拟初始化并推进 Adam 时钟；需要纯观察时检查底层状态，不能把副作用 snapshot 当 baseline。NaN 用位级快照比对，先验证 fixture 真正进入目标分支。
- DCP 普通同名 scalar 持久化复制的全局计数；本地量用显式 shard/key，先做不相等 rank 反例。方法体 scalar DCP 不代表完整模型恢复。
- git apply --check 只证明 patch 可应用；clean-base apply 后逐文件 SHA 必须等于实测源码，并保持生产 __init__ 与 staging bootstrap 的边界。
- PGID 无法覆盖 setsid/重挂父后代；按 PID/start ticks 跟踪拥有的完整进程树，处理新 session、新生子孙及 TERM/KILL，记录实际采样数量。资源采样是离散证据，不能包装成连续 peak。
- 大模型 online head 与 durable head 分开；异步 checkpoint 的实际完成距离才决定回退预算，保存间隔不是恢复点保证。权重安装 ACK 必须绑定 incarnation/revision/SHA。

## 新增恢复与资产经验（2026-12-09 V49）

- 同时验证初始化保存与正步恢复：Adam step、scheduler epoch和实际group LR必须与绑定配方一致，保留Tensor原dtype算式；失败恢复后的trainer不可继续。
- 准入零方差重采样必须发生于外层step递增之前；helper、worker或方法壳测试不代替实际生产循环接线。
- 源码冻结后不在原目录修改；工作区overlay stub不能被生产patch意外收录。
- 发布失败保留errno/phase/已处理行与字节数，不输出样本内容；部分索引恢复独立签发预算，逐字段声明绑定范围，不回写原失败为PASS。
- SQLite使用本地工作索引并核对最终发布inode；网络文件系统设计风险不等于某次OSError的已证实根因。

具体反例和证据见[异常案例 P133–P141](INCIDENTS.md)。


## 2026-12-10：完整状态与失败生命周期

- 初始state materialization要无真实step副作用；恢复校验包括完整矩/方差/参数归属、时钟和实际LR。参数值不变不代表Adam状态相同。
- DCP可能先原位写tensor后才调用load hook；完整restore失败必须丢弃进程/Trainer，不能继续用部分内存。direct optimizer-load的加载前校验和whole-DCP fail-stop是不同保证。
- 核实安装版本CheckpointException继承；异步upload future完成必须另验，同步DCP不代替。公开scheduler.load与DCP加载顺序分别回归，defer状态finally清理。
- pre-step admission、真正optimizer step、DCP durable完成、journal commit、worker安装ACK、cursor激活分别有状态和失败边界。K1闭环尚未实测前禁止放开async K>1。
- 按实际producer schema/执行plan恢复；字段没存则UNBOUND，不由总数补造逐行值。源类型alias只诊断已读子集，同名目标歧义不任意选择，默认注解不匹配不直接判工具错误。
- 状态MEASURED与PASS分开；tool/controller/child退出码分别保存。outer丢失留UNKNOWN，新独立attempt不得追认旧成功。

案例与实际证据见[P142–P150](INCIDENTS.md)。


## 2026-12-10 V51：异步完成与持久化事务

- 在实际optimizer更新边界共同观察stage失败；upload完成后才能推进durable head。close/destructor不做collective，监督器负责信号中断后的全rank退出。
- baseline元数据不能含自身最终manifest hash；DCP加载目标使用固定叶子/严格解码，避免None与嵌套dict改变key树。
- owner先创建journal、worker后打开；局部installer明确no_dist或独立服务组。ACTIVE历史、RECOVERING当前fence、全worker新epoch ACK与cursor激活分别处理。
- marker字节SHA必须与journal核对；atomic link的临时文件放在generation外，实际注入link/unlink窗口与回滚字段验证。
- private lambda或recipe容器不代替真实运行scheduler/optimizer。修fixture必须保持生产检查并验证合法前态。
- 资产查找覆盖repo和scratch；stat、writer-time SHA、新全量hash、record coverage、语义/rights release各自保留证明范围。

实例与证据见[P151–P158](INCIDENTS.md)。

## V52：全量身份核对与候选框架准入

把source完整SHA、有序pack roster覆盖、token/target数组一致、答案质量、使用权分别声明。流式hash可在读取时完成，scope回执边扫边原子保存；失败保phase、artifact ordinal、bytes/rows与原异常链，不重读14GB来猜一个errno。交错generator共享current状态时，在异常源恢复自身归因后再传播。

为实际IO角色设置独立且有依据的AS/RSS上限，同时保留原宿主准入；不能为了让任务起跑而降低原17/32GiB门槛。controller拒绝-O与继承hard提升、目录逃逸、walk静默错误；worker另有累计写量硬预算。producer合法省略的字段用唯一canonical默认，不放行显式重定向。

完整CPU回归是证据的一部分。继续反查实际tokenizer目录/模板选择、loader所有callback实现、运行origin与未来LR配方；回归通过但身份闭包未完整的候选继续隔离，不升级成GPU/能力或数据release。见[V52实测](https://github.com/yuhaoyan04/YuFormer/blob/018d19ddd64cd200913f1fe2684526b237e473c2/report/POSTTRAIN_DATA_IDENTITY_20261210_v52.md)。


## V53：真实配置与更新/恢复接缝

使用真实typed Config和ModelSpec建立快照；回调绑定源码和selector。启动随机HMAC只能检查本进程配置漂移，不能进入DP一致性身份。Adam tuple betas与JSON list在bind/live两侧一致规范化，保留LR/betas/decay漂移反例。

分别通过更新与恢复还不足够：实际GRPO train_step→非恒定LR/Adam→同步DCP→独立worker安装ACK→游标激活→重启续训，比较参数、矩、时钟、RNG与来源游标。固定回答和方法壳不证明完整Trainer或模型能力。见[V53](https://github.com/yuhaoyan04/YuFormer/blob/018d19ddd64cd200913f1fe2684526b237e473c2/report/POSTTRAIN_FRAMEWORK_QUALIFICATION_20261210_v53.md)。


## V54：大文件审核的IO合同

O_NOFOLLOW稳定FD不要求禁用行缓冲；raw FileIO.readline可能每字节一次read。把大synthetic输入与底层read计数纳入合同，批量缓冲同时保存SHA/偏移/行数。长任务先有metadata preflight和进度回执，发现不可扩展行为应停止自有任务，保留失败证据后新票重跑。partial索引不是checkpoint。数组核验、语义、mask、来源用途分别给证据，不能用空queue替代。见[V54](https://github.com/yuhaoyan04/YuFormer/blob/018d19ddd64cd200913f1fe2684526b237e473c2/report/POSTTRAIN_SELECTED_SCOPE_AUDIT_20261210_v54.md)。


## 审核输入、显示与发布的边界（V65）

- 显示完整性、身份/quote绑定、语义真值和训练release分别验收；截断或stdin EOF不提供标签。
- 使用外部固定projection digest和完整分片重建；物理路径与逻辑filename分别绑定。
- 同时引用source与assistant以支持保真比较；名字缺失须考虑别名，子串命中不等于实体覆盖。
- 在积累每个输出前检查总wire预算，测试拒绝后不会继续生成；原测试PASS不能覆盖未测资源边界。
- 记录durable发布与外围资格的不同结果；进程生命周期maxRSS不代表当前阶段/整棵树，不能回写旧PASS。
- 只在显式源文件清单搜索；4K观察器不能替代16K/64K身份、LR/游标和能力门禁。

见[V65与剩余门禁](https://github.com/yuhaoyan04/YuFormer/blob/018d19ddd64cd200913f1fe2684526b237e473c2/report/POSTTRAIN_REVIEW_TOOLING_20261212_v65.md)、P198–P202。


## 长阶段诊断的参考与信任边界（V66）

- 分别核验source的真实路径、bytes和SHA；元数据过期不等于代码漂移。
- 用zero-phase与quarter-turn检验RoPE布局，再比较独立复数参考；镜像错误的自检不会发现约定错误。
- CPU选定位置测量、完整GPU位置轨迹、长能力与短能力分别验收，数值阈值不得事后挑选。
- long counter-only观察不补全RNG/张量结构；observed-during attempt不等于origin attempt，跨阶段不得拼接旧PASS。
- 运维source可能含控制字面量，先做值不外显的AST依赖提取，避免全量显示与归档。

见[V66](../../report/LONG_CONTEXT_CPU_READINESS_20261212_v66.md)、P203–P205。


## 分布式更新、后端准备与诊断身份

- 局部optimizer/hook/scheduler同步异常必须让全部rank共同拒绝；更新可能部分发生，失败后丢弃Trainer并从完整状态恢复。collective协议本身损坏或CUDA异步错误须独立故障canary。
- 全局监督非零仍要测试某rank全padding。按有效target数归一化与max-loss诊断分别对拍，并比较真实collective下的梯度/参数。
- 专用后端从锁定源码重建，逐文件SHA、实际import路径和最后ready共同绑定；普通pyc与额外源码分开处理。共享FS发布须实测rename/fallback，不覆盖已有输出。
- 测试父进程缓存模块与spawn重新导入可能不同；子进程须绑定实际来源。配置声明应直接决定launcher与worker的导入次序。
- CPU方法壳、小模型FSDP探针、完整Trainer和实际GPU资格分别报告。隐藏GPU不意味着CUDA构建会自动选CPU。
- 数据抽取先做完整合成端到端与fail-closed边界，再读新授权范围；负控满足无关先决条件。下载来源卡、行级归属、最终split和内容质量须分别举证。

见[V67](https://github.com/yuhaoyan04/YuFormer/blob/018d19ddd64cd200913f1fe2684526b237e473c2/report/POSTTRAIN_DISTRIBUTED_BOUNDARIES_20261212_v67.md)、P206–P213。


发布审计也要流式读取subprocess stdout，并在相同内存上限下实测真实仓库；独立进程临时配置应只信任已授权的精确工作区。源码交付先保留只读字节与CAS，再执行；稳定SHA检查不能替代历史字节留存。FD稳定身份比较排除读取会变化的atime，保留dev/inode/size/mode/nlink/mtime/ctime。见P215/P216及P212补记。


## 工具上下文与内容审阅校准（V68）

工具定义要在真实adapter→默认packer→generation共同路径验证模型可见与loss归属。规范化先于计长；幂等记录仍绑定recipe，普通记录不能丢计数守卫。spec hash与源码hash分别绑定，返回可变metadata使用副本；描述/参数名中的特殊chat token须转成普通JSON文本，且roundtrip保留原义。falsey错误类型不等于缺省字段；不支持的schema保留review。

审阅完整messages和reasoning/tool/unknown字段，明确task mode与域前提，分别记录最终结论、推理、指令、边界与事实依据。引用存在与高置信度都不能替代语义复核；有未知即保留不确定性，且不要把小型偏样本一致率称作总体质量。外部file/projection/messages身份每次对当前字节重算，防旧hash和bool/int别名。

RNG解析以真实writer格式的已知合成正例校准，再谈实际checkpoint与engine恢复。限制GLOBAL到有界wrapper，尺寸在分配前检查；合法header常数只作精确、局部例外。所有层次读取均计次数与字节，先lstat再FD绑定，源码偏差不能补发追溯PASS。见[V68](https://github.com/yuhaoyan04/YuFormer/blob/018d19ddd64cd200913f1fe2684526b237e473c2/report/POSTTRAIN_DATA_AND_CONTEXT_20261212_v68.md)、P217–P221。


## 独立数值 oracle 与真实序列化格式（V69）

已有K批量decode要用完整前缀对照token/logprob、混合EOS和版本失效；速度只能由实际GPUprofile声明。目标函数使用独立标量有限差分核对clipping两侧、KL与不等长归一化，检查未评分NaN不会污染梯度、行为策略/参考/advantage不会反传。

诊断器也要对真实writer产生的已知合成格式测试：stateless dataclass可能没有BUILD，控制项可能是TensorStorageMetadata，八卡location标签不可只支持四卡。先校验dtype/shape/chunk/FQN，再解析控制记录；raw backing storage必须按view窗口消费。测试夹具编码和oracle表示问题要与产品代码缺陷分开记录；保持旧失败，不能通过放宽安全边界换PASS。执行准入拒绝不是测试失败，也不能被同源其他路径的资格覆盖。见[V69](https://github.com/yuhaoyan04/YuFormer/blob/018d19ddd64cd200913f1fe2684526b237e473c2/report/POSTTRAIN_NUMERICS_AND_DCP_FORMAT_20261212_v69.md)、P222–P223。


## 从候选到消费链的回归

review registry的canonical ID、selector双重哈希、curated文件SHA、upstream asset SHA和完整messages digest各有职责。新增schema时先列共享字段，再拒绝新增字段，避免把旧合法字段判为混用。源recipe声明的隔离pins必须贯穿scoped producer、materializer、packer和训练release；漏参数或换旧registry应在写入前拒绝。用真实序列化tokenizer和默认reader/packer/loader做正反例，不能只测替身helper。

入口预检要走真实factory依赖解析、source attestation、origin publisher和config seal。声明module依赖前检查API究竟接受module还是module:attribute。配置对象可在CPU构建，实际Trainer/模型与GPU仍单独验；fake dispatch只证明生命周期顺序。先完成frozen PT/capability交接，再持既有lease重查完整handoff与GPU roster。

raw authority与normalized结构不要混用键名；stat阶段异常也必须释放已开的目录FD。读取前预留各层source/authority/metadata/control及输出验证预算，按admitted extent读，增长、路径变化与短读拒绝；有限float与geometry exact-int分开处理。observer解析失败不自动等同训练失败。完整字节、正确负例边界及真实退出码共同决定资格，预估测试数量错误的失败也应保留。

### 切换阶段时先切换指标坐标

完成4K后，step/loss/metric age/LR必须通过权威chain的seq_len和run/attempt选择；不能继续引用stages[0]。logical identity digest与run_identity文件SHA是两个角色，receipt使用哪一个就验证哪一个。Weight-only阶段切换应核对每rank step/scheduler/cursor归零与模型比较回执。训练吞吐能预测剩余更新时间，尚未执行的能力评测必须单独预算或标UNKNOWN。该复核范围不替代全张量finite、RNG engine restore或来源归属证明。参见P227。

### 让真实组件越过配置边界

构建typed Config之后，继续构造真实loader/checkpoint manager并检查其生命周期，不用同形状mock代替producer或manager。报告消费测试应实际运行上游producer生成小型合成报告；源行扫描提供revision/use等真实维度。meta-device预检应在底层分配前拒绝CPU/CUDA大tensor，避免Python工厂封装改变默认device分派；完整模型、DCP、GPU和能力资格仍各自实测。跨层IO预算还要包含builder结果和子进程输出读取，见P228–P231。


## Dec13：测试oracle、完整子集和逐字证据

- 数值oracle先锁定autoregressive next-token标签、跨对话mask和真实loss wrapper，再比较loss及全部参数梯度；加入非零优势/非零梯度、双侧clip与全ignore分块。[P232/V72](https://github.com/yuhaoyan04/YuFormer/blob/018d19ddd64cd200913f1fe2684526b237e473c2/report/POSTTRAIN_OBJECTIVE_AND_DATA_INTEGRITY_20261213_v72.md)。
- 全记录subset证明保留所有metadata，按实际40–64hex revision和SFT/RL全pool构造；相同record也不能换课程/split/source文件路径。输入读取上界与实际读取、outer代码控制预算、SQLite pager IO分别说明，不把小metadata统计当29GB内容验证。
- 审核者的quote是待验证输入：字面量、字段、role、Unicode codepoint、重叠occurrence都要核对，禁改写/模糊匹配。自定义review格式显式适配公开span格式；view hash、来源权威、semantic gold与数据release逐项保留各自结论。纳秒stat使用Python整数，不能容忍JS浮点舍入。

## Dec13：上下文、奖励与产物来源

- adapter输出要走真实质量决策、reader、packer和生成入口；审核标志须在消费边界生效，完整SFT消息与user-ended生成prefix分别验证。
- stdout/exit0不能证明函数返回；无法取得可信完成证据就不可评分，不能当作错误0。关闭有漏洞的能力要明确声明能力仍OPEN，合法gold也不能假校准通过。
- recipe spec hash与实现源码SHA分开；修改helper后，更新实际producer/CLI依赖闭包，并保留旧版本拒绝。
- 作业的外层源码pins不能代替产物自带的实现来源链。新策略需要raw重建，消费端核对完整keyset与上游身份；不能给旧status补当前源码hash来伪造继承。

详见 [P235–P238/V73](https://github.com/yuhaoyan04/YuFormer/blob/018d19ddd64cd200913f1fe2684526b237e473c2/report/POSTTRAIN_CONTEXT_AND_REWARD_GATES_20261213_v73.md)。

## 数据来源闭包与可消费资格

将处理实现、规范化策略、精确原始输入摘要和直接上游身份随产物传递；producer结束及consumer读取时核验当前源码。当前八阶段用保守的29实现文件union，任何相关实现变化都使旧链失效；这可能增加重建，不能给旧PASS补标签。配方spec、实现字节、实际执行和来源/语义授权是四个不同事实。候选audit必须绑定实际调用阶段、候选与roster原始字节、schema和tokenizer。

短答案用任务语义判断；一位数字与上游整数标签相等仍不是语义gold，不能覆盖缺上下文、许可或其他review原因。测试真实raw到pack链，并保留无GT与错误stage负控。

多进程测试启动器必须有main guard；只记录最外层terminal与实际计数。输入扫描每次读取前预留，失败不回滚；单次扫描状态在首次pread前消耗，按role核算，检测增长的额外字节也要记账。哈希读取与后续JSON/Parquet解析是不同pass；同FD、真实持有锁、解析预算、内核隔离和缓存行为均需另验。参见[V74报告](https://github.com/yuhaoyan04/YuFormer/blob/018d19ddd64cd200913f1fe2684526b237e473c2/report/POSTTRAIN_SOURCE_LINEAGE_20261213_v74.md)。

隔离runner省略交互环境后，Git信任、HOME和依赖路径可能不同；先做同等环境的最小元数据probe。按进程选择仅含当前仓库safe.directory的独立配置并绑定SHA，审计器保持原逻辑；每次修正文档/index后再审。目录所有权失败不能当作已完成扫描，也不能由交互shell的成功覆盖。

## Dec13 半日监控：覆盖与身份不能靠 exit code 推断

阶段选择正确后，仍需断言验证回执非空且数量满足要求，检查实际已遍历的步骤集合。缺失字段不能默认为空列表再返回成功；脚本运行结束和检查覆盖完整分别报告。producer的identity文件SHA、逻辑run identity及观察attempt分别命名，结合生产者源码建立映射后逐项核对，不把同名摘要当同一契约。失败读范围耗尽后，新读操作单独签发明确预算；只读检查失败不等于训练失败。见[P246](INCIDENTS.md#p246-零回执覆盖与文件身份逻辑身份混淆)。


## V75：审计与训练共享数值合同

rollout审计不能用double方差阈值猜测float32训练标准差判定。dtype、epsilon、比较方向、完整组和numeric-invalid策略应由同一训练classifier提供。用[0,1e-7]、[1e10,1e10+1]和超大有限数分别检验可训练小差异、float32舍入和溢出；非法数应结构化拒绝，不能变成零奖励或进程崩溃。改动审计的间接依赖后，数据产物的实现来源也必须失效重建。

producer正例要求输出行与assistant目标非零，核对source/index/decision/output计数；进程成功而全部drop不是训练数据成功。DCP只读工具则分别统计raw、metadata、scalar envelope、内层RNG与子协议字节，验证负例确实到达目标分支。用真实writer与接近规模的线格式补齐手工夹具，并在固定OS上限下单独核算allocation/memo/edge/walk，不用放宽内存来掩盖预算设计问题。

Main1002/56与独立桥接10、纯解析22+4分别保留范围，不加总；fake authority接线成功不证明生产issuer，任意代码grader与完整1.52B/GPU/能力依然各自验收。见[V75](https://github.com/yuhaoyan04/YuFormer/blob/018d19ddd64cd200913f1fe2684526b237e473c2/report/POSTTRAIN_OBJECTIVE_PARITY_AND_READINESS_20261213_v75.md)及P247–P251。


## 数值与真实入口的边界验证

有限输入不保证中间求和有限；均值反例同时覆盖1e308、正负抵消和最小subnormal。保持正常计算路径，只有已明确的溢出才进入精确比值fallback，避免预先除法造成下溢。诊断稳定性修复不能悄悄改变训练dtype、epsilon或目标。

容量等声明先验证存在性、精确类型与正值，再验证消费者容量方向；bool属于Python int子类但不是合法序列长度。集成测试使用真实worker和精确回调签名，避免lambda *args把接口错误藏起来。负例同时断言目标分支、实际读取量和资源清理；提前失败不算撤销成功。缓存advice只证明向owned FD发送建议，不能据此宣称缓存已冷却或硬RSS受控。见[V76案例](https://github.com/yuhaoyan04/YuFormer/blob/018d19ddd64cd200913f1fe2684526b237e473c2/report/POSTTRAIN_NUMERIC_AND_ADMISSION_GATES_20261213_v76.md)。


## V77：异步终点、持有式输入与节点交接

取消测试覆盖最后采样、返回前、重复取消及线程结算；使用事件握手证明正在运行，检查租约/锁和journal，不能把提前错误当目标行为。模型eval合同覆盖所有子模块。

分布式新session/rank必须独立验节点身份；打开FD后先登记清理责任，再做fstat等可失败检查。执行已核验源码字节，覆盖pyc/preload及同inode变化。step后fence只能阻止后续使用，不能回滚已完成更新。

路径注册不是held-FD I/O证明；producer/sealer小链路不等于生产issuer或完整DAG。依赖缺失/候选草案必须保持未运行，完整数据和GPU资格单独取得。准备拒绝、fixture故障与产品bug分别记录，修复后用相同源码身份重跑完整回归。见[V77](../../report/POSTTRAIN_CANCELLATION_AND_NODE_GATES_20261213_v77.md)及[P255–P261](INCIDENTS.md)。

## 全尺寸后训练与语义门禁：2026-12-15实测

- **文件缓存与真正驻留分开测量。** 1.95TB cgroup中raw余量把clean file cache全部扣除；DCP完成后文件仍在缓存可使下次准入排队。只针对已完成自有输出做有界、只读的cache advice，前置节点closed、八卡idle、无FD使用及文件身份复验。不要循环清全局缓存或把checkpoint删掉；保留`oom_kill=0`等原始证据，释放量只作观测。
- **保存实现要实际测全尺寸。** 同步单rank文件writer可在close前保留全部CPU items；完整1.52B试验曾达26.69GB PSS并被24GiB门槛停止。SFT同步路径逐item持久文件后，96真实更新含保存PSS峰值16.23GB，新进程恢复评测13.33GB。pinned异步不能继承同步结论，正式recipe必须显式选择checkpoint mode。
- **格式正确不代表监督正确。** 最终tokenizer重编码、revision/license、mask和split检查均通过的候选，仍发现算术、代码shape、题答矛盾和明确系统约束违背。偏置24条审查不能估计总体错误率；按sample ID与规范问题family同时隔离已知BLOCK/REVIEW，保留旧包，成功重包后原子发布新身份。
- **审核所有被监督的assistant轮次。** 多轮最后一轮正确不能修复此前被监督的错误。packer把每条对话的assistant轮数写入hash绑定的pack roster；语义release用既有一次roster流校验实际总轮数。新增答案正确性与指令遵循门禁拒绝只末轮、抽样、unknown或语法检查冒充全量语义证据；上游correct标记/最终整数匹配也不能自动证明整段推理。
- **数值对拍必须覆盖不等长和空rank。** 真实HSDP2×4以3个不同target数rank加5个padding rank，与原模型逐segment SDPA核对更新前梯度、主动clipping及AdamW结果；零梯度不能用过宽atol蒙混。tiny对拍、完整模型运行、真实数据拟合和正式能力分别报告。
- **no-grad仍会改变FSDP参数视图。** behavior forward后root wrapper可能保持unsharded参数，optimizer仍持原DTensor对象。通过public `FSDPModule.reshard()`恢复正确绑定，保持native ownership检查。DTensor摘要只能对完整本地replica使用`to_local()`，分片不能冒充全模型摘要。
- **把配置意图绑定到执行。** 声明seq_len必须等于pack geometry，未支持的warmup选项应提前拒绝；checkpoint保存模式是显式运行身份的一部分。新控制文件用固定run ID连结，并由外层分别hash scope/contract，避免二者互相包含对方digest而形成无法构造的哈希环。

完整1.52B试训96步耗时约64秒，固定507条验证集PPL3.4708→2.7303且四域NLL下降。这是教师分布拟合结果，不能替代下游正确率、agentic能力、正式数据release或未完成的64K预训练验收。见[实测报告](../../report/POSTTRAIN_GPU_QUALIFICATION_20261215.md)。

2026-12-15补充：模型组件名不等于DCP磁盘前缀。TorchTitan保存前会展开model state；评测适配器误加`model.`导致实机Missing key，纯结构fixture曾镜像了错误假设。修复后用实际原生转换与真实tiny DCP保存/加载检验，再跑完整模型。真实生成同时证明NLL下降、聊天边界学习和答案/格式正确性是不同测量：本次PPL下降但64条严格格式0分，保留FAIL并定向补数据。另有stdlib诊断因`yuformer_rl.__init__`间接引入Torch而碰到128MiB AS门槛；不能把轻量判题默认视为无Torch依赖，纯函数分析须明确依赖闭包。

## 八卡 online 与格式课程：实际边界修复

- DTensor不能直接转NumPy。策略身份须对全局逻辑张量按固定FQN/dtype/shape/bytes求摘要，不能用某个rank的本地shard代替。当前小模型适配器显式限制完整状态大小；不能直接扩成1.52B CPU副本。
- 接缝测试要调用真实组件：原生DCP manifest字段是`trainer_step`；采样worker把完整leased task spec交给reward callback。假设字段名或用字符串prompt ID代替真实参数，会让孤立单测通过而实际在线链失败。
- rollout转换的全部输入、response mask、behavior/reference logp和advantages必须在learner设备上。先构建CPU batch再期待Trainer自动搬运，会被更新前的设备门禁拒绝；应保留门禁并修复生产者。
- 恢复会更新journal epoch以拒绝旧lease/ACK，因此完整policy-head哈希应变化。严格恢复检查要固定实际权重、policy revision、模型/采样契约、run身份与checkpoint manifest，并验证epoch推进及新worker ACK，不能只比较一个旧哈希。
- SFT模型仅权重加载返回False或任一rank异常时，应在baseline验证和第一次更新前全rank一致失败。成功后再核验step、optimizer/scheduler和新数据游标均为0；完整恢复另核验共同终点，避免把随机初始化试训当作成功导入。
- 纯整数判题不应隐式加载Torch。包入口改为延迟导入，并用独立128MiB进程实际运行判题作为回归；仅在已导入Torch的测试进程里检查模块，发现不了这个问题。
- 父进程和torchrun子进程混用Main/隔离源码时，source-attestation应失败。保持原身份检查，把已验证分支整合Main并用同一源码重跑完整回归；不能为了让混合测试通过而放宽来源断言。
- 同步完整DCP落盘后会留下大量文件缓存。只在durable、节点closed、八卡空闲、无目标FD使用时，按新的exact身份和总量范围建议回收自有诊断产物缓存；保留有效checkpoint、数据与原内存门槛，不清PT或全局缓存。

本轮同题严格格式0→64/64，合规答案0→33/64；其中减法21/21、加法8/22、乘法4/21。格式修复不等于算术已达标。重复用于诊断的64题也不能升级成正式benchmark；后续须做独立评测和旧域保留能力检查。

## 完整恢复、分布式摘要和沙箱失败传播：2026-12-15

恢复模式应与checkpoint兼容identity分开绑定。否则父进程要求resume、worker丢失参数后仍可能接受同一identity并回退基模。当前以独立加载策略SHA约束父子进程，在各rank进入DCP前核对；完整resume要求正step、实际load=True及optimizer／scheduler／游标对齐，失败后不复用被部分改写的Trainer。真实中途续训要先校验load，再领取下一action window；“已结束后零步恢复”覆盖不了这个边界。

策略头hash包含lease epoch。恢复时权重／run／model／revision应保持，epoch应推进、hash应重新计算；用旧hash相等当恢复条件会拒绝正确恢复。校验完整规范head，拒绝伪hash，而非简化双字段fixture。当前tiny八卡已实际跨三组进程完成1步、续训1步、零步恢复。

DTensor的local shard不是完整策略身份。逐参数逻辑gather与有界CPU块可复用同一worker字节合同，先跨rank核名称／dtype／shape／mesh／placements再做collective。不得用各分片hash的复合值冒充完整字节hash；不得累积全部CPU参数。特别是size1切片的is_contiguous可能为真而stride仍非1，重新解释uint8前需真正dense目标。完整模型吞吐仍需另测。

POSIX shell的set-e不能保证管道前端失败退出。findmnt或tac失败、空枚举、remount失败和核验仍RW都必须阻止chroot；测试既要确认目标错误原因，也要有成功控制到达fixture-only chroot，避免所有负例被无关早期错误掩盖。只读探针用statvfs或自有一次性bind目录，不对宿主二进制做写打开。tmpfs可写与runtime只读应分别验证。

语义审计以固定case ID和assistant消息索引对齐；先验证逐case回合数、唯一性与全覆盖，再汇总。一次32条审核把下一case的HTML回答多计到前一case，已独立核回45回合；含糊语法判据不能直接当确定错误。新确认5个错误family后，旧诊断包须重新排除、编码和绑定，不能只更新文档后继续使用旧包。少量或有偏诊断不推总体错误率。


## 原生 SFT→RL 接缝：身份、精度与读取边界

新增交接工具应放在冻结训练源码根之外。SFT运行身份会扫描这些根下的全部Python文件；即便只加一个训练后登记工具，也可能使旧checkpoint的严格resume身份改变。本轮把登记和reader放进RL后端，保留原生SFT训练源码，不通过放松identity校验处理这个问题。

BF16计算不代表checkpoint保存BF16主权重。先检查真实DCP tensor properties，再按实际FP32字节核验；禁止依赖load自动cast掩盖源精度错误。worker摘要中的dtype字符串、原始名称排序、canonical名称、shape和所有字节必须一致。多维memoryview的len是第一维长度，不是字节数；哈希必须按扁平字节流分块，不能把整张embedding复制成一个巨大bytes对象。

原生SFT的identity是SHA字符串；完整model.state_dict通常返回OrderedDict，应接受Mapping。监督token总数只存在完成时的accounting文件，而不是一个虚构的DCP标量。读取实际step、scheduler、cursor、identity并交叉核验accounting，明确记录目标数的来源；原生SFT没有RL journal，不应为复用RL入口伪造一个。

先用真实tiny SFT manager保存，并核对训练时权重摘要、冷读取摘要和最终parent proof三者一致，再处理完整模型。本轮保持4,119个原文件不变，仅在外部登记描述文件；完整模型逐参数读取的峰值约1.67GiB，没有构造完整CPU模型。登记证明完整性，不能签发模型能力或数据质量release。

预算必须在读之前执行。descriptor预留量要传入逐文件hash、DCP计划读取和accounting读取，而不是完成后才检查；logical tensor大小、serialized slice大小、chunk覆盖与storage offset一一映射都要先验。单个rank的有界预算也不代表八rank总量相同，外层scope必须合计独立回调；配置、tokenizer与源码读取另列清晰范围。

同步保存的内存修复要沿实际继承链逐后端核查。SFT的逐item writer不会自动覆盖RL manager继承的按rank聚合writer。本轮为RL同步native路径补逐item保存，tiny真实GRPO/AdamW续训逐位一致；异步/HF委托路径保持独立范围，完整RL保存的PSS还需实测。

rollout子进程不能依赖父进程模块全局配置，也不应加入训练NCCL组。既有CPU worker若采用spawn，CUDA扩展应使用独立且显式的execution profile与序列化factory spec；保留原默认检查、journal和真实ACK。BF16 autocast是线程局部状态，必须包住实际generate_group执行，不能只包住向队列提交任务的线程。

主机MemAvailable包含可回收缓存，不能替代cgroup的原始余量。即便主机显示约1.9TiB可用，cgroup仍可能只剩16GiB而挡住17GiB的GPU准入；应使用运行时同一guard复核，并分别报告raw、保守credit和effective。fadvise建议量也不是实际释放量。本轮只对已结束自有输出做有界建议，原文件身份不变，不清PT或全局缓存。文件读取本身会改变atime，稳定性比较应使用dev/inode/size/mtime/ctime等约定身份，不能直接比较包含atime的整个stat_result。


### 原生SFT到RL来源与进程退出边界

原生SFT没有RL journal：parent proof应绑定原checkpoint的`.metadata`与外部登记descriptor，并冷读取权重。reader完整性资格、模型/数据质量与训练启动分别验收。source closure要覆盖真实model/config/attention/layers/transformer依赖；不要把存放approval tuple的origin模块放进自己的closure而形成循环哈希。

weight-only来源的`training_seed`保持None，新RL训练的Debug seed另行显式设置。完整续跑从本run的DCP恢复optimizer、scheduler、RNG、游标和策略头，不能再次依赖原SFT parent存在。测试既要有真实manager保存/加载，也要有未知receipt、依赖变化和proof/descriptor篡改的拒绝路径。

进程退出时，`/proc/status`的内存字段可能先消失，而`/proc/stat`暂时仍显示运行状态。本轮GPU训练子进程返回0，监控器因此将整轮判FAIL；原失败记录保留。修复后只有在有界重查证明原PID/start-tick已消失、成为僵尸或被复用后才忽略这条退出采样；活进程即使RSS为0也必须保留完整字段要求。7项独立stdlib边界测试及三轮八卡重跑通过，内存/节点门槛未降低。这些监控测试不累加到主套件数量。

## 2026-12-16：完整模型接力与源码身份演进

完整1.5166B八卡RL接力已验证更新1、全新进程更新2与第三组进程零更新零采样恢复；合成任务和KL=0的结论不能扩展为真实奖励/效率/能力release。详见[当前诊断](../../report/PRETRAIN_POSTTRAIN_DIAGNOSTICS.md)。

观察器也可能改变状态：容器state_dict可能初始化Adam状态，应检查已存在的底层optimizer状态，核对零步与正步时钟。ACK写入与ACTIVE提交之间存在合法等待窗口，只能在头、事务、代际和安装证明完全匹配时等待；激活前不得rollout。清理时先释放所有自有资源，再传播原始失败；不得用清理异常覆盖训练失败。

源码根identity可能包含数据CLI/reader。合并前将新文件与已验证原生SFT闭包逐项比较；两份数据文件变化也要重新核验，不能给旧checkpoint修改身份来通过full-state resume。逻辑trainer身份、物理进程身份和journal epoch按各自协议验证，避免核验器假设错误被误记为产品故障。

真实mmap生命周期必须跨过loader构造并保持到训练结束，临时I/O桥退出只能关闭未交接的maps。index、token和layout读取在实际访问/游标变化前预扣额，DCP读取与临时文件patch scope分离。合成桥测试通过后仍需真实Trainer/save/new-process-resume资格。

真实生产方法也要直接测试：此前SFT恢复方法用int()静默接收布尔/浮点计数，严格的TinyTrainState测试没有覆盖它。改为直接调用真实SFTTrainer方法，检查身份先于pickle、全部rank元数据/RNG先于本地状态写入；DCP其他组件可能已经修改模型/Adam，因此失败仍须poison并弃用实例，不能宣称整个restore原子。第一步验证也是实际I/O路径：两步canary仍会触发九域验证，不能为了缩短诊断而关闭。tokenizer Rust from_file、模型配置的重复读取、token文件head/tail对小文件的重复读取都须分别计入，Python open审计不能代表所有native I/O。

## 本轮工程经验：完整来源处理、缓存采样器与分片合并

- **完整来源与前缀试跑分别记账。** OpenCoder 四个固定资产的 400,404 条记录已在一次有界运行中全部处理：394,803 条 train candidate、2,016 条 validation candidate、2,049 条 test candidate，另有 6 条 review。耗时 580.10 秒，进程树 RSS 峰值约 661 MiB，输出与临时目录合计峰值约 3.13 GiB。这里的 candidate 仅表示结构筛选，答案正确性、跨来源去重、近似基准污染、既有人工隔离和重新打包仍未放行。不能把 400,077 条逐行 candidate 与去重后实际输出数量混用。
- **输入和输出需要不同的有限预算。** 通用小日志文件上限会阻止真实 SQLite 数据产物；独立数据准备 profile 使用每文件 4 GiB、输出与 TMPDIR 合计 16 GiB 的有限上限，同时保持 AS、RSS、准入及 600 秒墙钟限制。总输出为采样观测，不是对任意 native/unlinked I/O 的硬证明。输入 requested/returned、native SQLite 和物理存储读取分别报告。
- **失效标记与参数版本必须同时检查。** DCP 安装失败可能先设置 terminal，而尚未改变 tensor 版本；此前保存的采样 callable 若只比较版本仍可执行。最小修复在激活及每次调用时检查 terminal/in-progress。独立小模型的三种缓存数值对拍及保存 callable 失效负例共 4 项通过；当前集成源码已通过同一 499 项计划 pins 的 1494/74 完整 CPU 回归；仍不能继承独立路径的原生 GPU 资格。测试夹具曾使用错误的模型配置参数名及不满足约束的词表大小，最初四项在目标前失败，保留该失败并修正真实夹具。
- **分片结果不能直接摊平后全局去重。** 原 source producer 对相同 dialogue 保留最早原始行，而全局 ingest 可以把 review 升为 candidate 并增加 provenance。完整来源分片化必须按原始资产顺序与 source_row 重建 source-local 代表，再执行原全局算法；drop 行的 holdout/RL group 标记也必须合并。独立分片候选的非连续分片、倒序 parts、真实 producer/merge 与封存负测共 12 项及 3 个子测试通过；当前 Main 尚未应用，也未重建实际完整来源链。
- **生成时封存与消费时现算摘要分别使用。** 只在 merge 时计算当前 DB SHA 无法证明它仍是 producer 的原产物。候选协议在真实 db.close 后、最终状态发布前记录整个 DB 的 SHA、大小、文件身份及无 journal/WAL/SHM 条件；merge 在完成表读取前和 records/groups 扫描前验证同一封存值。两次全 DB 哈希共用明确的累计预算，不能每次重置额度，也不能计入 raw 输入预算冒充完整 native I/O。协议已有独立真实小资产的 12 项测试及 3 个子测试；实际大库容量、工期和新来源链仍待取得，历史完整来源结果不会因新源码自动获得新来源链或封存。
- **共享文件缓存会阻塞下一项任务。** 实际准入由共享 cgroup headroom 判断，不能从八卡空闲或宿主 MemAvailable 推断。只读 residency 观察与可回收量不是同一事实；缓存 advice 不承诺释放，也不能重复使用已耗尽的授权。后台顺序队列等待准入，维持原始门槛，避免人工高频轮询。

64K 尚未启动；原 RepoQA 与短域能力失败保留。上述数据、代码和系统诊断均不构成正式后训练或能力提升放行。

初始化异常也必须进入清理范围。本轮真实 shutdown 回归因 FIFO 两条绝对路径使 prompt ID 达到260字节而在 try 外失败，遗留 Gloo 进程组并触发后续15项连锁错误。单stem编码保持生产256字节限制，清理先释放 owned worker/loader 再销毁自身进程组；真实 FIFO 对齐、两种 shutdown 和两种真实初始化故障恢复共5项验收通过。当前同一 499 项计划 pins 的完整新源码回归已通过 1494 项及 74 个子测试；原生 GPU 身份仍按各自路径另验。

缓存扫描不能假定进程在两次 /proc 读取间存活。保持原无writer谓词，最多3次完整重扫，每次先持久扣除metadata额度；persist、权限或真实writer错误不重试。重试后、实际hint前再核原授权期限，final census后再核冻结文件身份，失败不退回chunk、不把failed ledger改成可复用。新候选26项stdlib合约通过，原24小时窗口与累计额度不重置。


编译并发需要按 rank 累计。真实八卡预训练诊断完成原 checkpoint 读取和每 rank 165 项初始化比较后，进程树 RSS 触及约 91.82 GiB；安装版 Inductor 默认每 rank 最多 32 个编译 worker。限制每 rank 编译并发为 1 保留 torch.compile/Inductor，真实对照将 RSS 峰值降到约 28.49 GiB，并完成第 1 步及原九域验证。RSS 的快速峰值与每秒 PSS 不一定是同时采样，不能用早一秒的 PSS 解释触线瞬间。

最终全态保存也需要单独压测。原第 2 步聚合保存触发约 25.33 GiB PSS，原 24 GiB 门槛保留。安装版 DCP 的 TORCH_SAVE 路径仍将 CPU tensor 留在整 rank 的 tensor_dict；此前 SFT/RL 逐 item 多文件修复不自动覆盖 PT。外部 scoped 同步 writer 改为逐 tensor 即写即释放，保留每 rank 单文件、九成员与 fsync。完整 1.52B 八卡 fresh2 / 全新进程 resume3 已通过，真实第 3 次更新与全态保存成功；异步/HF 路径与其他源码身份不能自动继承。原失败全部保留。
控制面与数据面分开执行节点断言。取得真实 preflight getter 时的 SDK witness 读取应在数据桥外完成，原 producer 调用及数据源验证仍在桥内；不能为了修一个 getter 顺序把控制目录加入无界数据白名单。真实单进程 bootstrap 需核两次原 preflight、实际 Config owner、真实 maps 生命周期和首批样本读取；这些证据仍不替代八进程训练或完整 DCP 恢复。

## 有界帧接力与诊断保护：2026-12-16

- **保持学习目标，改变执行边界。** 原 256 步 horizon、warmup 16、验证步 1/64/128/192/256 不变；600 秒诊断 controller 无法容纳整段时，显式按最多 16 步分帧，plan 与 scope 的真实起止和更新数必须一致，不能仍写旧 3 步预算。旧 profile 继续最多 3 步，未知 profile 拒绝。每次全新进程在取下一批前逐 rank 核模型、Adam、scheduler、数据游标和 RNG。
- **保存必须覆盖验证后的 RNG。** 原循环先保存再验证，验证可能消费 RNG。边界保存诚实返回 False 延后，原 Trainer.train 真正返回后同步全态保存，再返回原 YuFormer 最终 accounting postlude；predicate 不做 I/O，不用 True 冒充已有 checkpoint。中间帧不发完成凭据，最终也须由原 producer 和独立 bounded 文件核验共同确认；原 CLI/completion/audit 仍需实接。
- **逻辑配方与物理源码分别绑定。** V1 到 V2 仅在显式迁移中移除 operational io_adapter 键，其余 recipe、旧源身份和全态证据精确匹配；不能伪称源码未变。V2 连续帧额外绑定真实五源码物理文件、上轮 prefix 和八份关闭记录。110 项 CPU 闭包包含旧 80 项，不能相加，更不能替代真实八卡资格。
- **checkpoint 保留与缓存回收分别操作。** 新保存核验、节点关闭后才处理精确旧产物；同文件系统归档保留九个有效文件，不等于删除或清全局缓存。自有归档产物的干净缓存建议与旧 PT token-file advice 分开记账，余量变化不全归因于建议，原授权期限和已预留额度不重置。第 3→8、8→16 步 V2 都已实测恢复、更新与同步保存；后者再次核验完整 recipe、五份物理运行源码和八 rank 的取样前全态。第 2/3 步旧产物均归档保留，不作为实时输出目录中的额外副本。
- **null 不是摘要。** 保护脚本一度把 sha256:null 当应哈希，对 stat-only 文件多读约 18.3 MB 后失败；没有解码、打印内容或改数据，仍须保留失败与实际读取记录。修复应严格检查摘要字符串类型，stat-only 条目只取元数据，不把“修好后通过”改写成从未误读。
- **扫描数量与训练资源是两类边界。** 全局 FD census 的 4096 进程门槛曾先拒绝，改为有界流式 32768 PID / 1,048,576 FD / 120 秒后观察到 3244 FD；不是提高 48 GiB RSS / 24 GiB PSS 或准入门槛。必须把扫描本身的失败和新预算单独保留。

独立 uninterrupted step3 参考尚未运行，两臂 256 步未完成，原 academic/中文短域与 RepoQA FAIL 均保留。小队列 loss、框架微基准和恢复接缝通过不代表正式下游能力提升；64K 尚未启动。

数据隔离不能只记在存活样本上。producer group 折叠空白，而全局题族键删除空白时，同题族的 holdout/RL 行若提前 drop，其约束可能完全消失。应在 drop/质量过滤之前保留 keys-only family fence，合并全部源与分片约束后再决定训练可用性；反例应只保留一个可训练拼写，避免另一条存活 holdout 恰好掩盖缺口。该修复已在集成候选通过 13 项真实数据流程测试与 1509/74 完整 CPU 回归；实际来源须重新生成并封存，旧数据仍未放行。

- **诊断器也有独立成本与失败预算。** 一次八卡训练计算正常，但 1 Hz 全 FD 元数据采样在 214 次后耗尽 1 GiB 请求预算并中止该段。元数据请求预算不是实际 payload 读取量，测试小进程拓扑不能替代真实八卡资格；输出目录约束与事件归属采样可采用不同频率。预算失败不续加额度或伪装为训练成功，保留最近完整检查点，再以新计划恢复。


## 续跑事务、真实验证与输出审计

- 完成游标必须晚于所有持久关闭步骤提交。PENDING journal、归档或 next-anchor 的 fsync 任一失败，都保留上一个已闭合步数；可见文件内容不等于成功的持久事务。用真实文件/fsync 故障覆盖每个关闭位置，不能只测参数验证。
- 多个保护集可以合法相交。分别验证每个集合内部唯一，交集必须绑定同一身份与 SHA；不要为了满足总数而去重哈希、少扣预算或移除保护。当前 391＋48 有 12 个合法交集，仍执行 439 行保护核验。
- 验证计划要同时核原配置和真实完成凭据。此次静态摘要写成 1/128/256，而冻结配置与真实第 64 步均证明频率为 64；修正文档及消费者，不能改配置迎合错误摘要。构造期边读、源码 attestation 与样本逻辑读属于独立预算，分别对账。
- 小 Parquet batch 不约束列块请求。默认请求上限失败后保留失败，按真实资产大小在新票据中声明有限请求额度；禁止原地扩大已耗尽的共享预算。正例要使用真实大列块，不能只构造小批数组。
- 进程成功和结构状态不是独立数据放行。完成六个 JSONL 的全文件哈希／行数、只读 SQLite 完整性与计数，再做私有、预先固定选择的语义抽检。文件恰好达到内核大小上限尤其需要完整性检查；不能直接判定损坏，也不能忽略。原生 SQLite I/O 未计量时明确保留 unknown。
- 隔离环境的可选依赖也要覆盖真实完成分支。空 benchmark 配置仍可能实例化去污染索引；用已有锁定目录显式传给新进程并核对实际模块，避免只通过提前失败的负例便宣称合并可运行。


## 最终交接的实际反例：封存、语义与执行源码

- **退出零不等于 SQLite 完整封存。** 本轮原主库达到 2 GiB 文件上限后仍有大 WAL，不能单独用 immutable 主文件证明完整，也不能直接删 WAL 或断言损坏／唯一根因。先保留原主库、WAL 和 SHM，核无 writer／FD 与精确身份；只把 MAIN＋WAL 流式复制到新自有目录，旧 SHM 不复制。对新副本显式检查 TRUNCATE checkpoint 的 busy 返回、quick_check、关闭、无 sidecar、实际全库封存及输出计数，并复核原文件前后未改。写上限和副本总量须由新票据显式给出，不能继承旧 2 GiB 预算或抬旧守卫；SQLite native I/O 未计量就写 UNKNOWN。
- **源路径、源码角色与实际加载必须闭合。** final reviewer 的名字出现在逻辑配置里，并不代表它已进入 GPU 父进程 source-pin 闭包。以真实文件 materialize、动态加载和完整父命令走正负例，覆盖 498／499 这样的实际容量边界，才能发现闭包漏绑定。缺一个角色即拒绝；不能靠 mock 复制同一个错误假设通过。独立 64 项资格属于自身版本与范围，不与公开 1517／74 重复计数。
- **最终协议要按 V1／V2 的真实字段复核。** 相邻版本的 completion、frame、源身份与 accounting 字段并非可互换，不能凭字段名相似迁移 PASS。保存／恢复、原七字段 accounting、完整事件结果汇总、最终 CLI／audit 是分开的证据；71 项组件通过也不等于实际结果链已跑通。V1 没有 accounting 键，V2 必须有，未知协议不可用 get 默认值抹平；按实际版本与精确字段作类型化分支。当前独立 256 步完成，legacy对照已完成256步及完整结果链复核，原能力 FAIL 与 64K 门禁保持。
- **格式、验证器决策和语义分别记账。** OpenCoder 完整输出哈希／行数和 SQLite 对账通过后，固定私有 24 条诊断仍由 Root 确认 10 条 BLOCK、6 条 REVIEW及8条仅样本级静态接受。这不是总体错误率估计，也不应只隔离有偏样本后宣称其余全通过。保留原样本和固定 seed，以明确需求、最小反例及独立裁定形成单向 hold；未审核记录仍未知。数学全十片的 candidate／drop 来自源携带的 correctness_math_verify 与 reasoning_complete 布尔，本地没有重跑 MathVerify，更没有独立解题；不要把源的验证标签改写成本地验证结果。201 条 adapter 异常未入候选、仍待查，源侧完成也不等于 global／benchmark／pack／quality完成。
- **正式预算与诊断预算分账。** 独立 4K 注意力诊断的 256 步和 1,073,741,824 labels 不加入正式 946,255,953,920 labels，也不证明原 short_core／RepoQA 已改善。最终帧保存、取样前全态核验及后 15 段事件归属通过后，仍等待 legacy 对照、冻结能力套件和正式长阶段准入；历史第 128 步的 RSS／PSS 不能复制成第 256 步测量。


补充实测：私有 fixed24 的局部 hold 已通过27项组件与真实 whole-asset marker 父子进程正例，并执行独立复核；10 BLOCK／6 REVIEW／8条仅样本级静态接受，未知项为0，旧16 manual canonical pairs不减，partial canonical pairs32/global pairs16。完整ledger还须继承全部203,262个 benchmark/component held families，不能只继承手动子集就声明完成。两套规范化 family 按真实函数分别派生，保持全局题族与curation题族的独立字段；真实whole-asset shard状态只接受明确stage/schema/完整所选资产耗尽证明，不能因消费端只认旧full-source terminal而改写原source/global status。Root控制中的reason code也须遵守原schema，拒绝后发新票，不改原样本或旧状态。

- **执行目录也是运行合同。** 外层父进程要求 PYTHONPATH 属于 cwd，源目录与工作目录分离时，应选择真实工程根目录；内部子进程仍可使用自身工具目录。用真实临时目录验证正负例，不能靠虚构绝对路径测试通过。
- **启动检查要覆盖实际产物。** 新 fresh 配方重建输出白名单时，必须包含真实 Trainer 的日志目录与逐 rank 迁移／恢复凭据；保持条目和 checkpoint 总量上限，对未知文件继续拒绝，避免在训练若干步后才因合法产物触发保护。
- **指标覆盖按实有事件记录。** 连续状态链完成不等于每一段都有可信日志；此次仅后 15 段取得关闭事件资格，早期四段保持缺失，step256 保存不能冒充 step256 train log。验证 PPL 基本持平也不能写成能力改善。

- **固定样本审查保留裁定差异。** 当前24条已全部静审，10 BLOCK／6 REVIEW／8条仅样本级静态接受；旧16个manual pairs及原27／11局部约束均保留，新局部canonical32／global16。库版本冲突和未给定输入域留REVIEW，未执行GUI不能单独证明回答错误；静态接受不等于执行正确，更不是全库质量通过。
- **版本化消费保留完整历史闭包。** 新consumer不能要求旧producer重盖源码身份。保存原14份闭包，结合实际重跑的最小完整组件源码集合做精确并集；本次从585降为452份绑定源，未删除历史来源或提高512上限。后缀白名单需覆盖被原记录正式绑定的patch，仍核SHA、identity及共享预算。
- **资源负控必须满足真实先决条件。** 继承AS128 MiB硬限制时，完整资源批次正确先拒AS，不能误断言必须先拒FSIZE。分别以真实子进程验证AS优先失败与合法较低AS后FSIZE失败，并确认所有限制未部分修改。
- **输出位置应能满足输入隔离。** 数据分处不同目录而共同data root为/opt时，强制输出也在/opt会与输入根隔离条件冲突。新独立consumer支持严格命名、无符号链、当前owner及0700的一次性/var/tmp目录；保持原data root隔离、资源及旧producer上限。
- **直接接口也执行终止token校验。** 底层generate应在prefill前拒绝bool、float、负数及越vocab的EOS，同时保留合法0。缓存采样器本身已有head、版本、owner和revision防护；journal提交时还须验证当前lease／worker incarnation。局部契约与合成奖励资格不能替代完整工具执行和native冻结reference。

- **必须核真正工厂输出和构造时副作用。** YAML写disabled不代表typed config或实际stager已关闭。本次标准工厂硬编码pinned模式，已修复为严格读取原字段并保留缺省默认；真实工厂正负测试覆盖三种模式及非法类型，保存时临时切换不能替代构造前正确选择。冻结源保持不变，新生产源须重新绑定资格。
- **完整性与语义分别验收。** 合并库的全DB独立哈希、六JSONL哈希／行数、SQL计数、sidecar和关闭均通过后，新固定24仍发现明确代码／证明错误。最终答案匹配不能证明推导有效；旧partial工具也未自动联合所有global holds与完整component族，必须显式做两层namespace联合及完整传承，不能只删除抽中的错误行。

## 区分进程内存与继承的峰值统计

一次精确索引分析在128 MiB AS限制内执行，末尾却被 `getrusage(RUSAGE_SELF).ru_maxrss` 的约810 MB拒绝；同一进程的 `/proc/self/status` 显示 `VmHWM` 约91 MB、`VmPeak` 约98 MB。这类启动链上的历史高水位不能直接当作本次工作进程的RSS。记录启动前后计数及内核进程高水位，用独立采样核对，先持久化失败与分析结果，再作补充审阅；不要提高资源上限或把诊断工具的统计错误算成模型故障。此次原始两次失败保留，补充审阅没有重读token或提升门槛。

## 检索零分需要拆开核查

对固定评测子集，依次验证真实提示是否含目标、测量是否绑定同一参考、生成是否耗尽预算或产生完整代码围栏，再审查原始评分器的提取和阈值。完整目标出现在长输出中不保证BLEU与最佳函数匹配达标；无EOS也不能直接证明停止逻辑有bug。分别报告输入正确性、字面命中和正式任务分数，保留原始失败，避免用修正后的诊断指标覆盖原成绩。

## 用完整覆盖与结构化合同避免误诊

先记录评测的checkpoint、精度、后端、题目覆盖、提示和答案格式，再解释变化。全量、按固定顺序截取的子集与答案正文诊断分别保留；题目子集的few-shot现象不能直接推广。选项位置偏好值得调查，但不能单凭字母正确率断言知识消失；同时改变提示上下文与答案格式也不能分离两者的因果作用。

合同测试应比较结构化AST或数据，避免依赖 `ast.unparse` 的引号和源码排版。负例必须命中声明的目标分支：删掉一个case可能先触发总数门禁，不能把它写成验证了后面的矩阵分支。对控制器错误码，检查真实异常类型与完整行，不能靠子串或猜测 `RuntimeError`／`AssertionError`。本轮这些失败在新模型任务启动前保留并修复，没有用它们覆盖训练或能力失败。

源码读取也要先记账再读取。一轮source-only审阅申报825,109 B，超过524,288 B额度；该轮停止并记录，不能追认旧额度。新Root范围独立审阅、语法结构核对与CPU验收分别建立资格，不能把未运行候选当作合格组件。控制读取还有乘数：几KiB源码在336次重复校验后会增加MiB级预算。将独立诊断逻辑单次绑定加载，仍保留所有原有校验和128 MiB上限；源码整理须验证AST等价，不能削减模型或资源门禁。

## 先识别内存记账版本与层级

核查准入时先看观测记录的cgroup版本，再对应v1或v2文件。容器的self路径、可见挂载根和宿主统计可能不同；缺失v2节点不代表没有内存记账。host可用内存不能替代现行guard的raw/effective余量。区分文件缓存、匿名内存、映射页、dirty/writeback与OOM状态，保留无法确认的层级归属；不能根据大缓存数值直接宣称OOM或执行全局清理。
