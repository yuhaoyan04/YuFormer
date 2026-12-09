# SFT 数据质量与公开候选研究（2026-12-09）

## 当前供给事实与边界

审计依据是已完成的 V5 监督profile，而不是本轮重扫：1,597,636 条SFT训练记录、2,169,058,854个assistant目标。按profile的整条记录 `task` 标签，训练目标为instruction 627,935,582、math 665,265,752、science 101,197,616、reasoning 615,307,427、code 159,352,477。science + math 标签合计766,463,368（约35.3%）；这证明现有池不缺一般STEM体量，不证明科学答案正确或严格的逐token领域权重。instruction标签约占29.0%，是通用任务标签，不等于可机械核验的多约束instruction-following。

已在V5中出现的主要开放推理来源包括 `openr1_math`（304,118,882训练assistant目标）、`open_science_reasoning_2`、`openthoughts`；此外包含Infinity、SmolTalk、UltraChat等通用指令来源。现有profile区分source、task、语言、长度、reasoning字段与assistant目标数；这些维度不能回答“是否完整满足一组格式/长度/词汇指令”、数学/科学答案是否真值正确，或多轮tool轨迹是否真的可执行。

本轮只读既有聚合状态/报告，没有打开全池训练行、没有全量哈希或重新编码；没有下载任何数据，未运行外部数据代码。候选/用途和来源限制记录在[`data_research_20261209_v1.json`](../configs/data_research_20261209_v1.json)。

## 发现的真实缺口

- **指令遵循：** 有大量通用instruction标签，但V5标签不记录原子约束数、可验证checker、每条约束结果或遵循失败类型。Google IFEval论文把可程序验证约束作为独立测量对象，适合作隔离评测参考，不应拿benchmark题面补训练。当前能说训练覆盖通用指令，不能说已形成约束遵循专项数据或获得该能力。
- **Agentic / tools：** SFT消息契约允许OpenAI样式tool-call与result关联，renderer能渲染并监督assistant工具调用；这只证明格式与模型路径被表达支持。已审阅的V5聚合不含独立tool-call/agentic任务维度，不能声称已有高质量多步工具轨迹覆盖，更不能从结构通过推断工具行为正确。候选转换还需按source原始形态建适配器并独立做来源到标准消息审计。
- **STEM：** 数学和科学目标供给已有规模；主要风险是标签聚合掩盖真实正确率、难度和答案来源。不能单纯再加大型合成包。OpenScienceReasoning-2官方卡说明数据为合成、CC-BY-4.0、约1.6M行/15.7GB；它已经进入V5来源供给，无需重复下载。OpenR1-Math-220k卡披露DeepSeek-R1生成、Math-Verify覆盖“大多数”trace，并对12%使用Llama judge；这是有用验证证据，不是所有行已通过独立gold真值验证。
- **数据质量面：** 许可适用性、来源revision、完整teacher质量、重复/近重、评测污染和每源分布仍需针对新候选重新做独立证据链；原V5的资产通过不能继承为新候选的训练准入。

## 公开候选与获取决定

1. **UltraIF-SFT-175k：instruction-following候选。** [官方HF数据卡](https://huggingface.co/datasets/kkk-an/UltraIF-sft-175k)当前显示181,147行，名字中的175k是近似命名；原JSONL为503,664,171 bytes，SHA-256 `a79953464e7ccdb8f83ef9b603b87532142f6cbd20c61a4b555c4ce04fe5cc9d`，固定在repo revision `1c14ef537756de2a41ee75a61c34711719f18d74`。 pinned [README](https://huggingface.co/datasets/kkk-an/UltraIF-sft-175k/blob/1c14ef537756de2a41ee75a61c34711719f18d74/README.md)声明CC-BY-4.0，具体条款见[CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/legalcode)；字段为instruction/output/history，回复来自Llama-3.1-8B-Instruct。数据文件commit为`6ccfdbf1a55585e03573587eba171a439444eab1`。论文描述复杂约束合成和evaluation questions，可补当前metadata没有记录的约束类型；但公开SFT结构没有checker/question字段，checker是否随数据完整发布需确认。对样本验证约束、保留history、检查seed prompt许可/语言/隐私和heldout重叠后才可考虑。**未下载**。
2. **Team-ACE ToolACE：工具调用候选。** [官方HF数据卡](https://huggingface.co/datasets/Team-ACE/ToolACE)给出Apache-2.0、英语/中文、11,300行；锁定repo revision `6bda777c88d21e5a204703c1ee45597a8fa4f734`，数据文件commit `e0db1bccf18d6d02cbb03b1ecb63fafb21525311`。`data.json` 为37,154,735 bytes，SHA-256 `ba12c083fca7e8da48c67ad5b895e495447da7c66e39a2e19742c082e6cb537e`。 pinned [README](https://huggingface.co/datasets/Team-ACE/ToolACE/blob/6bda777c88d21e5a204703c1ee45597a8fa4f734/README.md)声明Apache-2.0，条款见[Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0)，并说明数据合成和双层核验；[论文](https://arxiv.org/abs/2409.00920)描述26,507个API定义和规则+模型核验，并明确tool agent会产生**模拟**结果；规则核验检查工具名、required参数与格式而无需真实执行，模型层检查参数幻觉、对话一致性和tool response与API定义的相符性。因此该方法不能证明外部API真实执行结果或真实世界事实正确。仍需检查每行调用参数、result状态和最终回答；API定义许可/内容来源及样例中的凭据样式文本、隐私需复核。**未下载**。
3. **STEM：** 先完善已入池OpenScienceReasoning-2/OpenR1-Math来源内部的验证器覆盖和正确性分层；当前不建议重复导入同源数据。GPQA与HLE按项目约束仅隔离评测，绝不作训练候选。IFEval同样保持评测/去污染用途。

## 新增的受限样本审计器

新增[`audit_instruction_agentic_samples.py`](../scripts/audit_instruction_agentic_samples.py)接收已经标准化的JSONL，强制最多1,000行且读取不超过10MiB（默认100行/1MiB）。输出不含prompt/answer，只写采样前缀SHA、采样边界、显式任务标签、license/revision字段存在率、verifier相关字段存在率、简单约束关键词信号和tool call/result结构统计。`canonical_messages_shape_valid`只表示message字段/role/首末消息与tool-call必要字段形状符合基本标准化约定，不表示答案质量或数据release PASS；空messages、非对象、未知role、非string content、tool缺ID等逐项计入shape错误。content缺省按既有contract视为空字符串，故assistant仅含tool_calls是合法消息形状；无非空final assistant的轨迹仍不会计为complete。它也标记arguments JSON对象、未知/重复result、未配对call和多调用记录；只有配对完整且最终assistant有非空答案的调用轨迹才计complete。多调用不必然代表串行多步执行。约束关键词规则仅是英文弱信号，对中文/其它语言和语义约束没有覆盖保证；不能用于估算语言能力。

## 如后续获批下载：固定源、流程和资源计划

研究配置现在也符合现有[`download_posttrain_sources.py`](../scripts/download_posttrain_sources.py)所需的 `sources` / `revision` / `patterns` / `license` 清单结构。优先复用该下载器，不新增平行下载实现。**当前配置 `authorized_to_execute=false`，主代理尚未给全量下载票，本节仅供评审，不得据此启动。** 如果后续授权，先重新确认原内存guard/磁盘余量和外部状态，再使用：

```bash
python sft/scripts/download_posttrain_sources.py \
  --config sft/configs/data_research_20261209_v1.json \
  --out data/raw/posttrain_research_20261209
```

两份源文件合计540,818,906 bytes，此外下载器还会从固定revision取上游README作provenance；配置总下载预算541,000,000 bytes。隔离输出位于`data/raw/posttrain_research_20261209/raw/<source-id>/<full-revision>/<filename>`，元数据锁、上游快照、状态、每文件receipt也在该新根目录，绝不覆盖`data/posttrain/curated-*`、V5二进制、SFT pack或生产manifest。下载成功必须同时有实际文件大小/sha与`VERIFIED_DOWNLOAD`回执；全任务状态`VERIFIED_ALL_DOWNLOADS`后才可进入独立research review，不能自动入SFT。

复用下载器按1MiB块流式传输/哈希，最多2个worker、单worker限制约8MiB/s；估算正常峰值RSS低于64MiB（含两组传输/哈希buffer及Python元数据），数据落盘约541MB，成功时partial原子改名不会再复制一份。每源最多6次尝试；合法Range可续传，断流/不完整或hash不符不晋升为final，hash失败partial移到`.rejected-<sha>`留证，receipt/状态以原子写入。保守预留磁盘：正常至少600MB；若连续6次发生内容不同的完整性失败，最多约3.3GB拒绝partial加运行残余，因此应给≥3.5GB可用空间。网络最坏可能达到六次源重传；只有实际final文件大小、SHA和receipt均一致才记完成。

得到下载许可后的清洗阶段应仍保持此候选隔离。先重验上游锁和回执，再做固定seed、分散行位置的≤100样本结构review（每源读取≤1MiB，输出仅计数/ID hash/原行号映射；样本选择偏差写清楚）；检查UltraIF `history` 序列与最终instruction/output边界、constraint是否可机械化、字段和语言完整率、teacher输出是否逐约束合规；检查ToolACE声明工具schema、函数名/JSON参数类型与required字段、调用参数是否由此前user/system上下文支持、call/result ID生命周期、工具观察后的assistant续答、轮数/并行或多步结构、异常/拒答/截断、同一工具输入和结果之间能否独立核对。所有解析/归一化必须留下原始行号和源记录哈希，输出到另一隔离attempt，不改raw。然后另行做人工/独立oracle答案审核、许可与隐私review、全候选近重复/heldout污染扫描、全量标准消息/assistant loss pack来源审计；任何缺口都保持quarantine。静态JSON类型正确、API schema参数合法、tool-call状态闭合都**不能证明真实API执行、外部世界状态、工具观察的事实准确或最终答案正确**；合成/LLM judge也不能独立确认teacher真值。若未来某个API确有独立本地确定性实现/fixture，可只在隔离、无网络环境用对照输入输出验证有限语义，不可将该结果外推到没有实现的API。

关键词标记只用于找到人工review样本，不能判断真正的instruction constraint，也不能代替IFEval的确定性checker。元数据中出现 `tests` / `correctness` 字段只说明存在字段，不说明验证器正确或参考答案真实。审计器明确将真值、checker有效性、工具执行语义、去污染、许可适用性和trainability列为未评估项；采样摘要也不构成全池结论或release gate。

新增独立测试[`test_audit_instruction_agentic_samples.py`](../tests/test_audit_instruction_agentic_samples.py)覆盖正常多调用、错误arguments/未回答调用、输出不回显内容、采样上限与硬边界。ToolACE适配器和[`test_toolace_research.py`](../tests/test_toolace_research.py)另覆盖有空格的函数名、嵌套literal参数/危险表达式拒绝、原始ID保留、派生ID和多调用歧义、JSON数组小chunk读取及大小/hash/行数/partial边界。共享写入协议由[`test_publication.py`](../tests/test_publication.py)覆盖EPERM下fallback、已存在目标不覆盖、symlink拒绝和同协议并发writer仅一个胜出。以上只验证本地逻辑，不读候选源资产，也不评估数据真值。

```bash
python -m unittest sft.tests.test_audit_instruction_agentic_samples -v
python -m unittest sft.tests.test_toolace_research -v
python -m unittest sft.tests.test_publication -v
```

预计测试只读/写合成夹具低于20KB、CPU低于2秒、RSS低于64MiB；不打开候选资产、不触及phase census heavy slot。主代理已回报这些数据用例在隔离小型证明中通过（v29窄证明，v30全部data测试通过）；更广的v30 fullsuite终态失败，不能写成完整suite PASS。此状态不包含真实下载、ToolACE全文件转换或逐行人工/独立oracle审核，新增代码也不包含在既有SFT 369项资格中。

## 下一轮候选审核门槛与优先级

目前仍无下载源数据、无转换结果、无逐行人工或独立oracle结论。HF卡片和论文只能支持候选选择与设计审核，不能代替本地数据验证。两候选都只有上游train split；任何后续数据仍先留在隔离research目录，不自动进入V5或正式SFT。

**P0：取得原始资产并复核身份、来源与许可。** 仅在主代理发采集票后，按配置固定revision/path/size/SHA取得数据；验证下载receipt及精确行数，再冻结只读raw。保存source commit、文件commit与SHA、行号/row SHA、原字段和所有转换映射。UltraIF的[CC-BY-4.0条款](https://creativecommons.org/licenses/by/4.0/legalcode)要求适当署名、许可链接、说明改动且不能暗示背书；ToolACE的[Apache-2.0条款](https://www.apache.org/licenses/LICENSE-2.0)对再分发规定包含license与保留适用notice等条件，但数据卡license本身不能自动证明每条对话中API定义、第三方服务描述或复制内容均可再分发。要保留上游署名/NOTICE与源URL，并逐类记录API/提示语的来源和适用许可；来源不明的子集先隔离，不因repo整体license标签自动放行。对邮箱、token、cookie、IP、账户/金融/医疗等敏感内容做模式筛查加人工复核，假阳性和已移除/隔离处置均留审计计数。

**P1：先做有偏差说明的分层小样本审核。** 每源固定seed抽取分散行，再有意加入边界行；按可见语言、history长度、约束类别、工具/API组、调用数和解析异常分层，报告每层样本数与选择方式。数据卡目前将UltraIF列为181,147行、字段为`instruction/output/history`，viewer可见history长度0–4；它没有发布可据以认定中文或多语质量的分布统计。ToolACE卡标English/Chinese，但语言标签不提供比例或中文质量证据。先报告语言分布估计及置信限制，由具备相应语言能力的审核者分别复核中文与英文样本；英文关键词marker不能代替中文抽样或语义评定。

- **UltraIF逐约束核验：** 保留history全部轮次并确认最终instruction、history、output的角色和轮次边界；逐题把自然语言要求拆成格式/结构、数量/长度、词汇包含/排除、顺序、多约束组合和语义/事实要求。记录每题约束数、每个约束是否可机械判定、checker/expected result是否实际随该发布文件提供、checker输入输出及逐约束通过情况。论文描述composer生成evaluation questions并筛响应，但公开卡的训练行字段仅列instruction/output/history，因此不能假定隐藏checker已发布或已核对该row。没有可追溯checker的要求只可人工判定或留作review；不使用英文关键词信号代替通过率。
- **teacher及checker隔离：** 卡称response由Llama-3.1-8B-Instruct生成，论文称8B模型也用于response generation/evaluation。按source记录teacher与filter lineage；同一teacher/同一评审模型自评只记弱信号。训练目标只放最终response，不把evaluation questions、checker答案、筛选标签或审计理由拼入用户提示/teacher目标；checker sidecar单独存放并仅由审核端使用。对样本声明的每一项约束独立检查，不满足的回答留在reject/review分层，不把生成方法本身当作答案质量证据。
- **ToolACE调用—结果生命周期：** 对每行统计assistant call、tool observation、最终assistant数与ID来源。首选上游ID的一对一关联；若无ID，只能把唯一未完成调用且工具名/response name/schema均一致的候选记为“可复核的推断关联”，不能伪装成来源ID或确定真值。并行/重复同名工具、多条pending calls下按顺序配对、孤立result、重复/未知ID、调用中断、缺最终回答一律隔离，不凭数组位置强造complete cycle。核对required/type/enum参数及取值是否由此前user/system上下文支持、调用schema是否与API定义对应、response name/shape与观察内容是否自洽，并分别报告显式ID、唯一名称、顺序推断、歧义/失败的数量。
- **ToolACE模拟teacher边界：** 官方论文说明使用双层rule/model checking，但API返回由agent模拟，规则检查参数和格式而非实际执行。可确认结构、引用关系和局部一致性；只有存在独立可执行的本地reference implementation时，才对该实现覆盖的API做有限结果核验。其余结果和最终回答均标`NOT_LOCALLY_VERIFIED`，不声称真实API成功或外部事实正确。先对样本中的密码/OTP、IP、cookie/token样式字段做隔离审查；明显凭据样式内容直接mask/reject并追溯同源生成模式，不把“看起来像虚构”当安全证明。

**P2：全候选去重、污染与heldout隔离。** 在任何训练选择前，把候选与现有全curated SFT/RL池及保留评测材料比对：原文SHA/exact duplicate、规范化文本、近重复/模板族、工具schema与API组、实体/题目来源；记录命中方向、频率、处置。保留评测集的问题、参考答案、checker不得进训练。按原始prompt/模板/工具API/实体族建立组级隔离，再分train/review/heldout，不能逐row随机切分以免同模板跨集合。IFEval、GPQA、HLE继续只作评测/隔离与污染检查，GPQA/HLE任何题面和答案均不得训练；UltraIF论文宣称实验未使用benchmark信息，不是这个发布文件零重叠的证据。

**P3：独立放行候选子集，不预设能力收益。** 小样本结果先决定是否值得申请全量审计；全量只处理隔离候选，生成有逐行出处、许可、语言、teacher、constraint/call-cycle、真值状态、重复/污染与reject原因的review账本。只有来源许可明确、必要信息未丢、约束/工具协议能被审核、无不接受的敏感内容/heldout重叠、且拟用子集达到主代理另行批准的质量阈值后，才能提出单独的训练子集方案。阈值、比例和recipe需根据实测分布另定；不能从论文实验或数据规模推出YuFormer未来能力一定大幅提升。

**当前优先未解项：** UltraIF还缺原文件中的逐条checker可用性、真实语言/中文分布、teacher约束通过率和history语义核验；ToolACE还缺许可细分来源、语言分布、ID/配对歧义率、局部schema合规率、敏感字段审核及模拟结果真实性证据；两源都缺与当前训练/heldout的实际重复与污染审计。当前不建议把任一源晋升训练，也不建议重复添加已有V5 STEM大包。没有证据保证新数据会带来能力提升。

## ToolACE来源格式与独立转换设计

HF官方viewer小样本显示列为`system`字符串及`conversations`数组，turn为`{from,value}`；角色取user/assistant/tool。assistant调用以文本表示，例如`[Function Name(arg="...")]`，tool observation也是文本，常包含JSON内容。viewer列未显示上游tool-call ID。官方示例还出现IP地址、OTP和auth-cookie样式输入；即使看起来是合成占位符，也应在隔离样本上跑secret/PII模式检查并保留命中review，不应自动把输入作为安全教学数据。

新[`toolace_research.py`](../src/yuformer_sft/toolace_research.py)复用现有`yuformer_sft.data_contract.validate_record`，使用标准JSON decoder流式遍历单个顶层JSON数组，每条源对象最多2MiB；不执行源代码/工具或网络调用。只解析完全匹配的括号调用和安全literal参数（JSON或`ast.literal_eval`），工具名可含空格，参数键/重复键、未闭合字符串/括号和不支持字面值fail closed。未识别assistant调用保留成原assistant文本并标记review；Tool结果只有唯一函数名匹配时按name关联，只有单pending call时可临时按顺序关联但加`tool_result_paired_by_order_only_review`，多结果/多待处理不唯一则保留原tool内容、不伪造配对。若源无调用ID，标准schema所需ID由repo/revision/file/row/turn/call坐标确定性派生，并记录`adapter_derived_no_upstream_id`、原turn/value hash及源row SHA；这些派生ID不冒充上游ID。system定义原文保留，若raw另有`tools`/`functions`结构也原样放metadata。每行的`metadata.quality.decision`固定为`review`，`answer_verification=NOT_LOCALLY_VERIFIED`、`tool_execution=NOT_EXECUTED`；完整转换只输出候选review JSONL，不写V5/curated corpus。

候选原始数据计划路径为`data/raw/posttrain_research_20261209/raw/team_ace_toolace/6bda777c88d21e5a204703c1ee45597a8fa4f734/data.json`；转换attempt只写`data/raw/posttrain_research_20261209/review/toolace/<attempt>/`。固定源大小37,154,735 bytes/SHA见manifest，预哈希+流式解析+后哈希约111.5MB读IO；每条source row≤2MiB、JSONL输出≤2×source bytes+1MiB（约75MiB），RSS按Python对象/JSON解码放大预估<128MiB。raw加候选输出和状态约需120MB；下载器反复校验失败的总体保留额外空间仍应按≥3.5GB预留。`--output`和`--receipt`都必须位于隔离review root，且receipt须与output位于同一解析后目录；缺省receipt为同目录`<output stem>.status.json`。两条最终路径及其`.partial`在开工前必须不存在，receipt不可与output别名。data和receipt共用[`publication.py`](../src/yuformer_sft/publication.py)的持久per-destination lock协议：锁文件用O_NOFOLLOW/regular inode校验及排他flock，不能unlink；锁下拒绝已有目的路径/符号链接，优先hardlink，遇文件系统明确拒绝时在同一锁下重新检查再replace，记录data的实际发布方法。所有本项目producer必须遵循同一协议；不保证拦截绕过协议的外部writer。receipt含源/输出完整SHA、大小、行数、逐类review reason计数、当前adapter SHA、发布协议和data actualmethod及`REVIEW_CANDIDATE_NOT_RELEASED`状态，并经flush/fsync后write-once发布。receipt写入失败时命令失败、不返回完成状态；已发布JSONL及任何receipt partial保留作故障证据，不能把JSONL单独当完整转换receipt。示例：`--receipt data/raw/posttrain_research_20261209/review/toolace/toolace-review-v1.status.json`。主代理回报data测试在v30通过；**没有下载真实源或执行完整ToolACE转换**。

规范结构能核验函数名、参数类型/必填字段（若schema可取得）、ID状态、role转移和最终answer是否存在，但ToolACE论文自己明确工具response是LLM模拟的，rule checker按API定义检查参数而不实际执行。离线独立审核可检查用户/system是否支持参数取值、工具名/参数能否匹配schema、result name/shape是否一致、最终回答是否声称了observation里不存在的值；如果没有独立确定性reference implementation，仍不能证明工具结果是事实、调用在真实API成功或最终回答真实正确。模型检查/合成judge只算额外风险信号，需独立oracle/人工抽核。
