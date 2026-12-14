# YuFormer 后训练与 RLVR 工程方案（2026-12-04）

当前结果见[V74](https://github.com/yuhaoyan04/YuFormer/blob/018d19ddd64cd200913f1fe2684526b237e473c2/report/POSTTRAIN_SOURCE_LINEAGE_20261213_v74.md)：Main984/56，真实重建/质量release/GPU/能力仍OPEN。以下来源、处理进度和实施叙述保留原日期范围，不表示旧任务仍在运行；当前任务状态以[维护入口](https://github.com/yuhaoyan04/YuFormer/blob/018d19ddd64cd200913f1fe2684526b237e473c2/report/POSTTRAIN_PREPARATION_STATUS_20261204.md)为准。

本文件是实施方案和当前验证范围，不是已完成正式RL的报告。1.5166B八卡pretrain仍运行；数据准备与CPU验证并行，正式SFT/RL等待真实父checkpoint及独立资格。不得把前沿实验室未披露的预算、算法或配方写成已复现。

## 公开工作能复用什么

[InstructGPT](https://arxiv.org/abs/2203.02155)公开了示范SFT、偏好奖励模型及PPO式RLHF流程；[OpenAI o1](https://openai.com/index/learning-to-reason-with-llms/)说明推理能力随RL训练计算与推理计算增长，但没有公开足以按原样重建的完整训练配方。不能推断其使用GRPO、具体卡数或特定异步队列。

[Anthropic Constitutional AI](https://www.anthropic.com/research/constitutional-ai-harmlessness-from-ai-feedback)公开原则引导的批评/修改、监督和AI反馈RL；这提供数据/奖励设计思想，不等于当前Claude完整配方。我们的第一阶段聚焦可验证STEM奖励；通用指令遵循靠SFT及保留能力评测，不能指望数学正确性奖励自动覆盖所有能力。

[DeepSeek-R1](https://arxiv.org/abs/2501.12948)和[DAPO](https://arxiv.org/abs/2503.14476)提供更可实施的公开推理RL参照。DAPO的非对称裁剪、动态采样、token级目标和长度处理需要分别验证；用其中几个机制不能称为严格复现其32B结果。

## 框架与版本裁定

早期候选verl v0.9.1/SGLang v0.5.20经源码复核尚不构成可用组合。锁定verl commit的pyproject实际要求Torch2.11/cu130与SGLang0.5.12，和此前Torch2.13/SGLang0.5.20记录不符；`rl/backend.lock.json`已标BLOCKED并保留旧记录。宿主驱动R535，候选环境尚未通过，禁止照抄任一版本直接点火。先核对真实wheel CUDA/驱动兼容、CUDAcontext隔离、通信和编译，再形成新的合格锁，不原地安装进pretrain环境。

当前[verl fully_async说明](https://verl.readthedocs.io/en/latest/advance/fully_async.html)指出旧异步实现在verl-recipe、基于v0.9.1/V0；最新[V1 async trainer](https://verl.readthedocs.io/en/latest/advance/v1_async_trainer.html)包含colocate_async/separate_async，但latest文档能力不能自动归属于旧pin。使用V1需独立选定实际实现commit并重新资格，不能混用配置。

YuFormer包含QK norm、部分RoPE、门控SWA与稀疏全局层，不能伪装成标准Llama加载到推理引擎。必须验证native权重导出、tied embedding、QGKV布局、位置/窗口和EOS；同一prompt逐token logits及采样logprob与训练后端对拍。否则即使reward能涨也不能准入。

为避免等待GPU时只写空配置，已在项目内实现GRPO/DAPO风格目标、带版本约束的有界group queue、原生YuFormer KV缓存解码与实际tiny YuFormer GRPO闭环。它们用于数值与协议验证，不替代verl/SGLang完整集成或工业GPU吞吐资格。

## 数据与学习顺序

SFT覆盖通用指令/约束、多轮、中文、短推理、数学、代码和科学。先审计候选与同题分组，再以最终tokenizer统计监督tokens与长度，按任务/语言/长度配额构造小规模pilot。目标是可扩展到百万级候选池；最终保留量、训练token量和epoch依据清洗结果及pilot决定，不先承诺固定百万条都合格。

先做短回答与中等推理SFT，再引入完整长推理；8K/16K/32K分别验证，长样本不静默截断。SFT按完整对话pack，assistant-only targets，跨对话attention隔离、position reset，显式且仅一次causal shift。有效监督token归一化跨microbatch和rank一致，不能把每microbatch平均再平均。推荐pilot扫描LR1e-5/2e-5/5e-5，warmup与预算先冻结；这些是待测候选，不是正式配方。

RL从SFT checkpoint出发，先用DAPO-Math-17k的prompt/ground_truth做数字答案RLVR，再扩展Codeforces题目及测试。参考答案、editorial、checker和测试留在grader侧，不拼进模型prompt。整数检查器不能冒充完整数学等价判定；代码奖励须在隔离执行环境验证。上游`correctness`只记录为上游证据，不写本地已验证。

候选集按first-user规范哈希绑定同题族，跨不同system/回答/后续轮共享split。所有上游test默认heldout；再做跨源全局exact/near去重、benchmark污染检查和SFT/RL题目隔离。源内PASS不等于混合后无泄漏。未知许可来源先review，保留GPL/CC等逐源信息，不把混合数据重标Apache。

## 第一版算法

- GRPO基线：每步64个prompt，每题G=8；采样temperature1、top-p1，优先保证behavior/train概率口径一致。先限制输出4096，初始长度目标约1024，再逐级扩展8192。回答长度是测量结果，不能假定每条都达到max_new_tokens。
- 每题完整8回答才进入分组；reward有限，组内标准差过小则不更新。动态补采样设上限并报告全对/全错率，拒绝无限补题或空batch做optimizer step。
- 初始每batch一个策略更新、明确token_mean与sequence_mean的差别。非对称clip可试0.2/0.28；KL参考策略固定为SFT checkpoint，beta从0/0.001对照。均为待pilot验证候选，未宣称可跨规模迁移。
- 截断/EOS/timeout分开：生成预算耗尽不得伪装完成；grader基础设施失败记infra_error而非错误答案。长度惩罚需验证不会奖励过早EOS或压掉正确长推理。
- heldout准确率/pass@k与训练reward同时观察，监控熵、KL、ratio尾部、clip率、零方差组、长度及拒答/语言漂移。避免只看奖励平均值或只增加思考tokens。

## 在线与异步的边界

严格online基线使用policy_lag=0。所有rollout worker在新权重SHA/version加载成功后ACK；同一回答和同一group只使用一个不可变版本。Actor完成更新、形成完整新快照、所有worker确认后才激活新版本；旧的排队/在途group丢弃并计数。仅设置一个Python版本号或把HTTP请求发出不算完成权重同步。

Actor训练与verifier/预取仍可流水并行，但零lag在版本切换处有屏障，会牺牲部分利用率。完全异步同时训练和生成通常引入策略滞后；不能承诺既无限异步又严格同一当前策略。第二阶段可试max_lag=1，必须保留behavior logprobs与完整version，使用经过对拍的IS/拒绝采样校正，并报告有效样本量和策略滞后。我们的队列目前只有版本边界，尚未实现完整异步IS训练资格。

[verl rollout correction](https://verl.readthedocs.io/en/latest/algo/rollout_corr.html)同时考虑训练/推理实现差异、时间滞后和历史轨迹。相同权重也可能因精度/kernel产生概率偏差；先验证同权重logprob，再测异步速度，不把ratio漂移全归因于staleness。

所有queue按group和总token双预算约束，不能只按请求个数计。当前原型具备group上限、response长度/总outstanding token预算、每版本ID上限、消费ACK与optimizer事务边界；RSS闭环、服务timeout/重试、幂等grader、worker故障与进度持久化仍是生产准入项目。不能将内存队列称为可靠持久化消息系统。

## rollout效率

已实现的原生cached policy分块prefill，避免完整S×S mask；全局层保存完整KV，SWA层只保留window历史。对GQA/QKnorm/部分RoPE/门控窗口与full-prefix logits进行CPU对拍；特别检查非方形decode使用绝对位置mask，避免is_causal错误对齐首key。权重变化拒绝复用旧KVcache。

正式backend应提供continuous batching、长度bucket、prefix共享、paged KV及异步grader；1.52B先测TP1多副本，避免不必要TP通信。缓存原型尚没有paged allocator/跨请求prefix共享，也未测H800生成TPS，不用CPU小模型时间外推大模型速度。每次更新使旧策略prefix缓存失效。

## 八卡与预算：只给可核算的pilot

全部GPU目前用于pretrain。之后同机比较：8卡colocated、4actor+4rollout、2actor+6rollout。较小模型可能生成瓶颈更明显，2+6只是候选；按实际生成/训练等待与显存选择，不按卡数直觉定案。参考策略可做独立worker或按框架可验证offload方案，不能和actor当前参数混淆。

SFT先以20–100M有效监督tokens做小pilot；完整数据规模按质量和下游收益裁定。有效监督tokens与实际前向tokens分别计数，不能用pretrain48k/卡直接估计SFT标签吞吐。

RL例：64prompts×8responses×平均1024输出=524288生成tokens/update。若测得全机生成吞吐为2k/5k/10k tokens/s，1000updates仅生成分别约3.03/1.21/0.61天；还须加actor前反传、ref logprob、grader、权重同步、保存和评测。此为算术情景，不是实际性能预测。8卡×3天=576GPU小时的pilot预算示例；完整7–14天=1344–2688GPU小时只是规划范围，尚未分配或启动。

先实测至少100个完整更新，记录p10/p50/p95时延、有效response tokens/s、end-to-end updates/hour、权重同步时间及失败率，才能估算工期；不借用o1/Claude未公开算力数字。

## 准入与恢复

SFT：模板/掩码/打包对拍，实际base权重身份，单卡/八卡梯度一致性，有限性与持续显存，保存加载及SIGKILL后下一批/下一步一致；短/长能力回归。RL额外验证reward对抗、behavior/train logprobs、EOS/截断、组数守恒、异步版本/权重ACK、mid-generation更新、worker/grader故障、队列重放与checkpoint。

恢复至少覆盖actor/optimizer/scheduler/AMP状态、所有rank RNG、prompt cursor、policy version、reference identity、grader版本、采样参数、队列中已接受/已消耗的rollout IDs。只恢复模型权重不是同一次RL续训。

当前在线CPU参考checkpoint已覆盖actor/Adam、冻结reference、Torch/Python/NumPy及各worker采样RNG、prompt游标、版本与生成/更新计数。周期保存只允许队列静止且generation credit为0、全部worker完成SHA ACK的边界。固定LR配置、模型/RoPE语义、reward函数代码/可序列化闭包、prompt全集和实现源码均冻结并校验，恢复失败后引擎禁止继续运行。它明确拒绝冒充GPU/分布式恢复；生产训练必须使用单独合格的native分片保存路径。

持久恢复v2真实实验通过：actor/optimizer/reference/采样与所有RNG精确恢复，控制下一组样本和下一更新参数差0；周期保存于更新2/4。对自有CPU子进程实际两次SIGKILL：state已fsync但无完成marker时拒绝加载，完整marker后恢复并实际继续至版本6。该实验没有杀生产pretrain进程。只覆盖固定LR、严格lag0、无在途任务的CPU协议；异步调度整体不保证逐位相同，GPU/native分片和队列在途重放仍未合格。

正式训练、GPU吞吐、完整代码grader、native到高效推理adapter和长任务评测尚未完成；新故障写入统一案例库，修复后用同一身份重测，不通过降低门槛签发PASS。

## 实际在线CPU闭环与吞吐反例（11UTC）

`online_training.py`已真正连接两个独立native-KV rollout worker、完整64-token分布自回归、每题G8、每次更新2组、行为logprob对拍、frozen reference KL与实际AdamW。每个worker独立采样generator；加载新权重等候其线程采样结束，核对完整权重SHA并ACK，全部完成后激活新版本。更新事务一次领取完整batch，梯度按全部回答目标token统一归一化；verifier失败不产生optimizer step。

旧strict-lag0预取在60次更新中丢弃292组旧样本，修为每版本generation credit和原子batch事务后，60次更新过期组0、两个worker确认版本60、总时长3.029秒。该时间仅为21696参数CPU协议实验，不能外推1.52B GPU吞吐。16道合成训练题准确率25%→18.75%，仍近随机；另一个固定提示正对照奖励类别概率.240243→.638636，只证明可学习优化/同步机制，不能声称自然语言或数学能力提升。

当前生成worker彼此并发，actor更新与版本切换有严格屏障；尚不具备跨GPU actor/rollout重叠、max_lag>0 IS/ESS资格、paged KV或GPU生产持久恢复。上述CPU静止边界恢复不能替代原生分片与在途queue重放。当前源码v4重新运行60更新，过期组0，worker版本60；多任务准确率25%→25%，仍近随机；正对照奖励类别概率.240243→.648941。两实验与其他CPU任务并行时分别14.275/13.976秒，不能与历史版本3.029秒直接解释为吞吐回退。TACO25443条训练题与1000条test均已下载，gold/负对照校准持续运行；test只作污染参考，校准未完不计入RL可训练release。


## 2026-12-05 实际进展校准

TACO及APPS/MBPP局部gold/负对照校准、重复奖励定义重建和V3完整候选契约审计已完成；TACO原始25443事件对应24835唯一对话，440组按规则隔离，最终3122candidate；全V3选中RL19150训练、143验证、226测试。这是数据契约，不是正式可训练release。全池词面/语义/组件split和最终任务/语言/监督token配方还需独立完成，旧pack不可复用。

新[持久任务与actor事务](DURABLE_DELIVERY_20261205.md)已通过真实CPU强杀控制：6次自有子进程SIGKILL、两种actor边界与不中断控制参数/Adam精确一致；主CPU184项通过。该能力还未完全接入长期online producer，不能把参考driver当完整异步服务。GPU高效推理adapter、分片权重传输/保存、跨设备故障及非零lag校正仍未合格；原backend锁继续BLOCKED。

新增[持续CPU runner](DURABLE_ONLINE_20261205.md)实际8更新、普通重启及4次自有子进程强杀通过，参数/Adam/计数精确一致；13项专项独立检查通过。task seed实际持久，原worker Generator不使用。本轮未触发零方差，定向补采样及verifier infra失败控制继续；长期RPC/GPU/非零lag与负载资格仍未完成。


## 2026-12-05 当前实现身份

当前主套件231项通过（含47项新科学源控制）；持续runner21项专项及prefill policy14项独立统计。P042已修复为显式sampling_seed20261205，容器身份仅隔离task IDs；当前开启prefill复用8更新、普通重启、不同无关RNG容器fresh对照、4次CPU强杀，以及关闭路径4更新/11零方差/2次强杀/预算与verifier预期不step控制通过。旧13/15项和旧版次数不累加。详见[当前runner](DURABLE_ONLINE_20261205.md)。

科学源252/252唯一资产已校验，完整1600812行正在CPU适配/过滤/ledger处理，reference匹配不证明科学正确；独立review配置已绑定已知内容风险raw行。GPQA/HLE官方访问仍403，等待用户本人接受各自条件后获取，只作为去污染/评测。当前没有新global混合/data release，正式GPU后训练仍等待完整pretrain链与实际资格。
