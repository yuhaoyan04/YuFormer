# RL 系统审查（2026-12-09）

## 当前资格边界

当前闭环已经有原生 KV CPU rollout、完整 group、strict lag0、全 worker 精确权重 SHA ACK、动作 token 归一化、原生 actor 的双 CPU rank/DCP 对照，以及 durable journal 的真实 CPU 强杀恢复。既有记录支持这些具体协议结论；不支持 1.52B 能力提升、GPU 吞吐、长期在线服务或 agentic 任务效果。正式 GPU RL 仍未启动。verl/SGLang 的现有锁与机器 Torch/CUDA/驱动组合不兼容；本审查没有安装依赖、修改环境或尝试绕过该阻塞。

独立的 C0 paired 能力协议由主代理维护，见 [`POSTTRAIN_CAPABILITY_PROTOCOL_20261209.md`](../../eval/docs/POSTTRAIN_CAPABILITY_PROTOCOL_20261209.md)。协议和效应量定义是待执行的测量契约，不是已达到的阈值或模型成绩。

## 代码审查和改进

### 零方差过滤参数必须有限

`audit_rollouts` 原来只检查 `variance_epsilon < 0`。NaN 会绕过该检查，使 `variance <= epsilon` 对零方差组恒为 false；审计因而把全相同 reward 的完整组标为可训练。这与 `grouped_advantages` 的 fail-closed 行为不一致。现在入口要求 epsilon 是有限、非负的非布尔数；group size 和最大长度也要求真实整数。完整训练样本的动作长度至少为 1，避免把空响应当有效 rollout。

`grouped_advantages` 会把输入转换到 float32。有限 float64 reward 可在转换时溢出成 infinity，继续算标准差/归一化会产生非有限 advantage。现在每个关键中间量都在返回前检查有限性，越界样本明确失败，不进入 optimizer。

### 生成 KV 预留按实际预算分配

缓存 decoder 的 global attention KV 原先按模型最大上下文长度一次分配，即使短 rollout 只用几百个 token。`generate` 现在把 `prompt_len + max_new_tokens` 传给 prefill；full-attention KV 按该上限分配，window attention 仍保留原有窗口缓存策略。直接调用 `prefill` 的默认容量仍是模型上下文上限，现有调用含义不变。分配长度仍需在目标 GPU backend 上测量，且未验证真实 1.52B 峰值显存或吞吐。

## 数学与协议复核

- GRPO 使用完整连续 prompt group 的组内均值和 population standard deviation；零方差组被过滤。异步训练器会放弃整个零方差组并补采样，不会用其零 advantage 改写其余样本的 token 分母。
- PPO/DAPO 型 clipped surrogate 采用 `min(ratio*A, clipped_ratio*A)`，正负 advantage 均遵循正确的保守下界；低、高裁剪范围允许非对称设置。
- token-mean 目标在 update 中按每组动作 token 数加权，等价于把本次完整 optimizer update 内所有有效动作 token 放进一个全局分母。native actor 另有 DDP mean 与关闭梯度除法的 FSDP sum 分母控制。二者均不能外推为 GPU collective 已验证。
- KL 使用 `exp(log_ref-log_new) - (log_ref-log_new) - 1`，其在新策略样本下估计 `KL(new || ref)`。KL 的采样口径依赖生成分布为完整 softmax、temperature 1；top-k/top-p 或其它变换不能直接复用已有行为概率。
- 已有队列严格 lag0 版本 fence 和 checkpoint/DCP ACK 边界；新缓存容量变更不更改采样策略或 checkpoint 身份。未来如果容量/采样开关影响状态字节布局或行为，必须加入新运行契约并做恢复拒绝反例。

## 采样、verifier 与数据质量边界

整数 verifier 只支持受限最终答案格式；代码 verifier 只对冻结的 stdio 或 literal-call 测试返回通过，sandbox setup 失败保持 infra 状态，不伪装成错误答案。两类代码 grader 都用单调时钟建立总 deadline，每个 case 的 sandbox timeout 是单 case 上限与剩余总预算的较小值。底层 `run_python` timeout 合同是有限正数且不超过 15 秒；正的亚秒剩余预算也传给 sandbox。总 deadline 已过时不启动下一 case；sandbox 返回后若已到 deadline，也返回 infra/`reward=None`，当前 case 不记作答错。此前 literal-call 最多 256 个 case 可仅受单测超时约束，现有总墙钟限制。grader 接收的 wall/total 参数要求有限、非布尔实数且在声明范围内。`validate_stdio_tests` 能拒绝数量不足、重复输入及明显常量输出的测试集，但不能证明题目正确性、测试覆盖率、隐藏测试代表性或来源许可。代码源适配器的精确 provenance、测试变体和 split 风险仍由其独立审计约束；新增样本源需要先由主代理确认官方可用来源和许可，并建立 benchmark/污染隔离。GPQA/HLE 仍仅用于隔离评测，不能作为 RL 训练样本。

当前 toy binary reward 和 synthetic prompt 只测试协议是否能学习/恢复。奖励组通过零方差过滤意味着存在组内可区分结果，不代表答案正确、题目难度合适或领域覆盖充分。后续真实数据采样应按固定 source/revision 与完整题目 family 去重，记录可评分率、每组 reward 方差、全零/全一组比例、截断率、verifier infra 率和各来源目标 token 量；只保留训练策略所需的任务，不把 verifier 故障计作负奖励。

## 面向 agentic rollout 的接口增量

当前 `Rollout` 是单段 token 响应加一个 terminal reward。它不表示 assistant/tool 多轮状态，也不记录工具调用、工具结果或 observation/action 对齐。因此当前代码不是 agentic runner。后续 API 应先定义不可变的 episode/task contract，再扩展 rollout 为有序 turn 事件：每个模型动作带 token span、行为 logprob 和 action mask；工具执行事件绑定工具名、版本、输入/输出摘要与受限执行状态；verifier 事件绑定 episode 末态及独立 infra 状态。每个 episode 仍以完整 group、同一 prompt/环境版本/策略 SHA 交付，并把所有轮次的有效策略动作 token 用同一个 update 分母归一化。

checkpoint/journal 应覆盖环境与工具实现身份、任务状态游标、每个 worker 的采样 RNG、工具调用幂等键和已提交观察；工具副作用需要可重放或有明确外部事务边界。能力测量则报告任务成功率/部分完成率、工具错误/超时、预算消耗与长度，并与未训练/SFT 对照 paired。实施前需把这个 schema 与主代理的 C0 能力协议统一，先做无副作用 toy state machine 和故障恢复资格，再由资源交接决定真实环境；本次没有实现 agentic runtime 或声称其效果。

## 测试与未解决项

新增定向用例覆盖 NaN/Inf/bool 方差阈值、空动作长度、float64→float32 reward 溢出、literal-call 亚秒剩余 timeout/越期/infra 结果、非可信 candidate 不执行，以及 KV 缩容后同 seed 逐 token与完整前向采样/logprob 对拍、EOS、版本和越界。遵循当前资源门禁，本代理没有运行 pytest、rollout 或多 rank 实验；这些用例均待主代理拿到资源票后执行。修改文件只做轻量语法编译。由于运行闭包对 `rl/src` 做整体 source pin，本次改动会改变现有 RL runtime source SHA；已有 CPU 回执保留原历史范围，不能直接当作这个新闭包的资格，必须重新执行必要的当前源资格后才能扩大声明。

仍需实测：完整 RL 定向测试与当前全量源闭包资格、GPU KV 峰值与吞吐、1.52B actor/reference 权重交接、FSDP2/NCCL 归约与 projection recompute、GPU 异步 checkpoint 强杀恢复、非零 lag 校正、verifier/adversarial tests 的端到端成本，以及按 C0 定义的 paired 能力结果。工业栈的替代路线应在独立、锁文件完整的环境中复核官方版本兼容矩阵，经过 future resource handoff 后再安装；本审查没有确认可用组合。
