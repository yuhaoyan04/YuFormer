# 后训练能力对照与发布协议草案

用户要求后训练改善指令遵循、逻辑/STEM 推理和 agentic 能力。目标由真实模型对照判断；数据量、代码检查、合成 reward 上升、格式通过或 CPU 恢复通过不能代替能力增益。当前没有完成 1.5166B 的正式 SFT/RL，也没有这些阶段的能力分数。

机器可读草案：`eval/configs/posttrain_capability_protocol_20261209_v1.json`。数据 revision、完整 checkpoint 与资源交接、中文指令集、最小实际效应阈值尚未冻结，状态必须为 BLOCKED。不得把该草案接入活跃 PT/context coordinator，或当作已有生产门禁。

## 公平的三段对照

C0 是实际完整 4K WSD→16K→64K 并通过原阶段门禁后的 PT checkpoint；中间 4K/24-step checkpoint 只能单独标作诊断基线。C1 是来源可追溯的 SFT checkpoint，分别记录短、长 SFT 阶段。C2 是从同一 C1 初始化的 RL checkpoint。分别报告 C1−C0、C2−C1、C2−C0；只改善相对 C0 不证明 RL 带来额外收益。

每个对照使用相同不可变测试 ID、prompt/chat template、工具描述、输出与调用预算、解码参数、seed 列表及 evaluator revision。显式保存 thinking/direct 模式，不能给候选更多采样、推理 token 或工具调用再称训练收益。base 的 continuation 评测与 chat 指令评测分别定义，不能混在一个表中。当前训练所用 special token 与 chat 模板必须绑定。

## 任务与计分

| 能力 | 首批候选评测 | 关键约束 |
|---|---|---|
| 指令遵循 | IFEval strict prompt / strict instruction；独立中文指令集 | 规则严格计分为主；中文数据与规则另行冻结，不用中文 BPB 代替遵循 |
| 数学/推理 | 独立数学测试及 GSM8K/MATH-500 候选 | 答案提取、单位、等价策略冻结；格式错、答案错、截断分开统计 |
| 代码 | EvalPlus HumanEval+/MBPP+ 候选 | 隔离执行、相同 sandbox/依赖/时限；基础设施失败不记成模型答错或零奖励 |
| 工具/agentic | BFCL 固定离线 single/multi-turn 子集；独立可执行状态任务 | JSON/AST 合法性、调用正确性和最终环境任务成功分别报告；离线子集不冒称完整 BFCL-V4 |
| 短/长能力保留 | 原冻结 core、RULER/长文 BPB/RepoQA 相关对照 | 完整长阶段规则继续有效；新后训练退化效应阈值需预注册，不挪用 smoke 的 PASS |

候选 benchmark 还要核对实际许可、immutable revision、去污染范围和 evaluator 自检；表格不是已完成下载或已签发资格的声明。GPQA/HLE 只可作隔离参考/评测，不能转入训练；科学难题分数不能单独代表 1.52B 模型的全部推理能力。

IFEval 的严格遵循定义见 [Google 官方实现](https://github.com/google-research/google-research/tree/master/instruction_following_eval)。代码评测参考 [EvalPlus 官方实现](https://github.com/evalplus/evalplus)。BFCL 的工具调用、多轮和 agentic 维度见 [Berkeley 官方说明](https://gorilla.cs.berkeley.edu/leaderboard.html)。这些是候选主来源，实际执行须 pin 具体 commit，不能用浮动 master/网页分数作为本项目结果。

## 数据隔离与统计

先区分训练、调参/选择用 dev、一次性封存 test。审核 RL task family 与 SFT 题族的重复，保留原始参考及 teacher 分歧；同题改写、不同答案版本和 benchmark 风格替换不能绕过隔离。污染报告说明 exact/near/semantic 各自覆盖范围；未证明语义去污染时明确保留，不宣称零污染。公布全部集及剔除命中后的敏感性结果。

逐样本保存输出、分数、finish reason、失败类型、模型/数据/工具/规则身份与实际 token/调用成本。配对比较按原题/题族聚类，不把同一题的多个 rollout 当成独立样本。使用固定 seed 的 paired bootstrap 或适合二元任务的配对分析，给出 95% CI、绝对百分点和样本量。pass@1、pass@k、best-of-N 分开；训练 verifier 与独立 evaluator 不能只用自测互相签发 PASS。

“大幅提升”的最小实际效应阈值目前没有批准。先用 C0 与独立 dev 校准难度、方差及可检出效应，再在查看候选封存 test 结果前冻结 primary endpoints、阈值、样本/rollout 数、停止规则、多重比较与退化容忍。不能看到成绩后挑领域、改门槛、加样本到显著，或只凭 CI 排除零就称大幅提升。

agentic 独立记录成功 episode 比率、正确状态变更、无效/重复调用、参数错误、无关工具调用、最大步数终止、工具异常、延迟与实际成本。环境应隔离且可重置；外部发送/付费/破坏性动作不得从 benchmark 中自动执行。只跑离线工具子集时，网络检索、长时记忆、真实外部任务能力保持未测。

## 运行与发布

先完成数据/源码/数值/恢复门禁，再在独立资源交接后跑完整模型 GPU canary 和实际能力评测。预训练 GPU 当前独占；后台代码/数据准备不等于可以抢卡。新 CPU 重工作继续原内存与并发门槛。候选不合格时保留结果，区别模型失败、数据/规则错误、基础设施错误和统计不确定；按证据修复并给新身份，不修改已发布旧分数或训练数据来追 test。

最终发布至少包含完整 checkpoint/source/config/data 身份、实际训练与 rollout 成本、全部预注册主指标和退化、配对 CI、污染范围、实际 wall time/GPU memory/failure rate、真实断点恢复证据。未执行 GPU 或完整 test 时返回 BLOCKED/NOT_MEASURED；不得由规则文件存在直接签发能力 PASS。
