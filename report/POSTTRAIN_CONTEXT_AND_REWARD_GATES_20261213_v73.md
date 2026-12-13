# 后训练上下文、奖励与数据门禁复核 V73

2026-12-13 UTC。完整 Main CPU 回归 **968 项、54 子测试通过**，286.50 秒；387 个源码/依赖 pins，含 336 个公开仓库源码 pins，采样峰值 RSS 3,364,147,200 B，无遗留子进程。输入均为合成 CPU fixture，未读取实际训练语料或使用 GPU。[源码映射](metrics/posttrain_cpu_qualification_20261213_v73.json)和[诊断汇总](metrics/posttrain_context_reward_gates_20261213_v73.json)分别记录资格与失败范围。

## 缺失上下文必须传递到实际打包入口

旧 adapter 可能在规范化消息时丢掉图片等非文本字段；仅在 metadata 标记 review，也可能被直接调用 packer 绕过。已将非文本/外部上下文标志传递到 adapter、质量决策和实际 pack 边界，保留短提示词、drop 等其他原因，并拒绝格式损坏的审核状态。结构化工具调用必须绑定源工具定义，完整 SFT 对话重新验证；生成时合法的 user-ended prefix 仍可使用。

工具配方更新为 v5，canonical spec 与实现源码 SHA 分开绑定，原有 `ToolDefinitionsV4` 文本标记保留。首轮完整回归为 **958 PASS / 16 FAIL / 51 子测试**：scoped producer 只识别 v4，真实 materializer 测试镜像还锁着旧源码并缺少新增依赖。已更新真实消费链，保留旧 v4、伪造绑定、遗漏 registry 等拒绝测试。修复后的专项 **150/6** 已包含在完整 968/54 中，不另行相加。

这不表示旧真实数据已经重审。旧 adapter 丢失的原始字段无法从 canonical messages 恢复，需从原始 acquisition 输入重建候选，再完成 global、curation、audit 和 pack。

## 不能把候选 stdout 当成函数返回证据

发现自定义返回对象可以用 `repr` 伪造结果，有限类型检查又不能解决更根本的提前退出问题。保留的旧实现实测中，候选打印 `YF_RETURN` 后 `os._exit(0)`，没有真正返回，仍得到 **reward=1.0**。对应回归明确失败：`1.0 is None`；这是漏洞复现，不是训练故障或通过资格。

当前修复移除该 stdout 评分 wrapper：函数式代码评分在运行候选前返回 **`GRADER_BLOCKED / reward=None`**。合法 gold 也进入 review，历史 literal v1/v2 的 PASS 不可进入候选奖励选择；历史契约哈希仍可审计。数学整数和标准输入输出题保留原评分路径，真实合成 APPS/TACO gold、负控、超时及基础设施证据回归通过。

**函数式代码 RL 目前不可用。** 关闭漏洞路径不等于实现了可信判题器。受限 AST 语言仍是独立、未资格的实验，未接入任何正式数据或 grader kind。源审查已发现并继续修正其 `min`、迭代器、列表别名等语义差异，不把它计入 Main 测试数字。

该问题与公开研究讨论的提前退出奖励投机一致。[Anthropic 研究](https://www.anthropic.com/research/emergent-misalignment-reward-hacking)提供背景；[EvalPlus 执行器](https://github.com/evalplus/evalplus/blob/26d6d00bb1fd0fa37f39c99d5290da67891d1c5e/evalplus/eval/__init__.py)检查逐例返回值、进度与完成数，但不能据此宣称任意对抗 Python 的安全边界。[SandboxFusion 配置](https://github.com/bytedance/SandboxFusion/blob/469de0845cb7d665bc68044d541aa3aa28c5b30a/docs/docs/docs/reference/config.md)的示例默认无隔离；执行成功字段也不是判题结果。本项目尚未部署或资格这些服务。

## 数据来源闭包仍是启动阻塞

外层 orchestrator 会绑定整个 SFT 源码包，但部分 producer 的 status、独立 audit 和 pack 产物没有完整、可由消费者核验的处理代码来源链。新增 helper 后，旧产物不能仅因数据字节/hash/count 未变而继承新清洗策略。当前正补生产者和消费端的逐阶段绑定；这项门禁尚未关闭。

现有候选数、token 数和 pack 数均保留原版本范围，不能直接作为当前 release。六类数据 release、真实完整 subset、来源与许可、实际 1.52B 权重/完整 Trainer/八卡数值恢复、外部 online rollout 吞吐与下游能力仍待验。正式 SFT/RL 未启动。

独立 stream controller 首轮 **30 PASS / 1 FAIL**：合成 fixture 跟随 runner 的 TMPDIR，落在其严格 synthetic path scope 之外。实际数据没有被扫描，执行票据未签发；正在修复测试输入位置并重新资格，不能把该失败解释成真实语料不合格。旧父子池的约 29GB 内容读取仍为 0 B，是否应作为历史 lineage 扫描需先与新重建版本对齐。

## 运行边界

保持原始 17 GiB raw / 32 GiB effective 准入、线程与 owned-worker 限额；内存不足时停止新增测试，不降低门槛或清理预训练缓存。预训练代码、driver、lease 和八卡未改。本轮未重新轮询 PT/GPU；最新实际观测仍为 [00:46 半日复核](PRETRAIN_HALF_DAY_REVIEW_20261213T0046.md)，下次约 12:46 UTC。

可复用经验见 [P235–P238](../docs/engineering/INCIDENTS.md)：测试实际消费边界；区分配方与实现身份；先验证完成证据再给奖励；把处理代码来源闭包随产物传递，禁止给旧 PASS 补标签升级。
