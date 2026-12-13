# V70：问题样本隔离消费链与 GPU 交接入口

当前 Main 完整 CPU 回归 **914 项、54 个子检查通过**，279.70 秒；370 个源码与依赖 pins 稳定，无遗留子进程，采样任务树峰值 3,332,472,832 bytes。其中仓库运行代码与测试的公开映射为 323 项。[完整机器记录](metrics/posttrain_cpu_qualification_20261212_v70.json)与[独立诊断范围及失败记录](metrics/posttrain_sourcebyte_and_entry_diagnostics_20261212_v70.json)分别维护。独立实验和 Main 有重叠，不能相加。

正式 SFT/RL 尚未开始。实际数据六类 release、1.52B/GPU 完整构造与恢复、在线 rollout 吞吐、最终能力仍待验；本次没有读取实际 PT checkpoint 或训练 RNG，也没有提前占用八卡。PT 继续按半日时段复核。

## SFT：从审阅注释到真实打包和训练入口

新增 schema 2 的 `source_byte_v1` review blocker，保留旧 schema 1。canonical sample ID 本身是 lineage digest；registry selector 使用 `SHA256(sample_id UTF-8)`，两者不能混用。curated JSONL 的文件 SHA、文件内字节定位与 upstream `source_asset_sha256` 分开保存；完整 messages digest 和逐条 root concern evidence 也分别绑定。该 registry 只表达 review/exclude 注释，不签发语义质量或训练 release。

新 scoped producer 保留父池 split、独立 shuffle 顺序和 source/revision/use/asset 白名单，要求已绑定父级 audit、全局 reservation/family 证据。它消费精确问题记录后只产生 candidate，并记录排除数量。工具 schema 通过已锁定 helper 的受限 AST 提取 Recipe V4，配方 SHA 和实现 SHA 分开验证；普通消息计数保留，受工具上下文变更影响的计数交给真实 packer 重新计算。

源 scope 声明隔离绑定时，遗漏 registry 参数或四个外部 pins 会被拒绝。materializer 同样要求源 recipe 与实际 CLI registry 一致，不能换成另一份旧清单或丢掉参数后继续。真正没有绑定的旧 status 保持兼容。无 registry 的新 producer 不输出全空占位字段。

独立实验包括 registry/release verifier 33 项、实际 packer 7 项、scoped producer 27 项，以及真实序列化 Tokenizers → CLI → curated reader → packer 8 项。合入 Main 后重新执行了完整回归，覆盖旧 loader 的实际 labels、EOS=0、cursor 恢复和阻断记录复查。默认脚本还检查了清除外部 PYTHONPATH 后的独立 CLI 导入。

V68 的 14 条完整消息审阅仍只是偏样本校准：8 correct、3 incorrect、3 unverifiable，root 不是专家 gold，不能据此估计全池错误率。独立 driver 的 9 项合成检查通过后，fresh root 精确票据下完成三条已知 concern 的实际 schema 2 review blocker 注释，共读取 31,408 bytes 的私有输入，GPU 未使用。该清单尚未用于生成筛选语料，也不签发六类 release。准备过程曾因 inherited pin 使用 basename 而非完整路径被拒绝，随后在新副本修正唯一匹配规则、使用新票据重试；旧读票不复用。所有实际原文、ID、locator、计划、QA 与状态禁止进入 Git/CAS。

## RL：真实配置构建与资源交接

新增 tiny GPU diagnostic 入口。它要求冻结 4K→16K→64K 训练和实际 capability 链完成、controller PID/start ticks 对应进程已退出、已记录退出码为零，以及八卡资源策略和空闲状态满足条件。入口获取现有 ContextPipeline RunLease 后再次完整核验 handoff identity、输出目录和 GPU roster，并持有租约覆盖 tokenizer 生成、dispatch、结果检查和清理。

真实 source attestation → fresh origin → origin publication → typed factory → config seal 的 CPU 测试覆盖 1/2/8 rank 配置对象、显式 float32、typed loader owner、一步/tiny 约束、修改参数后 seal 失效、resume/weight-only 拒绝。另有真实临时目录 RunLease 和 mock dispatch 的生命周期测试。Main 使用正常包导入及从项目位置派生的根目录，测试恢复它们改动的模块缓存。

该 GPU canary 使用合成固定回答和 toy reward，计划运行真实 RLActionTrainer 的一次 `train_step`。**实际 `config.build()`/GPU 执行尚未进行**；它不覆盖完整 `Trainer.train()`、真实在线 sampler、DCP save/restore、CUDA ACK 或 rollout 性能。正式 production approval 和 parent verifier allowlist 继续关闭。实际 1.52B 的 model-only 起点仍需要独立 parent 验证与资源资格。

## 长阶段只读诊断

新增[可复用公开快照](../ops/posttrain_snapshots/20261212_stage_native_v70/README.md)及其[独立资格](../ops/posttrain_snapshots/20261212_stage_native_v70/QUALIFICATION.json)：**31 项、9 子检查通过**。它包含真实合成 stage/run/attempt → metadata → 有界 worker CLI 的 19 项检查，以及 metadata-only ticket builder 的 12 项检查。测试只生成小型 CPU DCP 和本地 RNG 描述夹具；最终发布清除 stage collector 的一处尾部空格并同步其硬编码源码 pin，随后对新的确切字节重跑 31/9；其他核心实现保持原字节。

控制项是六个计数器、164 个 Adam step、164 个 LR 和一份包含八个 rank 描述的 RNG payload，共 335 项。RNG 序列化向量的合法长度变化不再被误报为模型结构变化；模型及 Adam moment 的 dtype/shape 仍严格匹配。827-FQN 合成 topology 曾超过旧 VM 节点预算，按测得的操作/节点数修正有界预算后通过；128 MiB AS、输入和其他结构上限保留。

builder、collector 和 worker 必须由 fresh root authority 分别预留并合计读取预算。builder 只输出 `NOT_EXECUTED_TICKET_CANDIDATE`，不会自行授权后续执行。当前实际 stage/attempt 归属、全模型与 Adam moment 的逐张量 finite、RNG engine restore 和实际 capability admission 仍 OPEN；4K 资格不能替代长阶段资格。诊断工具自身拒绝输入也不等于训练已失败。

## 本轮发现与修复

- 真实兼容回归：schema 2 校验把旧 registry 共享的 `source_output_sha256` 当成新字段，29 项实验出现 2 FAIL/1 ERROR。修复新旧字段集合后，新增新版 release 正例和重哈希 roster、错误外部 pin 负例，33 项通过。
- 真实入口错误：GPU factory dependencies 使用 bare module 字符串，实际 identity API 要求 `module:attribute`，5 项在配置构建前全部失败。修正为真实 callable selectors，实际配置链通过。
- 源码审查发现 scope/CLI 绑定可遗漏、租约获取前后 handoff 存在窗口，以及 observer 使用不存在的 V3 summary 字段。均在新副本修正，并由真实合成 CLI/生命周期测试验证。
- metadata builder 混用 raw authority 与 normalized 字典键，首轮 8 PASS/4 FAIL；同时修复 pre-read 失败时的目录 FD 释放，12 项通过。
- 夹具和控制器计数错误单独保留：无效 helper 文本未到预期 SHA 边界、只读 FD 上截断、buffered tempfile 未 flush、Main focused 预计 80 项但实际 79 项均通过。旧失败回执不改写，完整 Main 的 914/54 使用新的独立执行结果。

可复用做法是：先验证实际 reader/packer/factory 的完整消费路径；用独立数值或真实序列化输入检查边界；区分候选、运行机制和数据/能力资格；改动冻结字节后重新测试；将 actual 私有证据与可公开代码/合成夹具分开保留。异常记录见[案例库](../docs/engineering/INCIDENTS.md)。

发布审计另发现上述尾部空格；第一次清理后的 31 项复测为 30 PASS/1 FAIL，因为 collector 正确拒绝了未同步的 V3 source pin。同步后新 attempt31/9通过。发布审计与旧失败均保留，不能把变更前的 SHA 资格继承给新字节。
