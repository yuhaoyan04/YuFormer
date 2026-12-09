# 后训练并行迭代：候选改动与资格边界

2026-12-09，用户授权 3 个 Luna 代理并行推进数据、SFT 与 RL，主代理负责交叉审查、资源协调、当前源码资格及最终发布。本文记录本轮准备状态，不签发生产 PASS。

## 最新实际验证增量（06:25:55UTC）

v31已实际完成，controller与外层exec79899均exit0、自有owner退出。完整当前SFT/RL **418项＋3subtests通过89.61s**；small data/AST/publication另31项有部分重叠，不相加。真实workspace发布与Rust EOS窄桥各exit0。fresh native与research durable各8次更新/4次SIGKILL，zero/infra另2次；driver21控制另列；prefill为5case CPU测量，不是GPU速度资格。

真实双rank×2micro目标计数[[12,9],[6,3]]、global30，preclip梯度最大差1.1920928955078125e-7、全局CE差2.9802322387695312e-8、AdamW参数差2.3355823941528797e-8，native DCP恢复下一更新差0。实际warmup LR5e-5/clip.25，证据见sft-native-distributed-cpu-20261209-v4.json。显式Gloo/SUM harness不执行Trainer.train_step，未签GPU/FSDP2/NCCL资格。

原v28 hardlink EPERM、v29 collection缺导入、v30 actual391pass/26fail各保留原source/log/exit，不改为成功。P068–P072仅在对应真实FS、导入和CPU机制范围闭合。P018训练质量回升根因、P019逐文档CI/公开最终能力仍OPEN。

## 数据

原 V5 仍为 SFT train 1,597,636 条、2,169,058,854 assistant targets，RL train 17,571 条；三套约 250M target pilot 的六个 phase 具有原来源审计。新增数据不直接混入 V5，也不改变活跃 PT 数据。

新增研究候选是 ToolACE（37,154,735 bytes）与 UltraIF（503,664,171 bytes）。已研究官方许可/teacher/模拟结果范围并 pin repo commit、文件 bytes/SHA；manifest 包括 provenance README 的总预算为 541,000,000 bytes。**本轮4/4文件已下载并核验540,821,282 bytes；ToolACE11,300条已转成review，仍未训练准入**。UltraIF 名字中的 175k 不是实际 181,147 条的精确计数。

ToolACE 原始数据是 system 与 from/value turns，调用和模拟结果主要为文本，样例没有明确 call ID。隔离适配器保留来源哈希/turn 映射、明确标记派生 ID、留存歧义结果，全部输出 review；上游双层检查不证明真实 API 执行或答案真值。字面参数解析不执行候选代码。嵌套括号解析已修复并在当前测试实际通过；真实全量转换仍有4,300条调用未解析告警，前1,000条样本942结构有效、624完整工具回合，58缺call ID、132未答调用。全部review，不能称合格agentic训练集。

新增样本审核器只统计有限样本的可观察结构、元数据和弱词面信号；它不能证明中文约束遵循、科学正确或零污染。GPQA/HLE/IFEval 保持隔离参考或评测用途，不进入新增训练数据。

## SFT

候选修复补齐 tokenizer/model EOS=0、特殊 token atomic/unique 与 packed loss chunks/backend 前置检查。已有非零 EOS 且同步重绑 manifest tokenizer SHA 的反例，防止仅凭自洽元数据误过。

双 CPU rank harness 增强为 2 rank×2 microbatch、实际目标数不等、包含 EOS0 的 TorchTitan ChunkedLossWrapper 对照；训练与串行 reference 使用候选配置的真实 GuardedOptimizers 分组/超参和实际 warmup LR、clip，CPU 实现切为 for-loop。它仍是显式 Gloo/DDP 控制流与同步 native DCP，不调用 Trainer.train_step，不构成 FSDP2/NCCL/完整 GPU 资格。**当前已在上述418套件实际通过，完整模型GPU仍待交接后资格。**

`packing.py` 变化使旧数据审计的 module SHA 不再是当前 SHA。新的窄兼容工具检查完整模块 AST 仅新增准确 EOS0 拒绝分支，并计划通过真实冻结 Rust tokenizer 验证新增分支不改变合法输入的编码控制流。旧 12 份 pilot 回执与其余 13 个来源文件已做 metadata-only 复核；AST fixtures与真实Rust tokenizer probe已实际通过，当前窄桥v3保留原审计日期/来源。该工具不会重写旧回执或冒称重编码/当前 pack 字节复扫。

## RL

候选改动包括非有限 variance/reward/float32 归一化守卫、两类代码 verifier 的整组 deadline 与剩余子超时、infra/None reward 区分，以及按 prompt+generation 预算分配 native 全局层 KV。缓存生成需要与逐 token 完整前向的输出/logprob 对照，不能只断言分配 shape；相应逐token/full-forward与容量测试已在418套件执行；GPU性能未测。

主代理复核纠正了 timeout 合同：底层 sandbox 接受任意 `0 < wall_seconds <= 15`，不能把 grader 自己的声明范围当成底层 1 秒最小限制。亚秒剩余预算、实际 deadline 归因和不折算零奖励都纳入 mock 测试；不执行下载来的候选代码。

公开工业异步路线见 [系统对照](../rl/docs/INDUSTRIAL_ASYNC_ALIGNMENT_20261209.md)。现有 native lag0/weight SHA ACK/durable reference 不等于 GPU paged KV、continuous batching、非零 lag 或 mixed-version partial rollout。自有模型的滑窗/全局、gate、QK norm、partial RoPE 与参数布局也需要真实引擎 adapter 对拍，不能改名为 Llama 就认为兼容。

## 接下来的真实验证

1. 所有代理完成源码冻结，再按原 raw16/effective32GiB 守卫统一调度，保存命令、真实 exit、日志、源闭包、进程身份与 RSS。两个只读 PT 域计数队列继续保留其资源优先级；不占 PT GPU。
2. 执行小型数据/AST 反例、真实 tokenizer 窄兼容 probe、定向 SFT/RL 测试；之后完整当前源码 CPU suite 与适用 native/durable/online/fault 资格。修改后的源码不能继承旧 369/54 或旧 RL aux PASS。
3. 两源隔离下载与ToolACE流式转换已完成；接下来逐类诊断真实解析缺口、审核指令约束、中文覆盖、工具配对与heldout隔离。review输出不自动进入训练。
4. 原完整 PT/context 能力与资源交接通过后，才能执行实际完整模型 GPU 数值、吞吐、恢复与 rollout canary。
5. 按 [C0/C1/C2 能力协议](../eval/docs/POSTTRAIN_CAPABILITY_PROTOCOL_20261209.md) 做同采样/同预算配对比较，报告效应、CI、退化与实际成本。最小实际效应阈值尚未冻结，没有能力结果，不承诺必然大幅提高。

Git 发布前仍需完整 391 保护输入、source/evidence、staged size/secret/link 审计和远端 SHA 核验。旧等待 publisher 已主动撤销并保留原 trace/退出记录，避免其在新源码迭代期间引用旧资格自动发布。当前候选修复、数据计划与研究文档均尚未发布为新的训练资格。
