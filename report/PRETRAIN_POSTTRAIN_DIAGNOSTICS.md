# 预训练诊断与后训练接力：2026-12-16

正式 64K 预训练尚未启动。4K 与 16K 已累计消费 946.255953920B labels，原计划还剩 19.998441472B 的 64K 阶段。原长短能力门禁的 FAIL 保留；不能把诊断框架通过写成预训练结束或正式后训练放行。

## 已完成的实测

独立 RL 候选的完整 1,516,600,064 参数模型已在八卡上完成原生 RL 三阶段接力：更新 1、全新八进程恢复并更新至 2、第三组八进程恢复至 2 且零更新、零采样。三阶段源码快照一致；optimizer、scheduler、游标、策略版本、安装 ACK 与 checkpoint 时钟核验通过，节点均正常释放。更新阶段 behavior logprob 误差为零，第二次更新有八个非零 advantage group。

这条链使用合成任务与奖励，KL 系数为零。它证明完整尺寸的真实更新、保存与恢复接缝，不证明正式能力增益、奖励可靠性或高效 GPU rollout。此前失败记录与相应源码范围继续保留。

当前合并候选在同一份 499 项计划源码快照下通过数据/SFT/tools 838/50 与 RL 656/24，合计 **1494 项测试、74 项子测试**。包含真实 SFT 恢复计数、缓存采样器失效检查和 shutdown 夹具清理修复；437 份公开源码映射见[当前 CPU 资格](metrics/posttrain_cpu_qualification_current.json)。独立候选及旧 Main 的资格保留原范围，不能转移为新路径的原生 GPU 或正式训练资格。此前 1490/74 版本见[历史提交](https://github.com/yuhaoyan04/YuFormer/blob/fd053c824d063b4bca21372b03cfb889f66f180f/report/PRETRAIN_POSTTRAIN_DIAGNOSTICS_20261216_v89.md)。

## 预训练修复进度

原生精度对照表明，切换 FP32 AMP 与 BF16 view 均未消除 academic/中文的短域回退，精度不是充分解释；此结果仅覆盖固定小队列，不能替代完整准入评测。修复所需的原始数据配比审计已找到符合原九域容差的唯一完整候选块，未放宽阈值。

静态复核未发现现有正式 RepoQA scorer 与锁定官方算法存在差异。此前生成触及长度上限、未正常终止等现象仍需模型及生成诊断；不能通过换用直接参考答案 BLEU 或改阈值消除原失败。

原生读取 bootstrap 已实际尝试，尚未构造模型或 optimizer、未更新、未读取 source token payload。失败发生在真实节点 SDK 读取 witness 时：原 preflight 的文件白名单缺少节点控制文件，进而拒绝节点断言；原 preflight 函数与实际 loader batch 尚未执行。该节点已关闭、无后代，RSS/PSS 均未触及上限。正在补齐独立、有界的控制文件读取接缝，保留真实票据、当前 owner、进程祖先和 fencing 校验。已通过的合成测试不替代这个实际接缝。之后依次为两步更新/保存、新进程恢复、成对 256 更新修复与冻结门禁，再决定是否进入 64K。

## 后训练交接的剩余门槛

数据侧已补充 family 隔离、来源继承、生产者状态与打包前审计接线。当前 retained 流为 2037 train / 507 validation；必须用当前源码重建真实完整 DAG 并完成质量 release，旧包不能直接沿用。

OpenCoder 四个固定资产的 400,404 条记录已完整处理，输出 394,803 条 train candidate、2,016 条 validation candidate、2,049 条 test candidate 和 6 条 train review。耗时 580.10 秒，进程树 RSS 峰值约 661 MiB、输出与临时目录合计峰值约 3.13 GiB。它证明完整来源结构处理，语义正确性、跨来源去重、近似评测污染与打包仍未放行。

独立的完整资产分片候选通过 12 项真实流程测试及 3 个子测试，调用真实 producer、Arrow、Rust tokenizer、SQLite 与 merge。覆盖非连续分片和反序 parts 的原流程等价性、生成时数据库封存、两次核验共享预算、错误 SHA、sidecar 及篡改拒绝。该实现尚未应用到当前 Main；实际大库容量、完整合并工期及新来源链仍开放，历史完整来源结果不会自动继承新资格。

数据集成与恢复修复共改变原生 SFT 34 份身份源码中的三份。旧完整 SFT GPU 结果不能自动认证新身份；需要新源码的原生资格核验，并明确 model-only 导入与 full-state resume 的身份语义。合并路径变化也会改变训练身份，独立 RL 候选的 GPU 身份资格也不自动转移到新源码路径。正式 SFT/RL 还依赖 64K 基模与真实数据放行、固定下游评测、真实奖励和 rollout 效率验证。

## 本轮可复用经验

- 观察 optimizer 状态可能产生副作用：某些容器的 state_dict 会主动初始化 Adam 状态。零步快照应读取已存在状态，并核对 optimizer/scheduler/训练步数，避免诊断本身改变被测对象。
- 分布式恢复的 ACK 与 ACTIVE 是不同事务状态。worker 只有在头版本、事务、代际和真实安装 ACK 完全匹配时才等待激活，不能提前 rollout；失败与清理错误必须持续传播。
- mmap 构造、样本读取与 DCP 恢复属于不同生命周期。临时文件桥退出不能提前关闭训练持有的真实 maps，字节预算也必须在实际读取和游标推进前扣除。
- 恢复时逻辑 trainer 身份可以保持稳定，物理进程与 journal epoch 必须按协议变化。核验器应依真实状态机验证，不能用错误的身份假设制造产品失败。
- 数据 CLI 改动也可能改变训练源码根的 identity。合并前应比较原生身份闭包，记录需要重新资格的范围。
- 参数版本不变也可能已禁止采样。DCP 安装失败后保存的 callable 必须检查 terminal/in-progress，不能只比较 tensor 版本；最小修复的独立四测及当前完整回归均通过。
- 初始化必须进入清理范围。真实 shutdown 夹具因两条绝对 FIFO 路径使 prompt ID 达到 260 字节，在 try 外失败并遗留 Gloo，造成其余测试连锁报错。改用一个 FIFO stem、保持生产 256 字节限制，并对真实初始化失败/清理/再次初始化做验证；五项定向测试通过，旧 16 FAIL/637 PASS 记录保留。
- 缓存扫描遇到退出的短命 PID，应有界重做完整扫描。每次先持久扣预算，真实 writer/权限/persist 错误立即失败；实际 advice 前再核原授权期限，final census 后再核文件身份。26 项 stdlib 合约通过。旧失败预留 20 GiB 不退回，新执行仍受原 24 小时与 256 GiB 总额约束；累计预留 228 GiB 后达到 raw 80 GiB 停止点。该时点不保证未来余量，未改训练数据内容。

真实 SFT 恢复方法另补了 25 项 CPU 测试：旧身份在反序列化前拒绝；step、input positions、pack cursor 和各 rank assistant targets 拒绝布尔/浮点/越界值；所有 rank 元数据与 RNG 格式校验后才恢复本地 RNG 和计数。CPU 使用真实 pickle、单 rank Gloo 与 CPU RNG；不构造完整模型，也不声称整个 DCP restore 原子。

预训练读取接缝的当前独立资格为 153 项修复/真实合成 mmap/bridge 回归（6 项 native/CUDA 测试明确未运行）、15 项 guard 合同和 13 项 stdlib I/O glue 合同。这些范围不叠加成实际 Trainer 资格。源码复核确认第一步必执行九域、每域 64 个全局 16K 验证样本，须保留并覆盖真实 heldout 读取。数据 controller 的协议为 11 类阶段，节点总数随 source 实例变化；不能固定假设 13 节点，也不能把 selected benchmark 状态替代全量参考评测。
