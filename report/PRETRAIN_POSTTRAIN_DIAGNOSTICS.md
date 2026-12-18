# 预训练诊断与后训练接力：2026-12-16

## 2026-12-17：当前分板块验收

| 板块 | 已实测或核对 | 尚未通过的门禁 |
| --- | --- | --- |
| 长上下文／anneal | 4K＋16K 完成；两条 256 步诊断数值链闭合 | 原 short_core／RepoQA FAIL 保留，正式 64K 未启动，不能宣称预训练收尾完成 |
| 基模合法性与能力 | 完整 165 个 state tensor 名称／形状／dtype；1,516,600,064 unique parameters；原训练源码聚合身份；实际 Rust tokenizer 词表 65,536、EOS=0、八项中英文／代码往返 | 实际权重完整受控加载、生成退化／世界知识／基础推理及冻结能力评测仍 OPEN；metadata 正确不证明权重表现 |
| SFT 数据 | 14 片真实结构合并与完整输出审计；旧 203,262 个隔离题族、203,275 条原因已完整导出并独立重数 | 向新 versioned 数据池继承约束、语义质量／覆盖面、benchmark 去污染与重新 pack 尚未放行 |
| SFT 数值框架 | 八卡 HSDP 2×4、两轮累积、global target=4；真实生产 loss 与 FSDP reducer 的 SGD 更新对照通过；局部零 target 合法，全局零 target 拒绝 | 本试验未执行完整 Trainer 的分母组装／完整数据加载器，也不转移为当前基模＋数据的完整训练与下游收益资格 |
| RL／agentic | 历史完整模型同步恢复、合成任务与 KL=0 诊断保留原范围 | 完整模型独立 frozen reference、真实奖励、高效 GPU rollout／有界异步版本、tool sandbox 与 harness、能力增益仍 OPEN |

八卡数值对照源码见 [独立诊断脚本](../tools/diagnostics/hsdp_global_token_gradient_oracle.py)。须在锁定环境和独占八卡 Node scope 内用 torchrun 运行；配置通过 `YUFORMER_CANDIDATE_ROOT`、`YUFORMER_TORCHTITAN_ROOT` 指定。脚本无真实训练数据、tokenizer 或基模输入；它不是正式训练入口，也未与旧完整 CPU 1517／74 资格相加。

本轮 first attempt 在数值断言通过后因 Root 结果目录未创建而退出失败；失败保留。修复外层 writer 后的新进程八卡重跑完整通过，数值试验源码与训练实现未改。结果写入成功、进程树关闭、Node closed 和 source pins 稳定均是验收条件，控制器返回成功不能代替目标分支证明。

基模评测另发现训练原版与后续诊断分支的 forward 源码不同。原版源码聚合摘要与已完成 checkpoint 记录一致，后续行为评测锁定该原版；不能因参数名／形状一致就切换 inference 实现。目前严格 full-native 主机余量准入仍阻止实际权重评测，未降低 32／48 GiB 门槛或把候选元数据资格写成基模能力通过。

完整 hold 导出使用 canonical task hash；新全局数据池还有 global prompt hash。两种空间须分别继承全部原因。版本化 global status 不具有 classic lineage，禁止补造旧 stage binding；offline provenance replay 的读取量不同，需分别校验原运行与重放各自的 binding，不能要求两个合法但读取量不同的摘要相等。


正式 64K 预训练尚未启动。4K 与 16K 已累计消费 946.255953920B labels，原计划还剩 19.998441472B 的 64K 阶段。原长短能力门禁的 FAIL 保留；不能把诊断框架通过写成预训练结束或正式后训练放行。

## 已完成的实测

独立 RL 候选的完整 1,516,600,064 参数模型已在八卡上完成原生 RL 三阶段接力：更新 1、全新八进程恢复并更新至 2、第三组八进程恢复至 2 且零更新、零采样。三阶段源码快照一致；optimizer、scheduler、游标、策略版本、安装 ACK 与 checkpoint 时钟核验通过，节点均正常释放。更新阶段 behavior logprob 误差为零，第二次更新有八个非零 advantage group。

这条链使用合成任务与奖励，KL 系数为零。它证明完整尺寸的真实更新、保存与恢复接缝，不证明正式能力增益、奖励可靠性或高效 GPU rollout。此前失败记录与相应源码范围继续保留。

2026-12-16 合并基线在同一份 504 项计划源码快照下通过数据/SFT/tools 861/50 与 RL 656/24，合计 **1517 项测试、74 项子测试**。包含真实 SFT 恢复计数、缓存采样器失效检查和 shutdown 夹具清理修复；该基线442份公开源码映射见[历史完整 CPU 资格](metrics/posttrain_cpu_qualification_current.json)。独立候选及旧 Main 的资格保留原范围，不能转移为新路径的原生 GPU 或正式训练资格。此前 1490/74 版本见[历史提交](https://github.com/yuhaoyan04/YuFormer/blob/fd053c824d063b4bca21372b03cfb889f66f180f/report/PRETRAIN_POSTTRAIN_DIAGNOSTICS_20261216_v89.md)。

## 预训练修复进度

原生精度对照表明，切换 FP32 AMP 与 BF16 view 均未消除 academic/中文的短域回退，精度不是充分解释；此结果仅覆盖固定小队列，不能替代完整准入评测。修复所需的原始数据配比审计已找到符合原九域容差的唯一完整候选块，未放宽阈值。

静态复核未发现现有正式 RepoQA scorer 与锁定官方算法存在差异。此前生成触及长度上限、未正常终止等现象仍需模型及生成诊断；不能通过换用直接参考答案 BLEU 或改阈值消除原失败。

真实读取 bootstrap 已完成：原始 preflight 两次执行、真实 registry factory、原始 loader 的首批 CPU 样本读取与游标 0→16 均通过，批形状为 2×16K，逻辑读取量为 65,604 字节。实际 mmap 正常关闭，未提供受控 reader 的原始 DCP 调用被拒绝且 artifact 读取增量为零。这轮为单进程、八路数据几何，零模型、零 optimizer、零更新；不能称八进程训练通过。早期 getter 在数据桥内调用节点 SDK、canonical JSON 换行、环境根、惰性导入和审计打开次数不足等真实失败继续保留，最终修复保持原始验证规模与严格桥接边界。

完整 1.52B 模型的八卡 fresh2 与全新八进程 resume3 已实测通过：恢复后、领取下一批样本前，八个 rank 的模型、Adam、scheduler、数据游标和 RNG 全部一致；随后完成真实第 3 次更新与完整全态保存。逐 tensor 同步 writer 保持原九文件布局与 fsync，每 rank 编译并发为 1，原 48 GiB RSS / 24 GiB PSS 门槛未放宽。此前编译并发导致 RSS 超限、聚合保存导致 PSS 超限，以及保存后发布失败等记录保留，不能将最终修复写成所有尝试一直通过。

V2 已完成从第 3 步恢复、真实更新 4–8 和第 8 步同步全态保存；八 rank 恢复摘要与 V1 第 3 步一致。该次进程树 RSS 峰值为 20,863,041,536 字节、PSS 为 15,656,814,592 字节，节点已关闭、无后代、八卡空闲。迁移只显式移除 recipe 中的 operational io_adapter 键，目标、冻结训练源码和其余 recipe 不变。随后全新八进程从第 8 步恢复到第 16 步也已通过：取下一批前全态一致，五份物理运行源码与完整 recipe 一致，完成真实第 9–16 次更新和九文件同步保存。RSS 峰值 20,928,376,832 字节、PSS 15,565,385,728 字节，节点关闭、无后代、八卡空闲；最近一次输出目录与临时目录合计采样峰值 56,937,122,988 字节，低于原 64 GiB 上限。

V2 五源码闭包通过 **110 项 CPU 测试**，其中包含旧 80 项，不能重复累加；真实五源码动态加载→Guard→克隆 entry factory 的单项 AS128 MiB 接缝与 bounded-repair-frame profile 的 5 项 stdlib 测试分别通过。后者仅允许 plan/scope 一致声明每帧 1–16 步，保留原资源、节点、独占锁、一次性与读写上限。它们不是正式 256 步训练资格。每帧必须在 600 秒内完成，仍按原 256 步 horizon、warmup 16 和验证步 1/64/128/192/256 接力；验证先消费 RNG，再同步保存，下一进程全态恢复后才取样本。独立诊断臂现已完成 256 步，legacy对照臂已完成256步，17帧连续恢复及136份关闭记录均独立核验通过；成对结构／数值诊断已完成，不能据此宣称能力门禁通过；独立 uninterrupted step3 参考仍为 NOT_RUN。

旧第 2 步诊断 checkpoint 在 421 项哈希、18 项仅 stat 核验（哈希读取共 88,911,362 字节）、回归 pins、无目标 FD 和八卡空闲保护后同文件系统归档，九个有效成员均保留。仅建议回收这份自有已归档产物约 18.877 GB 的干净文件缓存；观测 raw 余量约 22.38→40.24 GiB，不将变化全部独占归因于建议。原 PT 定向方案当时累计预留 228 GiB。此后在同一授权期限内用完剩余 28 GiB，累计预留 256 GiB、剩余零；其中旧失败预留 20 GiB 不重放，已知成功 advice 为 236 GiB，未改数据或延长期限。保护脚本曾把 sha256:null 误判为应哈希，对一个仅需 stat 的文件多读约 18.3 MB 后失败；没有解码、打印内容或修改数据，失败记录保留。修复为严格字符串类型与 18 项 stat-only 不读。全局 FD 元数据 census 的 4096 进程上限也曾拒绝；后改为有界流式 32768 PID / 1,048,576 FD / 120 秒，实际观察 3244 FD。这是元数据扫描预算修正，训练内存和资源门槛未改。

原 result collector 已定位；有限事件读取已通过 9 项真实合成 TFRecord/protobuf 与原 result producer 测试，当时真实事件归属及最终 CLI/completion/audit 尚为 OPEN；后续实际闭合链结果见本文最新进度，原失败记录保留，不能用手写 PASS 文件替代真实 producer。之后也归档了已验证恢复链中的旧第 3 步，并仅对其自有干净缓存提出约 18.877 GB 建议，观测 raw 约 26.55→44.22 GiB；有效文件保留，PT 额度未消耗。下一步仍须完成两臂修复、原冻结能力套件与长阶段 canary，才可决定 64K。
MFU 来源已继续沿实际子类核查：基类初始化会打印 A100 fallback，但自有 MetricsProcessor 随后用已锁定 H800 硬件合同的 989 TFLOPS 覆盖分母；日志 80.02 TFLOPS 对应约 8.09%，与实际覆盖值一致。因此这条初始化 warning 本身不是最终 MFU 错误。首步包含编译和 warmup，仍不能用于稳态工期估计。

## 后训练交接的剩余门槛

数据侧已补充 family 隔离、来源继承、生产者状态与打包前审计接线。当前 retained 流为 2037 train / 507 validation；必须用当前源码重建真实完整 DAG 并完成质量 release，旧包不能直接沿用。

历史旧流程对 OpenCoder 四个固定资产的 400,404 条记录曾完整处理，输出 394,803 条 train candidate、2,016 条 validation candidate、2,049 条 test candidate 和 6 条 train review。耗时 580.10 秒，进程树 RSS 峰值约 661 MiB、输出与临时目录合计峰值约 3.13 GiB。它证明完整来源结构处理，语义正确性、跨来源去重、近似评测污染与打包仍未放行。

独立的完整资产分片候选通过 12 项真实流程测试及 3 个子测试，调用真实 producer、Arrow、Rust tokenizer、SQLite 与 merge。覆盖非连续分片和反序 parts 的原流程等价性、生成时数据库封存、两次核验共享预算、错误 SHA、sidecar 及篡改拒绝。该实现现已纳入新的集成候选，并由下述 13 项数据测试及完整回归覆盖；Main 与正式数据 release 仍未放行。实际大库容量、完整合并工期及新来源链仍开放，历史完整来源结果不会自动继承新资格。

数据集成与恢复修复共改变原生 SFT 34 份身份源码中的三份。旧完整 SFT GPU 结果不能自动认证新身份；需要新源码的原生资格核验，并明确 model-only 导入与 full-state resume 的身份语义。合并路径变化也会改变训练身份，独立 RL 候选的 GPU 身份资格也不自动转移到新源码路径。正式 SFT/RL 还依赖 64K 基模与真实数据放行、固定下游评测、真实奖励和 rollout 效率验证。

## 本轮可复用经验

- 观察 optimizer 状态可能产生副作用：某些容器的 state_dict 会主动初始化 Adam 状态。零步快照应读取已存在状态，并核对 optimizer/scheduler/训练步数，避免诊断本身改变被测对象。
- 分布式恢复的 ACK 与 ACTIVE 是不同事务状态。worker 只有在头版本、事务、代际和真实安装 ACK 完全匹配时才等待激活，不能提前 rollout；失败与清理错误必须持续传播。
- mmap 构造、样本读取与 DCP 恢复属于不同生命周期。临时文件桥退出不能提前关闭训练持有的真实 maps，字节预算也必须在实际读取和游标推进前扣除。
- 恢复时逻辑 trainer 身份可以保持稳定，物理进程与 journal epoch 必须按协议变化。核验器应依真实状态机验证，不能用错误的身份假设制造产品失败。
- 数据 CLI 改动也可能改变训练源码根的 identity。合并前应比较原生身份闭包，记录需要重新资格的范围。
- 参数版本不变也可能已禁止采样。DCP 安装失败后保存的 callable 必须检查 terminal/in-progress，不能只比较 tensor 版本；最小修复的独立四测及当前完整回归均通过。
- 初始化必须进入清理范围。真实 shutdown 夹具因两条绝对 FIFO 路径使 prompt ID 达到 260 字节，在 try 外失败并遗留 Gloo，造成其余测试连锁报错。改用一个 FIFO stem、保持生产 256 字节限制，并对真实初始化失败/清理/再次初始化做验证；五项定向测试通过，旧 16 FAIL/637 PASS 记录保留。
- 缓存扫描遇到退出的短命 PID，应有界重做完整扫描。每次先持久扣预算，真实 writer/权限/persist 错误立即失败；实际 advice 前再核原授权期限，final census 后再核文件身份。26 项 stdlib 合约通过。旧失败预留 20 GiB 不退回，新执行仍受原 24 小时与 256 GiB 总额约束；前四轮累计预留 228 GiB 后达到 raw 80 GiB 停止点；余量随后下降，第五轮在原范围内用完最后 28 GiB，累计额度已耗尽。该时点不保证未来余量，未改训练数据内容。

真实 SFT 恢复方法另补了 25 项 CPU 测试：旧身份在反序列化前拒绝；step、input positions、pack cursor 和各 rank assistant targets 拒绝布尔/浮点/越界值；所有 rank 元数据与 RNG 格式校验后才恢复本地 RNG 和计数。CPU 使用真实 pickle、单 rank Gloo 与 CPU RNG；不构造完整模型，也不声称整个 DCP restore 原子。

预训练读取接缝另保留 153 项修复/真实合成 mmap/bridge 回归（6 项 native/CUDA 测试明确未运行）、15 项 guard 合同和 13 项 stdlib I/O glue 合同。这些范围不叠加成实际 Trainer 资格。源码复核确认第一步必执行九域、每域 64 个全局 16K 验证样本，须保留并覆盖真实 heldout 读取。数据 controller 的协议为 11 类阶段，节点总数随 source 实例变化；不能固定假设 13 节点，也不能把 selected benchmark 状态替代全量参考评测。

数据源审核另确认一个未放行的隔离缺口：仅存在于 drop-only holdout/RL 样本中的规范化题族约束，可能没有传递给同族唯一存活训练样本。候选现已在 drop 前保存 keys-only family fence，并在全源与分片合并时先联合约束；Infinity 显式分片和独立 RL producer 入口也已修复。13 项真实 producer/Arrow/tokenizer/SQLite/CLI 测试通过，并计入当前 1517 项完整回归，不能重复累加；旧处理结果不能继承新代码资格。首次完整回归因测试 AST 夹具只识别常量、无法识别真实 producer 的 full/shard 条件状态而出现 16 FAIL；修复夹具解析，并新增两项直接从实际源码提取 shard 状态的拒绝测试，生产状态阈值未放宽。

第 16→32 步的新尝试在第 30 步仍正常计算，但独立事件 FD 诊断器在 214 次采样后耗尽 1 GiB 元数据请求预算，外层按规则停止。未出现训练内存超限；没有成功的第 32 步保存或恢复资格，当时的有效锚点为第 16 步。节点已关闭、无后代且八卡空闲，诊断器预算失败保留；此后将 FD 采样周期改为 5 秒、保留原 1 GiB 上限，已在新计划中成功恢复并接力至第 112 步；这条旧失败记录继续保留。


## 接力历史与最新验收

历史第 128 步接力已通过真实更新、九文件同步保存及全新进程恢复核验。每次取下一批前逐 rank 比较模型、Adam、scheduler、数据游标与 RNG；该历史第 112→128 步进程树 PSS 峰值为 16,146,685,952 字节。第 128 步九域验证及同步保存已独立核验通过；该历史帧的资源测量不转移为最终第 256 步结果。

验证频率的旧静态摘要遗漏了第 64/192 步。现已核验原冻结配置 `eval_every:64`，并核实第 64 步真实 heldout：每 rank 36 batches、72 窗口、九域各 8 窗口，逻辑读取 2,359,440 字节；构造期桥接读取 18,902,246 字节另计。原配置与预算未修改。第 128 步外层已实际核对八份真实完成凭据，全部通过；其 42 项 CPU 合同包含之前 33 项，不能重复累加。

续跑工具也修复两类真实边界：只有验证、归档、next-anchor 与完整关闭事件全部成功落盘，才提交完成步数；基础保护集和活跃集允许 12 个身份与 SHA 完全相同的交集，但各自内部重复及交集冲突继续拒绝。仍逐行检查全部 439 项、421 次哈希与 18 次 stat，哈希上限保持 88,911,362 字节。

当前代码另增加 8 项真实 RoPE/DCP/attention 测试，已纳入完整 1517/74 回归。权重形状相同不能证明 RoPE 语义相同；测试覆盖有效参数变化、滑窗、非均匀位置与 packed 文档隔离。正式 64K 基模导出和 RL 父模型语义交接仍待实际验收。

新 family-fence 代际的四个 OpenCoder 分片已完成原始流程的全来源合并：400,404 条 raw、398,874 条合并记录；train candidate 392,993 条，validation candidate 2,010 条，test candidate 2,043 条，另外 1,828 条 review 保持隔离。输入数据库按原共享预算各核验两次，共读取 4,033,069,056 应用字节；SQLite 原生页读取量未计量。进程树 RSS 峰值 751,751,168 字节，所有输入连接关闭。此配置未加入 benchmark 参考集，尚未取得评测去污染、语义审核或 packed release。输出 JSONL 共 1,679,044,111 字节，原 global index 主文件恰好达到 2 GiB，并保留 822,080,112 字节 WAL；原主文件单独以 immutable 读取并不完整。原文件全部保留，以新副本完成下述恢复和独立对账；退出零不能替代完整封存。

真实 Parquet 运行曾在单次 16 MiB 请求上限处拒绝：小 batch 不限制 Arrow 读取的列块大小。保留失败后，以新票据显式绑定所需单次请求上限；原共享总量、逐文件和资源门槛不变。独立 source-profile 的 36 项测试／21 子测试、合并 7 项与持久 fixture 3 项不累加到公开 1517 项。合并还暴露隔离 CPU 环境缺少已锁定的可选依赖，修复为显式使用已有 data-deps 路径，并核对实际二进制；没有修改训练环境或重新安装依赖。


## 最新聚合结果与未完成边界

独立 4K 注意力诊断臂已实际完成 **256 步**，消费 **1,073,741,824 labels**。最后第 240→256 步使用八张 H800 与完整 1,516,600,064 参数原生模型；完整保存、八个 rank 取下一批前的全态核验及原始七字段 accounting 均通过独立复核。19 段状态链及后 15 段真实关闭事件已通过最终结果汇总；legacy对照也完成256步、17帧全态和15事件完整复核；两臂结构／数值对照已完成，能力门禁仍需独立评测。原 short_core／RepoQA 能力 FAIL 保留，正式 64K 尚未开始。正式 PT 累计 labels 仍为 **946,255,953,920**，独立诊断 labels 不并入正式预算。最终第 240→256 帧实际 RSS 为 21,254,017,024 字节、PSS 为 16,405,021,696 字节，不能复用旧 128 步测量。19 段实际 JSON 全态接力 0→256 已最终核验。后 15 段事件共 30,539 字节，两次实际读取共 61,078 字节；校验 writer PID、节点、时间窗与 TFRecord/protobuf 后，原数值 producer 的显式闭合链 origin 返回 PASS，未生成旧 completion 标记。早期 0→16 没有此次关闭事件资格，不补造指标；最后 train log 在 step250。step64→256 总体验证 NLL 2.040606→2.040362、PPL 7.69527→7.69339，基本持平。稳态吞吐和下游能力仍须独立对照。

最终执行前发现 final reviewer 未进入 GPU 父控制器的 source-pin 闭包，已修复并用真实 materialize 接缝验收。相关 **64 项 owned CPU 测试**包含 498／499 源容量边界，属于独立私有资格，不能与公开 **1517／74** 相加；442源映射与504项共同源码绑定保留原历史资格；新增checkpoint配置修复使用独立4项真实工厂资格，不转移旧完整回归或GPU资格。最终 V1／V2 协议的 accounting 边界修复已通过独立 71 项组件测试，不能与 64 项或公开 1517／74 累加，更不等于完整结果链 PASS。V1 实际协议没有 accounting 键，V2 必须有；未知协议或缺字段不能用 get 默认值抹平。

OpenCoder 全四片的 **400,404 raw→398,874 global** 已完成独立结构对账。原主文件 2,147,483,648 字节与 WAL 822,080,112 字节均保留；不把 WAL 残留直接称为损坏，也不删原 WAL。新副本显式 TRUNCATE checkpoint、quick_check、关闭与封存后为 **2,347,085,824 字节**、398,874 条记录，无 sidecar；原三文件前后哈希核对相等。六份 JSONL 共 **1,679,044,111 字节**，全文件哈希、行数与恢复副本计数一致。SQLite 原生页 I/O 字节仍未知，这不是语义质量证明。固定 seed 的私有 24 条样本中，Root 已确认 **10 条 BLOCK／6 条 REVIEW／8 条仅样本级静态接受**；只作该固定诊断的局部发现，不能外推总体错误率或放行未审核记录、全 benchmark、pack 或正式训练。

数学十片现已全部完成源侧处理，并通过独立元数据复核：**93,733 raw／64,913 candidate／28,619 drop／201 条 adapter 异常待查**；异常行未入 candidate，数据库合计 **1,406,398,464 字节**。这不是 global merged 产物。过滤使用源数据携带的 selected 元数据中 correctness_math_verify 与 reasoning_complete 布尔标记，**未在本地重新运行 MathVerify**；不得称为本地验真或把 drop 全部解释为独立证实的错误答案。旧首片 9,374／6,513／2,839／22 只保留为历史快照。global 合并、全 benchmark 审核、本地独立解题、pack 与质量放行均未完成。


私有题族工具现已显式接受真实 whole-asset shard terminal，保留其 SHARD_NOT_FULL_SOURCE 语义及原 global upstream SHA／lineage 绑定，不把分片状态重盖成 full-source。27 项 owned 组件及真实 marker 父子进程正例均通过；actual 固定24已执行并独立复核，形成 **10 BLOCK＋6 REVIEW＋8条仅样本级静态接受，未知项为0** 的局部 hold。16 个旧 manual canonical pairs 全部保留，当前 partial canonical hold pairs 为 **32**、global pairs 为 **16**。该产物没有完成全库过滤或完整 ledger：原有 **203,262 个 benchmark／component held families** 仍必须完整继承，未审记录不自动 PASS。原样本及原 global／source status bytes 完全未改；新数据库恢复也没有重写原状态。

原始 legacy preflight 在未构建模型的独立节点内实际执行两次并一致返回，全部映射、补丁和子进程均关闭，进程树 RSS 峰值 961,912,832 字节。为保留原完整源映射，使用原生 AS 无上限的已批准外层，内部仍限制 RSS 4 GiB／540 秒；没有截短数据映射或降低内存准入。当前源合同 97 项及 DCP 隔离 2 项独立验收通过；当前legacy接力执行器76项、seed 8→16 composer及CLI合计12项也通过，均不与公开 1517／74 累加，真实fresh8、resume16及后续接力至256均已完成；每个续跑进程在取样前逐rank核验模型、Adam、scheduler、数据游标和RNG。

2026-12-17 两臂各256步的完整结构／数值对照已闭合。legacy有17帧、独立注意力臂有19帧；两者均覆盖原模型／Adam／scheduler／数据游标／RNG逐rank恢复、最终原生计数与真实writer事件。两臂事件均只覆盖16→256，0→16不补造；最后周期train log为250，原生完成计数为256。固定验证集legacy step64→256的NLL为2.040271→2.039923、PPL为7.69270→7.69002；独立注意力臂最终NLL2.040362、PPL7.69339，较legacy高约0.000439 NLL。差异很小，不能证明短域保持或RepoQA问题已经修复，原能力FAIL保留。续跑只对已关闭、无使用者的本次诊断checkpoint做有限只读缓存建议；未删除有效文件，未清全局或PT缓存。

代码四片与数学十片的真实全量consumer已合并494,137源记录为463,787全局记录：训练候选457,264、603,517,670 serialized tokens，另有独立验证／测试候选及1,828 review记录。数据库3,803,721,728字节已TRUNCATE、quick_check、关闭且无sidecar；独立审计重新流式核完该DB及六份JSONL，共6,827,751,889字节，哈希、行数与SQL分支计数一致。新审计器8项owned测试及真实父子进程链先行通过；JSONL／DB各4 GiB、共享8 GiB，读取前扣额，原producer上限不变。SQLite原生页I/O和物理盘读取量未测，明确记UNKNOWN。新固定24样本Root确认4 BLOCK及6 REVIEW，其余14仅子进程静态样本通过；旧canonical32／global16局部约束和原203,262个完整component族仍需联合传承，本地数学验证、去污染、packing及quality release仍未通过。抽样结果不估计全库错误率。

发现标准checkpoint工厂硬编码async pinned而忽略YAML的async_mode；当前集成代码已修复，字段缺省仍沿用历史默认，三种合法模式进入真实typed config，非mapping／错误类型／未知值在资产读取前拒绝。4组真实工厂测试在隔离候选和当前项目源上分别通过。该源码变化未重盖旧504源／1517项历史资格，未修改冻结训练源；完整Trainer／RankBound stager及新64K保存恢复仍须独立验收。新64K Guard／I/O 13项与真实Tiny Torch／DCP／RoPE 9项通过，尚非六合同、实际节点或八卡64K资格；实际完整回执还需单独测大小，旧64 KiB上限已被真实最小prefix超过，不能沿用或静默扩额。正式64K仍NOT_STARTED。


RL新增隔离验收：现有真实Torch缓存采样边界14项通过，直接生成EOS类型／范围修复候选17项通过（包含原14项，尚未改公开候选代码）；另5项真实owned SQLite schema2完成事务及4项Torch objective测试通过。覆盖替换worker、截止时刻、陈旧head／混版本、幂等重试及正KL系数必须提供独立reference输入。参考回合契约测试不代表tool executor接通，schema2不转移为schema4／GPU资格；CPU AsyncReferenceGRPO已有冻结reference实现，native合成诊断仍使用behavior clone／KL=0，正式reference接线待验收。各项独立测试不与公开1517／74累加。
