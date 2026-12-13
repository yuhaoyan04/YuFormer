# 后训练来源闭包与数据边界复核 V74

2026-12-13 UTC。新Main完整CPU回归 **984项、56子测试通过**，541.55秒，采样峰值RSS **3,396,734,976 B**，无残留子进程；393个计划pins加3个运行时控制，共396个实际pins，其中339个公开仓库源码pins。[资格源码映射](metrics/posttrain_cpu_qualification_20261213_v74.json)与[独立诊断范围](metrics/posttrain_data_lineage_20261213_v74.json)分别记录，正式SFT/RL尚未启动。

## 已完成的边界性修复

当前 lineage helper 把固定的 8 个数据处理阶段绑定到同一组 29 个本地实现文件，并由消费者重新校验当前源码与阶段。合成负例覆盖旧的未绑定状态、祖先实现变化、audit 阶段不符和输入摘要不符。来源哈希证明字节身份，不证明执行成功、来源授权或内容质量。

Math roster 的来源角色已显式区分普通 source_prepare 与 rl_source_prepare。短目标策略只让任务分类为 math、恰有一个 ASCII 数字且与上游 answer 完全一致的记录保留 candidate；上游答案缺失或不一致仍进入 review。任何待审上下文标记仍优先，带图片等未提供上下文的记录不会因数字匹配而成为 candidate。

隔离候选的完整 CPU 回归为 **984 PASS、56 子测试、222.55 秒**，峰值 RSS **3,338,514,432 字节**。隔离副本与Main各自完整通过，不能相互替代。共享目录Main复验比本地隔离副本慢；未单独profiling，不能归因单一组件或推断GPU训练吞吐。两者均非实际语料放行。一个由真实 producer CLI 组成的微型合成链（raw、global、roster、curation、audit、8K pack）及两条具整数标签的 RL 正例和一条无标签负例，报告为 **1 PASS**；它只验证格式与门禁接线，不验证标签正确性或真实来源。

“combined 38”与“portable 28/5”来自不同的合成测试范围，不能相加成一个总资格数字。portable 子集只检验所列 lineage 与短目标行为，不替代完整 Main 测试或真实数据审查。

## 仍关闭的执行与数据门禁

修复前 qualifier 因缺少 main guard，在 spawn worker 中递归启动；其历史结果为 SFT 490 PASS / 5 FAIL，并有 600 秒超时。guard 修复后的专项结果为 6 PASS。公开 tokenizer 与 lease 源码镜像缺口已补齐。早期失败完整保留；当前Main独立终态通过另行核验。

独立 controller 的 14 PASS 只覆盖生命周期合成用例，生产入口仍禁用。owned-I/O 的旧回归为 4 FAIL，新回归为 17 PASS；所有缓存建议均替换为记录回调或合成异常，未实际执行内核fadvise。真实锁签发器、解析多遍、Parquet 消费和硬隔离仍 OPEN。受限 AST 判题器的 59 PASS 仅属实验，未启用；函数式代码 grader 继续 fail-closed，不据 stdout 计算奖励。

真实 raw 重建、语义与许可审核、正式质量 release、完整 1.52B 权重/Trainer、GPU 数值恢复、在线 rollout 吞吐和能力增长仍 OPEN。当前来源处理不能把旧候选/pack 计数升级为新资格，也没有实际语料扫描或训练放行。此前约 29GB selected payload 的读取量仍为 **0 B**。

## 运行边界与下一次复核

没有新增 PT/GPU 轮询。本轮仍保持原始 17 GiB raw / 32 GiB effective 准入与资源边界，不触碰预训练 driver、lease 或八卡运行。下一次半日 PT 复核计划为 **12 月 13 日 12:46 UTC**；届时结果需另行核验，不能从本草案推断。

## 计数更正与可复用经验

V73正文和机器字段的387为计划pins；原始运行时前后快照实际390，另含3个注入控制。公开源码336和测试968/54不变，旧原始证据不改写；其schema标称v72也保留历史并在V74更正。当前393计划/396实际/339公开分别列明，不把独立控制与Main总数相加。

当前采用保守的全流程实现union，任何相关源码变更都可能使全链旧产物失效并增加重建成本；这是版本一致性措施，不代表最小增量重建已实现。Source-binding证明字节和契约一致，不证明producer确实执行或标签语义正确。正式数据仍须从原始acquisition按新版本重建和独立放行。

本轮25个代码/测试文件更新，含3个新增文件，未改预训练热代码、driver、lease、原始内存门槛或数据资产。已知合成测试使用公开Git绑定的tokenizer作为依赖，不能称为真实语料质量审核。工程案例 [P239–P245](../docs/engineering/INCIDENTS.md)记录祖先闭包、短目标、测试入口、检测字节、重复扫描和计数口径；[V73](POSTTRAIN_CONTEXT_AND_REWARD_GATES_20261213_v73.md)保留前轮上下文与奖励漏洞范围。

## 发布worker环境边界

首次隔离Git审计在扫描index前因目录信任配置缺失失败；环境计数配置与显式命令配置的两次尝试也未解决。保留三份失败后，在相同最小环境只读probe确认，以进程选择仅包含当前仓库safe.directory的独立配置文件可运行。审计源码未修改，用户全局配置、HOME和仓库ownership未改。首次成功扫描3417个文件无failure；文档补记后的最终index需再审，最终发布凭证独立记录。

29个本地源码闭包不等价完整第三方环境镜像。真实数据重建的准入还需root绑定Python/库依赖与环境fingerprint、精确worker registry、输入持有锁和解析I/O预算；当前生产数据controller仍关闭。
