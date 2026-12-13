# V75 后训练深测：训练目标一致性与下一阶段准备

**Main CPU 回归通过；正式 SFT/RL 未启动。** 本文只整理授权的合成测试状态与日志，不含训练样本、真实 checkpoint 内容或私有 QA。下面分开的隔离候选结果不能相加成一套资格，也不能视为已合入 Main。

## 当前基线

V75 Main 的完整 CPU 回归为 **1002 项、56 子测试**，pytest 539.13 秒；395 个计划 pins、398 个实际运行时 pins、341 个公开仓库源码 pins。峰值 owned-tree RSS 3,355,865,088 字节，源码稳定，无子进程遗留。原始状态 SHA `1b4f900852d23052b532d47b47b1c4e754767ab9d53c04c8770f7110c5c27f20`。四文件修复与 18 个新回归已合入当前工作树；旧 V74 的 984/56 保留其冻结源码范围。V74 的独立候选结果与 Main 结果来自不同源码副本和覆盖范围，不能彼此替代。

数据 lineage 目前把八个数据处理阶段绑定到固定源码集合，并在消费者端重新核对来源。这个身份绑定只证明源码字节一致，不证明上游产物真实执行成功、来源授权、语义质量或正式 release。V74 报告记录的 synthetic raw→global→roster→curation→audit→8K pack 链仍只属于合成链资格。

## 本轮合成回归带来的工程经验

**CLI 合同要核对实际入口。** 首轮绑定回归运行了 8 个测试方法：7 个通过，1 个方法的两个 acquisition-role 子例失败：重复来源角色没有被拒绝。另一组 worker AST 对照运行 2 个方法：1 个通过，另一个方法的两个 merge 子例均发现 builder 发出的参数不在实际 worker parser 中。修正 route、来源角色唯一性和实际解析参数后，V3 合成闭包运行 10 个测试并通过。可复用做法是分别核验各 stage 的真实 parser、直接与 scoped route，以及父级身份和角色数量；一个配置能解析不等于整条 CLI 链正确。

**格式识别和状态恢复必须分开。** Native 只读工具的 V6 回归运行 3 个测试，两个失败，先暴露出 DCP layout global 未支持。V7 运行 3 个测试，两个通过，一个正例失败：DCP 保存的 Bytes 控制项仍带 Torch 序列化 envelope，不能把 envelope 直接当内层 RNG pickle。V9 合成回归运行 3 个测试并通过，范围明确为 `335_CONTROL_FORMAT_ONLY`。这说明固定边界下的格式观察可以有正例，但不能推出 RNG 引擎已恢复、完整 Adam 状态有限、真实 checkpoint 来源正确或长程训练可续跑。

**惰性 metadata proxy 需要遵守上游对象语义。** Inert metadata 基线运行 7 个测试，三个 key-mutation 子例失败：`MetadataIndex` 经 SETITEM、SETITEMS、ADDITEMS 进入哈希容器后仍可能被后续 BUILD 修改。加入比较/哈希语义和冻结规则后，标准库回归运行 13 个测试并通过。另一个独立 tiny CPU Torch DCP writer fixture 运行 1 个测试并通过，写入范围只有 335 个 primitive control metadata 项和一个微型 weight metadata；它不是预训练 checkpoint，也没有恢复 RNG、完整 Adam moments 或训练权重。

真实 Torch DCP writer 的正例还揭示了手工夹具遗漏的 `StorageMeta.checkpoint_id=PosixPath`：第一次拒绝，受控合成诊断定位该全局类后，加入有界惰性 path parts 描述并保留 planner/storage 元数据，13 项标准库测试和同一真实 tiny writer 正例才分别通过。这里没有调用 live Path 构造器或根据元数据路径打开文件；路径格式兼容不能代替实际 checkpoint origin 验证。

**先锚定文件，再解析批次。** Owned-FD Arrow 合成回归运行 6 个测试并通过，覆盖 owner FD、协作式锁冲突、批次入口重新校验、零读取预算及撤销后的拒绝。它可复用为解析边界设计经验，但不代表实际私有语料、生产 cold-cache、真实 `fadvise` 或所有 Arrow/Parquet 并发条件已获资格。

**封闭 known-kernel 探针不等于启用任意代码判题。** 固定场景 enum、runtime pin、拒绝未构建和生产 dispatch 等合成回归运行 6 个测试并通过。该 helper 的 seccomp 只开放 write/exit 类调用，不能直接承载 Python runtime；该范围没有证明任意 Python candidate 可被可信地打分；stdout、exit code 或同进程 nonce 都不能据此成为可信奖励。函数式代码 grader 仍保持 fail-closed。

## 没有被这些结果关闭的门禁

真实数据重建、教师/许可/use 审核、正式数据 release、完整 1.52B checkpoint 与 Trainer、GPU 数值恢复、真实 RNG/optimizer continuation、在线 rollout 吞吐和能力增长仍为 OPEN。新增 inert metadata 与 RNG 格式工具是只读辅助候选，不替代 Torch DCP 训练路径，也不意味着这些只读工具已合入 Main。

V74 报告记录约 29 GB selected payload 读取量为 **0 B**，预训练已另行完成计划中的 12:46 UTC 半日只读检查；这些后训练 CPU 诊断未额外轮询 PT/GPU。预训练的资源门、driver、lease 与八卡运行状态不能从这些 CPU 合成回归推断。

## 案例记录

本轮可复用故障归档为 P247–P251，见 [工程案例库](../docs/engineering/INCIDENTS.md)。每个案例保留初始失败与后续修复后的测试日志摘要及 SHA；测试数来自 `unittest` 日志的 `Ran N tests` 行。状态 JSON 中的 wrapper `passed=0` 不等同于日志中运行了零项测试。


## 追加：非空生产器、规模边界和实际训练目标

原 source_prepare 8 项测试虽然通过，其正例却因 `revision="rev1"` 不满足不可变版本合同而丢弃全部 32 条样本。root 修订夹具为有效不可变版本，明确断言 source/index/candidate/output 均为 32、assistant targets 非零，并实际调用正式公开 YF64K tokenizer 的 `Tokenizer.from_str`（tokenizers 0.23.3），新 9 项测试通过。原始公开 tokenizer 读取 4,746,730 字节，生成后受锁定夹具的实际输入读取 9,502,480 字节；私有语料和 QA 读取仍为零。这证明有界输入到非空样本的合成链路，未证明语料质量、真实授权或正式 release。

提供器中三个 helper 还以真实 `yuformer_sft` 包导入方式重新执行 46 项所有权、协作锁、解析和异常清理测试并通过；不把之前平铺模块的通过结果继承给包内新字节。生产 issuer、environment、输出封存和其余七个 worker adapter 仍未放行。

固定保留检查点的单次只读 metadata 诊断读取了 1,559,755 字节；旧 parser 在对象图逻辑预算处拒绝，张量、控制 payload、私有后训练语料与 QA 均未读取。该读取范围已耗尽，未保留原始 metadata 快照；未修改训练或轮询 GPU。此前报告中的“checkpoint 读取零”仅属于当时的合成 fixture 范围，不能扩大到整天的这次单独诊断。

root 加入更接近规模的合成线格式：835 states、6,000 storage rows、6,000 tensor chunks，由实际 Torch metadata 类生成 970,485 字节 pickle。它依次暴露 memo 50k 与 opcode 300k 的独立限制。最终 graph-v4 使用明确的逻辑上限，仍保留每个解析子进程 AS 128 MiB、CPU 3 秒、raw 8 MiB、literal 总 6 MiB、深度 64；22 项标准库回归包括真实 VM 对 allocation/opcode/memo/别名遍历上限的拒绝测试。另一组两个 CPU 测试分别是一个真实 tiny DCP writer 正例和一个上述实际类线格式正例，均通过；后者不是一次真实 DCP writer，也不是实际预训练检查点资格。

纯标准库 native control 工具最初因旧夹具 metadata cap 32 MiB 超过 worker 8 MiB 而在解析前拒绝，并非缺少 observation 字段；root 撤回该早期推断。修正后又在两次 metadata 子调用后暴露 tuple `SCALARS` 与 list rosters 相加的 `TypeError`。新版本以展开 tuple 遍历修复，17 项标准库回归和 3 项 CLI 测试分别通过，正例与损坏 RNG 负例均实测完整 337 次子调用、335 个控制项和九类 IPC 通道。全部仍为合成格式资格，不是实际 RNG 引擎恢复或完整 Adam moments 验证。新的组合版本已另行通过 22 项标准库测试和 4 项 CPU/CLI 测试：前三项复核335项/337次子调用及负例，第四项把835 states/6000 rows合成线格式穿过真实 framed child 与 parent summary 校验。四项不等于四次完整训练恢复。

RL root 独立反例首先得到 1 PASS / 2 FAIL / 1 ERROR：旧审计用 double population variance 阈值，训练用 float32 population std 阈值，既会拒绝可训练的小差异，也会接纳 float32 已舍入成常量的组；有限 double 超出 float32 范围还会在描述性方差中溢出。修复沿用现有训练 classifier，保留 legacy variance 字段只作描述，并对超大 JSON integer 的 reward/KL/importance ratio 结构化拒绝。训练 epsilon 不变。47 项专项通过，包含 root 最初失败的四个独立用例及八个 stage 的新依赖失效检查。

该修复给 diagnostics 增加了 objectives 依赖，因此数据 implementation closure 从 29 个文件增为 30 个（含 helper 本身），所有旧数据状态需要重新构建，不能重签旧 PASS。CPU/GPU runtime 与 native dependency 的环境绑定仍须独立核验。Main 完整回归已通过1002/56；最后发布另做391保护项、Git index 审计和远端提交核验，发布身份由外部记录保存。


## 正式启动前尚待完成

- 数据：以新30文件实现身份重建 raw→global→curation→audit→pack，完成来源使用条件、教师、去污染、语义质量、配比与正式 release；旧候选计数不等于已获准训练的数据量。
- CPU 入口：bridge 的10项只证明合成接线和清理，真实 root issuer、环境/动态库与 tokenizer loader attestation、输出封存、其他七个 adapter 仍待实现及独立资格；不能将 fake callback 当权限证据。
- 模型与八卡：PT→16K→64K→能力与资源交接完成后，使用实际最终基模，验证完整构造、加载、forward/backward、吞吐、显存、SIGKILL恢复和离线指标；当前没有占用预训练八卡。
- RL：先保留严格 lag0、完整组和精确权重 ACK 的参考闭环。高效外部 rollout 后端、完整模型在线权重同步、匹配算力的能力收益仍待测；函数式代码 grader 保持 `GRADER_BLOCKED`/reward `None`。

已锁定的64K模型配置仍为 RoPE base5M；SFT正式配置会逐项比对 admitted base 的 RoPE、注意力与容量，不将8K pack长度误当基模容量。此为公开配置与校验代码复核，未读取新训练状态、运行新能力评测或变更实际配方。

对应 [Main源码映射](metrics/posttrain_cpu_qualification_20261213_v75.json) 与 [独立诊断范围](metrics/posttrain_readiness_diagnostics_20261213_v75.json)。预训练状态仍以 [12:46半日报告](PRETRAIN_HALF_DAY_REVIEW_20261213T1246.md) 为准，本轮无额外 PT/GPU进度轮询。
