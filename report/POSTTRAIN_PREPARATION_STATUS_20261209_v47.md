# 后训练准备状态：2026-12-09 v47

当前主代码完整 CPU 资格于 21:04:41 UTC 生成：**512 passed / 14 subtests，83.84 秒**。代码与证据闭包共 252 个 pins，包含仓库代码及外部控制器、计划和历史回执；运行前后身份一致。实际工具 outer、controller、pytest 均退出 0，同次运行的双 rank SFT/native DCP 恢复与 RL actor 报告已收集。owned descendants 采样最大 RSS 3,258,503,168 B，190 次离散采样，不是连续内核峰值。

机器证据见 [v47 组件快照](metrics/posttrain_parallel_integration_20261209_v47.json)，SHA `894ea9f90bf9b31198c76f0429e35dd9b01b832b133221ddecad3d26c106e7d0`。V46.1 的五项 RL 测量按自身源码与日志哈希复核，保留原日期复用，没有重跑，也不把多个套件数字相加。正式 GPU SFT/RL 尚未启动。

## SFT 实际接线

相对 V46 基线，本轮仅修改三个既有 SFT 源文件并增加三个文件。`materialize_curated_packs.py → build_packs → PackedSFTDataLoader(qualification_only=False)` 已接通 blocker registry、pack identity、完整 record roster 和 release evidence 校验。六类外部证据覆盖 review、quarantine、teacher target、history supervision、split contamination、use rights，绑定选中集、覆盖范围、方法及其资产哈希、未解决问题计数和限制。

这些检查验证证据的契约和身份；尚无实际训练选中集的完整六类签发证据。合成 fixture 可用于测试加载与拒绝路径，不能代替真实内容审查或许可判断。当前 UltraIF registry 只含两个已知 sample-ID hash，并绑定指定 normalized asset SHA；不逐条重验 registry 中记录的源行字节，不代表其他行正确，也不是全池错误率。

V5 独立 targeted 测试实际 5 项通过，覆盖合成 pack、EOS、监督 targets、cursor 恢复、release 拒绝和启动失败资源清理；V4 的 18 项标准库与另一次 4 项 loader 测试分别保留。V2 的 12/14 失败、六字节 stat-only 反例、冻结目录漂移与恢复均保留。主代码资格以本轮 512/14 为准，真实数据 release 仍 OPEN。

## 数据实际进展

正式 V5 池未替换：SFT train/validation/test = 1,597,636 / 5,451 / 5,455；RL = 17,571 / 132 / 208。GPQA/HLE/IFEval 仍仅作隔离评测与污染参考。ToolACE 11,300 行身份修复已完成，全部仍为 review；旧数据和回执没有改写。

xLAM 固定 revision `26d14ebfe18b1f7b524bd39b404b50af5dc97866` 的全量 typed call-completion 转换已完成。单遍读取 96,116,570 B 并验证官方 LFS SHA `4ef5c6f0dc552f2231f93f5853a9ef431e9e806d7aa514d0f6b615606ce576c6`；60,000 行全部进入 review，结构 quarantine 0，合计 100,011 个 call、168,870 个 available-tool entry。review JSONL 为 144,862,986 B / SHA `a9631cb1934ad820bf24ebc497a195b35b4af866933b3bd423d1a9e0ecd72c2d`，原始内容不入 Git。

实际转换耗时 14.876106 秒，工具 outer/controller/child 均为 0，源码身份稳定、无自有后代；parent+descendant RSS 299 次采样最大 47,267,840 B。之前 V8 的 14 fixtures、V10 的 17 fixtures 与 metadata preflight 分别记录，不混入全量数据数字。输出哈希在写流中计算，没有重读 145 MB 输出。

全量发现 260 行存在重复 tool schema name，147 行答案工具名有歧义；统计范围是行，不能把两数相加当独立问题行数。所有行的答案语义、工具执行、可选默认值、模型渲染及训练发布均未验证。该源只有 query→calls，没有真实 tool observation/final assistant；不能伪造这些字段进入共享 trajectory validator。后续先解析重复 schema 是否相同/冲突，再做按问题类型分层的内容审核与独立渲染。4 行定向内层读取只说明那 4 行的结构，不代表全量语义合格。

## RL 隔离候选与真实缺口

双 head 协议独立 20 项标准库测试通过，修订 incarnation/epoch、连续 lineage、snapshot cursor、重复 checkpoint ID 与保存背压语义；它仍是内存状态机，不是 SQLite journal/DCP 恢复结果。K 是保存频率，不能独立保证 rollback≤K−1；真正更新前须按 online 与最后完整 durable head 的距离背压。

TensorCachedSampler 独立 16 项 tiny YuFormer CPU 测试通过，使用真实模型与 KV cache，覆盖采样/LP、EOS/截断、同 seed 重试与权重/buffer/mode 漂移拒绝。候选未合入主 runtime；KV 算式仅 nominal reservation，不是 allocator/HBM 峰值上界。当前实际 journal 的 v1 ACK 只有 version/weight SHA，缺 worker incarnation/sync/head/contract 绑定；真实 journal→sampler worker 接线正在隔离实现。结果语义哈希与 delivery provenance 必须分清，不能同时声称跨 incarnation 字节幂等又把 incarnation 写进同一 payload hash。

严格 runtime 已暴露 TorchTitan step-0 lazy Adam materialization 的虚拟 step1/scheduler0 问题。修复候选在审查，现有 clock gate 不放宽；真实 Trainer constructor、完整分片 DCP/CheckpointManager、初始保存、恢复与在线权重安装 ACK 仍须单独验收。CPU reference 的 256 MiB state.pt 上限不能直接扩大来充当 1.52B 生产方案。外部 verl/SGLang 环境锁仍 BLOCKED，未修改活跃训练环境。

## 训练准入与监控

正式后训练仍依次等待：选中数据全量身份/六类真实 evidence/监督与去污染/许可 gate；真实 Trainer+checkpoint+journal+worker 全链路；1.52B GPU 数值、内存、吞吐、同步和故障恢复；PT→16K→64K 真实能力与资源交接。CPU tests 证明机制，不证明模型能力提升或训练效果。

最后 PT 实测仍为 12月9日12:46:12 UTC，4K decay，总标签预算完成83.568821%；本轮没有 PT/GPU 新观测。下一次完整检查为12月10日00:46:12 UTC，八卡继续服务预训练。旧时点 ETA 剩约6.08天，含未执行长阶段，不能当作当前测量或工期保证。

[异常案例库](../docs/engineering/INCIDENTS.md) 更新到132条近期+44条历史：新增 stat-only 身份盲区、越预算读取、源码冻结漂移、错误 fixture、计划门槛/ctime 算式不一致、真实 execute env 缺 attestation、旧授权票被复制等。失败不覆盖，UNKNOWN 不补造。发布仅包含代码、轻量聚合与无损源码快照；新样本、索引、checkpoint 和凭据不入 Git。
