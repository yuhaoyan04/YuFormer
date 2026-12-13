# V76 后训练数值与容量门禁

Main 已完成本轮修复与完整 CPU 回归。数据 release、正式 SFT/RL、完整模型 GPU 训练和能力收益仍分别验收。独立专项不累加进 Main 数字。

公开源码映射见 [CPU 资格记录](metrics/posttrain_cpu_qualification_20261213_v76.json)，独立基线与修复见 [诊断记录](metrics/posttrain_readiness_diagnostics_20261213_v76.json)。

## Main V76 CPU 回归

当前 Main 完整 CPU 回归为 **1026 tests / 62 subtests，PASS**。执行时间为 2026-12-13 16:01:52.495333 至 16:11:46.753421 UTC，总计 594.258088 秒；峰值 RSS 3,341,832,192 B。状态 SHA-256：`8b16c0b096becf8b3d27bfbf88dc14a743a4f677d27ec6226d8e245005e87b54`；日志 SHA-256：`308622769b3f1fa26eb12afbd885dbf6b6032dd398d238fb3b993c74bb9b50c5`。本轮没有子进程遗留，source pins 稳定。398 个计划 pins，运行时实际 401 个，其中 344 个公开源码 pins；公开映射由 root 从原始前后终态逐键导出。pytest 用时 591.61 秒，总控制器时间 594.258088 秒，未触及 600 秒上限。

本轮纳入五个文件变化：`diagnostics.py`、SFT `config.py` 与三个测试文件。

## 目标均值的数值边界

一个合成审计例发现 `statistics.fmean([1e308, 1e308])` 会在中间求和溢出，尽管每个 KL/importance-ratio 值有限。新实现保留正常 `fmean` 路径，仅在 `OverflowError` 时改用 `statistics.mean` 的精确比值路径；避免“先除再求和”造成最小 subnormal 均值下溢。训练公式和 epsilon 未改变。

独立基线为 **5 methods：2 PASS，3 error methods，5 error records**；修复后为 **9 PASS、6 subtests**。这些是专项合成回归，不代表训练目标或 rollout 数据的整体数值正确性已完成证明。

## SFT admission capacity 合同

`max_seq_len` 必须存在，类型必须是精确 `int`（拒绝 `bool`），且大于零；capacity 比较方向为 **current capacity >= admitted capacity**。基线 **15 methods：3 PASS、12 FAIL**，其中 7 个坏值被误接纳、4 个输入触发 `TypeError`、另 1 个无穷值虽被拒绝但拒因不准确。不能把 12 个失败统称为 12 次错误放行。修复后 **15 PASS**。

## 单独合成诊断与未解决接缝

- 自建 POSIX advice 文件探针：基线 1 PASS / 2 FAIL，主要是 fake fixture 遮蔽行为；修复后 3 PASS。正例限于自建 40,960 B 文件，hash + parse 总读取 81,920 B；同一个 owned FD 上观测到 11 次真实 OS advice 调用（1 次 `DONTNEED`、10 次 `SEQUENTIAL`）。这只证明 API 调用和 FD 身份符合夹具，不证明缓存变冷、RSS变化或生产输入性能。
- 真实 worker bridge 独立 **4 PASS / 0 skip**：实际 pinned worker、registry 和 CLI validator；32/32 候选有非零 assistant targets；未登记资产被拒绝；raw/receipt 与整个 attempt root 重叠在加锁/worker 前拒绝；raw 部分读取后撤销并关闭全部 FD。状态 SHA `9ea4e10e909091326991c668dc1b5c2c5b0f8e3ced6ab5980b1626116a97bb2e`，峰值 RSS 58,929,152 B。仅自建数据与 TinyWordLevel tokenizer，authority 仍显式未资格，返回 `WORKER_RETURNED_NOT_SEALED`，不等于实际语料质量或正式发行。
- 失败链保留：旧 3/4 参数接口不匹配；V4 首轮 2 PASS/2 ERROR 暴露测试 tokenizer loader 对已解码 str 再 `.decode()`；修正后 3 PASS/1 FAIL，揭示 99,500 B 撤销夹具小于实际 1 MiB hash chunk，不能证明部分读取。最终只扩大自建撤销夹具至大于库的 `CHUNK_BYTES` 并绑定该常量，保持库实现与原资源门禁不变，四项通过。
- 此前 fake bridge 的 10 PASS 仍只限接线/FD 清理；旧一次撤销 PASS 在 raw 前就失败，资格撤回。新正例和负例分别检查非空监督、读取分支和资源清理。

## 尚未关闭的门禁

生产数据 DAG、issuer/environment/输出封存、其余七个 adapter、完整 1.52B Trainer/GPU 构造与训练、GPU恢复、真实 rollout 吞吐和能力增长仍 OPEN。代码来源审查、synthetic fixtures、CPU admission 与实际生产执行分别是不同证据层级。

PT 进度只引用 2026-12-13 12:46 UTC 的既有半日报告；下一计划轮次为 2026-12-14 00:46 UTC。本轮没有额外 PT/GPU 进度轮询，后训练实际私有语料/QA/张量/控制 payload 读取为 0。原有一次独立 PT metadata 格式诊断 1,559,755 B 的 scope 已耗尽，不能作为新恢复资格。

工程案例 P252（有限均值中间溢出）、P253（SFT 容量声明类型）、P254（桥接接口和假阳性）已记录到[异常案例库](../docs/engineering/INCIDENTS.md)。

## 下一阶段启动顺序

1. 真实 worker 非空合成入口、部分读取撤销及输入/输出路径隔离已通过；继续实现并验收实际 issuer、环境绑定与输出封存，再集成可移植入口。
2. 按当前完整处理源码闭包重新生成 raw→global→curation→audit→pack，逐类做实际质量、去污染和 release 验收。旧 PASS 不补签新身份。
3. PT 完成 16K/64K 与能力/资源交接后，执行完整模型 SFT 的短程 GPU canary、断点恢复和 held-out 评测。
4. 在独立环境验收 RL rollout、权重更新和采样版本一致性，测量真实吞吐；函数式代码 grader 仍为 GRADER_BLOCKED/reward=None，不送入奖励。

现有 CPU 结果支持继续集成，不支持宣称后训练生产链路已全部可启动。
