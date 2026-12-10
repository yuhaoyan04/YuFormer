# V58：独立缓存采样与 GRPO/DCP 联合验证

Main 最终源码完整 CPU 回归 **700 PASS / 21 subtests**。隔离候选也为 700/21；五项独立 CPU controls 已在 Main 重跑并由 root 核对实际产物。正式 SFT/RL 尚未启动，数据 release、完整生产构造器、GPU 与能力门禁仍开放。

## 实际完成的链路

独立 spawn 采样进程使用原生 tensor KV cache，连接 schema4 journal、真实 GRPO/Adam/非恒定 LR、tiny native DCP 保存，以及 manifest/head/worker incarnation/sync epoch 绑定的权重安装 ACK。定向实测连续完成三次 optimizer update，其中包含低方差组过滤与补采样。奖励是合成的首 token 奇偶规则，模型很小，单 rank 新运行；这不证明自然语言奖励质量或任务能力。

`sampler_mode` 成为必填训练身份字段：`legacy_callbacks` 保留既有双 rank/恢复路径；`owned_pool` 使用独立采样池。两者各自校验 selector 集合与 recipe/source/run/DCP 身份。旧身份不自动迁移。新的 owned-pool 路径目前只允许 fresh DP1；同次运行恢复另行开发，不能借用 legacy 的恢复结论。

| 验证 | 实际结果 | 范围 |
|---|---:|---|
| C10 cached GRPO 定向 | 19 PASS | 三次真实 tiny CPU 缓存采样、GRPO、DCP 安装/ACK |
| C12 集成定向 | 89 PASS | 显式模式、身份拒绝、dispatch/zero-variance、DCP |
| C12 legacy DP2 与 owned-pool | 6 PASS | 真实 torchrun 双 rank 连续/恢复对照，另测新单 rank 路径 |
| 隔离完整套件 | 700 PASS / 21 subtests | 3,344,629,760 B 最大采样进程树 RSS |
| Main fresh 完整套件 | 700 PASS / 21 subtests | 3,373,789,184 B；1,660 个采样点；474 外层 pins |

两次完整套件源码前后稳定、controller/child exit 0、结束后无后代。隔离实际通过的 15 个 RL 文件经原 Main baseline 和资格 SHA 比对后应用，随后独立执行 Main 全量回归。Main 运行闭包的 272 个仓库相对路径 SHA 见[机器指标](metrics/posttrain_cpu_qualification_20261210_v58.json)。各定向和独立 control 不与完整套件计数相加。

双 rank 连续两步与一步后恢复再一步对比权重、optimizer、LR、游标和 journal/ACK；其固定 teacher-forced response 与合成 reward 资格仍限 Trainer 方法壳。旧 parity artifact 的 RNG 摘要覆盖 rank 0，不能扩展为每 rank 独立 RNG parity。

五项 fresh controls 包括 native-key CPU reference restart、driver 21 项、durable restart、zero/infra、五例 CPU prefill reuse。前两组恢复实测各 8 次 optimizer update、4 个受控 SIGKILL，zero/infra 为 4 次 update、2 个 SIGKILL，恢复参数零差异且 optimizer/counters 一致；zero/infra 拒绝不推进 optimizer。Prefill 的 seeded response、forward token 数和 <1e-5 数值误差已核对。见[独立核验](metrics/posttrain_controls_root_verification_20261210_v58.json)。CPU-reference checkpoint 与新 tiny native DCP 是分别验证的路径，不能拼成生产 GPU 恢复资格。

## 排查过程中保留的失败

- C2/C3：fixture budget 不合法，以及 parent/child 的 serialized config wire 字段不一致；startup cleanup 曾掩盖首个异常。改用严格 wire 编解码并保留原始失败。
- C4/C5：worker 权重安装拒绝被误报成 ACK schema 错误。增加 request-bound `REFUSED` 诊断后定位到 fixture 与生产 weight digest 的 tensor header 编码不同。
- C6/C7：fixture 修正后漏 import；修复后发现正常 DCP admission fence 导致 worker 退出。只把明确的临时 fence 转成等待；损坏 ACTIVE 身份仍终止。
- C8/C9：真实第二次更新和 ACK 已完成，第三次失败来自 initial/refill ordinal 0 的 task ID、cursor 与 seed 冲突。journal 正确拒绝不可变 ID 重用；fixture 采用显式域分离，未放宽 budget 或重复 ID 检查。
- C11：源码交付残留括号导致 collection 失败；C12 删除该括号，新增源码闭包 AST 检查，再执行全部验证。旧失败回执均保留。

## 数据审核辅助链路

有界 reader 的 10 项合成测试通过，区分 JSON metadata 与 JSONL 流，限制打开前角色/大小、累计字节、行长和输出，校验 fd 身份、SHA、EOF 与异常关闭。真正 tiny producer→selector→locator 的两项联合测试通过；14 项 mask fixture 验证 assistant/tool/EOS、pack-global next-token shift、位置重置与 padding。

先前 mask 审核器有 tuple 解包、局部标签代替 pack-global target，以及新测试误导入旧 worker 三个问题；这些是审核器/测试问题，未据此认定真实数据 mask 错误。最终测试绑定相邻模块的路径与 SHA。另一次 11 项旧 selector fixture 回归有 4 failures/4 errors，原因是手写 receipt evidence 不符合真实 producer；真实 producer 联合测试仍通过。旧负例须换成真正 producer 输出后才能证明对应拒绝路径，不能降低 validator 来使手写 fixture 通过。

上述均为合成验证；真实样本 pilot、答案语义与逐样本 mask fidelity 尚未完成。来源/数组的既有全量机械审核和 160.85 万条 hash-only frame 构建证据见[V56](POSTTRAIN_PACK_ACCOUNTING_20261210_v56.md)与[V57](POSTTRAIN_DATA_EVIDENCE_20261210_v57.md)。快照源码与资格范围见[审核指标](metrics/posttrain_data_audit_20261210_v58.json)，源码归档不自动构成独立可运行的数据发布包。

## 下一门禁

1. 按冻结抽样框执行分层真实样本审核，结合来源/use、语义、mask 与评测去污染，签发正式混合和 release。
2. 独立采样池同次运行恢复、完整 Trainer/parent provenance、实际模型权重分片安装。
3. PT 和长上下文完成后，在资源交接下验证 GPU/FSDP/NCCL、rollout 吞吐与恢复；strict-lag0 CPU loop 不等于高吞吐异步 rollout。
4. 对固定评测做 base→SFT→RL 成对比较，确认指令遵循、数学/代码与 agentic 能力及退化。

本次没有新增 PT 观测或改变其执行源码、数据、环境、租约。最近完整 PT 复核仍为 2026-12-10 12:46 UTC：200,520 步、87.04%，4K decay，16K/64K 未启动；下一检查按半天频率执行。
