# V60：采样进程恢复与 journal 一致性

Main 最终源码与隔离候选均 **704 PASS / 21 subtests**。Main 五组独立 CPU controls 已重新执行并核验。正式 SFT/RL 未开始，生产 GPU、完整 Trainer 构造器、正式数据 release 与能力门禁仍开放。

| 实测 | 结果 | 资格范围 |
|---|---:|---|
| C19 定向 | 83 PASS | schema4 worker、低方差、recipe、真实 WAL 交错与恢复 |
| C19 隔离完整 | 704 PASS / 21 subtests | 包含真实 CPU torchrun 双 rank 连续/恢复对照 |
| Main fresh 完整 | 704 PASS / 21 subtests | 272 仓库源码 pins、317 外层 pins；最大采样树 RSS 3,332,767,744 B / 1,701 点 |

Main 与隔离均 controller/child exit 0、源码前后稳定、结束后无后代。七个 RL 文件经原 Main V58 baseline、隔离实际执行 SHA 比对后应用，再独立执行 Main 回归。当前运行闭包完整绑定仓库源码与外部依赖；198 个历史候选/计划/patch 的重复 provenance 保留在旧回执与 CAS，移出新执行闭包，避免不断累加到 pin 上限。[完整指标](metrics/posttrain_cpu_qualification_20261210_v60.json)。

## 恢复与并发边界

`owned_pool` 的 tiny CPU 单 rank 路径现在验证了 fresh、ACTIVE durable head 恢复，以及 marker 完整但安装未完成的 pending 更新恢复。新 incarnation 与更高 sync epoch 先登记；worker 保持 fenced，安装 journal 选定的完整 DCP 并返回精确 ACK 后才激活。恢复过程不自行推进数据游标。真实安装拒绝的测试确认参数、Adam step、scheduler、ACK 和游标不继续推进；旧进程/ACK、step/manifest/cursor 不匹配均拒绝。

三处状态边界分别验证：

1. `claim` 在现有 `BEGIN IMMEDIATE` 内、`ready()` 前分类已知 DCP 过渡，返回专用的暂时 fence；RECOVERING/未知状态和损坏 ACTIVE 身份仍终止。
2. 服务循环将多次 journal 查询放进同一个可嵌套 deferred read snapshot。真实第二 WAL 连接在首次 ACTIVE 查询后提交 INSTALL_PENDING/head/ACK 变化，本次读仍一致，下次返回 WAIT，不把混合视图误报为身份损坏。
3. `NativeRolloutWorker` 的同步 pre-claim 身份检查也使用 snapshot；不把 await、采样或等待 worker lock 放入 SQLite read transaction。snapshot 与 claim 之间的正常切换由事务内的 typed fence 处理。

安装与 coordinator 的静态协议复核确认其查询发生在 fenced 阶段，激活等待当前 worker 的安装 ACK。该复核与实测范围分别记录，不将静态判断写成故障注入通过。

`legacy_callbacks` 双 rank 路径保留。其固定 teacher-forced response/合成 reward 的恢复对照与新独立缓存采样路径是不同证明；旧 parity artifact 的 RNG 摘要只覆盖 rank 0，不能扩展为每 rank RNG 资格。当前 deterministic provider 的连续/恢复比较覆盖 task seed、cursor、response、behavior logprob、reward 和最终 tiny actor；任意外部 provider 仍需证明 seed 不依赖恢复 epoch/incarnation。

## 独立 controls 与限制

五组 Main fresh controls 包括 native-key CPU reference restart、driver 21 项、durable restart、zero/infra 和五例 tiny CPU prefill reuse。两组恢复各 8 次 update/4 个受控 SIGKILL；zero/infra 为 4 次 update/2 个 SIGKILL，并验证拒绝不推进 optimizer。恢复参数零差异、optimizer/counters 一致；prefill responses、forward token 数及 <1e-5 数值误差通过。[独立核验](metrics/posttrain_controls_root_verification_20261210_v60.json)。这些 controls 的 CPU-reference checkpoint 不能与另一组 native DCP 方法壳测试拼成生产 GPU 恢复证明，计数亦不相加。

历史失败全部保留：C13 未覆盖 pending transaction 在 reopen 后变成 RECOVERING；C14 扩大回归暴露服务 ACTIVE 检查与 claim 之间的过渡竞态；C15 完整回归遇旧 fake 缺恢复上下文；C18 定向遇旧 fake 缺 snapshot 接口。后两项通过补齐 fake 合同修复，保留原有拒绝断言。C17/C18 的新 snapshot 修复分别有真实 WAL 交错测试，未通过吞掉所有 ValueError/StaleLease 来掩盖竞态。

仍待验收：完整生产构造器/parent provenance、1.52B 权重分片运输与安装、GPU/FSDP/NCCL 吞吐/恢复、高吞吐异步 rollout、生产 provider 种子合同、正式数据与 base→SFT→RL 成对能力评测。当前 strict-lag0 tiny CPU 系统不能证明这些范围。

数据最新进展见[V59](POSTTRAIN_PILOT_FRAME_AUDIT_20261210_v59.md)。本次未新增 PT 观测，未改 PT 执行源码、数据、环境或租约。
