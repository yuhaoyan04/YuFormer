# YuFormer 后训练框架 V50 CPU 资格报告

**状态：** `PASS_CURRENT_MAIN_COMPLETE_CPU_SUITE_NOT_GPU_RELEASE`。这是主源码上的完整 CPU 回归和小型机制资格，不是生产训练放行。

## 结果

2026-12-10 的 fresh Main full suite 实际通过 **585 tests、14 subtests**，耗时 **112.17 秒**。V50 运行记录为 `main-postintegration-v50-full-a2/status.json`（SHA-256 `224cc35da7c7a498306de16b9e4670b76102c1af0b8687a156bb7b36571b2b5c`），full-suite log SHA-256 为 `688de4ac62b213c59acad4de40b0647804117b73fd413c79c1bd3e1b694a6e7a`。记录了 **292 source pins**；运行期间 pins 稳定，没有遗留子进程。父进程与后代 RSS 采样最大值为 **3,249,598,464 bytes**，共 1,084 个采样点。

相关机器可读回执：`report/metrics/posttrain_cpu_qualification_20261210_v50.json`。这份完整测试结果不能替代 1.52B GPU 训练、FSDP/NCCL、完整 Trainer 构造或能力资格。

另有两项真实双 rank CPU 回执：SFT Gloo/DDP 与 native DCP resume 为 `report/metrics/sft_native_distributed_current_20261210_v50.json`，RL actor 的 Gloo/DDP 为 `report/metrics/native_rl_actor_current_20261210_v50.json`。它们是各自限定的 CPU 机制观察，详见“已验证范围”。

## 修复的训练状态问题

### AdamW 空状态不应产生虚拟更新

TorchTitan v0.3.0 的 `OptimizersContainer.state_dict()` 会调用 `init_optim_state()`。该函数为懒创建的 Adam 状态做一次零梯度、零学习率 `optimizer.step()`。参数值不变，但 Adam step 变成 1。对计划步数为 0 的新训练状态，这会造成 Adam clock 与 scheduler epoch 不一致。

SFT 的 clocked optimizer adapter 在首次 checkpoint 时直接建立 step=0、零 moment 的 AdamW 状态；它检查待处理 gradient、FQN 参数归属、状态字段、dtype/device、step 与 scheduler epoch。它不会调用 `optimizer.step()`，并验证模型参数版本没有变化。V50 full suite 中的真实 tiny optimizer/manager/DCP tests 覆盖了 virgin step-zero save、full DCP method restore 及正值 checkpoint 后的下一次更新连续性。

TT 的公开 `load(step=0)` 仍按上游规则仅恢复模型。测试单独调用 manager 的 DCP 方法检查完整 step-zero payload；这项观察不等于公开 `load(0)` 支持完整训练续跑。

### Moment 和 checkpoint clock 防线

SFT checkpoint 边界会验证每个 Adam 参数的 step 与 scheduler epoch 一致、moment 有限、`exp_avg_sq` 和 AMSGrad `max_exp_avg_sq` 非负，并要求 step=0 的 moments 全为零。输入的 flat state 在加载到 live optimizer 前检查；直接 optimizer-load fixture 验证损坏状态被拒绝且 live optimizer 未被修改。输出路径会在保存前检查相同的完整状态约束。

完整 manager DCP 加载失败不提供内存原子回滚保证。PyTorch DCP 会先对 `Stateful.state_dict()` 返回的目标 state 执行原位载入，再调用对应 `load_state_dict()`。因此，失败的整体 DCP 恢复可能已经改写部分内存。安全契约是 poison manager 和 Trainer，拒绝后续 checkpoint save/load、训练更新和 state export；需要从先前有效 checkpoint 在新进程/新 Trainer 恢复。测试不声称 DCP 已撤销部分写入。

### DCP 失败类型和 fail-stop

已安装 PyTorch 的 `torch.distributed.checkpoint.api.CheckpointException` 直接继承 `BaseException`，不是 `Exception` 子类。manager 对 DCP restore/save 异常执行 rank outcome 协议、poison 状态，并在需要时原样重新抛出 `CheckpointException`；`KeyboardInterrupt` 和 `SystemExit` 原样交由 supervisor 处理，不转换成普通 checkpoint 错误。同步 DCP 的缺失状态条目有真实 fixture 覆盖，并检查失败后拒绝复用。

这项结果仅覆盖同步 CPU DCP 机制。异步 staging/upload future 的端到端错误注入和恢复仍未资格化，不能从同步 DCP 测试推断 async future 生命周期安全。

### LR 恢复保留公开 API 和 DCP 语义

学习率 scheduler 的公开 `load_state_dict()` 会按恢复的 `last_epoch` 立即设置 optimizer group LR；Standalone resume regression 验证了该契约。DCP 使用排序后的 Stateful key 加载，`lr_scheduler` 先于 `optimizer`。因此 SFT manager 只在 native DCP load 期间临时延后 scheduler 对 group LR 的写入；`finally` 总会清除 defer 标志。随后 optimizer 恢复序列化 LR，manager 在所有 state 加载后检查 LR、Adam step、scheduler epoch 和 Trainer step。这样坏 checkpoint 的负值/陈旧 LR 不会被 scheduler 覆盖，常规 scheduler API 也保持可用。

### 首个完整运行的回归与修复

首轮 V50 full suite **583 passed、2 failed、14 subtests**。第一处失败是 standalone scheduler restore 留下 `.999` LR，而下一步期望 `.013781152949374527`；第二处是 target-guard shell fixture 缺少 `device` 及合法 optimizer/scheduler clock。V8 保留并修复了这两项：standalone LR API 恢复 group LR；只在 manager DCP 范围 defer；target-guard fixture 使用真实 tiny clocked optimizer/scheduler 和有效 step=1/epoch=0。随后完整 Main suite 达到 585 passed。未降低生产 guard。

## 已验证范围

- **完整 Main CPU suite：** 585 passed、14 subtests；V50 status 保存了 292 个源码与外部证据 pins。
- **SFT 双 rank：** 两个真实 CPU 进程、Gloo/DDP、真实 `SFTTitanModel`、packed loader 与 TT `ChunkedLossWrapper`；每 rank 两个 local microbatch，rank/microbatch 的 assistant targets 不等，比较使用一次全局 denominator 的 DDP 梯度与 serial global CE/AdamW 更新；同步 native DCP 恢复下一步。该 harness 没有调用 `Trainer.train_step`，不证明 FSDP2/NCCL、GPU async save 或 SIGKILL resume。
- **RL actor 双 rank：** FP32 Gloo/DDP、不等 action 长度、dummy-only rank、全局 action-token normalization、累积对照及同步 native DCP 的 model/Adam/counters 下一步一致。没有覆盖生产 admission、RNG/rollout cursor 接线、FSDP2/NCCL/GPU、async DCP、SIGKILL、吞吐或能力。
- **Checkpoint manager tests：** 使用真实小型 manager、optimizer/scheduler 与 DCP API；Trainer 部分通过实际方法调用或 tiny `Stateful` fixture 验证。它们不构成真实 SFT/RL `Trainer` 完整构造器或生产规模模型资格。

## 仍需独立放行

1. 八卡生产路径上的完整 Trainer/模型构造、FSDP2/NCCL 和真实 1.52B 权重/optimizer state。
2. Full-size DCP save/load 与 SIGKILL 后的参数、Adam、LR、RNG、dataloader/window cursor 原子恢复。
3. 异步 checkpoint staging、后台上传 future 报错和所有 rank 一致 fail-stop 的故障注入。
4. DTensor virgin zero-moment 的真实状态布局、`fused_opt_states_bf16` hook/step dtype 与 AMSGrad GPU kernel 的对照。V50 CPU fixture 不证明这些 GPU 实现。
5. GPU HBM 峰值、吞吐、16K/64K 实际能力、在线 rollout 与 dispatch/install ACK 完整闭环。
6. 数据 release 的语义质量、teacher/history 真值、污染和 use-rights。CPU optimizer/DCP 资格不解锁数据训练。

---

**证据边界：** 本文与 V50 metrics/status 和源 pins 一起审阅。不要将 `PASS_CURRENT_MAIN_COMPLETE_CPU_SUITE_NOT_GPU_RELEASE` 改写为生产训练或能力 PASS。
