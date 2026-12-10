# V50 框架修复案例与经验草稿

| 案例 | 观察/故障 | 修复与回归 | 经验 |
|---|---|---|---|
| Adam virgin checkpoint | TorchTitan 为构建 optimizer state 调用零梯度、零 LR 的 `step()`；参数不动但 Adam step 成为 1。 | SFT clocked adapter 直接建立 step 0 零 moment 状态，并用小型真实 optimizer/manager/DCP 测试恢复连续性。 | “参数值相同”不能证明 optimizer 状态相同；检查 step、moment、LR 与 scheduler epoch。 |
| Nonfinite moments | NaN/Inf moment 或负 variance 能通过只看 step/LR 的 checkpoint 检查，并污染后续更新。 | save/load 边界验证所有 moments 有限、variance/max 非负、step 0 moments 为零，失败即 poison。 | 仅验证模型权重或 optimizer step 数不够；要检查真实 optimizer payload。 |
| DCP failure 后的部分写入 | DCP 在调用 Stateful `load_state_dict()` 前会把 shard 写进 Stateful 返回的 tensor，失败不保证回滚。 | manager/Trainer fail-stop；直接 optimizer-load 仍验证校验发生在 live mutation 前；整体 DCP test 只要求 poison/refusal。 | 恢复协议必须定义失败后的进程生命周期。不要错误宣称整个 load 是事务回滚。 |
| `CheckpointException` 类型 | PyTorch 把 DCP planning/read 错误包装为直接继承 `BaseException` 的 `CheckpointException`。 | 管理器对 checkpoint 异常进行 poison/fence；监督信号 `KeyboardInterrupt`/`SystemExit` 仍原样退出。 | 只写 `except Exception` 会漏掉 DCP 的核心异常类型。核实安装版本源码和实际错误路径。 |
| Scheduler 与 optimizer 的加载顺序 | DCP 按排序 key 加载，scheduler 先于 optimizer；无条件写 LR 会遮住坏 optimizer LR。 | standalone scheduler load 正常设置 LR；manager 的 native DCP 窗口 defer，DCP 完成后统一时钟校验。 | 修一个 DCP 内部顺序问题时，保护公开 API 的既有语义，并对 defer flag 做 `finally` 清理。 |
| 方法 fixture 缺失字段 | LR pre-update guard 加强后，旧 shell fixture 没有 `device`、optimizer、scheduler 或合法 TT pre-step step。 | 构建真实 tiny optimizer/scheduler clock fixture；继续验证 all-ignored batch 不能复用上个 update 的正 target flag。 | 新 guard 测试应给出合法的前置状态，随后针对性触发拒绝条件，避免测试因无关 AttributeError 失败。 |

## 发布与资格建议

- 把首次 full-suite 的 583/2 失败与后续 585/0 通过同时保留，按源码和回执分开描述，不覆盖失败历史。
- 报告每个证明使用的路径：direct optimizer-state rejection、whole DCP manager rejection、two-rank DDP mathematical parity、公开 Trainer method guard，各自不互相冒充。
- 同步小型 CPU DCP 结果不能代表 async futures、FSDP2/NCCL、GPU kernel 或 full-size SIGKILL restore。相关门禁在单独实验拿到具体回执前保持 OPEN。
- 生产训练前先完成八卡实际构造器与 full-size checkpoint/RNG/cursor restore；再测 HBM/吞吐和 rollout/install ACK。预训练八卡权重/资源 lease 的所有权按当前交接记录核对，CPU PASS 不得触发 GPU 作业。
