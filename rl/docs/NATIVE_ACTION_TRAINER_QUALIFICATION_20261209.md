# 原生 action Trainer 接线与资格

2026-12-09：实际源码、执行记录及范围见 [v46 机器快照](../../report/metrics/posttrain_parallel_integration_20261209_v46.json)。当前完整 CPU 资格 489/14；七阶段结束无后代进程。此文描述候选接线，不是生产 GPU 准入。

## 更新契约

`RLActionTrainer` 通过独立 config/model registry 构造 actor；stateful loader 输出完整 `ActionUpdateWindow`。actor 与 runtime 共用输入 preflight。窗口全部 microbatch 使用同一全局 action-token 分母，DDP mean 与 SUM 按实际 reducer 处理。全局目标为零在 zero_grad/clip/Adam/scheduler 前拒绝；rank 局部零但全局正保留计算图。

factory 冻结绑定并验证模型参数与 optimizer/scheduler 归属；每次 forward 前再次 collective 检查参数、LR 与时钟。Adam 每个 trainable 参数的已初始化 step 必须为有限整数且等于 scheduler epoch；仅 epoch 0 可空。`from_trainer` 还要求外层暂增的 trainer.step−1 等于 epoch。Tensor step 按设备/dtype 聚合校验，GPU 开销未测。

checkpoint staging/preoptimizer hook 的 rank-local 失败必须全 DP success fence 后才允许 Adam。失败可已消费 RNG/梯度，因此实例标为 terminal，禁止继续更新或保存，恢复最后完整 checkpoint。TorchTitan 外层先增加 trainer.step，全局零窗口不等于完整 Trainer 无副作用 no-op。

## 计数与证据

trainer state 存复制的全局有效 action 数与 schema，不把不同 rank 的本地计数保存成同名普通 DCP scalar。`ntokens_seen` 是本地输入位置（含 padding），不是有效 action 数。

实际双 CPU rank 方法体 canary 本地 14/4、全局 18；与参考参数差 0；仅 scalar 的 DCP 3 文件/8,908 B 恢复为 18。测试通过 object.__new__ 注入属性，使用实际 train_step 和 CPU DDP adapter，明确替换 runtime factory；没有运行生产 Trainer constructor/from_trainer、FSDP/NCCL、完整模型 optimizer DCP 或 CheckpointManager。

TorchTitan optimizer container 的 state_dict 可能以零 LR 虚拟 step 初始化状态，不是纯观察。实际反例产生 Adam step 1/scheduler epoch 0；工厂现在拒绝这种偏移。检查失败不应再次调用有副作用 snapshot 掩盖它。

## 后续端到端门禁

journal 仍需独立接线。online policy head 与 durable checkpoint head 必须分别记录；同一整数 step 在回滚后可对应不同权重，需 incarnation/revision/SHA 和 fresh worker ACK 隔离。严格 lag0 限制行为策略年龄，周期 durable head 的距离定义恢复点窗口，两者不同。

DCP save 调用、目录存在或 CPU staging 完成不代表上传完成。只有完整保存和 manifest 验证后可推进 durable head；保留旧完整 checkpoint，处理未完成目录与回滚后旧任务。异步保存时不能仅按间隔 K 宣称最多回退 K−1 次；应按实际 online−last-complete-durable 距离背压和计量。

必须先完成实际 constructor/factory、完整 DCP、journal/ACK 及崩溃边界 CPU canary，再重跑受影响资格。生产 1.52B 还需实测分片字节/延迟、host/pinned/device 内存、同步安装 ACK 和吞吐。现有 CPU state.pt 的 256 MiB 上限不具备模型规模外推资格。
