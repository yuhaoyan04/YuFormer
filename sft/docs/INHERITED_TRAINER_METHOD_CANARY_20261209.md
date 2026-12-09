# SFT 全局监督数边界与真实 TT 方法体补测

本次在两个真实 CPU rank 调用 SFT adapter 和安装版 TorchTitan train_step/forward body，使用真实 tiny SFT 模型、TT ChunkedCE、GuardedAdamW、SFT scheduler。构造器由手工属性替代，checkpoint wait 为 no-op；DDP no_sync 累积并在真正 TT clip 边界显式 SUM，不能据此宣称生产 FSDP2/NCCL/GPU 或 checkpoint 资格。

旧源码全空监督反例在两个 rank 均得到 denominator[0,0]、无异常、参数改变、scheduler0→1。规范 packer 会避免整批全 padding，runtime 仍应拒绝这类输入。新 SFT adapter 每 update 重置 guard，在第一次真正 forward/backward 前检查 TT 已 across-rank/accum SUM 的正整数 scalar；每 update 增加一次 scalar 同步，GPU 性能待实测。零目标现在早拒，两个 rank 参数与 scheduler 均不变；不会消耗一次 optimizer 更新来掩盖坏 batch。

正常 fixture 的两个 rank 局部 targets 为[3,1]与[2,0]，包含 EOS0 和一份全 ignore microbatch；全局分母6，真正 clip 一次、Adam step1。preclip 梯度与串行全局 CE 最大差2.98e-8，参数最大差7.45e-9。actual-method-v6 child/outer0；[原始数值回执](../../report/metrics/sft_actual_trainer_method_cpu_20261209_v6.json)与[真实执行控制器](../../report/metrics/sft_actual_trainer_method_cpu_execution_20261209_v6.json)分别保存。

修复后完整 SFT/RL suite479passed、7subtests、96.36秒；其中8项守卫/生命周期 unit controls 与 full 重叠，不能相加，也不能把 lifecycle fixture 的模拟调用当成真实训练。上述独立方法体 canary 才是数值证据，仍不是生产构造或 GPU 证明。初始调度器class/module误接、DDP chunked/tied-head重入冲突、过宽attempt名字替换与原全空更新失败均在[失败历史](../../report/metrics/sft_actual_trainer_canary_failure_history_20261209.json)保留。

原 v1 canary plan 未运行，其 SUM hook 设计已被实际 v3 错误推翻；当前方案使用显式局部累计/SUM，不能继续把旧计划当实现。后续 GPU handoff 仍需真实 SFTTrainer 构造、完整数据/release/loader/DCP 恢复、FSDP2/NCCL、吞吐及故障 canary。当前 PT 执行源、安装环境和八卡租约保持冻结。
