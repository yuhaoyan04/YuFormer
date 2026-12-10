# 异步后训练边界对照（2026-12-10）

本文件为在线官方文档阅读和下一步设计，不是新实验或依赖安装。当前本机仍为Torch2.14.0+cu126/TorchTitan0.3.0；网页latest是移动版本，不能当作本机API资格。

[PyTorch官方异步DCP教程](https://docs.pytorch.org/tutorials/recipes/distributed_async_checkpoint_recipe.html)本次页面标2.15。其示例在参数更新前等待staging完成，在下一次save及退出前等待upload完成，并限制一个未完成保存。两future分别保护“复制出的训练安全快照”与“保存完成”；GPU→CPU拷贝完成不代表持久checkpoint可提交。

[verl V1 Async Trainer官方文档](https://verl.readthedocs.io/en/latest/advance/v1_async_trainer.html)页面标Last updated12/03/2026。它在模型保存与dataloader/TransferQueue保存都成功后才更新最新marker；异步恢复会重发未完成session并保持完整group。其partial rollout允许同一轨迹跨模型版本，因此同时监控轨迹version跨度、最新版本lag与最旧版本lag；outstanding与watermark防止完成队列无限累积。文档默认配置不是本项目采用值。

本项目据此保留以下工程顺序：先strictlag0、K1同步durable事务，分别验证DCP完整marker、journal恰好一次commit、worker安装ACK与cursor激活；未完成前禁止下一窗口或把部分上传当durable。随后独立注入staging/upload future故障、shutdown及SIGKILL，并记录rank一致失败和超时监督。只在完整恢复与实际八卡数值/内存/吞吐通过后，才研究K>1、lag控制与partial rollout；届时需要token级behavior logprob和policy版本来源，不能只记一个trajectory末版本。

这是一项设计推论：工业框架提供异步能力不意味着本机依赖、模型或质量已达标。当前外部verl/SGLang依赖锁仍BLOCKED，原生CPU参考loop与生产RL完整Trainer/FSDP/NCCL是不同范围。八卡资源继续服务PT/context。
