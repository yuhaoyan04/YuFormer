# RL 构建入口的资格边界

`build_rl_trainer_config` 已存在于[RL config](../rl/backends/torchtitan/yuformer_rl_ext/config.py)，会将输入的真实 TorchTitan `Trainer.Config` 转换为 `RLActionTrainer.Config`，选择 RL optimizer 与 RNG checkpoint manager。V50 的“专用生产 builder / 完整 Trainer 构造待验”指尚未闭合的输入配方和生产调用链，不表示该函数不存在。

当前源码严格要求输入 dataloader owner 同时满足 `BaseDataLoader` 与 `ActionWindowDataLoader`，optimizer owner 精确为 `GuardedOptimizers`，checkpoint owner 精确为 `YuFormerCheckpointManager`，并启用 full-state checkpoints。SFT 的普通 packed loader 和新 SFT optimizer/manager 子类不满足该输入契约；不能把现有 SFT 配置直接交给此函数，也不能为接线而直接放宽 owner 检查。

仓库内的引用目前是函数定义、测试导入与 callable 检查，没有实际生产调用者。`RLActionTrainer.should_continue_training` 已有 pre-step admission 源码 seam，但这不证明真实生产构造器与训练循环已通过端到端运行。

后续需要提供真实 action-window source 的 typed base recipe 和调用入口，并验构造、更新与完整 DCP → journal durable commit → worker install ACK → cursor activation。新的隔离 bridge 候选和 tiny CPU installer 在实际调用及故障测试前保持未资格。完整 1.52B 分片权重安装、异步上传、FSDP/NCCL、八卡数值/内存/吞吐和能力仍须独立验收。

RL RNG 的 manager 注册和 config 接线已经存在；本轮相应 DCP 测试使用 tiny train-state fixture，不能扩写为生产 Trainer 的完整 RNG 恢复资格。V50 的 585/14 与各控制实验结论保持原范围。


V51补充：已新增[独立schema4 typed recipe](../rl/backends/torchtitan/yuformer_rl_ext/rl_dcp_recipe.py)与同步K=1 manager。真实tiny CPU原生DCP/journal/installer调用及恢复已通过，完整套件595/14；这取代“tiny installer从未实际调用”的旧准备状态。生产prompt source、配方身份全绑定与launcher、完整Trainer构造、真实policy-gradient更新耦合、1.52B分片安装及八卡验收仍OPEN；CPU线性模型的合成梯度测试不代替这些门禁。
