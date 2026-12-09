# 后训练准备：工具数据、生成评测接口与分布式更新审核

当前 SFT/RL source41 的 **479 项与 7 subtests** 实际通过记录保留于 12:49:49 UTC，本轮重新核验源码身份，没有重跑该完整套件。SFT 全局空监督目标守卫与真实 TT 方法体 CPU 对拍的范围见[上一版](POSTTRAIN_PREPARATION_STATUS_20261209_v41.md)。八卡继续用于 PT/context；此次更新没有新增 PT/GPU 观测。

新增 Multi-IF 生成评测接口在仓库实际完成 **16 项合成控制**：逐轮使用模型自身前文，绑定完整 run/decoder/renderer/tokenizer/seed 身份，严格区分生成与基础设施失败，评分必须绑定确切响应和独立 grader seal。固定 manifest/roster 采用不可变拥有副本，避免调用方修改内存后重封哈希导致磁盘与内存身份分裂。它尚未接入实际模型、官方 checker 或正式能力发布。

同一当前源码的合成 metadata profile 使用 4,501 个 case：一次准备 0.2623 秒，实际全部 case 的局部输入检查合计 0.0220 秒。旧全 manifest 校验单次中位 0.1687 秒；重复 4,501 次的约 759 秒只是外推。测量没有执行真实题库、生成、评分或逐样本文件写入，不能当作生成或 GPU 加速。profile 的完整 timing samples 保留于私有原始回执，发布摘要显式标明投影范围。

APIGen-MT-5k **完整 127,761,256 bytes 已下载且与固定 revision/LFS SHA 相符**。独立严格结构扫描实际完成全部 5,000 条：21,955 个调用及同数观测，所有调用/观测缺显式 ID，5,026 个参数不是直接对象，378 个调用名不在该行 schema 中。它们仍需区分二次 JSON 编码、错误恢复与未知动作，不能直接判定错误率。源使用条件、τ-bench 关联污染、语义质量与历史 assistant 监督策略仍阻塞准入；候选未加入 V5。见[来源和监督边界](../sft/docs/APIGEN_MT_SOURCE_REVIEW_20261209.md)。归一化与 byte-span 索引目前仍在候选审核，未冒称全量转换完成。

RL bounded-group 协议原型完成 **19 项标准库串行测试**，覆盖有限队列/事件预算、同步尝试 epoch、失败时全部 worker 的 fenced rollback ACK。它只验证内存状态机；没有持久化、并发进程、GPU 权重/KV 回滚或异步吞吐证明。原事件预留计数失败和成功后源码改动的历史均保留，最终 19 项另行冻结 source/test/runner SHA，未继承旧 17 项 PASS。

原 CPU durable writer 有明确的 **256 MiB/CPU-only** 边界，每更新写一次组合 checkpoint，并未证明可直接承载 1.52B。按已知 unique 参数数量计算，actor+reference 的独立权重就约需 BF16 5.65 GiB 或 FP32 11.30 GiB，尚未计 Adam/梯度/激活。full-state clone、tied-name 重复拷贝、全量重哈希、目录保留与串行 ACK/checkpoint 都需另行优化和实测；不能只调大限额便宣布可扩展。

新的 RL distributed action-update 已实际完成隔离 tiny-model 双 CPU rank 控制：全 accumulation window 的真实 action-token 分母为 18，mean/SUM 两种归约的 preclip 梯度和更新后参数对串行参考最大差均为 0，preclip norm 为 1.881564；clip、Adam、scheduler 各一次。全局零动作不推进状态；单 rank 坏目标 dtype、NaN 目标系数、正数 behavior/reference log-prob、跨 rank clip/reduction 合约差异均集体拒绝。真实 finite -1000 behavior log-prob 在 forward 后触发 importance-ratio 溢出，两 rank 均在 backward 前拒绝，该模型实例终止使用。launcher 与两个 worker 实际 exit0、无残留子进程，5.95 秒，采样 tree RSS 约 1.78 GiB。见[独立来源绑定](metrics/rl_native_distributed_update_binding_20261209_v2_2.json)。仓库生产 RL 代码尚未变更；生产 FSDP2/NCCL、sharded checkpoint、rollout engine 与 sampler 概率/mask 接线仍未完成。

公开对照采用 [Tülu 3 的 SFT/DPO/RLVR、去污染与 held-out 评估流程](https://arxiv.org/abs/2411.15124v5)，以及 [verl V1 的有界队列、完整组处理、策略版本跨度和采样器恢复](https://verl.readthedocs.io/en/latest/advance/v1_async_trainer.html)。现有 strict-lag0 CPU reference 是后续对拍基线，尚不具备该异步 GPU 系统的资格。前沿实验室未公开的完整配方、算力或收益不作推测。

正式 SFT/RL 仍需依次完成数据 release、完整 PT/context/capability/resource 交接、真实 GPU 数值/恢复/引擎门禁，再做 C0 基模→C1 SFT→C2 RL 的固定题库、预算和 paired seeds 评估。工程控制通过不能保证能力增益；必须同时报告指令遵循/STEM/工具任务的增益、退化与不确定性。

机器入口：[组件状态](metrics/posttrain_parallel_integration_20261209_v42.json)。各组件分别保留原执行时间和自己的来源依赖，不将 479、16、19 或历史版本相加成新的“全套通过”数字。
