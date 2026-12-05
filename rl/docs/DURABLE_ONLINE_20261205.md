# 持续CPU online runner的实际范围

[`durable_cpu_online.py`](../scripts/durable_cpu_online.py)已将持久journal接入多轮CPU GRPO，使用独立native缓存副本、整G组、严格lag0、有限补采样、真实Adam与完整native CPU checkpoint。它是单机CPU runner API；正式GPU训练、RPC、多节点和长期负载仍未合格。

## 随机性、配置与任务

显式sampling_seed默认20261205，与版本、逻辑worker/ordinal、prompt和游标派生每个任务的独立采样RNG。task ID继续绑定完整run；原native worker Generator在此模式下不参与采样，其状态仍保存。driver参数、kwargs、policy类/路径/SHA、prefill_compute_reuse和sampling_seed在构造时冻结，run与native checkpoint绑定它们；换seed、开关或源码后恢复拒绝。

P042实际反例曾发现：相同actor/prompt/native worker seeds/游标，仅无关Python/NumPy基线RNG不同，run容器SHA变化就改变task seed。修复将采样随机性与容器身份分开。当前真实fresh-run对照故意改变无关全局RNG，base actor相同、run SHA不同，8更新后模型/Adam/采样计数仍精确相同；不声称故意不同的Python/NumPy状态也相同。旧源码与反例保留在Git历史及[反例回执](../../report/metrics/rl_task_seed_container_counterexample_20261205_v1.json)。

## 更新和恢复顺序

1. 收齐完整结果，零方差组保留结果和逻辑游标，有限补采样直到有完整可更新batch；infra错误分类有限重试，不写reward=0。
2. journal写PREPARED，绑定全部任务结果；执行真实optimizer更新，安装新权重并核验全部worker ACK。
3. 保存完整native CPU checkpoint及事务绑定，fsync原子发布latest.json指针，再提交消费。
4. 恢复实际加载指针的actor/Adam/reference/RNG/游标。旧指针先恢复旧状态再回滚/重放；新指针已完整时只补消费，不再次step。完整但未发指针的orphan保留，不自动删除或当最新状态。

初始化不完整的目录拒绝冒充可resume run。单机SQLite WAL只在已验证本机文件系统/版本运行，不放到仓库NFS。零lag wave无跨版本回答；非零lag需要另做behavior概率和校正资格。

## 当前实测与边界

当前[21项专项](../../report/metrics/rl_durable_online_unit_cpu_20261205_v3.json)7.02秒通过，独立于231项SFT/RL主套件与14项prefill policy控制。覆盖参数/路径/任务seed、复用实际工作量、恢复身份和dormant native sampler RNG。

[当前多轮v3](../../report/metrics/rl_durable_online_cpu_20261205_v3.json)30.5078秒，开启prefill_compute_reuse：每场景8次持久更新到version9，含正常重启、fresh容器独立性，以及4次真实自有CPU SIGKILL（结果提交后、optimizer更新后未保存、完整checkpoint未发指针、指针已发未记journal）。最终参数差0/Adam/采样计数精确相同，2个零方差、18任务DONE/8更新COMMITTED。指针已发恢复只再更新7次；其余中断恢复重放后更新8次。

[当前定向v3](../../report/metrics/rl_durable_zero_infra_cpu_20261205_v3.json)14.0026秒，关闭复用：4更新实际触发11个零方差，另外2次自有CPU强杀恢复同样精确；补采样预算1耗尽、verifier连续3次失败两个实际反例都停止、不step，模型/Adam/采样计数不变，任务保留READY/FAILED。v1/v2回执仅保留历史，不累加旧次数或测试项。

可选[组内prefill计算复用](GROUP_PREFILL_REUSE_20261205.md)默认关闭，仅相同prompt一次前向后提升为每回答私有KV；没有paged KV或跨请求cache。820480参数FP32 CPU实验不是1.52B/H800/BF16吞吐结论。

以上模型为21696参数合成协议控制，不证明自然语言/STEM能力。GPU/FSDP/native DCP、跨设备权重传输、非零lag/RPC/断电和长负载仍须完整pretrain链及资源交接后实测。
