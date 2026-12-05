# 在线RL的持久任务与更新事务

这一路径面向单机八卡的控制面。现有GRPO CPU闭环只能在队列静止、worker完成权重ACK的边界保存；新模块继续保持这个actor checkpoint边界，并为之前生成中的任务增加持久租约和消费记录。当前已通过真实CPU故障控制，不是GPU生产训练准入或长期online producer集成完成。

参考边界来自官方资料：[Ray actor fault tolerance](https://docs.ray.io/en/latest/core/fault-tolerance/actors.html)说明重启不自动恢复应用状态，重试可能再次执行任务；[SQLite WAL](https://www.sqlite.org/wal.html)要求同机共享内存，不支持网络文件系统，并说明WAL-reset修复版本。这里的单机服务使用本机overlay/ext4/xfs等、SQLite3.53.1，拒绝仓库所在NFS。当前准入要求≥3.51.3，历史backport未在此服务签发资格；不修改训练环境或安装依赖。

## 数据流与不变量

[`durable_rollouts.py`](../src/yuformer_rl/durable_rollouts.py)以事务管理`QUEUED→LEASED→READY→UPDATING→DONE`。任务绑定prompt SHA、policy version、完整weight SHA、随机种子和最大生成长度；重试保持任务/回答ID不变。complete要求整组、同策略、有限reward/logprob、合法EOS或确实用尽生成预算；部分回答和基础设施失败不伪装成错误答案。

coordinator持有排它文件锁，恢复时递增epoch使旧租约失效，并要求全部worker重新ACK实际模型版本/权重。到期任务有最大attempt数；worker/verifier错误分类持久化并有限重试，不写reward=0。组数、最坏response token和序列化字节同时背压，总任务数有轮转上限。

结果使用有SHA的SQLite BLOB，`synchronous=FULL`，避免结果文件与数据库之间产生未提交的双写窗口。结果在actor checkpoint确认后清除payload，保留任务/结果SHA和消费记录；后台worker重复完成相同结果不会重复入组，不同结果会报错。

## optimizer与checkpoint不能分别当作成功

1. actor挑选已完成且当前策略的完整组；journal写入PREPARED事务，绑定全部task/result SHA。此后禁止领取新工作，直到事务完成或恢复解决不确定状态。
2. 真正执行GRPO/Adam更新，向worker安装新权重并核验ACK，再在静止边界保存完整actor/Adam/reference/RNG/游标。
3. `rollout_journal`事务同时写入checkpoint tensor/primitive payload与最后发布的manifest；state SHA覆盖事务绑定。加载必须显式提供对应事务，不能只改manifest把模型重标为另一批数据。
4. journal验证完整checkpoint、源/model/reward/prompt契约、目标版本与所有worker ACK后，原子标记消费完成并推进策略。相同完成重复提交只返回已处理，不再更新模型。

optimizer与SQLite不能靠一个普通数据库事务实现原子提交。若更新后尚无完整checkpoint，先通过真实native loader恢复前一个actor/Adam/RNG/游标，再回滚PREPARED记录并使用保留的完整rollout重放。如果完整checkpoint已经发布，则恢复这个新checkpoint并补齐journal提交，不能再次optimizer.step。`abort_update_after_restore`的调用者必须实际执行恢复；独立存储测试本身不证明模型已恢复。

## 当前验证与后续门禁

18项journal协议单测覆盖租约替换、旧worker fence、coordinator独占、重启ACK、幂等结果、容量、无效/部分rollout和checkpoint绑定；测试中的合成marker不充当真实optimizer证据。另有3项真实checkpoint绑定新增测试，均包含在当前主CPU184项中；52项目标测试是主套件子集，不能额外相加。

[`qualify_rl_durable_delivery.py`](../../tools/qualify_rl_durable_delivery.py)使用21696参数native缓存生成、G8、真实GRPO/Adam和完整CPU checkpoint，实际完成两种actor故障控制，共6次自有子进程SIGKILL：各包含worker租约后生成前、结果提交后ACK前，及actor更新后checkpoint前或完成marker后。前一种真实恢复旧actor/Adam/RNG后重放一次更新，后一种真实恢复新checkpoint并补记journal、不再次step。两种最终版本均为2、2个task DONE、1个update COMMITTED；对不中断控制参数最大差0、Adam状态精确相同，重复finalize不再提交。资格耗时28.8156秒，冻结prompt经过非零组内方差筛选，只是协议控制，不是能力或代表性吞吐。见[真实回执](../../report/metrics/rl_durable_delivery_cpu_20261205_v2.json)。

首次v1脚本在restore helper已经ACK后重复调用resume，被框架正确拒绝；失败目录及旧源码SHA保留，仅修正脚本为复用已确认静止状态后重测，不降低核心恢复保护。主CPU184项59.37秒通过，含1个已知CPU Flex前向warning和3个已计入的subtests；见[主检查](../../report/metrics/posttrain_cpu_qualification_20261205_v16.json)与案例P039。

新增持续CPU runner已接入journal，并通过实际8更新重启/4次强杀控制，见[持续runner范围](DURABLE_ONLINE_20261205.md)。它仍不是长期异步RPC服务；此轮零方差分支未实际触发，需定向补测。GPU/FSDP/DCP分片、服务RPC和权重传输、断电恢复、多节点、高负载与非零policy lag均未合格。当前一组只有一个不可变策略版本；[verl V1](https://verl.readthedocs.io/en/latest/advance/v1_async_trainer.html)的partial rollout可能跨版本，不能直接装入现有单版本组并沿用同一概率口径，未来需逐token版本/behavior概率及校正资格。

GPU侧继续等待真实4K WSD→16K→64K完整能力链与资源交接；本轮仅CPU/nice15/CUDA隐藏。记录时分别报告协议结果、恢复一致性、控制面时延与真正生成吞吐，不从tiny模型外推1.52B或前沿实验室能力。
