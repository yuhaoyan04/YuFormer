# 原生 TorchTitan RL actor：CPU候选资格

新增 `rl/backends/torchtitan/yuformer_rl_ext/actor.py` 继承既有 YuFormerTitanModel，保留 `core.*` 权重键、tied embedding、QK norm、部分RoPE及门控滑窗语义。不转换成标准Llama，也不修改活跃pretrain或科学源处理依赖。该模块尚未接入生产GPU；新增[独立CPU在线接口](NATIVE_ONLINE_20261205.md)已接cached rollout及持久journal，分布式在线另行资格。

## 动作概率与内存边界

`shifted_actions` 接收完整 prompt+response token、真实token mask及response mask，进行S+1移位。prompt和padding不计分；EOS=0仍是有效目标。要求右padding、非空prompt及连续response后缀，允许整行response mask清零的dummy样本。target独立存储，原地填充 `-100` 不会覆盖重叠input。

`RLTitanActor.forward` 在模型forward内部返回每个动作token的log probability，非计分位置明确为0。词表projection按 `logprob_chunk_tokens` 分块，FP32交叉熵取负得到选中token概率；非重入activation checkpoint在backward重算projection，避免同时保存各块完整logits。CPU hook实际检查每次head输入行数不超过预算且发生重算；**尚无GPU峰值显存或吞吐测量**。所有位置包括dummy仍执行projection；各rank必须使用相同padding几何和累积步数，FSDP重算的collective次序另行资格验证。

当前概率契约仅支持**完整softmax、temperature=1、不使用top-k/top-p变换**。其它采样分布不能直接把其行为概率与此actor概率相除后宣称on-policy。rollout版本、权重SHA和组完整性仍由独立journal/queue契约约束，尚未与该分布式actor完成整合。

## 全局token归一化

`policy_loss_sum` 复用已存在的非对称clipped objective及reference KL，返回未归一化token总和。零方差组先从response mask排除；仅把advantage置0而仍计入分母会改变其它样本权重。dummy-only rank仍返回连接全部actor参数的零loss，参与其它rank的collective。

更新前一次性统计**整个梯度累积窗口**的有效动作token数N，`global_token_denominator` 必须显式选择梯度归约语义：DDP默认mean对应除数N/world；现有YuFormer TorchTitan策略关闭FSDP梯度除法，对应sum及除数N。不能按每条回答/每个microbatch独立取均值。N=0时不调用backward/optimizer/scheduler，也不推进policy version；不能执行带weight decay的“零梯度更新”。完整生产事务如何推进仍须与journal整合。

## 实际验证与失败保留

[专项v3](../../report/metrics/rl_native_actor_cpu_20261205_v3.json) **22项/9.41秒**通过；这些测试会计入下一版SFT/RL主套件，不能额外累加。覆盖tied/untied、chunk1/3/128、全logits概率和全部参数梯度对拍、EOS与prompt/pad mask、非法几何/target、dummy及projection重算。

[历史主套件v21](../../report/metrics/posttrain_cpu_qualification_20261205_v21.json) **253项/66.98秒**通过，22项actor控制已包含；3个subtests亦已包含，仅既有CPU Flex未编译forward警告。v20测试脚本新basetemp缺少父目录导致150pass/103setup errors，保留失败记录并修正脚本建目录，未修改算法或放宽门槛。新资格回执漏warnings字段曾使报告导出拒绝，已补实际1条Flex警告；原回执字节/SHA保留，测试时间及计数未改。

[实际两rank回执](../../report/metrics/rl_native_actor_two_rank_cpu_20261205_v1.json)为两个真实CPU/Gloo进程、FP32、原生actor及AdamW：一rank无有效样本、不同回答长度、microbatch2与microbatch1累积、全局全零不step。DDP与串行全局目标最大参数差 **3.725290298e-9**；累积划分最大差 **4.603061825e-7**，均低于事先固定2e-6门槛。同步原生DCP恢复模型、Adam及2更新/11动作token计数后，下一次更新参数差 **0**、Adam状态精确一致。

v1的tiny fixture误用vocab48，被模型64倍数约束拒绝（11pass/10fail）；修正为64。v2为20pass/1fail，target view原地填sentinel会覆盖input，被词表校验拒绝；复制target并加独立存储反例后v3通过。失败源码完整快照及日志保留在本地资格目录，轻量v1/v2失败回执保留在Git。不存在对应生产训练事故。

正式GPU资格仍缺：真实1.52B/BF16前反向、FSDP2/NCCL与projection重算collective、八卡持续吞吐/显存、rank故障及GPU异步DCP恢复、rollout/reference/actor完整权重交接、在线journal和所有rank RNG/游标事务。CPU同步DCP不覆盖这些项目；既有严格pretrain完整链及资源释放门禁保持不变。
