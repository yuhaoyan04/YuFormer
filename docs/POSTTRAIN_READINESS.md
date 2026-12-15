# 后训练就绪状态

2026-12-15当前快照。Main V83通过完整CPU **1194项／74子测试**和四轮当前源码八卡诊断，450共同源码pin一致。正式PT链最近核验仍在16K step7152能力门禁停止，64K未启动；正式全量后训练尚未放行。

| 环节 | 已执行结果 | 尚未完成 |
|---|---|---|
| Main CPU | A686／50、B508／24；450计划源码、453份含控制器快照、452共同快照一致；388公开源码map | 结构资格不替代总体数据质量或能力 |
| 完整模型SFT | 1.5166B、8 H800、HSDP2×4；99更新及50／99全态保存；必需初始加载与禁止基模fallback的显式完整恢复 | 正式数据／配方、旧域保持及长负载 |
| SFT恢复 | step99／scheduler99／cursor792／targets60843一致，恢复零新标签且NLL一致；34份native运行源码与当前Main相同；父子进程另校验加载策略SHA | 正式CLI仍需真实基模、数据及资源放行；全尺寸pinned异步保存另验 |
| 完整actor桥接 | 1.5166B八独立GPU副本，FP32 SFT DCP→BF16，动作logprob误差0，真实clipped loss反传 | 该桥接没有RL optimizer更新、HSDP保存或online rollout |
| 原生online | 1.263M／DP8／CPU单worker；fresh更新1→新八进程恢复并更新2→第三组八进程零更新零采样恢复；三代实际摘要与ACK、16非零group | 完整1.52B native RL factory／parent verifier／optimizer保存恢复、高效GPU rollout、长期负载 |
| 权重摘要 | 精确worker字节合同；16MiB CPU块、单tensor1GiB、总state8GiB上限；实际NCCL2×4不均匀FP32／BF16、跨副本分歧及布局错误负例 | 完整1.52B摘要与性能，不把小DTensor当完整HSDP训练 |
| 代码reward沙箱 | 缺helper／枚举／反转／remount／只读核验失败均阻止执行；真实namespace、seccomp及资源探针通过 | 下载任务测试集充分性、正式reward质量；非多租户安全认证 |
| 数据 | 历史11 family隔离后，新32条／45回合又确认5个错误family并补隔离清单 | 旧2042train／507val包必须重打包；完整DAG、八项质量release与逐监督回合正确性仍OPEN |
| 能力 | 历史格式课程：同64题格式0→64／64、合规答案0→33／64 | 反复诊断题不作正式benchmark；广泛指令、数学代码、agentic及旧域保持需独立测量 |

[当前源码资格](../report/metrics/posttrain_cpu_qualification_20261215_v83.json)、[详细实测](../report/POSTTRAIN_ONLINE_FORMAT_QUALIFICATION_20261215.md)、[中途online续训](../report/metrics/native_online_rl_positive_resume_gpu_20261215.json)、[数据边界](../report/metrics/posttrain_retained_sample_quality_20261215.json)。旧96步PPL3.4708→2.7303和程序课程PPL8.44688→1.21260属于不同heldout，不能互比绝对数值。

SFT→RL下一步是明确的native-SFT模型导出／parent验证合同，再测完整1.52B原生HSDP更新、同步保存、新进程恢复与GPU rollout。当前parent verifier allowlist及生产批准仍未准入，候选源码不等于执行结果。

正式SFT须重新绑定raw→global→reservation→curation→audit→pack与有效assistant-target混合；qualification不签发生产数据release。原PT停止原因见[阶段诊断](PRETRAIN_STAGE_DIAGNOSIS_20261214.md)。旧[V82](https://github.com/yuhaoyan04/YuFormer/blob/3a8aad45c8f366a0c9f58bcd31281010802c0c09/report/metrics/posttrain_cpu_qualification_20261215_v82.json)及更早计数不累加到当前结果。
