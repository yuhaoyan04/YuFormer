# 后训练就绪状态

2026-12-15当前快照。Main V85完整CPU **1221项／74子测试**和三轮当前源码八卡原生续训通过，459共同源码pin一致。原生SFT父模型reader已完成完整1.52B冷校验；完整模型online RL仍待GPU验收。正式PT链最近核验仍在16K能力门禁停止，64K未启动；正式全量后训练尚未放行。

| 环节 | 已执行结果 | 尚未完成 |
|---|---|---|
| Main CPU | A686／50、B535／24；459计划源码、462快照、461共同快照一致；396公开源码map | 结构资格不替代总体数据质量或能力 |
| 完整模型SFT | 1.5166B、8 H800、HSDP2×4；99更新及50／99全态保存；必需初始加载与禁止基模fallback的显式完整恢复 | 正式数据／配方、旧域保持及长负载 |
| SFT恢复 | step99／scheduler99／cursor792／targets60843一致，恢复零新标签且NLL一致；34份native运行源码与当前Main相同；父子进程另校验加载策略SHA | 正式CLI仍需真实基模、数据及资源放行；全尺寸pinned异步保存另验 |
| 完整actor桥接 | 1.5166B八独立GPU副本，FP32 SFT DCP→BF16，动作logprob误差0，真实clipped loss反传 | 该桥接没有RL optimizer更新、HSDP保存或online rollout |
| 原生SFT parent | 完整SFT99逐参数FP32读取，4119原文件不变；身份／99步／scheduler99／cursor792／targets60843一致；峰值CPU约1.67GiB | 不签发模型/数据release；reader完整性准入已注册，多rank完整RL接续及模型/数据release仍独立 |
| 原生online | 1.263M／DP8／CPU单worker；当前同步逐item writer下fresh1→新八进程continue2→第三组restore2零更新；实际权重、Adam／scheduler／journal和ACK通过 | 完整1.52B HSDP更新／保存恢复、GPU sampler及长期吞吐 |
| 权重摘要 | 精确worker字节合同；16MiB CPU块、单tensor1GiB、总state8GiB上限；实际NCCL2×4不均匀FP32／BF16、跨副本分歧及布局错误负例 | 完整1.52B摘要与性能，不把小DTensor当完整HSDP训练 |
| 代码reward沙箱 | 缺helper／枚举／反转／remount／只读核验失败均阻止执行；真实namespace、seccomp及资源探针通过 | 下载任务测试集充分性、正式reward质量；非多租户安全认证 |
| 数据 | 新5个错误family已从retained流实际排除，2037train／507val，旧包保留历史身份 | 尚未重新编码打包；完整DAG、八项质量release与逐监督回合正确性仍OPEN |
| 能力 | 历史格式课程：同64题格式0→64／64、合规答案0→33／64 | 反复诊断题不作正式benchmark；广泛指令、数学代码、agentic及旧域保持需独立测量 |

[当前源码资格](../report/metrics/posttrain_cpu_qualification_20261215_v85.json)、[父模型完整性](../report/metrics/native_sft_parent_integrity_20261215.json)、[同步writer](../report/metrics/native_rl_sync_writer_20261215.json)、[详细实测](../report/POSTTRAIN_ONLINE_FORMAT_QUALIFICATION_20261215.md)及[数据边界](../report/metrics/posttrain_retained_sample_quality_20261215.json)。旧96步与程序课程heldout不同，不能互比绝对PPL。

SFT→RL使用现有原生DCP与checkpoint外部登记描述文件，不再复制一套model-only导出或伪造SFT journal。下一步是完整1.52B原生HSDP更新、同步保存、新进程恢复及GPU rollout；原生SFT parent reader的源绑定完整性资格已注册，真实tiny保存→冷proof→新RL来源→worker再验证及原parent移除后的续跑元信息检查已通过；模型/数据release和完整RL生产启动仍独立。

正式SFT须重新绑定raw→global→reservation→curation→audit→pack与有效assistant-target混合；qualification不签发生产数据release。原PT停止原因见[阶段诊断](../report/PRETRAIN_STAGE_DIAGNOSIS_20261214.md)。旧[V82](https://github.com/yuhaoyan04/YuFormer/blob/3a8aad45c8f366a0c9f58bcd31281010802c0c09/report/metrics/posttrain_cpu_qualification_20261215_v82.json)及更早计数不累加到当前结果。
