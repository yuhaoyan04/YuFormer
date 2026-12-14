# 短来源 replay 与真实短上下文的差异

2026-12-14源码复核；这是训练语义诊断，不是能力回退的因果结论，也不是新GPU资格。[12月8日诊断手册](../midtrain/docs/LONG_CONTEXT_DIAGNOSTICS_20261208.md)已记录来源比例与实际短attention的区别；本次补充当前停止后的源码核对和隔离对照设计。

当前16K已完成7152更新，但[进入64K的原能力门禁未通过](PRETRAIN_STAGE_DIAGNOSIS_20261214.md)。进一步源码显示：25% replay按来源token确实成立；这些来源是长度不超过4096的文档，但文档被保留EOD并拼成完整S+1窗口。每8个窗口有2个short来源，所有窗口均输出S个有效labels，S为16384或65536。

`WindowDataLoader`只传input，未传文档mask、重置位置或replay标志；`YuFormerTitanModel`的可选position_ids与attention_mask均为None。因此每个replay窗口仍使用完整S的RoPE位置和正常causal/SWA attention。EOD是学习到的边界token，不能当作强制注意力隔离。短文档可能落在高于4096的位置，并能在允许的注意力范围内访问前面的文档。

两个[冻结长阶段模型配置](../midtrain/configs/production_total966b_stage_plan.yaml)均保持RoPE base=5,000,000、head_dim=64、rope_percent=.334：实际旋转维度截断到20，剩余44维不旋转；18层中15层采用128-token滑窗、3层采用全局attention。复制其他模型的base数值不能保证相同频谱、位置敏感性或有效上下文；这些结构参数在当前诊断中保持冻结。

## 与公开方案比较

Llama 3通过逐级扩窗并要求短上下文表现恢复来评估适应，使用约800B长上下文训练token。该要求支持继续检查短域回退，但不能据此把本项目的每域CE零回退标准称为Meta的逐字门禁。[Llama 3 §3.4.2](https://arxiv.org/html/2407.21783v3#S3.SS4.SSS2)

Qwen2.5-1M后续扩窗阶段报告75%当前最大长度序列、25%较短序列，并分阶段调整RoPE；后训练另有先短指令再长短混合的安排。Qwen2.5-Turbo报告的另一配方是40%最大长度、60%较短序列。两者说明比例是具体配方，不存在可照搬的统一工业比例；这里的序列长度混合也不能由本项目短来源窗口比例自动证明。[Qwen2.5-1M §3–4](https://arxiv.org/html/2501.15383v1#S3)、[Qwen2.5 §3.3](https://arxiv.org/html/2412.15115v2#S3.SS3)

## 准备的受控对照

保留原源码、配方和FAIL，另做隔离canary。对short来源行，在每层attention内部将S分成独立4096片段；每片段从位置0计算RoPE，并限制attention在片段内。long行继续用原S上下文。标签、来源占比、每更新4,194,304目标token与sample cursor保持原定义；checkpoint增加语义身份，防止旧状态被当作新语义恢复。

候选使用原Flash/短Flex路径，避免构造64K平方的dense mask。拆分放在attention内部，FSDP包裹block在所有rank仍各调用一次，避免按rank不同分支多次调用整个block造成collective次数不一致。[独立CPU实现/输出/梯度/loader及tiny Titan检查已实际21项通过](POSTCACHE_CPU_DIAGNOSTICS_20261214.md)，后续恢复工厂、原生helper及SFT兼容37项通过，包含此前用例。真实元数据接线另发现基础token数据集与长窗口dataset ID被候选误混用，正在分别绑定；新配方需按实际生产Titan源码重新资格检查。GPU/Flex反向、八卡吞吐和同一canary全状态恢复仍待分别验收。

对照必须固定同一封存model起点、model-only优化器重置、数据顺序、cursor和有效labels预算，只改变attention语义；学习率消融另行比较。原16K peak LR为2e-5、min ratio为.1，末期约2e-6；5e-6或1e-5只能称相对原peak降低，不能称低于原末期学习率。新256-update试验也不能误用旧7152步的resume时钟。

在原评测协议实际复验前，不把这项差异称为短域回退的已证实根因，不宣称64K或最终基模已放行。
