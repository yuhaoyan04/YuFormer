# 后训练并行准备进度（2026-12-04）

采样时间：2026-12-04T07:59:03.300450+00:00。正式pretrain继续运行；本次没有启动正式SFT/RL或占用GPU。

## 已落地

- 首批67个文件中60个通过下载校验；Infinity7文件401失败保留，原attempt仍INCOMPLETE。中文替代源4文件另行完整校验。
- 统一metadata schema、来源适配、thinking/answer规范化、逐回答验证标记、流式读取、磁盘exact去重/源内题族split已实现；4路source worker执行中。
- 44项CPU测试通过，含真实YuFormer packed/full-prefix对拍、监督token归一化、精确CPU恢复、GRPO梯度方向、策略版本与缓存边界、代码grader隔离。
- 两条真实候选+最终tokenizer的tiny YuFormer SFT跑20次更新，训练样本loss11.0926→8.7501；保存恢复后的下一次更新逐参数差0。
- tiny YuFormer GRPO跑80次更新，受控16题/4动作任务的训练诊断25%→100%，正确动作平均概率0.2497→0.9752。这是小任务闭环/拟合检查，不能称为自然语言或heldout能力。
- 原生KVcache实现并对拍分块prefill、GQA/QKnorm/部分RoPE/门控SWA；采样behavior logprob对拍teacher forcing。正式GPU吞吐未测。
- 修正旧RL锁中Torch/SGLang/CUDA组合不一致，当前明确BLOCKED；不升级正在训练的驱动或环境。

## 数据处理快照

| 来源 | 状态 | 实际处理行数 |
|---|---|---:|
| smoltalk | BUILDING_STRUCTURAL_CANDIDATE | 340000 |
| openthoughts | BUILDING_STRUCTURAL_CANDIDATE | 94000 |
| openr1_math | STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE | 93733 |
| opencoder | STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE | 400404 |
| ultrachat | BUILDING_STRUCTURAL_CANDIDATE | 180000 |
| alpaca_zh | BUILDING_STRUCTURAL_CANDIDATE | 47000 |
| belle_zh | PENDING | 0 |
| dapo_math | PENDING | 0 |
| codeforces | PENDING | 0 |
| coig | PENDING | 0 |

以上行数只覆盖各源当前已处理部分，源内完成仍不等于全局合格。OpenR1所选data子集实际93733源行，不能按仓库名220k认定数量。

## 未完成与继续工作

跨源全局去重/split、benchmark去污染、局部代码/数学验证和质量抽检仍在推进；最终mix、token预算、GPU后端与分布式恢复待资格。代码grader目前仅验证Python stdlib和受控隔离自测，未对下载题目宣称成绩。

[完整机器快照](metrics/posttrain_preparation_20261204.json)、[SFT准备说明](../sft/docs/PREPARATION_20261204.md)、[工业RL方案](../rl/docs/INDUSTRIAL_PLAN_20261204.md)。大数据/权重在外部data/posttrain，不入Git。
