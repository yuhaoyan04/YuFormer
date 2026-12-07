# SFT 启动几何与实际更新 LR

本次只修改独立SFT代码，不改活跃pretrain源码、数据、环境或TorchTitan安装。当前完整CPU资格为369项/3subtests/87.73秒；54项定向包含在内，旧319项及初版40项不累加。[当前CPU实证](../../report/metrics/posttrain_cpu_qualification_20261207_v27.json)。全部原数据pack与六项来源审计的冻结依赖未变；没有GPU/full-size/BF16/FSDP2/NCCL或能力资格。

## 几何门禁

原自然32K候选128对齐，共2048pack=1968真实+80dummy。若改成global32，虽然2048可整除32，最后两次完整更新却无任何assistant目标。真实文件SHA与尾部mask检查后，原native loss紧凑CPU重现为NaN；未运行实际LLM或optimizer更新。已有finite-gradient guard仍提供参数更新前的防御，不能把该复现说成生产模型已经损坏。

[builder](../backends/torchtitan/yuformer_sft_ext/config.py)现在要求：DP/microbatch/accum是正整数，real/padding计数为非负整数、至少一个real、和等于总数，总pack可分完整实际更新，且padding尾部严格小于一个实际global batch。允许更大的离线alignment，只要不会出现完整空更新；不通过隐式舍弃dummy或跳step来改变budget/LR/cursor。换几何时需重打包和新身份审计。[原反例](../../report/metrics/posttrain_sft_padding_geometry_negative_20261207_v1.json)与[实际修复重放](../../report/metrics/posttrain_sft_fixed_geometry_lr_replay_20261207_v1.json)保留。

## LR 与恢复

配置必须显式选择`optim.schedule="sft-actual-update-warmup-cosine-v1"`。warmup的第一个实际更新使用peak/warmup，warmup末更新到peak；之后无隐式stable/virtual step，有限预算最后一次实际更新使用peak×min_ratio。无warmup时第一更新peak、最后更新min；只有一次更新时，peak和min不同会拒绝。正整数horizon必须等于完整pack推导的更新数，不静默clamp或用另外的debug总步数。LR、clip、epsilon、decay、betas等数值在模型更新前检查有限性/合法范围。

stock TorchTitan有意添加virtual extra step，16updates/warmup1实测使用的末LR约2.1966715934e-6，之后未使用的下一LR才达到2e-6。[原语义实测](../../report/metrics/posttrain_sft_stock_lr_endpoint_20261207_v1.json)。本项目为SFT选择明确的实际端点，不能据此称上游通用设计错误。真实候选metadata推导16次更新、假设warmup1的原生标量AdamW首/末为2e-5/2e-6；这些是假设政策验证，没有批准最终生产超参。当前模板warmup20对于16步阶段仍直接拒绝。

[scheduler](../backends/torchtitan/yuformer_sft_ext/lr.py) checkpoint保存策略名、总步数、warmup、min_ratio与更新counter；完整运行身份还绑定optimizer/数据/源码。恢复会核对策略与counter，并把重算LR写回实际optimizer group，不能只恢复缓存的last_epoch。真实AdamW参数/moment后续更新与连续运行完全一致；[当前双CPU-rank SFT DCP](../../report/metrics/sft_native_distributed_cpu_20261207_v3.json)同时覆盖optimizer、实际LR、data cursor与各rank RNG，下一更新参数差为0。这是CPU同步机制，不替代未来GPU异步DCP与SIGKILL。

最终8K/32K各阶段batch、warmup/decay、weight-only或完整恢复及能力消融仍须明确计划并通过实际GPU资格。不能把80/20目标比例当更新比例，或把数据候选/CPU机制PASS当生产recipe和能力PASS。
