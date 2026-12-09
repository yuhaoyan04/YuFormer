# 工业开源 RL 系统对照与异步路线

2026-12-09 官方文档研究快照。本文定义后续验收路径，不是已安装的执行后端、吞吐结果或算法资格。原 verl/SGLang 锁与宿主 Torch/CUDA/驱动组合不兼容的 BLOCKED 保留；禁止修改活跃 PT 环境来解决。重新选版本必须完整 pin 并在独立环境验证，不能把浮动 latest 文档的参数直接套旧 lock。

## 与公开实现的明确差异

[verl V1 Async Trainer](https://verl.readthedocs.io/en/latest/advance/v1_async_trainer.html) 当前区分 colocate_async 与 separate_async，使用 TransferQueue/流式 dataloader/partial rollout；中断恢复的一个回答可能跨多个模型版本。文档还定义 local/global batch 与 parameter_sync_step 的关系，不能只把 async 开关打开而沿用同步计数。

[OpenRLHF 异步训练文档](https://openrlhf.readthedocs.io/en/latest/async_training.html) 用有界队列重叠 rollout 与更新，队列深度关联 off-policy lag，partial rollout 可让单样本包含新旧权重生成的 token。其 async 与 sleep/offload 有明确兼容限制，建议在同步收敛已验证后使用吞吐方案；本项目尚无实际 GPU 同步收敛证据。

[SGLang RL 系统接口](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/sglang_for_rl.mdx) 提供权重更新、版本和 cache 管理路径。接口存在不证明 YuFormer 模型可正确载入，也不证明我们已完成传输、ACK 或 GPU 恢复。正式接线需 pin 具体源码并检查该版本完整接口合同。

本项目已有 native CPU KV、严格 lag0/version+weight SHA ACK、完整组、背压、checkpoint-coupled durable journal。该闭环是 correctness reference；不是 paged GPU KV、continuous batching、GPU IPC/RPC、非零 lag 或跨版本 partial rollout 的资格。本轮源码变更后，旧 CPU/native/DCP/SIGKILL 结果仅覆盖旧 source，必须补相应当前资格。

## 必须先解决的模型接口

YuFormer 不是可以直接改名为 Llama 的 checkpoint。18 层中 15 层 128 滑窗、3 层全局，有 attention gate、QK norm、GQA、部分 RoPE（head_dim64、rotary_dim20）、tied embedding 及自有参数布局。引擎 adapter 必须保留这些语义，不能 silently fallback 全局注意力、full rotary 或别的 gate。

接入次序：冻结模型结构/Tokenizer/chat hashes → 原生 DCP 到引擎权重布局的显式映射及 tied-weight 检查 → 短/长、跨滑窗、EOS0、不同 batch/padding、prefill/decode 的逐 token logits/logprob 对拍 → FP32/BF16 与实际并行布局 → GPU 吞吐/显存与 cache/weight-sync 故障测试。只看 load 成功、参数数量相近或输出看似合理不能签发 adapter PASS。

## 分级实现，逐级保持可对照性

1. **当前 source 的严格同步/lag0 基线。** 实际模型 fwd/bwd、response mask、GRPO group advantage、DAPO clipping、KL/importance ratio/截断及 reward 与 infra 区分；同一预算下验证 C1→C2 能力与保留。先冻结 correctness reference。
2. **同权重版本下请求并发。** 异步工具 IO、多个 rollout 请求及可中止有界任务；仍不让一个回答跨版本，也不放宽 durable lag0。每组 G 个回答完整对账；backpressure 以 token/bytes/任务数共同限制，而不是无限队列。该级并发不自动意味着 trainer 与 GPU generator 完全重叠。
3. **有界非零 lag 的独立实验后端。** 单轨迹对应一个真实行为版本，存实际 sampler 的 logprob、temperature/top-p/seed、weight SHA、接受时 age。冻结 staleness/drop/importance-correction 规则；比较同样本/同生成成本下的吞吐、梯度与能力。不能热改现有 lag0 队列并沿用其资格。
4. **跨版本 partial rollout。** 如一个回答在权重更新后续写，需逐 segment/token 的真实行为分布与版本 provenance、KV 失效/重建、mask 与恢复边界；只有一个 sequence policy_version 的当前 schema 不够。不能用更新后的策略重算值冒充旧行为 logprob，也不能仅设置更大 max_lag 当作已支持。

各级都需完整组处理零方差/超时/重复/截断，记录丢弃与重采样成本，避免选择性过滤低 reward 来制造收益。工具观察不是 actor 生成的 action token；多轮训练 mask 与轨迹终止必须明确。

## 权重更新与故障一致性

训练更新、完整 durable checkpoint、rollout 端权重安装、cache 处理、全 worker ACK 与提交版本构成明确事务边界。实际 SHA/版本匹配后才发行新任务；崩溃需辨别 PREPARED 与 COMMITTED，不漏更新或重复消费 group。重启不能仅恢复计数而沿用错误 engine weights/KV。权重传输成功返回不是所有 GPU worker 已采用该版本的证明。

故障测试至少覆盖：worker 领取/生成/提交、checkpoint 写入前后、权重传输中、部分 worker ACK、版本提交前后、工具超时及 coordinator 重启。保留实际 kill/退出码、日志、下一更新对照与源闭包；不能用 CPU mock 代替 GPU transport/断电资格。

## 八卡资源与效率验收

PT/context 链完全交接前不占用 GPU。随后基于 1.5166B 实测，比较同池分时与训练/rollout 分离拓扑；actor/rollout GPU 比例是待测参数，不在无数据时固定。评测主线包括 accepted rollout tokens/s、有效更新 labels/s、tool/queue 等待、P50/P95 latency、权重同步时间、trainer/rollouter idle ratio、KV 峰值、实际总 GPU-hours 与失败/丢弃率。CPU 小模型 prefill 加速比不能换算 GPU 收益。

算法效应另按 C0/C1/C2 [能力协议](../../eval/docs/POSTTRAIN_CAPABILITY_PROTOCOL_20261209.md) 验收。异步吞吐提高不能抵消同预算下能力回退；模型效应、系统资格与数据真值分别记录。OpenAI/Anthropic 未公开的完整训练配方不作已知事实，目标是复现公开可核验的方法与工程合同。
