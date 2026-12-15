# YuFormer RLVR

> 当前 Main V85 完整 CPU **1221项／74子测试**通过；[同源资格](../report/metrics/posttrain_cpu_qualification_20261215_v85.json)。原生SFT父模型reader已核验完整1.52B checkpoint；[同步逐item writer](../report/metrics/native_rl_sync_writer_20261215.json)通过tiny真实GRPO/Adam逐位续训及当前源码三组八卡恢复。完整模型的native optimizer／HSDP保存恢复、受监督GPU sampler和真实奖励质量仍OPEN，见[最新实测](../report/POSTTRAIN_ONLINE_FORMAT_QUALIFICATION_20261215.md)。

历史 V46.1（2026-12-09 18:21 UTC）完整CPU套件489项/14subtests通过（214 source pins）；fresh native与research durable各8updates/4SIGKILL，zero/infra另2SIGKILL、driver21控制及prefill5case测量均已完成。严格lag0/权重ACK为CPU参考路径；**正式1.52B GPU RL、长期负载/RPC、高效GPU backend及真实STEM-agentic能力仍待资格。** 新数据保持隔离review，工业异步对照与C0/C1/C2协议仍是计划。

最新数据与实验状态见[动态准备报告](https://github.com/yuhaoyan04/YuFormer/blob/018d19ddd64cd200913f1fe2684526b237e473c2/report/POSTTRAIN_PREPARATION_STATUS_20261209.md)、[工业方案](docs/INDUSTRIAL_PLAN_20261204.md)和[持久投递说明](docs/DURABLE_DELIVERY_20261205.md)及[持续CPU runner](docs/DURABLE_ONLINE_20261205.md)。CPU机制通过不代表STEM能力提升；现有多任务tiny控制仍接近随机，正对照仅证明可学习优化与同步。

## 实现入口

[八卡原生online诊断](experiments/native_online_diagnostic/README.md)使用同一套Main actor／Trainer／journal／pool，固定总horizon2，以fresh一步、continue一步和restore零步三阶段验证；奖励仅为合成奇偶控制。另有[逻辑权重摘要诊断](experiments/actor_weight_digest_diagnostic/README.md)，使用微小2×4 DTensor验证一致性，不构成完整模型RL训练。

- `src/yuformer_rl/objectives.py`：GRPO分组优势、非对称裁剪、token/sequence归一化与reference KL。
- `online_training.py`、`cached_policy.py`：原生KV rollout、真实AdamW更新和完整权重ACK；严格同策略组。
- `scripts/durable_cpu_online.py`：实际持久在线CPU runner及默认关闭的组内prefill计算复用，配置/source/checkpoint身份与恢复绑定。
- `backends/torchtitan/yuformer_rl_ext/actor.py`：原生动作logprob分块重算、显式DP归约与dummy rank边界；[22项专项及真实双CPU rank/DCP候选验证](docs/NATIVE_ACTOR_20261205.md)，完整1.52B在线与高效rollout尚未合格。
- `backends/torchtitan/yuformer_rl_ext/online_cpu.py`：[原生actor/cache rollout/journal候选接口](docs/NATIVE_ONLINE_20261205.md)，保留core.*，实际CPU重启/强杀验证；完整GPU准入另做。
- `durable_rollouts.py`、`online_checkpoint.py`：有界租约、整组持久结果、actor checkpoint绑定与恢复消费；仅已验证的单机本地文件系统/CPU路径。
- `verifiers.py`、`python_sandbox.py`：严格整数答案及隔离Python stdio校验；literal-call当前关闭并返回GRADER_BLOCKED/None，可信函数判题仍待实现。
- `scripts/run_cpu_async_grpo_smoke.py`、`scripts/qualify_cpu_online_recovery.py`及[`tools/qualify_rl_durable_delivery.py`](../tools/qualify_rl_durable_delivery.py)：真实CPU诊断，不是GPU launcher。

普通rollout诊断可以先运行：

```bash
PYTHONPATH=rl/src python rl/scripts/audit_rollouts.py \
  --input data/rl/attempt/rollouts.jsonl \
  --out data/rl/attempt/rollouts.audit.json \
  --group-size 8 --max-response-tokens 8192
```

它检查完整G组、有限reward/长度及零方差等统计；生产更新还要验证完整policy/weight/behavior概率、prompt及grader release，不能只用此JSONL基础审计签发训练资格。

## 当前阻塞

[`backend.lock.json`](backend.lock.json)仍为BLOCKED：旧verl/SGLang组合的实际依赖与早期计划不一致，未在R535宿主合格安装。不能按历史Torch/CUDA说明直接安装，更不能改活跃pretrain环境。参见[源与版本边界](docs/SOURCE_PROVENANCE.md)。

原生模型含QK norm、部分RoPE、门控SWA和稀疏全局层，高效推理adapter必须逐token logits/logprob对拍。paged KV、continuous batching、跨GPU权重传输/FSDP-DCP恢复、非零lag校正、长期journaled online服务与GPU负载故障均待实测。训练reward、heldout pass@1/pass@k、长度、KL/ratio/clip、熵、零方差及base/SFT回归需分别报告。

正式GPU后训练须等待真实4K WSD→16K→64K完整训练与能力链、数据质量release及资源交接通过。当前PT链在16K能力门禁停止，用户已授权空闲八卡进行独立qualification诊断；须使用Root节点reservation、独占GPU及逐次资源/资产scope，不能伪造正式准入。CPU准备保持nice15/CUDA隐藏和原内存守卫。
