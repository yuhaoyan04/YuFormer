# YuFormer RLVR

> 2026-12-13 V71：Main完整CPU918项/54子检查通过。修复tiny-loader与真实DCP manager构造接口；实际Trainer.train CPU/Gloo method-shell已覆盖step0 baseline、真实journal/window、GRPO更新、DCP/ACK/ACTIVE及源耗尽负例。该scope不覆盖完整Trainer.__init__/sealed GPU入口/实际1.52B或外部sampler；journal-less tiny GPU诊断仍拒绝完整load/save。见[当前报告](../report/POSTTRAIN_FULL_LOOP_AND_DATA_EVIDENCE_20261213_v71.md)。

历史 V46.1（2026-12-09 18:21 UTC）完整CPU套件489项/14subtests通过（214 source pins）；fresh native与research durable各8updates/4SIGKILL，zero/infra另2SIGKILL、driver21控制及prefill5case测量均已完成。严格lag0/权重ACK为CPU参考路径；**正式1.52B GPU RL、长期负载/RPC、高效GPU backend及真实STEM-agentic能力仍待资格。** 新数据保持隔离review，工业异步对照与C0/C1/C2协议仍是计划。

最新数据与实验状态见[动态准备报告](../report/POSTTRAIN_PREPARATION_STATUS_20261209.md)、[工业方案](docs/INDUSTRIAL_PLAN_20261204.md)和[持久投递说明](docs/DURABLE_DELIVERY_20261205.md)及[持续CPU runner](docs/DURABLE_ONLINE_20261205.md)。CPU机制通过不代表STEM能力提升；现有多任务tiny控制仍接近随机，正对照仅证明可学习优化与同步。

## 实现入口

- `src/yuformer_rl/objectives.py`：GRPO分组优势、非对称裁剪、token/sequence归一化与reference KL。
- `online_training.py`、`cached_policy.py`：原生KV rollout、真实AdamW更新和完整权重ACK；严格同策略组。
- `scripts/durable_cpu_online.py`：实际持久在线CPU runner及默认关闭的组内prefill计算复用，配置/source/checkpoint身份与恢复绑定。
- `backends/torchtitan/yuformer_rl_ext/actor.py`：原生动作logprob分块重算、显式DP归约与dummy rank边界；[22项专项及真实双CPU rank/DCP候选验证](docs/NATIVE_ACTOR_20261205.md)，GPU与分布式在线尚未合格。
- `backends/torchtitan/yuformer_rl_ext/online_cpu.py`：[原生actor/cache rollout/journal候选接口](docs/NATIVE_ONLINE_20261205.md)，保留core.*，实际CPU重启/强杀验证；完整GPU准入另做。
- `durable_rollouts.py`、`online_checkpoint.py`：有界租约、整组持久结果、actor checkpoint绑定与恢复消费；仅已验证的单机本地文件系统/CPU路径。
- `verifiers.py`、`python_sandbox.py`：严格整数答案及隔离Python stdio/literal-call校验，基础设施失败不写reward=0。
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

所有GPU后训练必须等待真实4K WSD→16K→64K完整训练和能力链通过并完成资源交接。当前八卡仍服务pretrain；数据与CPU准备保持nice15/CUDA隐藏和原内存守卫。
