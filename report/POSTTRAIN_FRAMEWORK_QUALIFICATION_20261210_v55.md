# V55：后训练框架与恢复资格

**状态：Main 与隔离完整套件均 680 PASS / 21 subtests，五项 fresh CPU controls 经 root 回执核验通过。正式 SFT/RL 数据放行、完整异步 rollout、生产 GPU 与能力门禁仍开放。

## 完整回归

| 来源 | 结果 | source pins | 最大采样进程树 RSS |
|---|---:|---:|---:|
| 隔离候选 W54 full a5 | 680 PASS / 21 subtests；controller/launcher/worker exit 0 | 424，前后相同 | 3,358,224,384 B（1,263 个采样点）|
| Main fresh full a1 | 680 PASS / 21 subtests；controller/launcher/worker exit 0 | 425，前后相同 | 3,316,273,152 B（1,578 个采样点）|

两次均 CPU-only、未读 corpus、未用 GPU，进程树结束后无后代。Main 应用回执将隔离候选的 **21 个 source-union 路径**绑定到 SHA；其中 12 个路径相较此前状态发生新增/变化，9 个路径保持相同。这是资格依赖 union 数量，不是“改动了 21 个文件”。Main fresh full a1 是应用后的独立实测，不能由隔离 a5 替代。

## Fresh controls

四项 control 均在 Main V55 当前源码上独立重跑，controller/worker exit 0、source pins 前后相同（各 437 pins）、没有后代：

- **Native cached online**：tiny CPU cached sampler、真实 GRPO/Adam、严格 lag0；8 次 durable optimizer update、4 个受控 SIGKILL 边界，显式 seed `20261205`。范围为单机 SQLite、CPU reference checkpoint。它不是 GPU/FSDP/native DCP/RPC 资格。
- **Driver**：独立 driver control 21 PASS；该数不与完整套件或其他 control 相加。
- **Durable online**：tiny CPU strict-lag0 路径，8 次 durable update、4 个受控 SIGKILL 边界；范围仍限单机 CPU reference 恢复。
- **Zero/infra**：正向 case 各 4 次 durable update；观察到 11 个 zero-variance groups，2 个受控 SIGKILL；verifier infrastructure/budget 拒绝不推进 optimizer。它不证明自然语言 reward 或任务能力。

Native control 附带 `native_qualification`，注明 `core.*` actor keys 和 CPU-reference `torch.save`，不是 native DCP。该组旧 cached GRPO restart controls 与下一节 B9 的 tiny native DCP/journal launcher parity 属于不同证明路径，不能拼成完整在线 Trainer/GPU 资格。

## Two-rank launcher、run origin 与 rank-record 发布

W54 B9 的真实 torchrun 双 CPU DDP canary 用 Trainer 方法壳、固定 teacher-forced responses 与 synthetic rewards。连续两步与一步后恢复再一步相比，actor、optimizer、scheduler、journal head/cursor、global action-token accounting 和 policy revision 相同；resume actor 初值匹配 first-half final。parity artifact 中 RNG 摘要只覆盖 rank 0，不代表每 rank 独立 RNG parity。它不覆盖真实 sampled rollout 或完整生产 Trainer constructor。

Torchtitan seed 字段 owner 是 `DebugConfig.seed`：`TrainingConfig` 没有 seed 字段。Fresh origin 要求实际生效的 debug seed 与 origin seed 一致。Weight-only parent 的 origin `training_seed=None` 合法，但本次训练仍须显式非负 debug seed，且 seed 纳入训练 recipe identity。Same-run resume 的权威是已提交 DCP marker、journal 与保存的完整训练身份；传入 resume 意图本身不是认证。

B11 原子 write-once rank record 修复 peer 可能读到 partial 文件的发布竞态，目标为 16 PASS / 7 subtests。随后 a3 full suite 保留了真实 launcher cleanup 失败：two-rank worker 已成功，但 finally 漏删 `.rank-N.json.publication.lock`，导致 rendezvous 目录不能移除。B12 清理只处理已确认进程组退出后的预期 rank JSON 和对应 lock；活进程组或仍持有的 lock 会拒绝，未知 partial 保留。B12 target 为 21 PASS / 7 subtests，但 fake cleanup fixture 因缺少 `debug` 字段失败。B13 仅将该 fake fixture 改为 `SimpleNamespace(debug=SimpleNamespace(seed=913))`；它不是实际 typed `DebugConfig` fixture，B13 target 为 4 PASS。B12 生产实现未改变。后续隔离 a5 和 Main fresh a1 完整回归均通过。

Tiny-origin V6 的定向 fixture 1 PASS，只说明 tiny manager/origin 字段合同。它不能认证正式 parent-weight provenance；生产 parent verifier 和完整来源发布仍开放。

## 历史完整套件失败保留

| attempt | 结果 | 历史状态和失败记录 |
|---|---:|---|
| a1 | 673 PASS / 21 subtests | FAIL，旧 tiny-origin fixture 缺生产者签发的 origin 字段；status/log SHA 保留 |
| a2 | 674 PASS / 20 subtests | FAIL，真实 rank agreement record 发布竞态；status/log SHA 保留 |
| a3 | 675 PASS / 21 subtests | FAIL，rank publication lock 遗留导致 rendezvous cleanup 失败；status/log SHA 保留 |
| a5 | 680 PASS / 21 subtests | 当前隔离候选完整 CPU 回归通过 |
| Main a1 | 680 PASS / 21 subtests | 应用候选后的 Main fresh 完整 CPU 回归通过 |

早期失败记录未被覆盖。a1/a2/a3 与后续 a5/Main a1 分属不同 attempt 和 source 时间点。

## CPU prefill-reuse benchmark

Main prefill 独立 control 外层 controller、child exit 0，source pins 前后稳定（437 pins），没有后代；benchmark artifact 记录 `MEASURED_CPU_GROUP_PREFILL_REUSE_NOT_GPU_OR_RUNTIME_RELEASE`，5 cases。测量对象为 820,480 参数、float32、单线程 tiny CPU 模型；不是 YuFormer 1.52B 或 GPU。五个 case 的 prompt 长度为 32/128/512（group size 8）及 128/512（group size 16），生成 response 长度分别 256 或 497 tokens，`max_new_tokens=32`。seeded responses 一致，最大 behavior-logprob delta 约 `4.77e-7`，最大 logits delta不超过 `5.96e-7`。测得 prefill 时间比（baseline/reuse）约 2.53–12.76，whole-generation 比约 1.08–3.42。它们只描述该 CPU fixture 的 measured timings；root 已独立核验五例 token 数、响应和误差；这些结果仍不构成更宽的效果或运行时结论。

## 预训练状态边界

现有 09:40 UTC PT 记录是轻量 health check：step 199480、4K decay、86.59%；16K/64K 未开始，event prefix rehash 未执行。它不是 full review，没有改变 review due，也没有触发本轮 PT 报告导出。

## 仍开放

- Prefill 的 root semantic validation/receipt 核验。
- 完整生产 Trainer constructor 与 producer/parent-weight verifier。
- C1 cached sampler 到生产 worker/update 的连接；当前独立候选不等于已接入。
- 1.52B 权重分片安装、生产 DCP、GPU/FSDP/NCCL 吞吐与恢复。
- 正式数据质量和 rights/use release 六项 gate。
- paired downstream capability、退化与 agentic execution evaluation。

因此，V55 通过的是指定的 CPU 测试与 tiny controls；它不是完整 post-training release、GPU 资格或能力提升结论。字段 owner、rank publication 和 cleanup 的根因与修复如上；P177/P180 后续核验已同步案例库，不重复增列相同问题。

Root 核验包括全部恢复 case 的 actor 参数零差异、optimizer/counters 一致、实际 SIGKILL=-9；prefill 五例 seeded response 相同，logit/logprob 最大差异低于 1e-5，按实际 prompt/group 核对 forward token 数。参见[完整套件](metrics/posttrain_cpu_qualification_20261210_v55.json)、[集成指标](metrics/posttrain_parallel_integration_20261210_v55.json)与[五控制回执](metrics/posttrain_controls_root_verification_20261210_v55.json)。

## 发布前最终源码复验

仓库 staged 审计拦截测试文件一处行尾空格。清理后 AST 完全相同，仍重新执行 Main full a2：680 PASS / 21 subtests，425 pins 前后稳定、无后代，采样 RSS 3,366,285,312 B / 1,614 点；状态 SHA `8e9a10ec8960ac89a9636b1f02fe9cf82650f69190d84aec50e026ecb8b5b0e5`。上文 Main a1 与五项 controls 保留各自原始字节证据，controls 在这次仅测试空白清理之前完成，运行时算法源码相同。首轮发布审计失败保留，未提交或推送失败候选。最终轻量 full-suite 指标引用 a2。
