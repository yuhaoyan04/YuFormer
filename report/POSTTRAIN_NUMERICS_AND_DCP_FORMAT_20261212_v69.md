# 后训练严格数值回归与长阶段格式诊断（V69）

新增 CPU 实验验证了已有批量 rollout 的正确性及 RL 目标的独立数值梯度。[完整 Main 回归](metrics/posttrain_cpu_qualification_20261212_v69.json)839项与32子检查通过，257.73秒，306仓库源码pins稳定，无遗留子进程；正式 SFT/RL 数据和 GPU 资格仍 OPEN。

## RL 数值和采样

现有 sampler 已将同一 prompt 的 K 个回答批量 decode；本轮没有重复实现，也没有测得 GPU 速度提升。新增四项 tiny CPU 回归比较 K=4 的缓存与完整前缀采样、行为 logprob，检查不同时间 EOS、action mask、同 seed 重试、stale head 与参数原位变化。源稿的 vocab32 不符合模型的 64 整除约束，首次四项均在构造前失败；仅修正合成夹具为64后全部通过，不是算法修复。

另外三项采用独立 Python 标量 oracle 和有限差分，分别核对不等长回答的 token/sequence mean、非对称 clipping、KL 项、停止梯度输入以及 masked NaN/Inf 的有限零梯度。它们通过，但不证明真实奖励信号能提升模型能力。重复 prompt prefill、EOS 后无效行和同步开销仅是待测候选，不能当作已测瓶颈。

## 新诊断器的真实序列化格式

以本地已知合成状态调用现有 Torch 的真实 CPU DCP writer，生成一份 world-size=1 的小 checkpoint 格式夹具：9个 metadata entries、13个序列化控制探针。RNG 负载只含8组本地合成描述，不读取训练 checkpoint 或捕获训练 RNG。

独立 metadata/ZIP 解析链发现并修正 stateless BytesStorageMetadata 只有 NEWOBJ、没有 BUILD 的兼容问题，以及 ZIP storage location 只允许 cuda:0..3 的错误假设。控制项不能一概当 BytesStorageMetadata：Adam step 与 RNG 可以是 TensorStorageMetadata，必须在读取和解析前绑定 dtype、shape、chunk 与 FQN。cuda:4..7 仅作为字符串元数据解析，不调用 GPU。

root隔离候选最终30项在128MiB限额内通过，峰值约42MB；涵盖 metadata→8个控制项→RNG8描述链、模型矩阵拒绝、非法 GLOBAL/循环和 ZIP 声明尺寸。uint8 descriptor 的 payload 是原始 backing storage，消费者必须按 storage_offset/numel 切片，或严格要求完整连续 offset0，不能直接假定为逻辑向量。

手写 pickle 缺 GLOBAL 前缀/SETITEM、错误负例编码、探针字段差异和 base64/hash oracle 表示差异均作为测试夹具问题独立修正，保留失败记录；没有通过放宽安全边界来让错误夹具通过。该诊断器尚未用于实际训练 checkpoint，不证明全模型/Adam finite 或 RNG engine 恢复。

## 数据和交接

本轮只重新读取当前 V5 producer metadata，确认 refinement 指向当前 curation SHA；整理90个候选文件的私有 scope index，没有扫描样本、旧索引或数组。metadata汇总仍是 SFT train/validation/test 1,597,636/5,451/5,455，RL 17,571/132/208；32K SFT 各split为52,580/641/644。这是生产者清单绑定，不是输出文件的新全量哈希或语义放行。

较小的可证明子集应保留全局 heldout、question reservation 和 family split，并重新计长、按 RecipeV4 物化 pack。既有 release gate 已绑定 manifest、payload 和 roster digest；仅缺少显式 assistant-turn/token 分母不能直接证明存在 stale-receipt 绕过，也不需要新增签名或用户审批。

原始样本、私有审核引用、身份和读取票据不公开。八卡保留给预训练、长上下文及能力/资源交接；本轮没有提前轮询 PT。交接后仍需真实1.52B dtype/DCP/full Trainer、单卡→双rank→八卡训练与 rollout 吞吐/内存/恢复 canary，再启动带独立heldout的SFT/RL学习pilot。

可移植快照先有两次原raw17GiB准入拒绝，均未起测试；余量自然恢复后，新attempt实际30项通过、峰值41.5MB、pins稳定、无遗留子进程。没有降低门槛，先前拒绝保留；root候选、公开快照与Main完整资格分别记录。

轻量证据见[诊断指标](metrics/posttrain_deep_diagnostics_20261212_v69.json)；[可移植合成快照](../ops/posttrain_snapshots/20261212_dcp_control_v69/README.md)的执行范围单列。

另有本地SFT子集生产候选14项通过，包含真实curated_reader的合并读取和篡改分片拒绝；源稿revision字段误取在静态审查中修正。尚未生成实际子集，工具recipe绑定仍需真实helper对照。3条已审阅concerns已绑定完整messages和准确样本身份，准备review-only阻断库存；旧registry要求的normalized ordinal未知，没有编造，消费适配仍待完成，不能称数据已过滤。
