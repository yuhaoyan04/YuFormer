# 长上下文启动诊断与故障处置

用户于 2026-12-08 要求：长阶段启动后深入分析 RoPE、混合与工业方案差异；系统和质量合格则继续，发现实际故障则诊断修复。本文是执行手册，新增的诊断项不冒充已经部署的自动门禁。现有冻结 coordinator、数值守卫、阶段能力门禁继续负责运行控制；不修改其 114 文件闭包。

## 触发点与证据

4K 真实完整终态、16K 配置生成/首个实际更新、16K warmup 结束（72）、首次保存/验证（128）、后续已有验证节点、16K 完整终态，以及 64K 对应节点（warmup 48）。阶段准备完成不等于开始训练；必须核对真实 attempt、PID/start ticks、更新日志、native 控制状态与冻结身份。16K/64K 都要检查最终非 cadence 对齐更新。半日助手检查遇到 context 变化时，旧的仅限 4K reviewer 会要求人工分析，此时改用阶段证据，不绕过断言或重写旧 receipt。

只读复用已有标量、日志、原生控制回执和评测结果，不启动竞争 GPU 任务。不用首批编译/保存耗时当稳定吞吐。轻量后台事件观测可以运行，新增 CPU 重任务须先通过原 raw16/effective32GiB 门槛、nice15/隐藏 CUDA/单线程及 RSS 预算；没有事件时不增加助手轮询。额外全量数据扫描、完整 tensor 扫描或 GPU 对照需要独立资源交接，不能混入现有运行。

## RoPE 与 attention

冻结模型 head_dim=64、rope_percent=.334，实际截断至偶数 rotary_dim=20，共 10 个频率对，其余 44 维不旋转。三个 context 的 base 都是 5,000,000；频率分母是 rotary_dim，不是 head_dim。核对真实加载配置、权重结构、位置范围、cos/sin 表长度、FP32 频率生成与 BF16 应用、Q/K 半区布局、position_ids 与同阶段恢复。特别保留先前 compiled backward 半区别名故障的资格来源，不能为了“对齐论文”重写已合格的旋转布局。

静态频谱报告见 `report/metrics/long_context_rope_static_inventory_20261208.json`：列出各频率、周期、4K/16K/64K 端点相位和低频位置敏感度；仅为解析计算，不是实际 tensor 对拍或模型能力结论。较大 base 使低频变化更慢，不能据此直接推断外推必然更好。与 1M/10M 的比较只是候选假设；如需性能消融，必须从同一封存 parent 分出独立分支，匹配 labels、数据顺序、更新/计算预算并保留短能力约束，不能热改主线。

本模型 18 层中 15 层 128-token 滑窗、3 层全局，使用确定性 Flash 全局 attention 与编译 Flex 滑窗。检查所用 kernel/编译/重计算策略与已有数值资格一致，禁止回退到显式平方 mask。64K 的 MLP 选择性重计算、32 路 loss 分块和 allocator 策略是已测组合；不将整个 attention 算法描述为线性计算复杂度。低显存占用不能证明跨窗口远距离检索有效。

## 实际数据混合与有效上下文

按实际 reader 的 (source_id, token_offset, replay) 三元组和全局 consumed_samples 审计；16K 每更新 256 窗口、64K 每更新 64 窗口，均为 4,194,304 labels。每 8 个窗口中恰好 2 个 replay；全 rank 汇总去重后再计数，不能把每 rank 的本地游标当全局偏移。同阶段恢复检查接续区间无遗漏或重复，阶段间 weight-only 初始化应重置优化器/LR/RNG/游标。

每条窗口独立读取 S+1 token，分别生成 input[:-1]/target[1:]。禁止把三元组窗口展平成 stride-S 流导致边界漂移；EOS=0 是有效监督目标。25% 是回放来源窗口/固定长度 labels 比例，不是 25% 实际短 attention 序列，也不是 25% 不重复数据。对 replay 和主长源分别分析文档长度、EOD/边界、重复、来源/语言/代码数学份额；原数据审计未包含的分析明确标作未测。不把长 packed 窗口内许多短文档当作自然长文，也不把 declared replay flag 当作实际短能力保持证明。

优先复用既有 source-byte/window admission；只在新证据需要时，按原 CPU 守卫执行已消费索引区间统计。数据源、tokenizer、release/index/parent 与实际 run identity 都要绑定。保持训练/验证去污染范围声明，RepoQA 的 no-context control 不等于已证明从预训练语料中排除。

## 数值、吞吐与学习率

对照实际 optimizer 使用 LR、warmup 最后步、cosine 首尾与保存的 next LR，遵守现有 frozen scheduler 的虚拟终点语义；不把新 SFT actual-update policy 移植到 PT/midtrain。检查 loss/grad norm 有限、loss 归一化/有效 labels、gradient clipping、rank 同步、Adam step、逐 rank RNG、checkpoint/control/source 及游标。不同 batch 的端点 loss 不作为质量对照。

warmup 后复用实际稳定窗口 P10 TPS、MFU、显存、allocator/通信/保存异常和数据等待，区分编译开销与长期下降。记录原有硬件告警和 memory.failcnt 的增量与证据；单独的分配失败计数不能证明 OOM kill。

## 能力与继续/停止标准

正式能力规则仍是 `eval/configs/context_stage_gate_v1.json`，不得事后放宽。实际封存 parent/candidate、冻结 paired cases、逐样本预测与无舍入分数覆盖：RULER 13 类任务（含非 needle）、books/code/math 长文 BPB、六语言 RepoQA 及 no-context controls、九域 short_core。按距离/深度/长度查看已有输出；如缺这些维度则明确证据缺口，不凭想象补曲线。诊断子集成绩不写成完整公开 benchmark。

系统守卫通过且阶段能力合格，继续冻结主线。单次有限 loss 波动或与论文超参不同先保留观察，不能直接称崩溃。非有限 loss/梯度、错误来源/游标/LR/断点身份、实际 NCCL/CUDA/worker 失败、损坏保存属于故障；现有控制器应 fail closed，确认其真实终态，不重复杀已退出进程。能力门禁失败则停止升级 context，保留完整 parent；不自动重训已完成 4K。

处置顺序：封存原失败/日志/控制/版本/窗口 → 判断数值、数据、编译/kernel、保存或资源原因（未知就保留未知）→ 在隔离分支复现 → 最小修复及独立数值/数据/断点资格 → 实际八卡 canary/必要的 SIGKILL 恢复 → 新不可变运行身份与恢复点 → 继续。禁止补写 PASS、删除原失败、盲改 RoPE/LR/混合、改变 active lease/generation 或直接从未合格 checkpoint 接续。

## 公开工业参照的适用范围

- [Llama 3 §3.4.2](https://arxiv.org/html/2407.21783v3#S3.SS4.SSS2)：405B 的 8K→128K 六阶段、约 800B 长阶段 tokens，按短能力恢复及 needle 验证适应。其规模与 tokenizer 不同，不能按绝对 token 数判定本项目 50B 是否足够。
- [Qwen2.5 §3.3](https://arxiv.org/html/2412.15115v1#S3.SS3)：普通版本 4K→32K 并调整 RoPE base，Turbo 使用更多长度阶梯及 40% 当前最长/60% 较短序列；推理另用 YaRN/DCA。本项目固定 base、固定长度来源回放与这组长度分布不等价。

2026-12-08 当前状态：只完成静态配置/公式盘点和既有系统资格，正式长阶段尚未开始，新增清单不是能力 PASS。最终依据真实稳定运行、配对能力和冻结规则决定继续或修复。
