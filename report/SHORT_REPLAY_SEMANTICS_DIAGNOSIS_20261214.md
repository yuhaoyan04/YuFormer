# 短域回放与实际短上下文：门禁结果和对照草案

**2026-12-14 独立诊断快照。** short-source比例不等同于实际attention上下文长度；25% source windows不自动代表4K独立attention。

## 训练与评测结果

| 阶段/指标 | 事实 | 状态 |
|---|---:|---|
| 4K | 916,258,291,712 labels | 完成 |
| 16K | 29,997,662,208 labels；7,152步 | 完成训练，能力门禁停止 |
| 完成链合计 | 946,255,953,920 labels | 4K+16K总和，不是16K单阶段数量 |
| 64K | 19,998,441,472 labels | 计划，未启动 |
| RULER 13×32 | 0.0821314→0.3891026；non-needle 0.05729→0.11167 | PASS |
| Long-BPB 3×8 | 0.7224048→0.6653043 | PASS |
| Short CE：9 domains×2,816×4,096 | macro 2.1616080→2.1478608 | 逐域零回退门禁FAIL |
| Academic | +0.130630%；delta 0.00280936；CI [0.00250094,0.00311779] | 原门禁失败域 |
| Chinese | +0.081162%；delta 0.00223037；CI [0.00067446,0.00378628] | 原门禁失败域 |
| RepoQA | official pass@.8两侧均0；192条生成都达768-token cap且无EOS | 门禁未通过；未确认scorer或RoPE bug |

这些指标呈现长域改善与短域逐域回退并存。RepoQA输出停在token cap并不能单独定位prompt、scorer、RoPE或模型容量根因。原case和评分协议不改；参考[RepoQA项目页](https://evalplus.github.io/repoqa.html)及[论文](https://arxiv.org/html/2406.06025v1)仅用于基准背景。

## 候选对照（未启动）

设计两个256-update arm，每次update 4,194,304 labels，合计增加2,147,483,648 labels：

| Arm | attention | LR |
|---|---|---|
| A | legacy full-S | peak 5e-6；warmup 16；cosine；end 5e-7 |
| B | short-source样本独立4K片段attention | 与A相同 |

使用同一模型起点、输入/source order、labels预算、seed、checkpoint身份与评测roster。保持RoPE base=5,000,000、head_dim=64、20个旋转维度。旧16K LR为peak 2e-5、end约2e-6；新peak低于旧peak但高于旧end，不称作低于旧末期LR。

原计划包括剩余64K在内共966,254,395,392 labels；加两臂后为968,401,879,040 labels。这是规划计算，不是执行记录。当前没有真实1.52B原生预检或GPU canary实测；PT能力门禁仍STOP，64K未启动。
