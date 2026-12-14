# 技术报告与实验结果

从[技术报告](TECHNICAL_REPORT.md)了解架构、预训练配方、选型与实际结果；从[后训练接力状态](../docs/POSTTRAIN_READINESS.md)查看尚未完成的门禁与接力顺序。

| 入口 | 内容 |
|---|---|
| [技术报告](TECHNICAL_REPORT.md) | 项目的当前结论和限制 |
| [轻量指标](metrics/README.md) | 带时间/版本/范围的实际测量 |
| [当前框架资格](POSTTRAIN_SOURCE_IDENTITY_AND_RECOVERY_20261214_v78.md) | V78完整1069/62同源CPU回归与实际失败边界 |
| [当前PT停止诊断](PRETRAIN_STAGE_DIAGNOSIS_20261214.md) | 16K完成后能力门禁失败，64K待诊断放行 |
| [最近完整PT复核](PRETRAIN_HALF_DAY_REVIEW_20261213T1246.md) | 2026-12-13T12:46历史快照，非实时状态 |
| [长上下文CPU准备](LONG_CONTEXT_CPU_READINESS_20261212_v66.md) | 合成阶段合同与RoPE诊断，不是GPU/能力放行 |
| [历史报告与日志](../docs/engineering/HISTORY_INDEX.md) | 已发布Git原件、哈希及大小 |
| [工程经验](../docs/engineering/PLAYBOOK.md) | 经过具体异常验证的可迁移做法 |

旧版本保留其当时范围，不能覆盖当前未验收项；raw数据、权重和运行日志按外部资产管理。实验脚本保留在experiments，历史原始日志不继续堆在当前目录。
