# 项目结构与入口

YuFormer复现完整LLM工程流程：数据获取/治理 → tokenizer → 模型 → 八卡预训练 → 长上下文 → SFT → RL → 评测。源码、配置、测试与操作说明按阶段放置，外部语料/权重和运行证据不混进源码目录。

| 目录 | 职责 |
|---|---|
| `data-process/` | 数据下载、清洗、去重、过滤和配比 |
| `tokenizer/` | BBPE训练与固定词表/聊天模板 |
| `model/` | 原生PyTorch模型与架构配置 |
| `pretrain/` | TorchTitan分布式训练、WSD、恢复 |
| `midtrain/` | 4K→16K→64K与长短能力诊断 |
| `sft/` | 指令数据治理、assistant-only打包与训练 |
| `rl/` | 问题集、verifier、rollout、GRPO/DAPO及恢复 |
| `posttrain-control/` | SFT/RL共用节点预约和租约 |
| `eval/` | 固定版本下游基准与长上下文评测 |
| `experiments/` | 可复现研究脚本、轻量结果；历史原始日志留在Git |
| `report/` | 当前技术报告、近期资格和轻量指标 |
| `docs/engineering/` | 操作规范、事件记录与可复用排障经验 |
| `tools/` | 审计、报告、维护工具 |
| `ops/` | 运行控制与冻结代码快照，训练期间保留身份 |

阶段内部使用 `README.md`、`configs/`、`scripts/`、`src/`、`tests/`。生产入口只指向当前明确合格的配置/数据身份，研究候选和旧方案不自动成为生产默认值。新产物要有来源、schema、字节/行数/哈希和使用范围。

[技术报告](../report/TECHNICAL_REPORT.md)解释配方和结果；[轻量指标](../report/metrics/README.md)保存带版本的实际测量；[工程手册](engineering/PLAYBOOK.md)保存通用规则；[异常索引](engineering/INCIDENTS.md)与机器记录保存具体反例。README负责导航，AGENTS只保留当前协作边界，避免多份文档重复维护动态结论。

清理历史产物后，以已发布commit永久链接定位原件。历史蓝图见[018d19d版AGENTS](https://github.com/yuhaoyan04/YuFormer/blob/018d19ddd64cd200913f1fe2684526b237e473c2/AGENTS.md)。从Git保留失败与原始实验，是为了复核结论；历史配置不表示仍建议运行。
