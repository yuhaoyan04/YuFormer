# 当前预训练与后训练交接

更新时间：2026-12-14。执行约束以[AGENTS](../AGENTS.md)和用户最新指令为准；此前运行日记的完整版本保留于[已发布Git原件](https://github.com/yuhaoyan04/YuFormer/blob/018d19ddd64cd200913f1fe2684526b237e473c2/report/ACTIVE_PRETRAIN_OPERATIONS.md)，历史PID与运行快照不能当作当前状态。

## 当前阻塞

16K完成7152个更新；阶段链于2026-12-13T21:39在实际长短能力门禁停止，64K尚未由该链启动。RULER、长BPB改善；RepoQA零分以及academic/chinese短CE小幅回退未满足冻结门禁。见[2026-12-14诊断](PRETRAIN_STAGE_DIAGNOSIS_20261214.md)。不得将上一次正常训练快照用于宣称实时健康，不沿用未修正的一天工期预测。

保留原始测量、FAIL和checkpoint。先区分真实能力回退与推理/评分实现缺陷，再设计具备新身份的修复；不覆盖测量、不绕过门禁、不热改冻结训练依赖、不重复启动训练或铸造新的lease。GPU保留至PT→长阶段→最终能力与资源交接完成，当前未启动正式SFT/RL。

## 后训练与维护

用户明确授权Luna并行源码审查和具体任务；Root审阅、执行和集成。Main V77已发布1065项/62子测试。V78的SFT/工具615项、46子测试已过；RL首次启动因继承FSIZE hard8MiB与子进程64MiB上限冲突，在exec前拒绝；修正启动继承契约后，a2真实454项/16子测试通过；V78完整1069/62同源回归完成。独立实验不加到Main总数。

[后训练接力状态](../docs/POSTTRAIN_READINESS.md)列出数据、SFT、RL和评测验收。实际数据release、生产issuer/封存、完整1.52B/GPU数值与恢复、online rollout吞吐、正式下游收益均单独验收。既有候选池不自动继承新源码资格。

目录清理只移除经核验过期且不被活跃进程/保护集/源码证据依赖的文件。当前历史日志和报告从HEAD移除后，由[历史索引](../docs/engineering/HISTORY_INDEX.md)追溯；原始数据与权重不进入Git。私有范围授权和工作状态留在data/health，不能整份上传。

## 低频接力

PT约半日复核，关键停止/资源变化立即处理；后台轻量队列负责等待。当前已发生的门禁失败由Root主动诊断，无需等待下一个半日周期。不要重复启动旧timer或调用旧4K reviewer/exporter覆盖长阶段。保持会话与有效准备工作，等待不做高频LLM轮询。
