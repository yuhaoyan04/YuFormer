# 后训练就绪状态

2026-12-15当前快照。八卡按用户安排用于独立后训练诊断；正式PT链仍在16K能力门禁停止，64K未启动，没有伪造PT完成或正式后训练release。

| 环节 | 已执行结果 | 尚未完成 |
|---|---|---|
| Main CPU | V79完整1073项／62子测试，A616/46、B457/16，同源424共同pins | GPU/真实数据能力不由CPU总数替代 |
| 完整基模SFT | 1.5166B、8 H800、HSDP2×4；原生PT加载、3次合成更新、3次完整DCP保存、新进程全状态恢复 | 真实精选数据pilot与固定前后评测 |
| 保存内存 | SFT同步逐item文件，实测PSS约14.15GiB；恢复约10.01GiB | 长序列、长期吞吐和文件数量负担 |
| 数据 | 90文件／1,626,453行机械审计；SFT正reported targets与RL question-only分流交叉核验 | 最终重编码/mask、15条空中间轮审查、teacher/history/rights/去污染等六类release |
| RL | 实际八卡构建通过；CPU457项／16子测试 | behavior前向后FSDP参数所有权问题；真实GPU更新、online rollout/版本ACK/DCP组合 |
| 下游能力 | 未签发提升结论 | 固定任务、prompt、seed的基模与SFT后对照 |

逐阶段证据与失败边界见[GPU验收](../report/POSTTRAIN_GPU_QUALIFICATION_20261215.md)、[Main V79机器摘要](../report/metrics/posttrain_cpu_qualification_20261215_v79.json)和[技术报告](../report/TECHNICAL_REPORT.md)。

真实小规模SFT可以按现有qualification模式做candidate诊断；必须如实标记，不能把它转换成正式六项quality release。训练pack仍需通过最终tokenizer、asset/manifest、segment/mask、几何、cursor与来源划分检查。候选评估框架[草稿PR #1](https://github.com/yuhaoyan04/YuFormer/pull/1)尚未合入Main，不能当作Main现有功能。

旧独立CPU与恢复工作记录保留于[历史快照](https://github.com/yuhaoyan04/YuFormer/blob/a4bdebd3d45d422a2d6b1231a8bb41bb5751ad69/docs/POSTTRAIN_READINESS.md)。本页替代旧队列与旧“GPU未启动”状态。
