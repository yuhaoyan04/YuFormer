# 后训练接力状态

当前目标：预训练收尾期间完成数据与框架验收；拿到最终基模后，先保留基线评测，再进行SFT与RL对照。能力改善必须由相同评测协议实测，不能由loss下降、结构测试或代码测试数量推断。

## 已完成与正在等待

| 环节 | 事实 | 下一步 |
|---|---|---|
| 当前完整框架资格 | [V78](../report/POSTTRAIN_SOURCE_IDENTITY_AND_RECOVERY_20261214_v78.md)完整CPU1069项/62子测试 | 真实数据/生产GPU/能力仍需验收 |
| 工作区V78回归 | SFT/工具615项、46子测试通过；RL454项、16子测试通过，完整1069/62 | A/B共同源码身份完全一致；首次启动限制失败保留证据 |
| 数值诊断 | tiny模型24条件完成，FP32选中LP216项满足现有容差；BF16误差已量化 | 完整模型/真实GPU同策略LP与采样分布验收 |
| 停机恢复 | 真实tiny schema4 pool独立2项通过 | 正式模型/online吞吐/长期恢复仍待验；owner重启与worker替换不能混作同一重试协议 |
| 数据交接 | 独立索引FD/provider/global/prequality链25项通过；仍是隔离合成范围 | 生产issuer、输出封存及剩余stage实际接线；不能继承旧数据资格 |
| 问题预留 | 质量筛选前teacher-free引用候选及空流输出修复已在25项中通过 | Main接线与实际DAG仍待验；同问题heldout/RL标志全局归并 |
| curation | 持有式输入adapter和格式接口候选已准备 | 实际worker尚需显式接入；代码奖励输入需新版typed导出 |
| 全池审计工具 | [流式审计V5.1](../experiments/e8_posttrain_stream_audit/README.md)独立20项合成测试通过 | 完整格式10万条/128分组已完成；768分组保留报告上限失败。真实90文件审计600秒超时，无聚合报告；须有界分阶段继续全局索引 |

表中独立实验不能与Main测试总数相加；工作区预期值不作为通过结果。

## 数据验收

下载完成后逐层验收：来源与不可变revision/使用范围 → 原始格式adapter → 唯一身份与canonical split隔离 → tokenizer/chat渲染与assistant-only mask → 长度/分桶与混合 → 完整pack记账 → 六类release。

机械审计应报告各来源/任务/语言/split/use的样本与token分布、空答案/超长/重复率、SFT/RL交叉、review/drop原因及verifier覆盖。上游reported token_count需与重新编码的计数明确区分。工具调用还需核验函数schema、参数、回复关联及上下文是否充分；STEM奖励需要真实独立答案或测试，拒绝把格式正确当答案正确。

六项release是review、quarantine、teacher、history_supervision、split_contamination、use_rights。每项须绑定当前选中population、方法和来源证据；生成一份PASS JSON不代表语义质量。先由Root给出明确输入名单、哈希、每层字节与输出预算，再读实际数据；候选/抽检不能冒充全池验收。

## 基模到训练的交接顺序

1. PT→16K→64K完成，并验收最终checkpoint完整性、身份与资源交接。当前保持八卡和训练环境冻结。
2. 保留不可变base checkpoint与tokenizer/chat模板、模型配置、数据与源码身份。固定同一评测版本、任务、prompt、seed和解码口径，取得base基线。
3. 数据release通过后跑正式模型SFT构造、8卡loss/mask/梯度与DCP恢复canary；配置warmup和总更新数，使用有效assistant tokens报告吞吐。完成后对比base的指令、数学、代码及长短能力，报告回退。
4. RL先验收可信verifier、同策略old/new logprob与ratio、权重更新ACK、policy staleness、rollout吞吐与断点恢复，再扩大预算。函数调用式代码grader尚未合格时保持阻塞；已验收的数学/stdio任务与未验收任务用显式配置区分。
5. Base、SFT、RL均使用隔离评测数据和一致协议；只把正式测量写进能力结果表，不将smoke分数用于宣称收益。

## 运行与证据

PT按半日解释性复核，轻量后台队列负责等待资源。最新[停止原因诊断](../report/PRETRAIN_STAGE_DIAGNOSIS_20261214.md)确认16K已完成但未通过进入64K的能力门禁；正式SFT/RL仍等待最终基模放行与资源交接。此前半日报告保留其历史范围。

进一步发现[短来源replay与独立短上下文的语义差异](../report/SHORT_REPLAY_SEMANTICS_DIAGNOSIS_20261214.md)。[新增独立CPU诊断](../report/POSTCACHE_CPU_DIAGNOSTICS_20261214.md)中，回放21项、SFT双rank全局目标/零目标2项、恢复配置与原生helper37项、索引FD/问题引用25项、prompt6项，以及RL/SFT tiny权重桥接2/5项实际通过，各范围有重叠。真实接线暴露基础与长窗口dataset双身份混用，正在修复；同一canary全状态恢复、八卡smoke、真实SFT producer与能力对照仍待完成；不能据此宣称已证实回退根因、已恢复训练或64K已放行。

[目录结构](PROJECT_LAYOUT.md)负责导航，[技术报告](../report/TECHNICAL_REPORT.md)解释已测结果，[历史索引](engineering/HISTORY_INDEX.md)定位旧报告/日志，[工程手册](engineering/PLAYBOOK.md)与[异常索引](engineering/INCIDENTS.md)保留可复用经验。
