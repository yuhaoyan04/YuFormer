# 后训练准备状态：2026-12-09 v46

最新完整 CPU 资格于 18:21:06 UTC 完成：**489 passed / 14 subtests，86.21 秒，214 个源码身份运行前后一致**。七个阶段退出码均为 0，结束后均无自有后代进程。完整套件的递归进程树采样最大 RSS 为 3,260,829,696 B（153 次采样）；这是离散观察，不是连续内存峰值。正式 GPU SFT/RL 尚未启动。

机器证据以 [v46 组件快照](metrics/posttrain_parallel_integration_20261209_v46.json) 为入口，组件 SHA-256 为 `80f631e063f6cf69e90cac9d632d26f98e709275478929c7d8959fdefc40a93d`。各项实际执行日期、失败尝试、来源和范围分别保留，测试数字不相加。

## 框架与恢复

已合入七个原生 RL actor/runtime/Trainer 模块及五项契约回归测试。固定完整 accumulation window，DP 全局有效 action-token 分母，mean/SUM reducer 补偿、全局零目标拒绝、Adam/scheduler 时钟及参数归属校验已接到实际更新路径。原 pretrain registry 和生产运行闭包保持冻结。

隔离双 CPU rank 的实际 Trainer 方法体 canary：rank 本地 action 数 14/4，全局 18，参数与参考更新差 0；持久化复制的全局标量经 DCP 三文件共 8,908 B 恢复为 18。该 canary 采用手动实例属性和 CPU adapter，不证明 Trainer 构造、生产 from_trainer、FSDP/NCCL、完整模型优化器 DCP 或 CheckpointManager 已通过。细节见[原生 RL 接线资格](../rl/docs/NATIVE_ACTION_TRAINER_QUALIFICATION_20261209.md)。

本次新跑 native-online、durable-online 各 8 更新/4 次实际 SIGKILL；zero/infra 为 4 正更新、11 零方差 group、2 次 SIGKILL；prefill 五例和 driver 21 例分别记录。这些是 CPU reference 与故障恢复控制，不构成 GPU 异步 rollout 吞吐证明。

## 数据

正式 V5 池未替换：SFT train/validation/test 为 1,597,636 / 5,451 / 5,455，RL 为 17,571 / 132 / 208。GPQA、HLE、IFEval 继续只作隔离评测/参考。

ToolACE 新身份重建完成 11,300 行：565 个 sample_id 和 source_record_sha256 修正，其余投影字段差异 0。新 review 与身份索引显式选择，旧 review/receipt 和旧 combined DB 保留为历史；所有行仍为 review，不凭投影相同升级语义或训练资格。见[修复记录](../sft/docs/TOOLACE_ROW_DIGEST_FIX_20261209.md)。

xLAM 官方固定 revision 的 96,116,570 B 已通过离线恢复及独立完整外层结构扫描，SHA 与官方 LFS 一致，外层共 60,000 行。所有 tools 为字符串，另一个字符串字段只有键指纹与候选 answers 对应，后者名称仍为推断；内层 JSON 尚未解码。空 arguments 统计不代表没有参数；整数 ID 未进入字符串 ID 去重统计，不能据此声称 ID 唯一。下一步是有界定向二次解码和独立 call-completion 契约，不能补造工具观察或答案。完整行 raw/canonical 未见重复不等于 prompt 去重。

UltraIF 181,138 review + 9 quarantine、APIGen 5,000 行结构/4,904 review + 96 quarantine 保留原日期与资格边界。内容审核、teacher/history 监督策略、污染、license/use 和最终配方仍 OPEN；此前四行传递失败的语义审核仍为 0/4。

## 上线前剩余门禁

1. 数据 release blocker registry 接入发布 API，完成真实内容审核、污染/来源使用约束及 assistant/tool 监督和 tokenizer/pack 身份锁定。
2. 实际 RL Trainer 构造、生产 runtime factory、完整分片 DCP/CheckpointManager 与 journal/worker 权重安装 ACK 的端到端接线及崩溃恢复。
3. 1.52B GPU canary：数值、内存、吞吐、checkpoint staging/上传、在线权重同步和严格 lag0。CPU 256 MiB monolithic state.pt 不可通过提高上限充当生产方案。
4. 正式 PT→16K→64K 的能力与资源交接后，才启动 GPU 后训练与真实能力消融。

最后真实 PT 检查仍为 12:46:12 UTC，4K decay 已完成总标签预算的 83.568821%。本轮没有新增 PT/GPU 观测；下次完整检查排在 2026-12-10 00:46:12 UTC。按该旧时点推算剩约 6.08 天，包含未执行的长阶段，不能当作当前实测或完成保证。

## 本轮工程异常

保留错误解释器缺 pytest、snapshot 虚拟 Adam step、rank-local 标量 DCP、不完整 fixture 生命周期、patch 可应用却与实测源码不同、PGID 漏 setsid 后代及 HF/ESTALE 的失败证据。后续修复使用新 attempt，不覆盖失败、不追认旧 PASS。[异常案例库](../docs/engineering/INCIDENTS.md) 现为 119 近期 + 44 历史案例；[工程手册](../docs/engineering/PLAYBOOK.md) 记录复用规则。源码/计划的无损轻量快照在 ops 中，原始样本、私有索引和权重不入 Git。
