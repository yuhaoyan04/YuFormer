# 后训练准备：来源行身份修复与完整回归

当前完整 SFT/RL CPU 回归为 **484 passed、14 subtests，85.93 秒**，实际检查于 2026-12-09T15:08:43.313189UTC。两个阶段均实际 exit0，无残留自有子进程。新 full-suite 内的双 rank native 回执来自本次真实运行；SFT 正目标 guard、packing 门禁与此前 RL 控制仍包含在完整套件中。不同版本和定向控制不相加。

ToolACE 的跨块解析缺陷已修复：旧代码压缩 buffer 后未同步行起点，使 565 / 11,300 个来源行哈希错误。一次完整源流的独立 byte framer 对拍确认，新代码行哈希全部正确，旧/新解析出的 canonical 会话对象没有变化；严格资产解析也已拒绝重复 key、非有限数及非法 UTF-8。见[具体修复及证据边界](../sft/docs/TOOLACE_ROW_DIGEST_FIX_20261209.md)。旧 review 与依赖来源哈希的索引仍待重建，保持隔离，未继承新 PASS。

APIGen-MT 另完成全部 5,000 条的结构归一化 dry-run：4,904 条 review、96 条 quarantine；计算出的规范化 JSONL 为 200,389,754 bytes，SHA `9fc944361d4432ee9bbbc38cb6a00d0ab422f920f7eb1a0fac8787b1f672b83a`，正文没有落盘。21,564 个派生调用 ID、21,048 个 schema matched、147 个 mismatch、369 个未匹配名称均仅覆盖 4,904 条成功归一化记录。行分区计数 4,904/96 的分母是全部 5,000；96 条未记录的具体契约错误仍未知。

四条定向内容审核尚未完成，均 **UNREVIEWED**。第一轮完整展示预算不足，未用截断内容下结论；第二轮实际完整 compact 输出 82,840 bytes，但外层 JavaScript 使用不存在的 `TextEncoder`，内容未送达审阅模型，且没有可恢复的缓存。两个有界定向读取各 88,164 bytes，原始样本未落盘或发布；这不是模型/数据内容错误。索引和行 SHA 通过不等于语义审阅通过。API 参数正确性、模拟观测真值、来源使用、τ-bench 关联污染与历史 assistant 监督策略仍阻塞准入。

用户确认访问后，xLAM 的固定版本 HEAD 已实际返回 302，96,116,570-byte 目标及 LFS SHA 已锁定。首次离线 fixture 因 BytesIO 无真实 fileno 而失败，未发 payload 请求；修复 fixture 后 10 项通过。随后来源 API/README 共 13,777 bytes 已核验，cardData 标示 CC-BY-4.0，但 payload 获取尝试失败，CLI/controller/tool outer 实际为 1，保留 0-byte partial；网络已读取字节未被记录，不能由空文件倒推为零。错误被归为 `UNEXPECTED_FAILURE`，具体类型未知，正在补充安全诊断而非盲重试。[失败回执](metrics/xlam_payload_acquisition_failure_20261209_v2.json)不代表下载完成。它可能是单轮 function-call completion，需要自己的任务/结束契约，不能补造观测把它当完整 agent 轨迹。

仓库 Multi-IF 接口的 16 项合成控制仅重验自身源码身份，保留原执行时间；官方 grader、真实模型和能力分数仍未通过。原 RL kernel 双 CPU rank mean/SUM 对串行梯度/参数一致的测量也保留原时间，未迁移为新 runtime/Trainer 的资格。

RL 新 runtime 正在 `/opt` 隔离迭代：共同拒绝 rank-local 配置异常、拥有不可变配置、验证实际 reducer/hook 与目标函数边界。另一分支准备独立 RL registry/Trainer 接线，现有 pretrain registry 不会构造 RL actor，单独 helper 不会自动接入 `Trainer.train_step`。Trainer step、输入 token/动作计数、checkpoint 与 sampler/journal 生命周期必须贯通，尚未宣布完成。GPU/FSDP2、异步 rollout、sharded durability 和 C0→C1→C2 能力验收继续保留独立门禁。

八卡仍留给 PT/context，本次没有新增 PT/GPU 观测或修改其代码、配置、环境、数据与租约。下一完整检查为 UTC 2026-12-10 00:46；当前进度与 ETA 仍只引用 12 月 9 日 12:46 的观测。[组件机器快照](metrics/posttrain_parallel_integration_20261209_v43.json)分别记录当前完整回归、真实源审计、历史结果和未完成项。
