# 后训练就绪状态

2026-12-15当前快照。Main V82通过同源完整CPU1152项/68子测试及tiny八卡online两更新/全新八进程恢复。正式PT链仍在16K step7152能力门禁停止，64K未启动；本轮使用单独授权的空闲八卡做诊断，正式全量后训练未放行。

| 环节 | 已执行结果 | 尚未完成 |
|---|---|---|
| Main CPU | V82完整1152/68，A676/50、B476/18；441计划、444运行时、443共同pins一致，382公开源码map | CPU结构资格不替代总体数据质量或能力 |
| 完整基模SFT | 1.5166B、8 H800、HSDP2×4；真实子集96更新；格式课程99更新；同步完整保存与新进程恢复均通过 | 总体语义release、正式配方、旧域保持和更长持续负载 |
| 格式课程 | 8192train/512heldout；完整最终tokenizer/EOS/目标记账；99步warmup→cosine；恢复99/cursor792/scheduler99/targets60843 | 全量真实训练数据的八项质量验收 |
| 生成效果 | 相同64题、同严格grader：聊天协议54→64、指定格式0→64、合规答案0→33 | 加法8/22、乘法4/21仍弱；正式独立benchmark和一般推理 |
| RL | 1,263,104参数、DP8 replicas、CPU单采样worker；原生Trainer两更新/16有效group，三代不同实际权重摘要+安装ACK，全新八进程step2零更新/零采样恢复 | 完整1.52B online、HSDP传权、高效GPU rollout、长期负载和真实奖励质量 |
| 数据 | 历史90文件/1,626,453行机械审计；有偏24条语义诊断发现11须隔离family，真实子集已隔离和重打包 | 八项质量release，包括全部监督回合的答案正确性/指令遵循；未知保持OPEN |
| 保存与恢复 | 完整SFT同步逐item文件；完整状态、LR/数据游标与目标计数已实际恢复 | pinned异步全尺寸保存、长期文件数量；显式SFT完整resume拒绝基模fallback正在下一版本补强 |

[最新八卡实测](../report/POSTTRAIN_ONLINE_FORMAT_QUALIFICATION_20261215.md)、[CPU同源机器摘要](../report/metrics/posttrain_cpu_qualification_20261215_v82.json)、[当前Main RL GPU范围](../report/metrics/native_online_rl_gpu_20261215.json)、[格式课程结果](../report/metrics/sft_format_curriculum_20261215.json)。旧96步验证PPL3.4708→2.7303与新程序课程PPL8.44688→1.21260属于不同heldout，不能互相比绝对数值。

真实96步pilot使用33份逐文件等同Git `6b665f2`的冻结SFT源码；99步课程绑定当时Main的34份SFT运行源码。旧V80/V81与最初格式0/64结果保留历史范围，不叠加到V82计数。反复用于诊断的64题虽然按63个family排除训练，也不升级为正式benchmark。

正式启动仍需按当前源码绑定raw→global→reservation→curation→audit→pack，以及有效assistant targets的来源/任务/语言/长度配比。当前代码目录中的qualification入口不签发生产数据release；正式issuer/环境/封存、长阶段PT验收继续独立。候选正式评测框架[草稿PR #1](https://github.com/yuhaoyan04/YuFormer/pull/1)仍未合入Main。

原PT停止原因见[长阶段诊断](PRETRAIN_STAGE_DIAGNOSIS_20261214.md)。历史状态保留于[早期快照](https://github.com/yuhaoyan04/YuFormer/blob/6b665f2039d614b511d12c6702ff331ab39c0bcb/docs/POSTTRAIN_READINESS.md)，不作为当前运行状态。
