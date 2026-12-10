# 后训练准备状态：2026-12-10 v50

当前主分支完整 CPU 套件 **585 passed / 14 subtests，112.17秒**；actual outer/controller/child0，292代码与证据 pins 前后一致，没有残留后代。parent+descendant离散采样1084次，RSS最大3,249,598,464B，非连续峰值。[组件证据](metrics/posttrain_parallel_integration_20261210_v50.json)、[完整资格](metrics/posttrain_cpu_qualification_20261210_v50.json)。正式GPU SFT/RL尚未启动。

## 恢复与更新状态

修复SFT首次保存通过零LR真实step初始化Adam而使step1/scheduler0的问题；现在直接物化virgin step0/零矩。新的真实CPU反例又发现：时钟和LR合法时，加载NaN一阶矩仍会使下一步权重变NaN。SFT/RL现在在保存/加载边界验证矩有限、二阶矩与AMSGrad max非负、step0矩全零、完整参数归属与LR计划一致。每个update只做轻量时钟/LR检查，不逐步扫描全部矩。[详细框架报告](POSTTRAIN_FRAMEWORK_QUALIFICATION_20261210_v50.md)。

完整DCP失败可能已经原位改写部分内存；manager/Trainer进入不可继续状态，必须丢弃实例并从有效checkpoint在新进程恢复，不能声称内存已回滚。已安装PyTorch的CheckpointException直接继承BaseException；现在覆盖该异常并保留监督信号退出语义。RL逐rank Python/NumPy/Torch CPU/CUDA RNG payload及拓扑/身份/步数接入manager，实际单/双CPU rank同步DCP测试不证明GPU CUDA恢复。

首次Main完整测试583通过/2失败：一处是scheduler standalone load不再设置实际LR的回归，一处是旧方法fixture缺少device和合法optimizer/scheduler。V8将defer限定在manager DCP恢复窗口，finally清理；公开scheduler API仍恢复LR。独立49项通过后，fresh Main585/14通过。较早组合测试85/10、91/4、94/1、95/1和最后96/0的失败及原始SHA均保留在[尝试谱系](metrics/recovery_dispatch_failure_lineage_20261210_v50.json)，没有覆盖为PASS。

## Rollout与恢复控制

真实journal新增opt-in V3窗口预留/中止账本和受预算约束的动态重采样；保留V1/V2兼容，拒绝隐式迁移。Trainer的should_continue_training seam在外层step递增前共同准入完整正action-mask、非零advantage窗口。零方差、数值无效、基础设施错误分别记账，预算/超时耗尽不推进Adam或scheduler。正窗口执行后的状态仍是STEP_EXECUTED_PENDING_DURABLE：完整DCP完成标记→journal恰好一次commit→worker权重安装ACK→cursor activation尚未端到端实现，禁止下一窗口/不完整state export。

当前源码五项独立CPU控制全部重新执行，未复用改动前源码的PASS：native driver为8次durable更新、4个自有SIGKILL边界、final version9；driver测试21项；durable控制8更新/4SIGKILL；directed zero/infra为每正例4更新、2SIGKILL、bootstrap后11个零方差组，负例保持状态不变；prefill复用5个配对case获得实测结果与数值/采样一致性。prefill receipt的状态是MEASURED而非生产PASS，CPU速度比不外推GPU。这些数字不与585相加。

native第一次执行child/controller0，但工具outer结果在上下文切换后不可取回，保留UNKNOWN；第二次独立新attempt实际outer/controller/child0，不追认第一次。同步小型DCP、方法壳与CPU journaled driver不是生产Trainer constructor/FSDP/NCCL、完整分片权重安装、异步上传或1.52B能力资格。双CPU rank SFT/native RL artifact来自同次完整套件，不重复算实验。

## 数据

V5保持SFT1597636/5451/5455、RL17571/132/208。SFT packer/production loader六类typed release gate已接线，真实选中数据release仍未签发。ToolACE11300行review，GPQA/HLE/IFEval仅隔离评测/污染参考；两个已知UltraIF ID拦截不是全池质量率。

xLAM60000行typed review完成。旧分类器OSError/errno/read_started UNKNOWN与exit1保留。新本地恢复验证已有SQLite投影与60000ordinal/offset，两个逐行count仍UNBOUND。新seek仅18行/53192B；8条私有详情的源类型别名诊断中，11个唯一目标调用的15个参数类型匹配，两个同名冲突调用不评分。两个默认值注解不匹配不能直接当工具错误。没有执行工具或补造观察/最终答案，也未进入V5。[数据报告与有界证据](DATA_PREPARATION_20261210_v50.md)。

## 正式准入与PT

后续阻塞仍包括：真实数据release/污染/use-rights/配方；专用生产RL builder与完整Trainer构造；完整DCP—journal—ACK—cursor事务及故障恢复；1.52B分片权重安装；八卡数值/HBM/吞吐/恢复；held-out能力验收。外部verl/SGLang依赖锁BLOCKED，活跃环境不混装。

既定半日任务已于12月10日00:46UTC独立完成：196520updates/824264622080labels，总预算85.3051%，4K decay；八卡99–100%、ECC0；786控制回执/19654实际LR观测通过，非新全浮点扫描。192k→194k→196k九域宏CE2.210346937→2.210004330→2.202177286，8域端点改善；web2.677999020→2.678431511→2.679200649（+0.0448704%）仍ATTENTION，根因UNKNOWN。exp宏CE9.04468仅域PPL几何均值，逐文档CI与公开最终能力仍OPEN。[半日原报告](PRETRAIN_HALF_DAY_REVIEW_20261210T0046.md)。

该时点预计剩5.522天，约12月15日13:17UTC，含尚未执行16K/64K，不保证验收日期。下一次完整PT/GPU检查12月10日12:46UTC；本次后训练发布不重放PTreview/exporter或修改published_reviews。八卡继续保留给完整PT/context/capability/resource交接，冻结114文件执行闭包、数据、驱动、环境和租约。
