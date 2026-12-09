# 后训练准备状态：2026-12-09 v49

主分支完整 CPU 套件实测 **542 passed / 14 subtests，86.51 秒**，9 个 warning 保留；279 个代码与证据 pins 前后一致。工具 outer/controller/pytest 均退出0，无残留自有后代。parent+descendant RSS 离散采样832次，最大3,335,651,328 B，不是连续内核峰值。[组件证据](metrics/posttrain_parallel_integration_20261209_v49.json) SHA `5ce2a79e64a019aa0833a4c869382db045e34aa0d855e310420c2db24a1b09d6`；[完整资格](metrics/posttrain_cpu_qualification_20261209_v49.json)。正式 GPU SFT/RL 尚未启动。

## 修复的恢复漏洞

TorchTitan 的初始 Adam state materialization 会执行一次零LR的真实 optimizer step，使 Adam step1 而 scheduler0。RL-only optimizer 改为直接构造 virgin step0/零矩状态，保留优化器实现与参数组契约，拒绝部分/外来/过期状态。真实 TorchTitan optimizer、scheduler、CheckpointManager 和单进程 DCP 的 CPU method fixture 已验初始保存、正步恢复与下一次参数/矩状态连续性；fixture 用 object.__new__ 创建 Trainer 方法壳，没有运行生产 Trainer constructor，也不是完整分片 GPU DCP。

进一步的真实 CPU 反例发现：有限负 LR 能通过旧加载和 clock gate，已知+1梯度把标量权重1推向1.0504999160766602，更新方向错误。该反例实际 outer/controller/child0 仅表示成功复现漏洞。[原始反例](metrics/negative_lr_reproduction_20261209_v49.json)保留，不作训练PASS。修复拒绝负值、非有限、布尔和复数 LR，并在保存、恢复、runtime factory 和更新前按实际绑定的 TorchTitan LambdaLR 重新计算 expected LR，核对 epoch/base/initial/group LR，不能只信可被污染的 `_last_lr`。Tensor LR 保持原 dtype 乘法，再转换比较，防止 float32 warmup 合法值被误拒。恢复失败后 trainer 被标记不可继续。

独立联合测试实际53项通过，含17个新LR范围、计划一致性、Tensor warmup/cosine连续性用例；随后才跑本轮主分支542/14。先前52通过/1失败为 fixture 的错误消息断言，生产行为已拒绝并 poisoned，失败保留。原V48主分支525/14发生于LR修复前，作为历史保存，不能冒充当前资格。

## Rollout worker 与恢复范围

真实 durable journal 新增 opt-in schema V2：worker incarnation、sync epoch、online head 与配置/奖励/sampler契约共同绑定ACK；claim/renew/complete/fail接到真实 TensorCachedSampler worker。lease 由事务内单调时钟判断，调用方不能传入伪造 now_ns；decode边界可取消。语义结果哈希排除delivery provenance，另存lease/incarnation绑定摘要，避免重投与重启幂等性冲突。已有V1保持兼容。

V2 `begin_update` 当前故意拒绝：生产 Trainer 的 update 前准入、零方差重采样预算、冻结窗口与完整checkpoint事务还在实现。通过worker测试不代表已打通生产online更新。verifier线程不能强杀忽略超时的代码，仍需进程隔离与supervisor。KV预算是nominal reservation，未测allocator/HBM峰值。

新代码上的native CPU journaled driver实测8次durable更新、4个自有子进程SIGKILL边界，final policy version9；[独立receipt](metrics/native_restart_20261209_v49.json)明确没有生产Trainer、native DCP、FSDP、NCCL或GPU资格。driver另测21项通过。durable、zero/infra与prefill三项实验使用原V48日期，其自身21/21/19个runtime pins和原日志逐一复核未变，未重复跑；controller宽闭包中未使用的旧backend pin不声称仍当前。各实验数字不相加成一个测试总数。

完整套件同次收集[双CPU rank SFT/native DCP](metrics/sft_native_distributed_current_20261209_v49.json)与[native RL actor](metrics/native_rl_actor_current_20261209_v49.json)，保留原始artifact版本身份。它们不是额外重复实验，不调用生产Trainer训练循环，也不代表GPU异步保存或故障恢复。

## 数据与 SFT

V47已经接通的SFT packer/production loader六类typed release gate保持；真实选中集六类签发证据、内容审查、污染与use-rights仍待完成。registry仅拦两个已知UltraIF ID，不是全池质量估计。正式V5池保持：SFT1597636/5451/5455、RL17571/132/208；GPQA/HLE/IFEval仅作隔离评测与污染参考。ToolACE11300行仍review。

xLAM固定rev26d14ebfe18b1f7b524bd39b404b50af5dc97866，60000行已完整typed转换为review，100011calls/168870tools；260行重复工具名、147行答案名歧义。分类器V3的12个合成fixtures通过，真实单遍分类在索引发布阶段遇到OSError，outer/controller/child均退出1。具体errno与原因没有记录，为UNKNOWN，不能归因为已证实ESTALE或OOM。旧read_started UNKNOWN保留。

仅元数据观测到已生成36,978,980 B classification JSONL及9,879,552 B私有SQLite partial，未因此重读145MB review或96MB原始源。正在准备单独恢复票：只复制该新partial到node-local SQLite，验证完整性/源身份/60000行offset，单遍37MB分类与已有列及派生codes核对。原DB没存逐行tool/call count，两字段必须显式UNBOUND，仅核对总数，不能宣称全行投影等价。原失败不回写为PASS；执行、语义、渲染、默认参数与训练release仍OPEN。SQLite官方指出[网络文件系统的锁与同步契约可能不满足其假设](https://www.sqlite.org/useovernet.html)；采用本地索引是设计约束，不是本次错误的因果诊断。

## 训练准入与预训练监控

正式后训练仍等待全量选中数据release、生产Trainer/checkpoint/journal/worker全事务链、1.52B完整分片权重安装和八卡数值/内存/吞吐/故障恢复、held-out能力验收，以及PT→16K→64K能力与资源交接。外部verl/SGLang依赖锁保持BLOCKED，不修改活跃环境，不扩大256MiB CPU state.pt上限冒充1.52B方案。

最后真实PT观测仍为12月9日12:46UTC：4K decay，总标签完成83.568821%。本轮没有新PT/GPU观测；下一次按约定12月10日00:46UTC检查，八卡继续服务PT/context。旧ETA剩约6.08天，含未执行长阶段，不是当前实测工期保证。

代码、轻量聚合和无损小源码快照随Git维护，原始样本、索引、权重、凭据不入库。失败与UNKNOWN保留；新准备方案不继承旧PASS。
