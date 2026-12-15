# 八卡格式课程与在线 RL 验收

2026-12-15。完整1.5166B模型完成99次格式课程SFT更新、50/99同步完整DCP保存、新进程恢复以及严格生成对照。指定格式从0/64改善到64/64，格式合规且答案正确从0/64改善到33/64。小模型八卡online RL已完成两次真实更新、三代权重安装确认及全新八进程零更新恢复。正式总体数据质量、广泛能力和完整1.52B在线RL仍未放行。

## 完整模型的格式课程

历史2042条真实子集（现已发现新增须隔离family）SFT使固定507条heldout总体PPL从3.4708降至2.7303，但64条生成题仍全部不符合指定格式。新课程直接针对这个失败：8192条训练、512条独立验证，英语/中文各半，四种格式各占四分之一。全部答案由整数运算校验，不含教师推理链。训练与验证无数学family交叉，并排除原64题覆盖的63个唯一family。

最终tokenizer完整编码且无截断。512长度打包后，训练792 packs、60843 assistant targets，验证56 packs、3802 targets；全部8704监督回合保留EOS 0。训练使用八卡HSDP2×4和packed SDPA，从前一轮SFT权重导入，重置optimizer、scheduler和数据游标。前5次实际更新LR为6e-6、1.2e-5、1.8e-5、2.4e-5、3e-5，最后降至1e-6；loss、梯度和LR均有限。

| 同一验证口径 | 课程前 | 课程后 |
|---|---:|---:|
| 512条程序生成heldout NLL | 2.13380 | 0.19277 |
| 对应PPL | 8.44688 | 1.21260 |
| 64题聊天协议有效 | 54/64 | 64/64 |
| 严格指定格式 | 0/64 | 64/64 |
| 格式合规且答案正确 | 0/64 | 33/64 |

两次完整checkpoint各4119文件。全新八卡进程恢复step99、pack cursor792、scheduler99和60843累计targets，不新增训练标签；恢复后验证NLL与保存前一致。生成使用同一seed、题目、严格grader、4096上下文、greedy和128新token上限，并独立重新判分。

课程后减法21/21，加法8/22，乘法4/21。当前结果支持格式遵循改善，不能证明一般数学推理或广泛指令能力已达标。原64题用于反复诊断，保留family隔离也不能把它升级为正式benchmark。下一步必须补独立评测、旧四域保留能力和可执行STEM数据验收。

机器摘要见[课程结果](metrics/sft_format_curriculum_20261215.json)与[99步完整数值轨迹](metrics/sft_format_99_step_training_trace_20261215.json)。[生成与打包源码](../sft/experiments/format_curriculum/README.md)保留未release身份，语料、权重、私有计划和逐题回答不进入Git。

## 当前原生RL与完整模型桥接

Main V85在已验证的同步逐item writer下固定两次更新的配方，使用三个不同八进程组：fresh完成step1并退出；continue真实恢复step1的optimizer／scheduler／数据游标／策略头后完成step2；restore再用第三组进程恢复step2，零更新、零采样。原生journal的step0／1／2对应三份不同实际actor权重，三代均有安装ACK。恢复保持权重／manifest／policy revision，推进lease epoch并重新计算head hash；不能要求恢复前后head hash相同。

该项仍是1,263,104参数、DP8 replicas、一个CPU cached rollout worker、合成奇偶reward、KL beta0；两次更新共有16个非零优势group。完整1.52B另完成八个独立GPU副本的SFT DCP FP32→BF16加载、动作logprob误差0与真实反向传播，尚没有完整模型RL optimizer更新或HSDP保存恢复。见[中途续训](metrics/native_online_rl_positive_resume_gpu_20261215.json)与[完整actor桥接](metrics/sft_to_rl_actor_bridge_gpu_20261215.json)。

## 新修复与统一源码验收

完整CPU1221项／74子测试（SFT/tools686／50、RL535／24）通过。459计划源码pin与三轮当前Main八卡续训逐项一致；462含控制器快照、461 CPU共同快照一致，396公开源码见[机器摘要](metrics/posttrain_cpu_qualification_20261215_v85.json)。旧V83四轮GPU保留450源码范围，历史结果不累加。

SFT显式`--resume`要求存在step>0的完整checkpoint，拒绝回退基模、从0重启或非bool加载结果；各rank在DCP前核对加载策略，失败后该Trainer终止。父进程把独立加载策略SHA传给worker，避免checkpoint兼容identity不变时丢失resume参数。完整1.5166B八卡99更新及全新进程恢复已经实际通过，34份native SFT运行源码等同当前Main；正式CLI批准仍独立。见[必需加载与完整恢复](metrics/sft_required_resume_gpu_20261215.json)。

新的逻辑权重摘要逐参数gather、逐16MiB块传CPU校验，保留worker同一名称／dtype／shape／字节合同，不累计完整模型CPU字典。真实NCCL2×4验证FP32／BF16不均匀分片与scalar，并在副本实际权重不同、单rank Tensor／DTensor布局不同时共同拒绝；布局错误不进入full_tensor。size1切片可能被PyTorch判contiguous却保留非1 stride，已用真实dense CPU目标修复uint8 view失败。该实测使用微小tensor，完整模型摘要和性能仍待验。见[摘要范围](metrics/actor_weight_digest_gpu_20261215.json)。

代码reward沙箱原来的findmnt／tac管道可掩盖前端失败，已改为显式依赖检查、逐命令状态检查、逐挂载只读确认，全部通过后才进入chroot。七种失败负例、成功mock控制和五项真实namespace／seccomp探针在当前Main通过；只读检查读取statvfs，保留有界可写tmpfs。见[沙箱修复](metrics/rl_sandbox_readonly_fence_20261215.json)，这不构成多租户安全认证或任务测试集质量证明。

## 原生父模型与同步写盘接缝

[原生SFT parent完整性](metrics/native_sft_parent_integrity_20261215.json)实测现有SFT99：FP32主权重、BF16计算配置、选定preset和真实identity／时钟一致，4119原文件不变，外部描述文件登记666个metadata/model/scalar文件。完整1.52B逐参数读取没有累计CPU权重字典；最大CPU驻留约1.67GiB。targets来自完成时accounting并与原生step/cursor/identity交叉核对，不虚构DCP标量或SFT journal。该证据不是模型/数据质量release，生产parent allowlist仍独立。

21项接缝测试包含真实tiny SFT manager保存，训练时权重SHA、冷读取SHA与四参数parent proof一致；还覆盖FP32源dtype、chunk/storage映射、分配前上限、预留descriptor的读前预算、CRLF和create-only发布。工具放在RL目录，避免无关新文件改变冻结SFT训练根的resume identity。

RL manager沿继承链原先仍使用按rank聚合的同步writer。新[sync writer](metrics/native_rl_sync_writer_20261215.json)仅对native同步路径逐item落盘，真实tiny GRPO／Adam状态与连续运行逐位一致；当前三组八卡续训亦通过。完整1.52B RL保存的PSS和受监督CUDA sampler仍待实测，不把tiny成功当作全尺寸结论。

## 真实数据与正式启动边界

历史11 family隔离后的候选再次审核：固定每源8条、共32条／45个assistant回合，Root独立确认5条／5个新增错误family，已补私有隔离清单。新retained流已排除5条，保留2037train／507val，但未重打包或质量release；旧2042／507包不得直接复用；历史96步NLL测量不据此改写为质量release。手工审计多计一条跨case HTML回答已纠正，含糊代词判据的BLOCK撤为REVIEW，其余LLM PASS并未全部独立确证。见[范围与计数](metrics/posttrain_retained_sample_quality_20261215.json)，不能据此推算全库错误率。

正式PT链最近核验仍在16K能力门禁停止，64K未启动。本轮独立诊断未修改PT配方或把旧FAIL改PASS。完整raw到pack身份、八项语义质量、正式benchmark／旧域保持、native-SFT parent验证准入、完整1.52B原生online及高效GPU rollout继续验收。


原生SFT reader现已按精确源码与八个依赖selector完成[完整性资格注册](metrics/native_sft_parent_verifier_qualification_20261215.json)。新增四项真实tiny测试验证权重来源、篡改拒绝及旧parent移除后的同run来源校验；它们不替代当前run的完整DCP恢复、模型/数据release或完整1.52B online验收。三轮V85八卡复验还使用了修复退出采样竞态的监控器：只在证明原进程已退出后忽略缺失的内存字段，保留活进程的严格校验与原资源门槛。
