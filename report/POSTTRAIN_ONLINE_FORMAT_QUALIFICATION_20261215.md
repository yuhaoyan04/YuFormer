# 八卡格式课程与在线 RL 验收

2026-12-15。完整1.5166B模型完成99次格式课程SFT更新、50/99同步完整DCP保存、新进程恢复以及严格生成对照。指定格式从0/64改善到64/64，格式合规且答案正确从0/64改善到33/64。小模型八卡online RL已完成两次真实更新、三代权重安装确认及全新八进程零更新恢复。正式总体数据质量、广泛能力和完整1.52B在线RL仍未放行。

## 完整模型的格式课程

前一轮2042条真实子集SFT使固定507条heldout总体PPL从3.4708降至2.7303，但64条生成题仍全部不符合指定格式。新课程直接针对这个失败：8192条训练、512条独立验证，英语/中文各半，四种格式各占四分之一。全部答案由整数运算校验，不含教师推理链。训练与验证无数学family交叉，并排除原64题覆盖的63个唯一family。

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

## 在线 RL 的实际范围

该项使用1,263,104参数模型、八个learner replicas、一个CPU cached rollout worker，合成奇偶奖励及非零组相对优势，显式关闭reference KL。它调用真实原生Trainer外循环，完成两次更新和16个有效group；第二轮采样使用新安装的策略。DCP step0/1/2的实际actor权重摘要三者不同，三代均收到worker安装ACK。

恢复先验证同进程完整状态，再由全新八进程加载同一step2 checkpoint。后一阶段零optimizer更新、零rollout请求，实际权重摘要与checkpoint manifest一致；journal epoch推进以失效旧lease，并重新绑定worker。严格lag0仍生效。

整合Main后重新通过完整CPU1152/68和八卡fresh/全新八进程restore，两轮GPU均保持全部441份CPU计划源码hash一致。首轮隔离结果不重复累加；当前代码与机器范围见[在线RL摘要](metrics/native_online_rl_gpu_20261215.json)、[CPU源码资格](metrics/posttrain_cpu_qualification_20261215_v82.json)及[公开入口](../rl/experiments/native_online_diagnostic/README.md)。CPU采样器的通过不能代表高效GPU rollout；1.52B完整online更新、HSDP传权、长期故障恢复和真实奖励质量仍需实测。

## 本轮修复与剩余条件

实际组件暴露的问题包括DTensor转NumPy、DCP manifest字段名、reward参数ABI、CPU/GPU batch设备、恢复epoch与策略头身份，以及SFT权重加载False时未立即停止。修复保持来源、ownership和数值门禁，并分别增加实际DTensor、原生manifest、真实worker调用路径、设备与恢复身份测试。独立128MiB整数判题现在不再隐式加载Torch。可复用的故障边界见[工程手册](../docs/engineering/PLAYBOOK.md)。

正式PT链在16K能力门禁停止，64K未启动。本轮使用用户授权的空闲八卡做独立诊断，未修改PT配方或把阶段FAIL改为PASS。总体八项语义质量、完整raw到pack身份、正式benchmark/旧域保持、完整1.52B在线与高效rollout都继续独立验收。

SFT下一项边界修复是显式完整resume：本地SFT checkpoint缺失时拒绝回退基模/从0开始。该修复仍在独立source-only候选中，未把当前V82标为生产就绪。
