# 后训练 GPU 验收：2026-12-15

按最新任务安排，八卡用于独立后训练框架诊断。正式预训练链仍停在16K后的能力门禁，64K未启动；本轮没有修改该状态，也没有签发正式SFT/RL资格。[机器摘要](metrics/posttrain_gpu_qualification_20261215.json)与[独立入口](../sft/qualification/README.md)。

| 实际执行 | 结果与范围 |
|---|---|
| CUDA TinyNet CE/backward、SFT优化器/调度器、PROCESS+pinned完整DCP | 保存、重新构建后加载、下一步参数与优化器逐项一致；单独硬件测试通过 |
| 真实YuFormer SFTTrainer、8 H800、HSDP 2×4 | 16个合成packs、2次更新、同步完整DCP保存通过 |
| 新进程8 rank完整恢复 | step=2、scheduler=2、全局pack游标=16 |
| 同配方第1步保存后停止，再续训到第2步 | 8个rank的model、optimizer、CPU/CUDA RNG、scheduler、cursor及输入/监督计数与连续训练逐项一致 |
| 角色感知审阅视图 | 7项合成回归及24条实际诊断记录的角色/字段覆盖通过；覆盖system开头、多轮assistant、tool、空字段与UTF-8 |

八卡训练任务树采样峰值约15.78 GiB；这些小规模测试保留原17 GiB raw／32 GiB effective门槛，没有执行缓存回收。它们没有测量完整1.52B的后训练吞吐，也没有证明下游能力提升。原Main V78 CPU1069项／62子测试保持其历史范围，新增独立测试不并入该总数。

## 已定位边界

长TMPDIR会使multiprocessing.resource_sharer创建的Unix socket超过路径限制，真实CUDA异步DCP上传因此失败。改为短的私有临时目录、在子进程树退出后清理，原测试随后通过。检查点管理器在失败时正确拒绝继续使用Trainer；没有将此问题误报为OOM。正式启动器继承TMPDIR时仍须保持同一约束。

审样脚本曾用messages[0]/[1]假定user/assistant，导致三个带system开头的样本被误判缺答案。Root核对真实assistant后撤回这三条BLOCK，原错误决定与勘误留存。新视图逐条核对role/index并验证字段、字节分段的完整覆盖；LLM审阅本身仍须复核，不能直接变成全池release。

32条合成对话不等于32个packs。实际packer产生16个packs，因此本轮是2次更新；更新数应由最终manifest和global batch计算，不能写死。

## 数据实物核查

已完成审计数据库的单次只读流式交叉核验，未重扫原语料：1,608,542条SFT候选都有assistant及正的reported target；17,911条无assistant且target为零的记录全部属于RL问题；15条普通SFT记录含空的中间assistant轮次，须隔离审查。reported target尚未替代最终tokenizer重编码和mask验收。原池没有实际tool call/response，不能据此宣称agentic数据已就绪。

另取八类来源共24条字节分层诊断样本，保留抽样偏差、未知正确性和审阅勘误，不估算全池错误率。部分代码边界、事实支撑与任务分类仍需处理；对候选的判断不代表实际数据放行。

## RL实机新阻塞

八卡RL已实际进入真实Trainer构建，RL配置进入full_dtensor分支时仍持有普通Tensor，与锁定FSDP接口要求不符，在参数分片阶段失败，尚未发生优化器更新。源码复核纠正初步推断：SFT与RL使用同一个parallelizer；SFT明确选择partial_dtensor，而RL诊断配置遗漏该设置。正在修复RL构造端的后端选择，不修改被冻结的PT实现。Root节点reservation真实注册、错误输出目录和过期ticket拒绝已验证，失败进程树和GPU资源均已回收；不能用CPU通过替代这次真实FAIL。

## 正式后训练前仍需完成

完整1.52B检查点桥接与真实精选数据的tokenizer／assistant mask／来源及split验收；实际HSDP全局梯度数值对照；固定协议的基模与SFT后下游评测；RL真实CUDA更新及在线采样、行为logp、版本权重安装ACK和DCP恢复的组合验收。RL CPU或单步GPU测试不能替代完整在线链路。正式SFT和RL尚未启动。
