# 后训练 GPU 验收：2026-12-15

按最新任务安排，八卡用于独立后训练框架诊断。正式预训练链仍停在16K后的能力门禁，64K未启动；本轮没有修改该状态，也没有签发正式SFT/RL资格。[机器摘要](metrics/posttrain_gpu_qualification_20261215.json)与[独立入口](../sft/qualification/README.md)。

| 实际执行 | 结果与范围 |
|---|---|
| CUDA TinyNet CE/backward、SFT优化器/调度器、PROCESS+pinned完整DCP | 保存、重新构建后加载、下一步参数与优化器逐项一致；单独硬件测试通过 |
| 真实YuFormer SFTTrainer、8 H800、HSDP 2×4 | 16个合成packs、2次更新、同步完整DCP保存通过 |
| 新进程8 rank完整恢复 | step=2、scheduler=2、全局pack游标=16 |
| 同配方第1步保存后停止，再续训到第2步 | 8个rank的model、optimizer、CPU/CUDA RNG、scheduler、cursor及输入/监督计数与连续训练逐项一致 |
| 角色感知审阅视图 | 7项合成回归及24条实际诊断记录的角色/字段覆盖通过；覆盖system开头、多轮assistant、tool、空字段与UTF-8 |

八卡训练任务树采样峰值约15.78 GiB；这些小规模测试保留原17 GiB raw／32 GiB effective门槛，没有执行缓存回收。它们没有测量完整1.52B的后训练吞吐，也没有证明下游能力提升。当前 Main V79 两组完整 CPU 回归通过1073项／62子测试（SFT/工具616/46、RL457/16），424个共同运行时pins完全一致；独立硬件结果不并入该总数。

## 完整 1.52B 桥接已实测通过

实际1516600064参数基模在8 H800／HSDP 2×4完成原生PT model-only加载、24个合成packs／3次SFT更新及3次完整同步DCP保存。新进程8 rank从最后检查点恢复model、Adam、scheduler、RNG及数据游标，step/scheduler=3、cursor=24、全局assistant targets=5976，恢复阶段新增labels为0。原始PT和tokenizer资产身份保持不变。这是seq512合成诊断，不是长序列吞吐或真实数据能力结果；全尺寸恢复后的下一步bitwise未测。

原同步writer在单个rank文件关闭前保留多块CPU tensor，曾在实测PSS26,688,923,648B时触发24GiB诊断上限，未发生系统OOM。SFT现在仅在同步DCP分支使用`single_file_per_rank=False`，保持同一durable writer、文件/metadata及目录fsync、标准DCP planner/reader；HF/async仍走父类。真实tiny新旧布局互读回归通过，完整基模训练/保存峰值PSS15,191,106,560B、恢复10,751,682,560B。此前保护停止的峰值不是完整旧方案峰值，不能作严格速度/内存基准比。

代价是最后检查点产生4119个文件、18,877,531,887B，文件和fsync数量增多。保留最新完整检查点及所有日志/回执，确认无使用者和保护集冲突后回收本轮失败碎片及已被最后检查点替代的两个合成中间检查点；没有清全局或PT源缓存。原17/32门槛不降，全尺寸诊断采用32/48 GiB准入及48RSS/24PSS上限。

## 已定位边界

长TMPDIR会使multiprocessing.resource_sharer创建的Unix socket超过路径限制，真实CUDA异步DCP上传因此失败。改为短的私有临时目录、在子进程树退出后清理，原测试随后通过。检查点管理器在失败时正确拒绝继续使用Trainer；没有将此问题误报为OOM。正式启动器继承TMPDIR时仍须保持同一约束。

审样脚本曾用messages[0]/[1]假定user/assistant，导致三个带system开头的样本被误判缺答案。Root核对真实assistant后撤回这三条BLOCK，原错误决定与勘误留存。新视图逐条核对role/index并验证字段、字节分段的完整覆盖；LLM审阅本身仍须复核，不能直接变成全池release。

32条合成对话不等于32个packs。实际packer产生16个packs，因此本轮是2次更新；更新数应由最终manifest和global batch计算，不能写死。

## 数据实物核查

已完成审计数据库的单次只读流式交叉核验，未重扫原语料：1,608,542条SFT候选都有assistant及正的reported target；17,911条无assistant且target为零的记录全部属于RL问题；15条普通SFT记录含空的中间assistant轮次，须隔离审查。reported target尚未替代最终tokenizer重编码和mask验收。原池没有实际tool call/response，不能据此宣称agentic数据已就绪。

另取八类来源共24条字节分层诊断样本，保留抽样偏差、未知正确性和审阅勘误，不估算全池错误率。部分代码边界、事实支撑与任务分类仍需处理；对候选的判断不代表实际数据放行。

## RL实机仍有阻塞

RL配置补齐`partial_dtensor`并在配方封存前拒绝不兼容后端；真实八卡FSDP构建已通过。诊断参数摘要原先直接对DTensor调用numpy失败，现对完整本地副本使用`to_local()`，真实CPU/Gloo DTensor回归通过；不把该摘要用于真正跨rank分片。

后续八卡实际进入首次train_step，在计算behavior概率后，actor当前parameter对象与optimizer持有对象不一致，严格ownership guard拒绝更新。正在核对no_grad前向后FSDP保持unsharded状态的边界及显式reshard；不放松ownership检查。另一次16GiB summedRSS诊断保护停止保留原FAIL，后续用实测PSS与24RSS/20PSS预算区分共享映射和私有内存，没有系统OOM。RL尚无已通过的真实GPU optimizer update，online sampler／权重ACK／DCP组合链也未放行。

## 正式后训练前仍需完成

真实精选数据的tokenizer／assistant mask／来源及split验收；实际HSDP全局梯度数值对照；固定协议的基模与SFT后下游评测；RL真实CUDA更新及在线采样、行为logp、版本权重安装ACK和DCP恢复的组合验收。RL CPU或单步GPU测试不能替代完整在线链路。正式SFT和RL尚未启动。
