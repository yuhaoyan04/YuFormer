# 后训练审核工具与长阶段监测准备：V65

运行时代码仍是V64的 **755项/29子检查** CPU资格，282个仓库source pins未变。本轮新增的是隔离审核工具和源代码快照：控制器28项、授权执行器14项、分片工具11项分别通过，不能把它们相加当成一次新的Main完整回归。[指标与范围](metrics/posttrain_review_tools_qualification_20261212_v65.json)、[源码快照](../ops/posttrain_snapshots/20261212_qa_v65/README.md)。正式SFT/RL尚未启动。

## 数据准备与实际抽检

SFT仍有1,608,542条候选、2,198,454,191个assistant监督targets；六scope共283,664packs的机械核算保留V54/V56范围。RL候选17571/132/208（train/val/test），尚未完成SFT actor难度校准。当前不是正式质量放行。

三个既有32K私有候选快照完成了完整显示和身份/摘要/Unicode证据片段绑定，全部标记`review`，root adjudication未签发、formal release=false。原始producer归因和审计bucket含义不能由快照自证。它们不新增数据量，也不能用于计算整个数据池的错误率。创作题不能因包含科学名词就算可验证STEM；虚构情节不能直接按事实幻觉判错；角色覆盖需考虑别名、集体指代和子串误匹配；摘要保真需要同时提供source与assistant证据，引用绑定本身不证明推理正确。

最后一条此前发生NameError和工具显示截断，已改用15个各不超过4KiB的分片。producer先用外部固定projection digest验证完整重建，reviewer逐片读58,884B；root另读61,984B做重建和初版quote检查，最终修订后的双向证据由独立controller读取原快照再次绑定。旧失败和撤回的标签均保留，不覆盖为成功。

## 本轮修复与验证

| 工具 | 修复 | 验证范围 |
|---|---|---|
| 审核控制器V4 | 逻辑filename与磁盘basename分离，保留路径边界、symlink/nlink、原始与canonical摘要、完整身份检查 | 28合成回归；实际2+1候选绑定，非语义真值 |
| 授权执行器V5 | 显式私有projection batch许可，精确绑定计划、路径、字节与两类摘要；使用既有owned进程树监测 | 14合成回归；实际两次调用均outer/child=0、无残留子进程 |
| 分片工具V3 | Unicode codepoint范围、外部projection绑定、全量重建；总wire上限在追加每包前检查 | 11合成回归及实际单快照分片/重建，非模型能力 |

独立审查发现V1在所有packet积累后才检查8MiB总wire上限。V2修复了实现，但回归spy把hash-body序列化也算作最终packet；该夹具问题在运行前发现，V2未跑，不能写成实际失败。V3修正spy后fresh11项通过，超预算时在第二包停止，不再序列化后续包。

最早两次root临时身份脚本没有可靠逐次计数，实际读取量UNKNOWN、保守上限278,584B；先前48,538B精确计数撤回。旧sidecar与raw/canonical摘要实际均一致，先前摘要归因也已撤回。稳定文件身份不应包含读取会改变的atime。后续有明确计数的projection读取合计787,214B；这包含一次显式资源复核，未隐瞒重复读取。授权流水未读取冷DB、索引、全量token数组或原始数据池；越界检索的实际范围UNKNOWN，另列P202。

一次controller已成功发布durable候选bundle，但外围`ru_maxrss`检查随后失败（1,263,333,376B），整个外层调用保留FAIL，峰值所属阶段UNKNOWN。Linux文档说明[getrusage指标跨exec保留](https://man7.org/linux/man-pages/man2/getrusage.2.html)，但这不能证明本次就是继承峰值；新的无数据基线也未复现。随后用新票据、新输出和既有owned进程树采样独立复核，两候选与单候选调用的采样最大RSS分别21,893,120B与21,520,384B，各只有一次采样，不能称连续峰值。AS/树cap仍128MiB，原17/32GiB内存门槛未降低；先前失败和输出均保留。

## 长阶段与监控边界

最新完整PT证据仍为2026-12-12 00:46UTC：212520步、92.2504%，4K decay；九域宏CE2.162971735且近期九域改善，八卡98–100%/ECC0，无告警。预计全链路余3.29天至Dec15T07:49UTC，含尚未执行16K/64K，非保证或能力结论。[本次PT报告](PRETRAIN_HALF_DAY_REVIEW_20261212T0046.md)。本轮没有主动调用新的PT/GPU巡检。

源码审查确认旧半日reviewer是4K专用：chain状态、seq4096、validation4096路径和顶层LR均不能作为16K/64K证据。阶段改变时它会拒绝继续，而不是给长阶段PASS。适配阶段身份和每阶段receipt/LR的观察器仍需准备；RoPE实际dtype/position/kernel、窗口与replay轨迹、长短能力四组门禁也不能用宏loss代替。[源码审查](../ops/posttrain_snapshots/20261212_qa_v65/long_stage_monitor_source_readiness_v1/review.md)为静态结论，不是新运行观察。下一原定4K复核仍Dec12T12:46UTC；不改训练热代码或抢占GPU。

随后一个source-only子任务误把data/health纳入rg，并广搜build Python文件；860行输出被截断，实际文件/读取字节及是否含lease字段UNKNOWN。已停止任务、拒绝使用该输出生成合同，无新合同文件写入，也不把越界检索计作有效巡检。原始输出和任何私有控制值不进入Git/CAS。上述已冻结源码审查在该事件前完成。

## 剩余门禁

正式来源/use/teacher与去污染、代表性语义质量、语言/领域/长度/工具配方、fullconstructor/provider seed、真实1.52B dtype/DCP/GPU/HBM、rollout吞吐与在线异步更新、最终能力仍OPEN。GPU设计仍是提案；755CPU或本轮小工具的通过不证明1.52B训练、异步吞吐或能力提升。工程案例P198–P202和此前失败均保留。
