# V77：后训练取消语义、节点准入与完整 CPU 回归

本次 Main 完整 CPU 回归 **1065 项通过、62 项子测试通过**。SFT/七个工具模块与 RL 分为两个互不重叠、顺序独占的组；分别613/46和452/16。原每进程600秒、树RSS 8GiB与17/32GiB内存准入不变。两组使用相同416计划pins、各419运行时pins；358份公开仓库源码身份在两组之间及执行后均一致，无子进程遗留。pytest合计595.77秒，控制器合计600.832267秒，树RSS峰值3319795712B。分组耗时不能用于声称加速。

见[完整源码映射与两个原始结果摘要](metrics/posttrain_cpu_qualification_20261213_v77.json)、[独立诊断与保留失败](metrics/posttrain_readiness_diagnostics_20261213_v77.json)。本次23份运行时/测试/共享控制文件变更，独立原型结果不与Main累计相加。正式SFT/RL尚未启动，真实数据release、完整模型GPU和能力提升均未放行。

## 修复与验证

缓存采样器在最后一次multinomial之后及最终返回前检查取消，构造和forward分别核验整个模块树的eval状态；不能只检查根模块。旧实现9PASS/5FAIL，修复候选14PASS。T=1原始分布、已有目标函数及阈值不变。

重复取消原先可能再次取消等待线程结束的awaiter，线程仍在运行时调用者已退出。改为持有私有executor future并循环shield等待其结算，保留contextvars和线程异常优先级。基线1PASS/2FAIL，修复3PASS，覆盖真实schema2 worker/SQLite journal及事件握手。另3项真实worker边界测试验证租约到期后重领、旧token拒绝、reward阻塞时取消、EOS0 logprob。没有据此宣称发现durable commit原子性缺陷；pool stop_event排空与立即取消策略仍需裁定。

SFT和RL共用节点预约合同。SFT实际父进程/新session worker在构造前检查节点上下文，preflight worker仍隐藏CUDA；独立基线7PASS/3FAIL、候选10PASS。RL身份绑定已预约的run_root；CLI准入先于首次H0，H0仍在租约前及租约内各核验一次，config身份由现有handoff核验。worker进入factory前再检查，train step前后fence，失效后保持terminal状态并拒绝state_dict。独立15项与2项真实FD故障回归共17PASS。节点源码只执行检查过的字节，对pyc、已加载模块和目录/文件身份做一致性校验。目录fstat故障路径的2项基线FD泄漏已复现并修复。更新已经完成时不能靠事后fence回滚参数。

上述分布式launcher测试使用真实进程/预约/租约，但模型factory、配置或trainer仍有fixture。它们不证明完整TorchTitan构造、真实1.52B、八卡GPU或线上吞吐已通过。

## 数据链路与未完成项

独立持有FD的producer→sealer合成链3PASS，32条非空候选与targets、输入锁保持至proposal fsync；输出明确为UNSEALED_PROPOSAL_NOT_PRODUCTION。单独sealer19PASS、NodeReservation9PASS均不与该3项或Main相加。生产issuer、环境身份、输出封存和其他七个stage adapter未完成；Main保守数据闭包仍30文件，独立shadow35文件。旧raw→global→curation→audit→pack须按当前身份重建，不能沿用旧PASS。

ZIP候选实测17方法为1PASS/16方法ERROR（含subtest共18个error实例）；补齐CSV参数及修复非ZIP夹具的hash前置后16PASS/1FAIL，确认descriptor预算在部分字节读取后才拒绝。Root修复完整16B probe读前预留及null扩展列JSON键长度，增加4项边界回归后独立21PASS，AS/tree128MiB、峰值46374912B、源码稳定且无遗留。覆盖真实held-FD/provider、两类descriptor、CRLF/多行/空索引表头及非法cap读前拒绝；无签名descriptor实际extent12B，保守probe预算仍16B。该候选未接入Main或完整stage。SQLite候选8个真实pager测试草案因APSW缺失而NOT_RUN，本轮不安装依赖。路径注册不能替代持有FD的实际读取。BF16 cached/full-prefix的12条件诊断仍待独立执行，不调整容差以制造通过。真实六类质量release、可信代码grader与sandbox、完整模型构造/DCP恢复、异步online吞吐与版本新鲜度、长期恢复和能力增益仍是启动门禁。

## 失败保留与范围

Main A1因测试路径导入错误0测试/1ERROR；Main B2因旧run_plan夹具未模拟新增节点准入，448PASS/4FAIL/16子测试。修复路径及夹具后重新执行当前源码的完整A3/B3，保留租约占用、handoff变化、双次核验及异常释放断言；独立目标4PASS不是完整回归替代。冻结NodeContext实例mock错误、队列atime自变、错误摘要和截断源码输出均作为准备/夹具故障记录，不能当作生产缺陷或目标负例通过。

本轮实际私有corpus/QA读取0、额外PT/GPU进度poll 0；八卡继续保留给PT。最近PT事实仍以[12:46半日报告](PRETRAIN_HALF_DAY_REVIEW_20261213T1246.md)为准，没有发布新的进度或能力结论。P201实际checkpoint格式335/RNG引擎/full Adam finite/origin/capability仍OPEN。

可复用教训登记为[P255–P261](../docs/engineering/INCIDENTS.md)。旧资格与失败保留版本身份，不能用新的测试通过替换历史结果。
