# 代码校准失败证据传递

P034原始MBPP校准曾返回review，但当时断言未保存底层原因。后续单项/重复/完整套件通过只能说明之后通过，无法追溯原事件的根因。

本次实际代码检查发现两个可复现的诊断丢失点：sandbox已有status/returncode/wall_seconds/stderr，stdio和callable grader遇到失败只返回status/reward/case；gold通过但negative control基础设施失败时，calibrate的except只保留gold_trials，又丢掉已执行的negative_controls。它们是可观测性缺口，不是已确认的P034历史根因。

新grader在失败结果附加sandbox_diagnostics：原status、存在时的退出码/耗时/缺依赖reason、完整返回stderr的SHA及最多1024字符摘要，另有截断标记。不保留stdout；stderr摘要仅进入私有review校准元数据，不作用户消息或正常训练回答。原sandbox已对返回stderr做字节上限，最多1024字符的Unicode摘要可能多于1024字节。缺失字段保持缺失，不伪造0或耗时。

奖励分类继续由sandbox状态决定：INFRA_ERROR仍reward=None，运行失败/timeout仍reward=0；候选在stderr伪造SANDBOX_SETUP_FAILURE不提升为infra。没有改变sandbox权限、CPU/内存/输出/时间预算、gold/三负对照门槛或成功记录。calibrate进入review时保留已经产生的全部负对照结果和诊断；早期未执行负对照不虚构结果。

新增11项控制覆盖stdio/callable×infra/runtime/timeout、Unicode摘要与SHA、缺失runtime字段、实际calibrate的gold故障链路及第一个/最后一个负对照故障链路。和既有真实sandbox/gold/负对照一起，21项9.65秒通过；这11项将包含在下一完整CPU套件内，不再额外相加。旧v1的19项被v2覆盖。

还从Git `6f4e0065e91fe727db10175a215433c9beb03dd7`提取精确历史verifier/preparer源码，实际执行两个grader和一个负对照失败链路：旧版丢诊断，新版保留，status/reward不变；输入为明确合成infra结果，不声称复现原P034主机故障。

完整当前复验已完成：全部六stage/split独立SFT来源审计20:29实际exit0，随后core319项85.64秒及3 subtests通过，新增11项已包含；定向21不相加。实际当前native8 durable更新/4次SIGKILL37.443秒、research online4次SIGKILL31.514秒、zero/infra2次SIGKILL13.080秒与runner21项7秒均通过。当前native双CPU rank Gloo/DDP/DCP报告直接来自该次319真实运行，没有重跑或合成报告。见[当前完整CPU](../../report/metrics/posttrain_cpu_qualification_20261206_v26.json)。

最后prefill benchmark child实际exit0并输出MEASURED，旧汇总器误把输出目录当文件而outer exit1。原失败保留；新的显式artifact合同工具15项后从原benchmark_status.json恢复收集，没有重跑这些实验或把测量升级成PASS。820480参数FP32单线程5组prefill比2.53–12.61、32输出生成比1.09–3.50仅属CPU微实验，不能外推1.52B/H800。见[实际证据恢复](../../report/metrics/rl_current_closure_collection_recovery_20261206_v2.json)。

P034保持OPEN/历史原因未知。当前CPU代码与实验资格已重验，GPU/BF16/完整模型/分布式rollout/长期负载/能力及正式SFT/RL准入仍独立，等待实际pretrain完整链路与资源交接。
