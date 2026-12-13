# V71：真实训练循环、构造边界与数据证据链

当前 Main 完整 CPU 回归 **918 项、54 个子检查通过**，290.72 秒，373 个源码与依赖 pins 稳定，其中公开仓库运行代码/测试映射326项；任务树采样峰值3,336,425,472bytes，无遗留子进程。[机器资格](metrics/posttrain_cpu_qualification_20261213_v71.json)与[独立范围和失败谱系](metrics/posttrain_full_loop_and_data_evidence_20261213_v71.json)分别维护。独立计数不能与Main相加。

正式SFT/RL尚未开始。完整Trainer构造、真实1.52B/GPU/HBM、线上采样吞吐、最终能力及六类实际数据release仍待验；当前八卡用于16K预训练。最新PT情况见[半日16K复核](PRETRAIN_HALF_DAY_REVIEW_20261213T0046.md)。

## RL：构造接口与真实外层循环

V70的tiny loader虽能通过typed Config构建，却缺少真实DCP manager要求的discover_resume_context和bridge身份字段。Root以真实manager执行两个负例，确认构造前拒绝。当前loader已补齐构造所需身份/目录字段与hook；其journal-less模式仍明确拒绝load，保存许可为false，不伪造恢复或保存成功。新回归使用source-sealed tiny config与真实manager，验证构造成功及load失败时poison状态。该检查不是完整config.build或模型构造资格。

另以现有CPU method-shell调用实际TorchTitan Trainer.train：真实schema-v4 journal、JournalActionWindowDataLoader、RLActionDurableCheckpointManager、GRPO更新、DCP文件/marker、installer ACK和cursor激活均参与。合成worker通过真实lease/complete提交固定token回答，并计算实际actor行为log-prob。正例完成step-zero baseline→一步更新→保存→ACK→ACTIVE；候选源耗尽的负例只保留baseline，更新/scheduler/cursor不推进。

该单rank CPU/Gloo fixture仅替换GPU专用PG timeout硬件辅助为实际monitored_barrier与Gloo timeout；DCP、manager和ACK保持真实。初次实验在完成更新/保存后的CUDA设备查询处失败，同时负例查错generation目录；新副本修正硬件边界、manager.folder路径、线程异常传播及group清理顺序后2项通过。Root另修正decorated train方法globals取值与parallel_dims关键字。它仍是method-shell，不能外推完整Trainer.__init__、sealed GPU入口、外部sampler或恢复等价性。

## SFT：非空隔离清单的完整消费

新增实际序列化tokenizer→三条合成父池记录→schema2 blocker→scoped producer→真实materializer/reader/packer回归。1条精确ID/asset/messages匹配记录被排除，另2条成功打包；省略registry时必须在指定绑定检查处拒绝。六类release保持OPEN。首版fixture使用任意token_count，真实packer正确拒绝；按同一renderer重算提示计数后通过，未放松计数校验。

实际三个已知concern的私有review-only annotations已在V70准备，仍未用于生成新的实际筛选语料。SFT候选保持1,608,542条（train1,597,636 / validation5,451 / test5,455），assistant targets2,198,454,191；RL候选train17,571 / validation132 / test208条，统计单位是记录。这些数量是已有机械准备范围，不能代替质量或使用权release。

## 真实上游报告契约

源码审查发现scoped candidate当前所期望的family schema/status并非真实all-input family auditor产出的契约；原先仅status/标签/少量hash的fixture也不能证明完整population。独立strict helper草案现由真实reservation CLI和candidate-audit CLI在全合成输入上产出报告，再验证schema/source pins、parent/reservation hash、计数与cohort。Root实际8项/2子检查通过；该helper与hook尚未合入Main，family始终NOT_READY。

global curator输出source_train_counts与cohorts，audit的cohort维度顺序又不同，不能臆造parent.source_scope_counts。精确revision/use覆盖只能来自scoped producer实际行扫描。Root还在执行前拦截一个63位source SHA抄写错误，在新manifest使用核验的64位SHA；另保留7PASS/1负例错误regex的旧回执。

下一步准备全新SQLite的流式严格subset proof：核对新版池每条canonical完整记录都存在于已审父池，保持split/family/source/use/messages，允许删除并拒绝新增、改写和重复。它将避免读取旧family/ID索引，并把新source coverage绑定到实际扫描；当前只是source-only准备，没有实际subset证明或release。14条早先语义校准仍是8correct/3incorrect/3unverifiable的偏样本，root非专家gold，不能估计全池错误率。

## 长阶段诊断的读取预算衔接

新增[公开快照](../ops/posttrain_snapshots/20261213_native_budget_v71/README.md)及[实际R位置资格](../ops/posttrain_snapshots/20261213_native_budget_v71/QUALIFICATION.json)：33项/9子检查通过，B位置同字节执行另保留独立回执。Collector消费root外部SHA绑定的builder authority、result wrapper和flat worker ticket，核对分角色读取账、stage/run/attempt/config与source bytes，要求B(builder实际)+C(collector预留)+W(worker上限)≤P，且C覆盖子进程stdout/stderr的最大读取。

该快照仅验证全合成stage与metadata/control CLI；实际335控制项读取、全模型/Adam moment finite、RNG engine恢复和完整origin/capability仍未在本范围放行。manifest与README保留执行前声明时间，新增QUALIFICATION记录本次执行；不能将其准备标签当作当前执行结果或资格继承。

本轮经验是让typed config继续走到真实构造与生命周期，并由真正的producer产出跨层报告；同时把合成方法壳、完整构造、实际数据、GPU和能力各自的实测边界写清。案例P228–P231记录问题、修复及剩余项。

## 生产规模符号结构核对

[公开meta测试](../ops/posttrain_snapshots/20261213_model_meta_v71/README.md)及[执行资格](../ops/posttrain_snapshots/20261213_model_meta_v71/QUALIFICATION.json)独立3项通过：PT/SFT/RL三个实际模型构造器均为1,516,600,064参数、165个state entries，core.* key、shape、meta dtype完全一致，embed/lm_head保持同一Parameter。该范围仅符号图；initializer入口是meta-only no-op，没有完整权重物化、初始化算法、forward、checkpoint或GPU访问，峰值RSS730,025,984bytes。真实DCP metadata key匹配、dtype/tied-storage加载、完整Trainer与parent admission仍待验。

首轮1PASS/1FAIL的工厂封装/device=None交互保留：保存的原factory返回CPU，后置检查中止于Embedding临时张量，未注册/初始化完整模型权重。修复采用TorchDispatchMode在ATen allocator delegate前检查设备，保留Torch工厂identity，并专测显式device=None与CPU分配拒绝；新3项通过。训练进程与环境未修改。

父/子候选各90个文件已完成stat-only完整性预检，无缺失，声明总29,210,533,559bytes，仍未读取实际selected corpus内容。初次预检误认global manifest含file字段，在数据读取前停止；新fresh metadata票支持global相对key与scoped的file字段两种实际格式。完整subset worker还需加入原17/32GiB准入、周期检查和自有fd的缓存建议后进行合成资格与实际执行，不能用stat或声明计数代替proof。
