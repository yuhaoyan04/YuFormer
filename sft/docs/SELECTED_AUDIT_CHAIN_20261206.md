# 新选中数据的独立审计链

完整V4筛选仍在进行。当前已通过29项消息/归属/全输入split/family审计控制11.39秒、12项all15入口/严格零review控制0.27秒、15项调度控制0.54秒。它们独立于308核心和21项selector资格；旧family24项/all15入口10项分别是新版29/12项子集，不能重复相加。工具控制不是实际整池审计结果。

`tools/audit_selected_family_policy.py`要求实际curation父PASS、完整结果SHA和新鲜独立契约审计。它重新扫描全部原global/code及新增source规范记录，复现`source_record_sha256`（含与producer一致的prepared_source_directory赋值）、canonical任务及分支，建立按ID/源记录SHA查找的本地索引；同一上游ID可保留多个不同payload身份。所有输入split取最大值，再独立读取完整1600812原始science参考，纳入被drop teacher的held-out别名。

每条实际选中记录须同时匹配输入payload哈希、允许的SFT canonical messages或完全不变的RL messages、不可变来源/许可/上游/reward归属投影、原始任务/分支、全部输入最大split、完整原始science split以及闭合ledger直接SQL查询。选中记录声称NO_HOLD也不能跳过真实hold表；不调用selector的policy.apply。原始RL任务文本从完整保留题表取，避免actor包装改变题族身份。逐文件全SHA/行数、父结果、配置、schema、tokenizer、roster及所有cohort均复核；异常失败终态、不签发release。当前29项包含真实微型新selector→旧契约审计→新审计全链，以及伪造源哈希/canonical/policy、drop held-out漏隔离、重复/不完整/错parent、完整数据库输入与路径边界。

这里的哈希绑定对象是筛选前的规范源记录，不冒充原始Parquet字节哈希；后者已有独立asset/raw行契约。独立执行复用已冻结的规范化定义，不证明该定义对应完整语义等价。该审计不重算未选中teacher的所有benchmark/reward决定；代码奖励变体由新鲜原契约审计另行验证，实际选中文本由下一步all15完整重扫。科学真伪、语义质量、目标token配方、near组件、packing及GPU资格仍独立。

`tools/audit_curated_all_benchmarks.py`在隔离auditor实例中复用完整15来源解析器，要求实际新curation和新鲜契约结果；扫描所有SFT/RL user/assistant/reasoning。`--require-zero-review`保留已计算的overlay，但任何review都会非零退出，不能只看COMPUTED状态当通过。控制器还独立检查review_required/matched_records/budget_review_records全0，即使子进程误以0退出，也拒绝正计数artifact。

`tools/run_selected_posttrain_audit_stages.py`在独立模块实例适配既有source-pinned controller，原controller及其它运行进程不变。只允许三个CPU审计入口；OMP1/CUDA隐藏、nice15、原raw16/effective32GiB门槛，绑定源码/config/dependency/owner PID启动时间及真实退出。15项真实微型子进程控制覆盖三个入口、非零退出、错状态、源/依赖变化、正计数、训练脚本拒绝、强制零review标志及原模块隔离。

两路已排队：`posttrain_v4_contract_family_audits_v1.json`等待真实V4结束后先运行完整契约，再运行来源/split/family审计；`posttrain_v4_all15_selected_audit_v1.json`等待同一份新契约后运行完整all15。每路最多一名worker，两路合计最多两名；筛选未实际终态前均不会启动重任务。状态分别在data/posttrain/v4-contract-family-audits-20261206-v2/controller_status.json和data/posttrain/v4-all15-selected-audit-20261206-v2/controller_status.json。等待状态不等于审计通过。

资源事件：新all15入口资格曾因raw/effective比原门槛少220577792 bytes（约0.205GiB）在pytest前拒绝，under_oom=false，未改变门槛。完成真实SQL canary后重新核对实际/排队引用图，已发布science SQLite不再是这些流水线的SQL输入；它与source JSONL、代码DB、canonical/hold索引、活跃selection SQLite均不同。确认原producer退出、无FD/maps/sidecar/别名/保护inode及完整SHA后，仅对该已闭合DB逐文件fsync+DONTNEED，驻留44436283392→0 bytes，文件/stat保留。raw/effective随后58785427456/75965296640 bytes，原守卫恢复并实际通过12项资格。不是内存泄漏或OOM归因，不触及pretrain/活跃source缓存，cgroup差额含并发工作。见[缓存建议](../../report/metrics/posttrain_closed_published_science_cache_advice_20261206_v13.json)。


P055修复：旧checker只验证输入SHA回指存在，未证明选中消息/许可仍与该输入一致。实际两条合成篡改（改assistant正文并重编码，或改license/cohort）均通过新鲜旧契约/schema/token检查，也被v1 checker错误接受，详见[预期失败反例](../../report/metrics/selected_family_fidelity_negative_20261206_v1.json)。这不是发现实际语料被改写。

旧v1两等待父均核验PID/ticks且无任何audit worker后显式SIGTERM，实际exit130；V4筛选与PT继续。原checker/测试/配置/日志和停止回执保留。新checker为输入保存独立canonical消息SHA及不可变归属SHA，选中时实际消息必须相等；SFT只允许冻结canonical_messages转换，RL消息保持完全不变。来源/revision/license、source行/asset/split、language/use、upstream/global lineage及reward定义逐字段投影绑定，另查license_cohort一致。schema_version、最终split、质量与curation等声明派生字段不冒充原始归属。

新29项覆盖两旧反例、cohort单独改写拒绝、合法thinking canonical化与RL换行不得静默变化，旧24项不再重复计数；闭包重新验证12项/15项。06:35 v2运行队列重新启动并仍在等真实V4完成，原canonical config路径更新新资格与68项bound_files，旧配置字节存data/posttrain/source_snapshots/selected-fidelity-queued-controllers-20261206-v1。控制器v2不是实际新选中整池审计已通过，所有source/config/资格闭包继续冻结。

P055旧源码与原两条反例的历史版本：`7dc38ecf53fd787084b18c782e6ce6ceddf9adaf`，与失败资格的SHA一致；最终修复提交将以它为父，从而在Git历史复现问题并保持当前实现唯一。此捕获使用独立Git index，未改变任何活跃工作树源码。


2026-12-06T13:59更新：V4已真实6683957整池结束，1634598选中/90分片。原raw16/effective32GiB守卫曾让契约队列等待，selector私有SQLite在producer/controller结束且确认不为任何独立审计输入后，仅单文件缓存建议恢复原准入（P031 v15）；未改source/队列/阈值。实际契约worker843976/startticks1177526100于13:58启动，其余family/all15及两个只读诊断lane继续等待依赖。筛选完整不是独立审计PASS。


2026-12-06T15:46更新（P057）：原契约1634598条PASS；SFT token数为分层抽样重编码，最终全部重编码/pack独立。原family在5054602输入后因空WAL误拒退出；原两诊断父随依赖失败退出，均非等待。原all15已真实1634598条/90分片严格matched/review/budget零、exit0，实际code/config pins仍匹配。旧闭包全退出后才接入closed_sqlite_input，保留无写入的空WAL/SHM，完整SHA/stat/无FD或映射/无别名，拒绝非空WAL/journal，成功marker前显式close验证。

当前30项来源审计与独立22项reader（后者未重复计入30）通过、实际两code源30299只读接口通过，12/15闭包重验，review16未变复用。当前配置[完整family重审](../configs/posttrain_v4_family_reaudit_v1.json)、[新near/component](../configs/posttrain_v4_near_component_reviews_v2.json)、[新监督盘点](../configs/posttrain_v4_supervision_profile_v2.json)。父847106/子847107运行v4-family-reaudit-20261206-v3，完整重扫而不接受旧失败前缀；新near/component父847119及supervision父847133等待新family及原全15父实际PASS，新输出均v2路径、原失败不覆盖。当前80/81项bound_files冻结；尚无新full family/near/profile/配方/pack/GPU PASS。
