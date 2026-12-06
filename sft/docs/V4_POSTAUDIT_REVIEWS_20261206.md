# 新选中集的近重组件与监督目标盘点

完整global/code/science筛选不继承旧V3近重图或监督统计。候选集完成并通过[独立审计链](SELECTED_AUDIT_CHAIN_20261206.md)后，重新生成近重图、保守review组件和监督目标盘点。排队不是实际数据审查通过。

[`run_posttrain_review_stages.py`](../../tools/run_posttrain_review_stages.py)独立加载已有CPU controller，只允许三个只读入口。每个stage都要求两个不同audit父的完整PASS及owner绑定，正式配置另绑定同一实际curation、契约、payload/family与all15结果。契约→family和all15两路结束后才允许两路诊断开始，每路最多一名worker，总共最多两名；nice15/CUDA隐藏/OMP1/OPENBLAS1，保留原raw16GiB/effective32GiB准入。

- [`posttrain_v4_near_component_reviews_v1.json`](../configs/posttrain_v4_near_component_reviews_v1.json)：完整新选中集→MinHash候选检索/精确Jaccard复核→跨split、SFT/RL和未充分检索成员的整组件review。使用原冻结阈值和预算，保留数字/运算符；NFKC/词面相似不证明语义等价。所有review边及unresolved成员保留，不自动判定未标记补集可训练。
- [`posttrain_v4_supervision_profile_v1.json`](../configs/posttrain_v4_supervision_profile_v1.json)：同一完整新选中集的branch/stage/split/source/task/language/reasoning-field/license分组，精确加总新鲜完整契约审计过的assistant目标元数据；与source/stage/审计总计对账。此步骤不再次分词。标签zh和基本CJK字符band不是精确中文token，reasoning字段条件的整条权重不是思考token比例，RL prompt不当SFT监督。

新adapter的[16项CPU控制](../../report/metrics/posttrain_review_stage_cpu_20261206_v1.json)使用真实微型子进程检查三入口、两父门禁、原内存守卫、错误退出/状态、source/dependency变更及原模块隔离。既有near/controller27、component22、profile21项源码资格逐项校验仍匹配，未重跑或累加为core308；旧全池统计不继承到V4。

2026-12-06T07:23UTC两路实际父分别834252/startticks1175153251和834264/startticks1175153375，状态在`data/posttrain/v4-near-components-20261206-v1/controller_status.json`、`v4-supervision-accounting-20261206-v1/controller_status.json`，均WAITING且无worker。每路冻结86项bound_files及自身config；发布/报告可更新，实际绑定的source/config/tests/资格不得热改。

实际图与盘点结束后，仍需判断并隔离新review组件，制定与验证assistant目标token配方、8K→32K及短样本replay，重新完整编码/pack。最终数据准入和1.52B GPU SFT/RL资格独立；预训练完整链路与资源交接未结束前不占GPU。


2026-12-06T15:46更新（P057）：原契约1634598条PASS；SFT token数为分层抽样重编码，最终全部重编码/pack独立。原family在5054602输入后因空WAL误拒退出；原两诊断父随依赖失败退出，均非等待。原all15已真实1634598条/90分片严格matched/review/budget零、exit0，实际code/config pins仍匹配。旧闭包全退出后才接入closed_sqlite_input，保留无写入的空WAL/SHM，完整SHA/stat/无FD或映射/无别名，拒绝非空WAL/journal，成功marker前显式close验证。

当前30项来源审计与独立22项reader（后者未重复计入30）通过、实际两code源30299只读接口通过，12/15闭包重验，review16未变复用。当前配置[完整family重审](../configs/posttrain_v4_family_reaudit_v1.json)、[新near/component](../configs/posttrain_v4_near_component_reviews_v2.json)、[新监督盘点](../configs/posttrain_v4_supervision_profile_v2.json)。父847106/子847107运行v4-family-reaudit-20261206-v3，完整重扫而不接受旧失败前缀；新near/component父847119及supervision父847133等待新family及原全15父实际PASS，新输出均v2路径、原失败不覆盖。当前80/81项bound_files冻结；尚无新full family/near/profile/配方/pack/GPU PASS。


16:30实测更新：新family完整6683957输入/1600812 raw参考/1634598选中于16:20 PASS且实际exit0；P057失败修复的真实整池复验完成。新监督盘点16:23 PASS，1605665 SFT train行/2193792033 targets，8K1487626789/32K706165244，zh标签条件目标4.274799%/5.982116%/.678118%，不是精确中文token。science100k行占26.520582%目标，code任务7.286452%；若仅混合两自然stage，假设长阶段5% zh标签目标需81.48348% short-target replay、10%不可达，不当冻结推荐。完整新near/component及隔离后重profile仍待做，原盘点仅作剪除前基线。
