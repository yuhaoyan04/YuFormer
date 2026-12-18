# YuFormer 开发与运行约束

目标：从零完成数据获取/治理、自训 tokenizer、八卡预训练、长上下文、SFT、RL 和统一评测。目录导航见 [项目结构](docs/PROJECT_LAYOUT.md)，已发布结果见 [技术报告](report/TECHNICAL_REPORT.md)，可迁移排障经验见 [工程手册](docs/engineering/PLAYBOOK.md)。旧版蓝图与全部历史记录保留于 Git，不在本文件重复。

## 当前事实与接力

- 2026-12-18基模系统诊断见report/BASE_MODEL_DIAGNOSTICS.md。统一resident BF16协议四任务各240题的4K/16K配对子集已独立复算，全量尚未完成；C-Eval实际tokenizer预检及16K/64K同尺度数据抽检完成，不代表能力release。最新eval参数精度策略／转换／mock接线／生成CPU25／5、RepoQA Unicode CPU10通过，独立于历史1517／74；新wrapper完整GPU资格OPEN。禁止混拼旧FP32+autocast与新BF16分数，旧能力FAIL、64K未启动与正式SFT/RL暂停保持。

- 2026-12-17新增真实八卡HSDP2×4全局token梯度oracle已通过：两轮累积、global targets=4、跨rank不同有效目标和local-zero、真实loss/reducer/SGD更新对照，以及global-zero实际SFT guard拒绝。不是完整Trainer分母组装或全1.52B／真实数据资格；不与1517／74相加。基模165 tensor结构与实际tokenizer检查通过，实际权重行为／64K／正式后训练仍OPEN；评测须使用与已完成checkpoint源码聚合身份一致的原版，不能替换成后续诊断分支。

- 2026-12-16集成基线完整CPU1517/74=A861/50+B656/24，504源码绑定资格保留原范围。2026-12-17当前checkpoint async_mode工厂修复另有4项真实测试，不重盖旧完整回归或原生GPU资格；冻结PT源未改。两臂256步结构／数值链已闭合，原short_core／RepoQA FAIL仍在，64K未启动。真实14片合并及约6.83GB独立全量完整性审计通过；语义、完整题族传承、benchmark、pack及正式后训练仍未放行。当前事实见report/PRETRAIN_POSTTRAIN_DIAGNOSTICS.md。下列Main V85保留历史资格。

- 当前Main V85统一资格1221项／74子测试：A686／50、B535／24，459计划源码、462含控制器快照、461共同快照一致，396公开源码map见report/metrics/posttrain_cpu_qualification_20261215_v85.json。新RL同步逐item writer已通过CPU真实GRPO/Adam/RNG/游标逐位续训及三组当前源码八卡fresh1／continue1→2／restore2零步；459共同源码完全一致、节点closed无后代。旧V83四轮GPU保留450源码历史范围；正式后训练仍未放行。

- 旧V821152／68、V831194／74、V841217／74及仅parent工具455源码1215／74均保留各自历史范围，不累加。完整1.5166B八卡99更新及全新进程恢复已实测，34份native SFT训练源码保持不变。native parent工具位于RL后端，避免新增SFT训练根文件改变旧checkpoint identity；当前Main reader已实际逐参数冷核验完整SFT99原文件4119项不变。21项接缝测试包含真实tiny保存的live weight SHA＝冷读取SHA＝parent proof；已注册源绑定parent reader完整性资格，正式模型/数据release仍独立。完整actor八GPU副本FP32→BF16加载／logprob误差0／真实反传仍没有RL optimizer更新或HSDP保存。
- 完整1.5166B/8H800/HSDP2×4已完成2K/4K Flex合成更新/保存/恢复；冻结33份SFT源码逐字节等Main6b665f2的真实子集96更新、48/96同步全态保存及新进程恢复也通过。实际PSS训练16.23GB/恢复评测13.33GB，507条固定heldout总体PPL3.4708→2.7303、四域NLL均改善；不称正式benchmark或总体语义release。历史tiny8rank bitwise续训保留旧保存布局范围；全1.52B pinned异步保存仍需独立资格。
- 自有格式课程已实测完整1.5166B/8H800/HSDP2x4/SDPA512共99更新，8192train/512heldout，50/99全态保存与全新8进程恢复99/cursor792/scheduler99/targets60843；PPL8.44688→1.21260且恢复NLL一致。原64题/63唯一family排除训练，同题同grader格式0→64/64、合规答案0→33/64（减21/21、加8/22、乘4/21）；保留一般推理和旧域保持OPEN，不能当正式benchmark。
- RL当前tiny1,263,104参数／DP8／CPU单采样worker，共两次真实更新、16非零group；三组互异八进程核optimizer／scheduler／游标／策略头、DCP0／1／2三份不同实际权重及worker ACK，最终恢复零更新零采样。bounded digest逐参数／16MiB CPU块保持worker精确字节合同，小NCCL2×4及副本分歧／布局错误拒绝通过；完整1.52B摘要和native HSDP optimizer／保存／恢复、高效GPU rollout及真实奖励仍OPEN。
- 代码reward沙箱已修复findmnt／tac管道掩盖失败：显式依赖／命令／逐mount只读检查后才chroot，7失败＋成功mock及5真实benign namespace探针在当前Main完整回归通过。只读测试用statvfs，禁止用宿主二进制写打开作探针；不宣称多租户安全认证。
- Main 数据实现闭包仍30文件，独立持有FD交接链37文件；实际 raw→global→reservation→curation→audit→pack须按新身份重建，八项质量release、生产issuer/环境/封存、完整1.52B在线RL/GPU、online rollout吞吐及能力增益仍开放。合成结构通过不代表真实数据放行。
- 2026-12-14新范围核查：16K step7152完成，链于Dec13T21:39在长短能力门禁停止；RULER/BPB PASS，RepoQA与short_core FAIL。64K尚未由该链启动；Root优先诊断，保留FAIL、不绕过门禁。最近完整PT复核Dec13T12:46已过时；不重复timer或调用旧4K reviewer/exporter。
- 历史24条诊断13PASS／5BLOCK／6REVIEW、11 family已隔离；新32条／45回合Root又确认5条／5新错误family，私有隔离清单已补。新有界retained流已排除5条，保留2037train／507val，尚未重打包或质量release；旧2042／507包不得直接复用。其余LLM PASS未全部独立确证，不推全库错误率。
- 权威私有工作状态：`data/health/posttrain-next-iteration-working-state-20261209.json`。只按任务明确范围读必要字段，不把整份私有状态加入Git/CAS。

## 正在训练时的边界

1. PT配方、冻结源码、数据和旧driver/lease不动，原能力FAIL保留。用户最新授权空闲八卡优先后训练框架诊断，可在Root专用节点reservation/资源scope下运行独立SFT/RL GPU，不伪造PT完成或production release；不安装混装依赖、不在CPU构建完整1.52B。全尺寸原生诊断保持32GiBraw/48GiBeffective、48GiBRSS/24GiBPSS；tiny八卡RL诊断24RSS/20PSS、原17/32准入；均单GPU任务独占、固定wall≤600与实际资产逐次scope。
2. 保持启动门槛raw≥17GiB、effective≥32GiB；只计1/4 clean inactive file，credit≤16GiB，排除active/shmem/dirty/writeback。nice≥15、CUDA隐藏、BLAS单线程；最多2个自有重任务，完整回归/双rank独占。不得降低门槛或清全局/PT缓存。已完成、durable且节点closed/八卡idle/无FD使用的自有诊断checkpoint，可按新exact身份/总量/停止阈值scope只建议回收其clean file cache；不修改或删除有效文件、不复用旧PT cache授权，实际释放不保证。
3. stdlib测试AS/进程树128MiB；Torch父soft AS128MiB、child AS16GiB，树RSS4GiB（完整回归8GiB），wall≤600秒。selected流式controller专用AS/树512MiB，不能提高继承hardcap。源码准备与普通小文件编辑不伪装成已执行测试。
4. 两个不可变guard：`sft/scripts/orchestrate_posttrain_cpu_pipeline.py` SHA `a6feed06cab90082ec58a357bc08f180b3849dd42d1f54f613ec5c2e9db8e499`；`sft/configs/posttrain_cpu_pipeline_v2.json` SHA `93953471db4d2959e03117a9c556ecccf2ade573d4254c827a8981c7c8f29232`。实际DAG未合格，不能直接运行旧生产入口。
5. B=`/opt/yuformer-build`。禁止读取、重打印或复制 `B/recover_live_pretrain_supervisors_20261118.py`及副本（P205）。不广扫B、data/health或旧agent目录；依赖先用不输出字面量的AST检查。R内部分rename可能EPERM；原子替换的临时文件须与目标位于同一文件系统，跨B→R替换曾触发EXDEV。遇权限失败保留证据，不覆盖冻结文件。

## 数据、并行与证据

- 过去私有corpus/QA/实际checkpoint metadata/source/index读取范围已EXHAUSTED。新任务由root发exact路径身份、逐文件/逐层字节上限和总预算；旧票据含未用额度也不能复用。真实内容、样本ID、quotes、locators、实际输入hash、私有计划/状态不进入Git/CAS。维护保护集只流式hash，不当作质量抽检。
- 用户授权Luna并行；主线程决策/审阅/执行/集成，Luna在新B目录source-only准备。默认regular/nonsymlink≤128KiB/文件，任务总0.5或1MiB含重复；root可为具体任务另给预算。未授权不import/test/compile/读实际assets或运行状态。输出新版本+精确pins+读取账本；冻结不是执行资格。
- 源码cache要逐文件核SHA；输出过长、可解析的截断JSON或摘要不足都不能当已读证据。超过预算或越界后停止并如实记录，不追认授权。
- CAS只收明确公开源码/合成结果：≤1MiB/文件、≤16MiB/批、≤100文件。真实数据与私有控制不得整份CAS。候选测试必须证明到达目标分支，禁止skip/fake/提前报错冒充通过。
- 固定schema、确定seed、样本级恢复、assistant-only mask、EOS=0、源码/模型/tokenizer/数据/优化器/环境身份绑定必须一致。未知值显式OPEN，不为通过降低阈值或改目标函数。

## 清理、发布与通信

- 用户已授权整理、正常commit/push到 `yuhaoyan04/YuFormer`；不要重复请求。先具体核验再删：保护391项、回归pins、活跃进程打开文件与证明依赖，年龄不是删除依据。过期报告/日志从HEAD移除后用已发布Git commit永久链接追溯，保留轻量指标与故障经验；不移动活跃训练依赖，不为整理重启训练。
- 每次发布fresh391（389 hash+2 stat）、最终staged size/secret/boundary/link审计、当前运行源码与index一致性、正常推送及远端Git/API双核。保护基线 `data/repository_maintenance/20261123-protected-before-cleanup.json` SHA `ebb30981b3e7fea7f3914559c71dd1fd88f351dfba0a4fcaffd176685e9024d5`。其hash成员含校准/排列资产，不全是公开代码。禁止force和上传语料/权重/凭据。
- 后训练发布不调用PT exporter/reviewer，不改39条published_reviews（canonical SHA `a44dc7265aa911ba87886f723676963c135d03b44fc8f631a258229a578f529d`）和半日别名。GitHub CLI `B/github-cli-2.105.0/gh`，`GH_CONFIG_DIR=B/github-auth-yuhaoyan04`；当前账户已授权，不重新登录或打印token。HF_HOME=`B/huggingface-posttrain-auth`，已授权账号不重复登录，既有资产不重复下载，GPQA/HLE/IFEval只作隔离评测。
- 源码/测试/配置集中在各阶段，正式训练后端TorchTitan v0.3.0 + 已锁定PyTorch环境；RL原生参考与verl/SGLang候选资格分别记录，不原地混装。正式基准必须固定任务/版本/prompt/seed；smoke不能写成正式能力结果。
- 保持持续有效工作，等待交给轻量后台队列，PT约每半天检查；只在关键结果或阻塞变化播报。用户要求会话持续，不主动final结束，不用高频轮询空转消耗token。
