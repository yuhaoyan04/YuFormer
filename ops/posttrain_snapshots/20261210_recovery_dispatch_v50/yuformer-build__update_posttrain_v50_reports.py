import hashlib,importlib.util,json,os,resource
from pathlib import Path
R=Path('/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer');B=Path('/opt/yuformer-build')
resource.setrlimit(resource.RLIMIT_AS,(128<<20,128<<20));os.setpriority(os.PRIO_PROCESS,0,15)
sp=importlib.util.spec_from_file_location('report_guard',R/'sft/scripts/orchestrate_posttrain_cpu_pipeline.py');g=importlib.util.module_from_spec(sp);sp.loader.exec_module(g);a=g.headroom(json.loads((R/'sft/configs/posttrain_cpu_pipeline_v2.json').read_text()));assert a['admitted'] and a['raw_headroom_bytes']>=17<<30 and a['effective_headroom_bytes']>=32<<30
def sha(p):assert p.stat().st_size<=1<<20;return hashlib.sha256(p.read_bytes()).hexdigest()
def text(p,s):p.write_text(s,encoding='utf-8')
def new(p,s):assert not p.exists(),p;text(p,s)
D=B/'public_data_report_draft_20261210_v50_v2'
expected={'xlam_recovery_20261210_v50.json':'0eb3b3006a475110870e99afcc38f91de119629dd4581cd231a65e3e1a959746','xlam_seek_audit_20261210_v50.json':'59f3adaa951c0bdcd6f5e2a8f1fe24bdd0d6db23e5271c4a474e5b9c1975b2b1','xlam_type_alias_fixtures_20261210_v50.json':'e7e023f7346bc50419d044c51f904af4cba7143b32050c03e32fec1c0f826815','xlam_type_alias_real_20261210_v50.json':'c6a48c9eb1b4134f3709fd1c5523636030b0631c53d6ab65d60959f3b3192bc6'}
for f,h in expected.items():assert sha(D/f)==h;new(R/'report/metrics'/f,(D/f).read_text())
p=D/'DATA_PREPARATION_20261210_v50_v2.md';assert sha(p)=='e3025d0b887d13f4d155818c97db869cd752b4577c6b85cd5655694efe858081';s=p.read_text()
for f in expected:s=s.replace(']('+f+')','](metrics/'+f+')')
s=s.replace('The root report publisher is expected to attach these metadata-only sidecars:','The following metadata-only sidecars preserve the recorded evidence. Their outer return codes are null because those JSON files do not record the tool-layer result:')
new(R/'report/DATA_PREPARATION_20261210_v50.md',s)
p=B/'sft_framework_v50_report_draft/FRAMEWORK_REPORT_DRAFT.md';assert sha(p)=='505b3469c6a889155dacd83490fcb63cd3cb26771110876f432c1df3d5bba62e'
s=p.read_text().replace('CPU 资格报告草稿','CPU 资格报告').replace('**审稿边界：** 本稿应与','**证据边界：** 本文与');new(R/'report/POSTTRAIN_FRAMEWORK_QUALIFICATION_20261210_v50.md',s)
new(R/'report/POSTTRAIN_PREPARATION_STATUS_20261210_v50.md','''# 后训练准备状态：2026-12-10 v50

当前主分支完整 CPU 套件 **585 passed / 14 subtests，112.17秒**；actual outer/controller/child0，292代码与证据 pins 前后一致，没有残留后代。parent+descendant离散采样1084次，RSS最大3,249,598,464B，非连续峰值。[组件证据](metrics/posttrain_parallel_integration_20261210_v50.json)、[完整资格](metrics/posttrain_cpu_qualification_20261210_v50.json)。正式GPU SFT/RL尚未启动。

## 恢复与更新状态

修复SFT首次保存通过零LR真实step初始化Adam而使step1/scheduler0的问题；现在直接物化virgin step0/零矩。新的真实CPU反例又发现：时钟和LR合法时，加载NaN一阶矩仍会使下一步权重变NaN。SFT/RL现在在保存/加载边界验证矩有限、二阶矩与AMSGrad max非负、step0矩全零、完整参数归属与LR计划一致。每个update只做轻量时钟/LR检查，不逐步扫描全部矩。[详细框架报告](POSTTRAIN_FRAMEWORK_QUALIFICATION_20261210_v50.md)。

完整DCP失败可能已经原位改写部分内存；manager/Trainer进入不可继续状态，必须丢弃实例并从有效checkpoint在新进程恢复，不能声称内存已回滚。已安装PyTorch的CheckpointException直接继承BaseException；现在覆盖该异常并保留监督信号退出语义。RL逐rank Python/NumPy/Torch CPU/CUDA RNG payload及拓扑/身份/步数接入manager，实际单/双CPU rank同步DCP测试不证明GPU CUDA恢复。

首次Main完整测试583通过/2失败：一处是scheduler standalone load不再设置实际LR的回归，一处是旧方法fixture缺少device和合法optimizer/scheduler。V8将defer限定在manager DCP恢复窗口，finally清理；公开scheduler API仍恢复LR。独立49项通过后，fresh Main585/14通过。较早组合测试85/10、91/4、94/1、95/1和最后96/0的失败及原始SHA均保留在[尝试谱系](metrics/recovery_dispatch_failure_lineage_20261210_v50.json)，没有覆盖为PASS。

## Rollout与恢复控制

真实journal新增opt-in V3窗口预留/中止账本和受预算约束的动态重采样；保留V1/V2兼容，拒绝隐式迁移。Trainer的should_continue_training seam在外层step递增前共同准入完整正action-mask、非零advantage窗口。零方差、数值无效、基础设施错误分别记账，预算/超时耗尽不推进Adam或scheduler。正窗口执行后的状态仍是STEP_EXECUTED_PENDING_DURABLE：完整DCP完成标记→journal恰好一次commit→worker权重安装ACK→cursor activation尚未端到端实现，禁止下一窗口/不完整state export。

当前源码五项独立CPU控制全部重新执行，未复用改动前源码的PASS：native driver为8次durable更新、4个自有SIGKILL边界、final version9；driver测试21项；durable控制8更新/4SIGKILL；directed zero/infra为每正例4更新、2SIGKILL、bootstrap后11个零方差组，负例保持状态不变；prefill复用5个配对case获得实测结果与数值/采样一致性。prefill receipt的状态是MEASURED而非生产PASS，CPU速度比不外推GPU。这些数字不与585相加。

native第一次执行child/controller0，但工具outer结果在上下文切换后不可取回，保留UNKNOWN；第二次独立新attempt实际outer/controller/child0，不追认第一次。同步小型DCP、方法壳与CPU journaled driver不是生产Trainer constructor/FSDP/NCCL、完整分片权重安装、异步上传或1.52B能力资格。双CPU rank SFT/native RL artifact来自同次完整套件，不重复算实验。

## 数据

V5保持SFT1597636/5451/5455、RL17571/132/208。SFT packer/production loader六类typed release gate已接线，真实选中数据release仍未签发。ToolACE11300行review，GPQA/HLE/IFEval仅隔离评测/污染参考；两个已知UltraIF ID拦截不是全池质量率。

xLAM60000行typed review完成。旧分类器OSError/errno/read_started UNKNOWN与exit1保留。新本地恢复验证已有SQLite投影与60000ordinal/offset，两个逐行count仍UNBOUND。新seek仅18行/53192B；8条私有详情的源类型别名诊断中，11个唯一目标调用的15个参数类型匹配，两个同名冲突调用不评分。两个默认值注解不匹配不能直接当工具错误。没有执行工具或补造观察/最终答案，也未进入V5。[数据报告与有界证据](DATA_PREPARATION_20261210_v50.md)。

## 正式准入与PT

后续阻塞仍包括：真实数据release/污染/use-rights/配方；专用生产RL builder与完整Trainer构造；完整DCP—journal—ACK—cursor事务及故障恢复；1.52B分片权重安装；八卡数值/HBM/吞吐/恢复；held-out能力验收。外部verl/SGLang依赖锁BLOCKED，活跃环境不混装。

既定半日任务已于12月10日00:46UTC独立完成：196520updates/824264622080labels，总预算85.3051%，4K decay；八卡99–100%、ECC0；786控制回执/19654实际LR观测通过，非新全浮点扫描。192k→194k→196k九域宏CE2.210346937→2.210004330→2.202177286，8域端点改善；web2.677999020→2.678431511→2.679200649（+0.0448704%）仍ATTENTION，根因UNKNOWN。exp宏CE9.04468仅域PPL几何均值，逐文档CI与公开最终能力仍OPEN。[半日原报告](PRETRAIN_HALF_DAY_REVIEW_20261210T0046.md)。

该时点预计剩5.522天，约12月15日13:17UTC，含尚未执行16K/64K，不保证验收日期。下一次完整PT/GPU检查12月10日12:46UTC；本次后训练发布不重放PTreview/exporter或修改published_reviews。八卡继续保留给完整PT/context/capability/resource交接，冻结114文件执行闭包、数据、驱动、环境和租约。
''')
text(R/'report/POSTTRAIN_PREPARATION_STATUS_20261209.md','''# 后训练准备入口

当前版本为[2026-12-10 v50](POSTTRAIN_PREPARATION_STATUS_20261210_v50.md)：完整CPU套件585项/14子测试通过，修复SFT初始Adam、非有限矩恢复、DCP失败处理与LR加载语义；生产DCP/journal/worker全事务与八卡验证仍待完成。

[机器证据](metrics/posttrain_parallel_integration_20261210_v50.json)、[数据准备](DATA_PREPARATION_20261210_v50.md)、[框架资格](POSTTRAIN_FRAMEWORK_QUALIFICATION_20261210_v50.md)分别记录范围。正式后训练数据release、1.52B GPU训练与能力验收尚未完成。历史[V49](POSTTRAIN_PREPARATION_STATUS_20261209_v49.md)保留原日期与结论。
''')
for rel,old,newvalue in [
 ('README.md','V49 release gate 与 RL 恢复修复已接线，当前 SFT/RL CPU suite 542 项','V50 release gate、optimizer/RNG/DCP恢复与预更新窗口准入已接线，当前 SFT/RL CPU suite 585 项'),
 ('sft/README.md','2026-12-09 v49：当前 SFT/RL CPU 套件实测 542 项','2026-12-10 v50：当前 SFT/RL CPU 套件实测 585 项'),
 ('sft/README.md','source closure 为 279 项','source closure 为 292 项'),
 ('rl/README.md','2026-12-09 v49：当前主代码 SFT/RL 完整 CPU 套件542项','2026-12-10 v50：当前主代码 SFT/RL 完整 CPU 套件585项'),
 ('rl/README.md','RL-only Adam step0与LR恢复一致性已修复，真实journal/sampler V2接线经CPU测试。生产update准入、完整分片DCP/权重同步与GPU全链路仍待验。','SFT/RL Adam矩与LR恢复、rank RNG及opt-in V3预更新窗口经CPU测试。完整DCP/journal/ACK/cursor事务、分片权重同步与GPU全链路仍待验。'),
 ('report/metrics/README.md','V49 当前 CPU suite 为 542 项','V50 当前 CPU suite 为 585 项')]:
 p=R/rel;s=p.read_text();assert old in s,(rel,old);text(p,s.replace(old,newvalue,1))
p=R/'report/metrics/README.md';s=p.read_text().replace('- [V49 当前组件证据](posttrain_parallel_integration_20261209_v49.json)。','- [V50 当前组件证据](posttrain_parallel_integration_20261210_v50.json)。\n- [V50 主分支完整CPU资格](posttrain_cpu_qualification_20261210_v50.json)。\n- [V50 原始失败谱系](recovery_dispatch_failure_lineage_20261210_v50.json)。\n- [V50 数据准备](../DATA_PREPARATION_20261210_v50.md)。\n- [V49 历史组件证据](posttrain_parallel_integration_20261209_v49.json)。').replace('V49 主分支完整CPU资格','V49 历史完整CPU资格');text(p,s)
p=R/'report/TECHNICAL_REPORT.md';s=p.read_text();start=s.index('当前完整CPU资格为542项');end=s.index('\n',start);s=s[:start]+'''当前完整CPU资格为585项/14子测试，112.17秒；实际outer/controller/child0，292代码与证据pins稳定。修复SFT virgin Adam状态、非有限矩恢复、DCP的BaseException与失败后不可复用，以及standalone/DCP scheduler加载LR语义。opt-in journal V3已在外层step递增前接入窗口准入，完整DCP—journal—权重ACK—cursor事务仍OPEN。五项当前源码CPU控制均已重跑；正式八卡、全数据release和能力验收尚未完成。详见[当前报告](POSTTRAIN_PREPARATION_STATUS_20261210_v50.md)、[数据](DATA_PREPARATION_20261210_v50.md)与[机器证据](metrics/posttrain_parallel_integration_20261210_v50.json)。'''+s[end:];text(p,s)
# Only refresh the operational handoff; preserve the development constitution.
p=R/'AGENTS.md';s=p.read_text();constitution=s[s.index('> 本文件是 YuFormer'):]
front='''# 当前运行交接（2026-12-10，后训练 v50）

用户明确授权三个Luna并行；root审核执行与发布。不要结束会话；完成有用工作后中断式安静等待。下一完整PT/GPU检查 **2026-12-10T12:46:12.619001UTC**，此前不轮询exec60530。queue `/opt/yuformer-build/queue_halfday_actual_review_20261210T1246.py` SHA ed814c69015d8df48e08df638833bec01da85af81156e5f795038f2163ef98bb。八张H800留给完整PT/context/capability/resource交接；114文件执行闭包/driver/env/data/lease冻结。

实际PT半日检查00:46:12.826540UTC：196520updates/824264622080labels（85.3051356%），4Kdecay；native196500/cursor201216000/anneal。786控制/19654实际LR/六计数/164Adam/8rank RNG/sourcepins通过，非全浮点新扫描。宏CE192k/194k/196k=2.210346937/2.210004330/2.202177286，8域改善，web端点+0.0448704%保持ATTENTION/根因UNKNOWN；P019逐文档CI/最终能力OPEN。exp宏CE9.04468不是corpusPPL。该时点余5.522天/总30.1204天/Dec15T13:17UTC，含未执行长阶段不保证。review SHA6e7eb466a26288b7ace38ffae10b1705eac227cfd954ffe6a7594fe46775a94a。该实际任务已写三PT报告，本轮发布只保留，不重跑review/exporter或改published_reviews。

PT/context966254395392labels=4K916258291712+16K29997662208+64K19998441472，4194304/update；16K micro2/acc16/7152updates，64K micro1/acc8/4768，HSDP2×4。RoPE5M/head64/rotary20(10pairs)/44unrotated，15SWA128+3global；25%短源windows≠短attention。跨context weight-only/同context fullstate；warm72/48/peak2e-5→2e-6/check128。按[midtrain诊断](midtrain/docs/LONG_CONTEXT_DIAGNOSTICS_20261208.md)验真实4K末态→16K与四能力gate→64K，失败保parent隔离修复，不自动重训4K。

CPU原guard raw≥16GiB/effective≥32GiB，quarter clean inactive credit cap16GiB，排除active/shmem/dirty/writeback；root留1GiB，启动raw≥17GiB。nice15/CUDAhidden/BLAS1，≤2heavy；fullsuite/双rank对其他自有heavy独占。fullsuite tree8GiB/model4GiB/纯stdlib128MiB AS+tree/report1GiB，Torch childAS16GiB。采样RSS非连续峰值；不降低阈值，不hash冷旧DB/碰PT cache/dropcache。新资产读取需root明确预算票。

当前Main完整CPU **585passed/14subtests112.17s**，exec32877 outer/controller/child0，292pins稳定；parent+desc sampledRSS3249598464B/1084samples/nochildren。core SHA5240af54afaef36d96cc803571aaf764069b4b8fb5b70e248e7f2b2b1c923c5b，[V50](report/POSTTRAIN_PREPARATION_STATUS_20261210_v50.md)/[组件](report/metrics/posttrain_parallel_integration_20261210_v50.json)。20最终源=初始18+V8两旧test。Main第一次583/2失败保留→target49→fresh585。同步tiny真实manager/DCP与双CPU rank不覆盖完整Trainerconstructor/FSDP/NCCL/GPU/async futures。

SFT/RL virgin Adam step0直接物化；保存/加载校验完整参数归属、矩有限/variance非负/step0零矩、clock/LR配方。新NaN矩反例真实污染下一步权重已修，不能只看LR/step。DCP可能先原位改tensor，失败poison manager/Trainer，丢弃实例新进程恢复，不承诺内存回滚。CheckpointException继承BaseException；监督信号仍退出。公开scheduler.load恢复LR，manager仅DCP窗口defer/finally清理。

五项fresh当前源码CPU控制全actual0：native-a2 8更新4SIGKILL/version9、driver21、durable8/4、zero/infra4更新/2SIGKILL/11zero、prefill5case MEASURED/非GPU速度。native-a1 child/controller0但outerUNKNOWN，独立a2不追认a1。opt-in journal V3预step准入已接线；positive STEP_EXECUTED_PENDING_DURABLE，全DCPmarker→journalcommit→workerACK→cursor尚未实现，不能开始下一窗口。RL bridge V3在/opt准备，未执行/应用；需要专用RL builder，当前SFT base不是已有可运行caller。外部verl/SGLang锁BLOCKED，不混装PT环境。

V5 SFT1597636/5451/5455、RL17571/132/208保持；真实六类release/语义/污染/use/recipe仍OPEN。UltraIF仅两已知ID拦截非全池质量率；ToolACE11300review；GPQA/HLE/IFEval eval/refonly。xLAM rev26d14ebfe18b1f7b524bd39b404b50af5dc97866/60000typedreview；旧分类器exit1/errno与read_started UNKNOWN不改。新本地恢复已有投影/60000ordinal-offset通过，但逐行tool/callcount UNBOUND。seek18row53192B、私有8detail13call源别名诊断15参数匹配/2冲突call不评分；两default注解不匹配不判工具错误。未执行/未release。见[数据](report/DATA_PREPARATION_20261210_v50.md)。

三Luna只/opt准备，root审核/票据执行/应用；冻结后新目录，不带旧attempt/票。CAS显式小文件≤1MiB/总≤16MiB，旧字节丢失不重构冒充。近期经验150+历史44。Git发布前基线97b4719dc7759b28c565a0fe5ac840cac3c87762；终态看ignored canonical data/health/repository-publication-20261123.json。normalcommit/push已授权；391(389SHA+2stat) baseline ebb30981b3e7fea7f3914559c71dd1fd88f351dfba0a4fcaffd176685e9024d5、新staged size/secret/boundary/link audit及remoteSHA必做。不force/raw/weights/credentials/private samples。

GH_CONFIG_DIR=/opt/yuformer-build/github-auth-yuhaoyan04，CLI=/opt/yuformer-build/github-cli-2.105.0/gh，yuhaoyan04，HTTPSpush/SSHfetch。HF_HOME=/opt/yuformer-build/huggingface-posttrain-auth在fresh child import前设，Yuhao04已授权不需重登/输出token。持续工作后安静等待，不发final结束会话。

''';text(p,front+constitution)
# Append new incidents; old records retain their original claims and chronology.
p=R/'docs/engineering/incidents.json';d=json.loads(p.read_text());assert len(d['recent'])==141
cases=[
 ('sft_checkpoint','SFT空Adam状态的零LR物化仍推进step','SFT仍继承PT Guarded optimizer；state_dict后Adam step1/scheduler0，参数未动。','上游lazy init通过真实optimizer.step创建状态。','SFT独立clocked adapter直接构造step0与零矩，边界校验并保留PT源冻结。','真实SFT probe实际复现，Main585/14包含初始与正步DCP方法恢复。','状态快照可能有副作用，逐项比较Adam矩/step/LR，不只比较权重。'),
 ('rl_checkpoint','合法clock与LR不能阻止NaN矩污染','真实CPU恢复接受NaN exp_avg，下一次有限梯度把标量权重变NaN。','旧守卫仅检查时钟与LR，未验证完整Adam payload。','SFT/RL加载前校验全部矩有限、variance/max非负、step0零矩与参数归属。','NaN反例outer0仅证明复现；新finite测试和fresh Main585/14通过。','checkpoint必须验证实际optimizer payload；保存/加载边界完整检查，每update保留轻量检查。'),
 ('dcp_recovery','完整DCP拒绝不等于内存回滚','恢复fixture要求损坏DCP拒绝后全部live矩不变，实际部分tensor已被改写。','DCP在Stateful.load_state_dict前原位写入state_dict返回tensor别名。','整体失败poison manager/Trainer，拒绝继续保存/恢复/更新；discard进程后从有效头恢复。','组合a2的三个no-mutation断言失败保留；调整为fail-stop，direct optimizer输入拒绝仍检查无修改。','明确恢复失败的进程生命周期，禁止承诺没有实现的整内存事务。'),
 ('dcp_failure','except Exception漏接CheckpointException','缺少RNG条目的真实DCP恢复未进入预期poison路径。','安装版本CheckpointException直接继承BaseException。','对DCP核心异常执行poison/fence并重抛；KeyboardInterrupt/SystemExit直接交supervisor。','组合a3 94pass/1fail→实际生产修复与a4/a5；同步单/双CPU rank通过，async仍OPEN。','核对安装版本异常继承和真实故障，不凭常见Exception层次假设。'),
 ('scheduler_recovery','DCP专用defer破坏standalone LR公开语义','首Main full583pass/2fail：scheduler.load后LR仍.999而期望.013781152949374527，另有旧方法fixture缺合法device/clock。','为DCP key加载顺序无条件延迟scheduler写LR，影响公开API。','defer限定manager._load作用域并finally清除；公开API恢复group LR，fixture补真实前置状态。','target49pass→fresh Main585/14；旧失败保留，未放宽负LR或target guard。','内部加载顺序修复须维持公开恢复契约，测试同时覆盖正常调用与DCP路径。'),
 ('numerical_fixture','零方差边界fixture误判float32实际分支','3e38组合被假设std或advantage必Inf，实际分支不符；另有重复worker sync和cursorpending前提错误。','测试按心算推断浮点归约并复用不合法协议前提。','保留生产数值守卫，使用安装CPU实际归约与合法独立worker/窗口前态构造反例。','zero V4 31pass/3fail→V5 33/1→V6 34/0，后Main585/14；GPU数值另验。','负例先证实命中目标分支，fixture不能因无关字段或协议错误通过拒绝断言。'),
 ('data_recovery','恢复计划与SQL列提取未绑定实际schema','恢复候选使用base plan SHA而producer记录授权执行plan；SQL列提取regex遗漏带数字标识符。','混用准备与实际执行身份，parser假设标识符仅字母。','按原producer与实际执行plan绑定，根V7修复SQL提取；tiny fixtures再授权仅新partial与37MB投影。','实际8fixtures与恢复PASS，仅已有列绑定；逐行tool/callcount UNBOUND，full_projection_equal false。','恢复不是重跑全源或补造缺字段；明确列级证明与原失败不可追认。'),
 ('tool_data_quality','源类型别名与同名工具歧义不能自动正规化','18行审查27次类型判定UNKNOWN；两个target在同名不同定义工具中无法唯一解析。','源注解str/int非旧profile的JSON类型词表，同名定义存在真实歧义。','私有8详情独立别名诊断，冲突call不选定义，不填默认/推required/执行。','11唯一call的15参数匹配；2冲突call不评分；2默认注解不匹配非工具错误/全池结论。','结构、注解、语义、执行与训练release分别记录，局部样本不外推全池。'),
 ('evidence_reporting','测量状态与测试PASS不应使用统一假设','证据组装首次误要求prefill receipt以PASS开头；首native outer结果在上下文切换后不可取回。','性能实验状态是MEASURED，过程退出层与功能证据层不同。','保留原组装失败；V2检查确切MEASURED和5case token/logit/logprob一致性；native独立a2重新取得outer0。','组装初次exec49893 actual1保留，V2 actual0；native-a1 outerUNKNOWN不回写，a2 actual0。','独立记录tool/controller/child/receipt及测量范围；缺证据不能根据内部成功补造外层结果。'),
]
md=R/'docs/engineering/INCIDENTS.md';s=md.read_text().replace('141 条近期案例','150 条近期案例',1)
for idx,(stage,title,symptom,cause,action,validation,rule) in enumerate(cases,142):
 obj={'id':f'P{idx:03d}','stage':stage,'title':title,'symptom':symptom,'root_cause':cause,'action':action,'validation':validation,'reusable_rule':rule,'status':'ACTUAL_CPU_OR_STATIC_SCOPE_AS_STATED; PRODUCTION_DATA_GPU_CAPABILITY_OPEN','evidence':['report/POSTTRAIN_PREPARATION_STATUS_20261210_v50.md','report/metrics/posttrain_parallel_integration_20261210_v50.json']};d['recent'].append(obj)
 s+=f'\n\n### {obj["id"]} · {title}\n\n现象：{symptom}\n\n原因：{cause}\n\n处置：{action}\n\n实测范围：{validation}\n\n复用规则：{rule}\n\n证据：[V50](../../report/POSTTRAIN_PREPARATION_STATUS_20261210_v50.md)、[组件](../../report/metrics/posttrain_parallel_integration_20261210_v50.json)。\n'
obs='2026-12-10T00:46:12.826540UTC半日复核：196520updates/824264622080labels85.3051356%，4Kdecay。786控制回执/19654LR与六计数/164Adam/8rank RNG/sourcepins通过，非全浮点新扫。192k/194k/196k宏CE2.210346937/2.210004330/2.202177286；web2.677999020/2.678431511/2.679200649，端点+0.0448704286%，其余8域端点改善。web仍ATTENTION，根因UNKNOWN，不归因噪声/配方或声称修复。exp宏CE9.044684944仅域PPL几何均值，P019逐文档CI/新公开最终能力OPEN。8GPU99–100%/ECC0，旧failcnt4/NVML extra3700MiB未增。该时点余5.522190天/总30.120444天/Dec15T13:17:46UTC含未执行长阶段、不保证。冻结运行输入和门禁，下一PT完整复核12:46:12.619001UTC。'
entry={'reviewed_at':'2026-12-10T00:46:12.826540+00:00','review_sha256':'6e7eb466a26288b7ace38ffae10b1705eac227cfd954ffe6a7594fe46775a94a','evidence':'report/PRETRAIN_HALF_DAY_REVIEW_20261210T0046.md','observation':obs,'status_unchanged':'OPEN_UNKNOWN_CAUSE','runtime_inputs_or_thresholds_changed':False}
next(x for x in d['recent'] if x['id']=='P018')['half_day_followups'].append(entry)
next(x for x in d['recent'] if x['id']=='P019').setdefault('half_day_followups',[]).append({**entry,'status_unchanged':'OPEN_EVALUATION_COVERAGE_GAP'})
text(p,json.dumps(d,sort_keys=True,indent=2,ensure_ascii=False)+'\n');s+='\n\n### 2026-12-10T00:46UTC — P018/P019半日跟进\n\n'+obs+'\n';text(md,s)
p=R/'docs/engineering/PLAYBOOK.md';text(p,p.read_text()+'''\n\n## 2026-12-10：完整状态与失败生命周期\n\n- 初始state materialization要无真实step副作用；恢复校验包括完整矩/方差/参数归属、时钟和实际LR。参数值不变不代表Adam状态相同。\n- DCP可能先原位写tensor后才调用load hook；完整restore失败必须丢弃进程/Trainer，不能继续用部分内存。direct optimizer-load的加载前校验和whole-DCP fail-stop是不同保证。\n- 核实安装版本CheckpointException继承；异步upload future完成必须另验，同步DCP不代替。公开scheduler.load与DCP加载顺序分别回归，defer状态finally清理。\n- pre-step admission、真正optimizer step、DCP durable完成、journal commit、worker安装ACK、cursor激活分别有状态和失败边界。K1闭环尚未实测前禁止放开async K>1。\n- 按实际producer schema/执行plan恢复；字段没存则UNBOUND，不由总数补造逐行值。源类型alias只诊断已读子集，同名目标歧义不任意选择，默认注解不匹配不直接判工具错误。\n- 状态MEASURED与PASS分开；tool/controller/child退出码分别保存。outer丢失留UNKNOWN，新独立attempt不得追认旧成功。\n\n案例与实际证据见[P142–P150](INCIDENTS.md)。\n''')
print(json.dumps({'status':'REPORTS_UPDATED_NOT_PUBLISHED','incidents':len(d['recent']),'data_sidecars':4,'memory_admission':a},sort_keys=True))
