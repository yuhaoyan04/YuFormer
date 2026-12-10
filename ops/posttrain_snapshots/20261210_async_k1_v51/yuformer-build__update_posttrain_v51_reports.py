import hashlib,importlib.util,json,os,resource
from pathlib import Path
R=Path('/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer');B=Path('/opt/yuformer-build')
resource.setrlimit(resource.RLIMIT_AS,(128<<20,128<<20));os.setpriority(os.PRIO_PROCESS,0,15)
def sha(p):assert p.stat().st_size<=1<<20;return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,s):p.write_text(s,encoding='utf-8')
def new(p,s):assert not p.exists(),p;write(p,s)
sp=importlib.util.spec_from_file_location('guard',R/'sft/scripts/orchestrate_posttrain_cpu_pipeline.py');g=importlib.util.module_from_spec(sp);sp.loader.exec_module(g);a=g.headroom(json.loads((R/'sft/configs/posttrain_cpu_pipeline_v2.json').read_text()));assert a['admitted'] and a['raw_headroom_bytes']>=17<<30 and a['effective_headroom_bytes']>=32<<30
core=R/'report/metrics/posttrain_cpu_qualification_20261210_v51.json';assert sha(core)=='fd74cb45a6c1a00d3fe235e5611458f665f46e33dccd5daf2ec7aaa75876d193';component=R/'report/metrics/posttrain_parallel_integration_20261210_v51.json';assert sha(component)=='c9f453a965403029f61bcc2c1c6eb878665f923ca556c512ba12fed7246dc29a'
new(R/'report/POSTTRAIN_PREPARATION_STATUS_20261210_v51.md','''# 后训练准备状态：2026-12-10 v51

主分支完整标准 CPU 套件实际 **595 passed / 14 subtests，132.47秒**，338个代码与证据 pins 前后一致；outer/controller/child0，无残留自有后代。parent+descendant RSS离散采样1264次，最大3,311,685,632B，非连续峰值。[完整资格](metrics/posttrain_cpu_qualification_20261210_v51.json)、[组件证据](metrics/posttrain_parallel_integration_20261210_v51.json)。正式GPU SFT/RL尚未启动。

## 本轮闭合的机制

| 路径 | 已执行证据 | 范围与待完成项 |
|---|---|---|
| SFT async wait/finalize | 单rank故障时双CPU rank共同拒绝；真实CPU ASYNC保存→上传完成→fresh恢复→下一步一致 | synthetic Future故障不是实际CUDA staging事故；pinned/PROCESS与GPU仍OPEN |
| RL schema4 K=1 | 真实tiny DCP与journal：baseline0→两次更新/恢复、marker中断/回滚、worker ACK后cursor激活、真正空目录双rank owner-first | 使用实际Trainer state/load方法壳及合成梯度，未执行生产policy-gradient train_step/完整构造 |
| 独立native GRPO driver | 当前源码8次durable更新、4个自有SIGKILL边界、final version9；driver21项 | 独立旧式CPU journal/actor闭环，不代替新TT/schema4生产算法链 |
| 其余fresh controls | durable8更新/4SIGKILL；zero/infra每正例4更新、2SIGKILL、11zero；prefill5个MEASURED配对case | 单独记录，不与595相加；CPU速度比不外推GPU |

SFT在TT现有pre-optimizer staging wait处，先核对各rank健康/config/future状态，等待后共同确认结果，再允许Adam与scheduler推进；upload wait与正常训练结束的finalize另有保护。close/destructor不添加collective，监督信号保留给进程监督器。保存返回scheduled/staged不能当upload-complete。完整DCP失败仍须丢弃实例，从有效checkpoint在新进程恢复。

新RL同步事务先写step前intent，正更新后保存完整DCP generation，核对manifest/不可变marker，提交journal，再实际tiny worker安装/结构ACK，最后推进cursor。source checkpoint区分前游标n与恢复n+1，用固定浅层JSON叶子避免DCP None/dict布局差异；baseline不嵌入自身最终manifest SHA，恢复只接受严格验证的step0特例。回滚重装predecessor时历史tx保持ACTIVE、当前admission保持RECOVERING，全部新epoch ACK前禁止派发。

新桥接故障测试是注入异常与fresh对象恢复，不是SIGKILL或断电资格；上表独立native控制的真实SIGKILL不继承给新桥接。[框架细节](POSTTRAIN_FRAMEWORK_QUALIFICATION_20261210_v51.md)、[失败谱系](metrics/async_k1_failure_lineage_20261210_v51.json)。

## 保留的失败与边界

原双CPU rank synthetic stage反例出现Adam0/1分歧；修复后共同拒绝。真实pinned CPU尝试a1只留下generic failure，原因UNKNOWN；保留异常链后的独立a2明确为DefaultStager需要可用accelerator，当前CUDA隐藏。该硬件测试单独失败，未skip或用普通ASYNC冒充通过。

RL实际尝试0/5暴露manager读取不存在self.config；0/6的fixture私有LR lambda被正确拒绝；3/6发现回滚SQL少选actor_weight_sha列，以及fixture import/glob错误；5/6剩余fixture错误要求恢复后admission立即ACTIVE。随后组合10/10通过。首轮完整593/2因两个旧测试源缺新intent接口；补齐合法接口，增加正例exact intent与零目标no-intent断言后，隔离595/14及Main595/14分别通过。失败原件与SHA不覆盖。

## 数据进度

V5保持SFT1597636/5451/5455、RL17571/132/208。六份8k/32k各train/val/test自然候选pack已在scratch找到，绑定当前curation；此前只查repo的库存遗漏已纠正。90个输入stat匹配（SFT14,472,409,475B、RL68,026,988B），42个非SQLite输出stat匹配；这不是新binary SHA验证。候选pack缺当前release字段，六scope各六gate共36份scope-bound evidence尚未签发，RL还需独立release。

下一步拟复用现有pack，一遍核对source roster/hash与约125MB pack roster，避免重复分词；worker/fixtures仍在隔离准备，未授权扫描、未生成假gate receipt。质量、污染、teacher/provenance与rights不能由框架测试或stat大小代替。[精确候选库存](metrics/v5_exact_candidate_inventory_20261210_v51.json)、[计数](metrics/v5_candidate_pack_metrics_20261210_v51.json)、[未执行计划](metrics/v5_release_execution_plan_candidate_20261210_v51.json)。

xLAM新增审查仅一次3086B pread：缺失字段有optional类型后缀和同类型default，不能直接判漏必填；请求范围与默认行为覆盖仍待语义复核。未执行工具、不填默认/观察/最终答案，保持review。[单行附页](DATA_PREPARATION_ADDENDUM_20261210_v51.md)。既有18行seek/8详情诊断与60000typed review的范围保持；V5未加入这些review候选。

## 正式训练阻塞与PT

仍需完成实际数据release、生产prompt source/完整配方身份与launcher、完整Trainer构造、真实policy-gradient更新耦合新DCP/journal/worker、1.52B分片安装与manifest I/O预算、真实CUDA pinned/PROCESS及八卡数值/HBM/吞吐/恢复、held-out能力。外部verl/SGLang锁仍BLOCKED，不混装活跃环境。

最后实际PT观测仍为12月10日00:46UTC：196520updates、824264622080labels（总预算85.3051%）、4K decay；8GPU99–100%/ECC0，786控制回执/19654实际LR通过，非新全浮点扫描。192k/194k/196k宏CE2.210346937/2.210004330/2.202177286；web端点+0.0448704%继续ATTENTION/根因UNKNOWN，P019逐文档CI/公开最终能力OPEN。该时点预计剩5.522天，含未执行16K/64K，非保证。[半日原报告](PRETRAIN_HALF_DAY_REVIEW_20261210T0046.md)。

下一PT/GPU完整检查12月10日12:46UTC。本轮只做后训练CPU工作，没有新PT/GPU观测、review/exporter重放或published_reviews改动。八卡继续留给完整PT→16K→64K能力与资源交接，114文件执行闭包/环境/数据/租约冻结。
''')
draft=B/'w51_framework_experience_draft_v2/REPORT.md';assert sha(draft)=='ba0e8e862545ad66ae1ba4b8d2745705149b9de6d87fc140c43689be3ed0a3da';s=draft.read_text().split('## Suggested experience cases')[0];s=s.replace('— V51 draft','— V51').replace('**Status:** Internal report draft.','**Status:** Actual Main CPU qualification.').replace('Separate fresh controls are still pending and are not folded into this report.','Five separate fresh CPU controls are recorded in the component snapshot, within their own scope.').replace('Five broader RL controls are separate evidence. One native control was still running when this draft was prepared; the remaining controls had not run. Their results must be added only after their own terminal receipts.','Five broader controls have now rerun on current source. Their own receipts are linked from [the component snapshot](metrics/posttrain_parallel_integration_20261210_v51.json); they are not extra full-suite tests.').replace('a private scheduler field (0/6)','an unsupported private lambda scheduler (0/6)');new(R/'report/POSTTRAIN_FRAMEWORK_QUALIFICATION_20261210_v51.md',s+'\nProduction full-constructor, policy-gradient-plus-DCP, full-size sharded install, CUDA/FSDP/NCCL, data release and capability gates remain OPEN.\n')
p=B/'xlam_missing_parameter_single_row_v2/publication_draft/DATA_PREPARATION_ADDENDUM_20261210.md';assert sha(p)=='ec53daf230f2ad916515ee3dafabeb9dab4e5bbae77733f7a6069597e3614bcf';s=p.read_text().replace('addendum (draft)','addendum').replace('Metadata sidecar: `xlam_missing_parameter_single_row_v2.json`','Metadata sidecar: [one-row metrics](metrics/xlam_missing_parameter_20261210_v51.json)');new(R/'report/DATA_PREPARATION_ADDENDUM_20261210_v51.md',s)
write(R/'report/POSTTRAIN_PREPARATION_STATUS_20261209.md','''# 后训练准备入口

当前为[2026-12-10 v51](POSTTRAIN_PREPARATION_STATUS_20261210_v51.md)：主分支完整CPU595项/14子测试、十项组合定向和五类fresh恢复/rollout控制已实际完成；生产GPU训练与数据release未放行。

[组件证据](metrics/posttrain_parallel_integration_20261210_v51.json)、[框架](POSTTRAIN_FRAMEWORK_QUALIFICATION_20261210_v51.md)、[单行数据附页](DATA_PREPARATION_ADDENDUM_20261210_v51.md)、[已有数据报告](DATA_PREPARATION_20261210_v50.md)。历史[V50](POSTTRAIN_PREPARATION_STATUS_20261210_v50.md)保持原时间与结果。

[构建入口边界](POSTTRAIN_BUILDER_CONTRACT_20261210.md)：旧配置转换函数与新schema4 typed builder均存在；实际prompt source/完整生产配方、launcher、Trainer构造及GPU能力仍待验。
''')
p=R/'report/POSTTRAIN_BUILDER_CONTRACT_20261210.md';s=p.read_text();s+='''\n\nV51补充：已新增[独立schema4 typed recipe](../rl/backends/torchtitan/yuformer_rl_ext/rl_dcp_recipe.py)与同步K=1 manager。真实tiny CPU原生DCP/journal/installer调用及恢复已通过，完整套件595/14；这取代“tiny installer从未实际调用”的旧准备状态。生产prompt source、配方身份全绑定与launcher、完整Trainer构造、真实policy-gradient更新耦合、1.52B分片安装及八卡验收仍OPEN；CPU线性模型的合成梯度测试不代替这些门禁。\n''';write(p,s)
for rel,old,new_value in [('README.md','V50 release gate','V51 release gate'),('README.md','CPU suite 585 项','CPU suite 595 项'),('sft/README.md','2026-12-10 v50','2026-12-10 v51'),('sft/README.md','实测 585 项','实测 595 项'),('sft/README.md','closure 为 292 项','closure 为 338 项'),('rl/README.md','2026-12-10 v50','2026-12-10 v51'),('rl/README.md','套件585项','套件595项'),('rl/README.md','完整DCP/journal/ACK/cursor事务、分片权重同步与GPU全链路仍待验。','tiny CPU schema4 DCP/journal/ACK/cursor事务通过；真实policy-gradient耦合、生产分片权重同步与GPU全链路仍待验。'),('report/metrics/README.md','V50 当前 CPU suite 为 585 项','V51 当前 CPU suite 为 595 项')]:
 p=R/rel;s=p.read_text();assert old in s,(rel,old);write(p,s.replace(old,new_value,1))
p=R/'report/metrics/README.md';s=p.read_text();s=s.replace('- [V50 当前组件证据]', '- [V51 当前组件证据](posttrain_parallel_integration_20261210_v51.json)。\n- [V51 主分支完整CPU资格](posttrain_cpu_qualification_20261210_v51.json)。\n- [V51 失败谱系](async_k1_failure_lineage_20261210_v51.json)。\n- [V50 历史组件证据]',1).replace('V50 主分支完整CPU资格','V50 历史完整CPU资格');write(p,s)
p=R/'report/TECHNICAL_REPORT.md';s=p.read_text();start=s.index('当前完整CPU资格为585项');end=s.index('\n',start);s=s[:start]+'''当前Main完整CPU资格595项/14子测试、132.47秒，338源码/证据pins稳定，实际outer/controller/child0。SFT已验async Future共同拒绝与真实CPU ASYNC DCP连续性；schema4 K=1真实tiny DCP/journal/installer恢复通过，使用Trainer state/load方法壳与合成梯度，未执行生产policy-gradient train_step。五类当前源码控制已重跑。CUDA pinned/PROCESS独立CPU尝试因无可用accelerator失败，GPU/full-size/data release/能力仍OPEN。六份V5自然候选pack在scratch存在，但不是release。见[当前报告](POSTTRAIN_PREPARATION_STATUS_20261210_v51.md)和[机器证据](metrics/posttrain_parallel_integration_20261210_v51.json)。'''+s[end:];write(p,s)
# Preserve the project constitution; refresh only the front handoff.
p=R/'AGENTS.md';s=p.read_text();front=s[:s.index('> 本文件是 YuFormer')];constitution=s[s.index('> 本文件是 YuFormer'):];front=front.replace('后训练 v50','后训练 v51',1)
start=front.index('当前Main完整CPU');end=front.index('\n\n',start)
front=front[:start]+'''当前Main完整CPU **595passed/14subtests132.47s**，exec79051 outer/controller/child0；338pins稳定，parent+desc sampledRSS3311685632B/1264/nochildren。core fd74cb45a6c1a00d3fe235e5611458f665f46e33dccd5daf2ec7aaa75876d193，[V51](report/POSTTRAIN_PREPARATION_STATUS_20261210_v51.md)/[组件](report/metrics/posttrain_parallel_integration_20261210_v51.json)。组合10/10后隔离full首593/2（旧fixture缺新intent接口）→补合法接口并加强零目标nostart→隔离595/14→Main595/14。13最终py源patch af72a9b59356cf928fd254edae4625fd21630aa4c23c5e25a85b9cedbde4080f。''' +front[end:]
start=front.index('五项fresh当前源码CPU控制');end=front.index('\n\n',start)
front=front[:start]+'''五项fresh V51 CPU controls全actual0：native8更新4SIGKILL/version9、driver21、durable8/4、zero/infra4更新2SIGKILL11zero、prefill5case MEASURED非GPU。schema4同步K1 bridge已通过tiny真实DCP+journal/installer/ACK/cursor与baseline0→2恢复，Trainer state/load方法壳+合成梯度，不是完整ctor/production policy-gradient loop/分片GPU。固定JSON叶子避免DCP动态None/dict树；严格baseline特例避免manifest自引用；marker canonical bytepin/外侧partial；owner-first新DB打开、rank0 tiny installer no_dist；SQL rollback字段与ACTIVE历史/RECOVERING fence已验。SFT async staging/upload统一fence，成功train结束finalize，close/destructor无collective。pinned CPU原a1原因UNKNOWN，新增异常链后的a2为nonblocking copy缺accelerator；硬件资格不skip/不冒CPU ASYNC PASS。生产完整recipe身份/prompt源/launcher、实际policy-gradient+DCP耦合与fullsize/GPU仍OPEN。外部verl/SGLang锁BLOCKED，PT环境不混装。''' +front[end:]
front=front.replace('近期经验150+历史44','近期经验158+历史44').replace('基线97b4719dc7759b28c565a0fe5ac840cac3c87762','基线dadb7a493eeb1ad7bf58b7e876de8bc2a6dd6db1');front+='''V5六exact自然candidate packs在scratch已找到（8k/32k train/val/test），仍无release；90输入与42非SQLite输出仅stat复核，非binary SHA新验。source14.47GB+RL68MB/pack roster125MB拟一次stream binder核对，worker+tiny fixtures在/opt准备，不得未签root预算读全source/旧DB。六scope×6 typed gates及单独RL release仍缺。metadata旧库存只查repo漏scratch范围已纠正；不重编码优先，但不冒质量/rights/污染PASS。\n\n''';write(p,front+constitution)
p=R/'docs/engineering/incidents.json';d=json.loads(p.read_text());assert len(d['recent'])==150
cases=[
 ('async_checkpoint','Async stage等待旁路导致rank更新分歧','双CPU rank synthetic Future：rank0 CheckpointException/Adam0，rank1继续tiny Adam1；双方未terminal。','TT optimizer前公共wait未经过原_save/_load保护；BaseException也绕过旧train_step Exception。','所有rank核对状态、等待并共同拒绝；runtime保留BaseException并terminal；正常成功路径显式finalize。','10组合及Main595/14通过；反例非实际CUDA/DCP staging事故。','在真实参数更新边界协调异步失败，不把一个rank的局部异常当全局停止。'),
 ('checkpoint_diagnostics','保存的scheduled状态与durable及硬件资格混淆','独立pinned CPU尝试失败；原generic RuntimeError丢失底层原因。','异步stage/upload不同；异常wrapper未保留cause，CPU无accelerator无法做非阻塞复制。','SFT save/load保留from local_exception；pinned单独实测且保持失败，不skip或以普通ASYNC替代。','a1根因UNKNOWN保留；新a2明确DefaultStager accelerator assertion。真实普通CPU ASYNC save/load/nextstep通过。','保存完成须验证upload；保留每次错误的phase与异常链，后续诊断不追改旧UNKNOWN。'),
 ('component_contract','跨组件配置与fixture取错运行对象','真实bridge读不存在self.config；fixture从recipe取live LR、用私有LR lambda、缺新intent hook或漏json import。','把TT不同组件的配置持有方式与运行对象混同，fixture未满足已强化的合法前置条件。','manager显式保存本类已验证字段；fixture用live optimizer groups、真实TT Config、完整intent协议，保持生产守卫。','0/5→0/6→3/6→5/6失败保留；最后10组合/隔离与Main595通过。','对接实际安装版本API，并以真实合法小组件构建fixture；不能靠放松守卫修测试。'),
 ('dcp_schema','初始checkpoint自引用及可变DCP key树','baseline保存时最终manifest尚不存在；UNBOUND的None与正步嵌套dict会改变strict DCP目标布局。','试图让被hash的状态含自身最终hash；把可变结构直接作为DCP树。','固定浅层canonical JSON叶子；仅精确baseline0/无predecessor/已验证generation与marker允许空self-manifest。','静态拦截原设计缺陷；最终真实CPU baseline restore/正步restore与0→2通过，未声称原缺陷实际重现。','checkpoint schema必须同时满足保存与恢复，消除自引用并保持目标叶子稳定。'),
 ('distributed_lifecycle','协调者锁与局部installer进入训练collective','fresh bootstrap重复开coordinator flock；并发worker可先于DB创建；rank0本地DCP reader默认WORLD会与peer broadcast错配。','未区分owner创建、worker打开、独立installer读取与训练进程组的参与者。','复用已打开journal，owner-first成功广播后worker打开；tiny installer no_dist=True，生产分片服务另验。','真实空目录、owner延迟/Event双CPU rank恢复与安装通过；非完整生产transport/拓扑资格。','每个collective明确参与组与顺序，不能在单rank回调中隐式加入训练WORLD。'),
 ('durable_recovery','回滚少选权重列及恢复fence与历史状态混同','实际before-marker恢复SELECT只取step却读actor_weight_sha，抛IndexError；旧fixture误要求bridge立即ACTIVE。','SQL投影未覆盖恢复字段；已提交历史ACTIVE与当前worker安装RECOVERING被混同。','显式选取step和actor_weight_sha；重装predecessor在新epoch ACK前保持fence，历史不回写。','3/6中的真实SQL失败修复后恢复通过；marker拒绝fixture断言RECOVERING且ready拒绝、历史/pins保持。','回滚恢复参数、计数和身份；已提交事实与当前admission许可是两种状态。'),
 ('checkpoint_publication','marker残留临时文件与原字节pin未被保护','link后unlink前中断可能把partial带入重算manifest；旧verify只比较解析JSON，未比journal中的marker bytes SHA。','临时文件放在被hash目录内；语义相等替代了不可变字节身份。','partial移到generation外并fsync目录；marker限长/canonical/精确journal bytepin，未提交marker另走核实commit。','真实tiny DCP注入发布异常与等价JSON重写拒绝通过；不是断电或SIGKILL证明。','定义完成marker的不可变字节和原子发布边界，外部残留不改变generation内容集合。'),
 ('artifact_inventory','只查repo导致遗漏已有V5 scratch pack','早期库存说没有exact V5 pack，后在scratch发现六个绑定同curation的自然候选。','检索范围未覆盖既有scratch baseline，而candidate/release也需要分别盘点。','按curation清单、六manifest及90输入/42非SQLite输出stat建立库存，正式release仍false。','metadata/stat only；未读payload/旧DB，未新验binary SHA或签发36 gate evidence。','先查完整资产位置与来源，再判断缺失；物理存在、身份匹配与训练放行分别记录。'),
]
md=R/'docs/engineering/INCIDENTS.md';s=md.read_text().replace('150 条近期案例','158 条近期案例',1)
for i,(stage,title,symptom,cause,action,validation,rule) in enumerate(cases,151):
 obj={'id':f'P{i:03d}','stage':stage,'title':title,'symptom':symptom,'root_cause':cause,'action':action,'validation':validation,'reusable_rule':rule,'status':'ACTUAL_CPU_OR_STATIC_SCOPE_AS_STATED; PRODUCTION_DATA_GPU_CAPABILITY_OPEN','evidence':['report/POSTTRAIN_PREPARATION_STATUS_20261210_v51.md','report/metrics/async_k1_failure_lineage_20261210_v51.json']};d['recent'].append(obj)
 s+=f'\n\n### {obj["id"]} · {title}\n\n现象：{symptom}\n\n原因：{cause}\n\n处置：{action}\n\n实测范围：{validation}\n\n复用规则：{rule}\n\n证据：[V51](../../report/POSTTRAIN_PREPARATION_STATUS_20261210_v51.md)、[失败谱系](../../report/metrics/async_k1_failure_lineage_20261210_v51.json)。\n'
note='V51单行审查worker V1只用parse_constant拒NaN/Inf，静态发现1e309浮点溢出漏口；新V2加finite parse_float，实际9项synthetic fixtures通过。真实额外数据只一次3086B pread，optional后缀/default不是漏必填错误；语义覆盖仍review，无全池率/训练release。'
next(x for x in d['recent'] if x['id']=='P105').setdefault('followups',[]).append({'scope':'V51 bounded worker parser and one-row review','observation':note,'evidence':'report/DATA_PREPARATION_ADDENDUM_20261210_v51.md'})
write(p,json.dumps(d,sort_keys=True,ensure_ascii=False,indent=2)+'\n');s+='\n\n### V51 — P105严格JSON与单行审查跟进\n\n'+note+'\n';write(md,s)
p=R/'docs/engineering/PLAYBOOK.md';write(p,p.read_text()+'''\n\n## 2026-12-10 V51：异步完成与持久化事务\n\n- 在实际optimizer更新边界共同观察stage失败；upload完成后才能推进durable head。close/destructor不做collective，监督器负责信号中断后的全rank退出。\n- baseline元数据不能含自身最终manifest hash；DCP加载目标使用固定叶子/严格解码，避免None与嵌套dict改变key树。\n- owner先创建journal、worker后打开；局部installer明确no_dist或独立服务组。ACTIVE历史、RECOVERING当前fence、全worker新epoch ACK与cursor激活分别处理。\n- marker字节SHA必须与journal核对；atomic link的临时文件放在generation外，实际注入link/unlink窗口与回滚字段验证。\n- private lambda或recipe容器不代替真实运行scheduler/optimizer。修fixture必须保持生产检查并验证合法前态。\n- 资产查找覆盖repo和scratch；stat、writer-time SHA、新全量hash、record coverage、语义/rights release各自保留证明范围。\n\n实例与证据见[P151–P158](INCIDENTS.md)。\n''')
print(json.dumps({'status':'V51_REPORTS_UPDATED_NOT_PUBLISHED','recent_incidents':len(d['recent']),'production_training_release':False}))
