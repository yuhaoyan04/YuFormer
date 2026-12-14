# SFT/RL数据与框架准备

当前结果见[V74](https://github.com/yuhaoyan04/YuFormer/blob/018d19ddd64cd200913f1fe2684526b237e473c2/report/POSTTRAIN_SOURCE_LINEAGE_20261213_v74.md)：Main984/56，真实重建/质量release/GPU/能力仍OPEN。以下来源、处理进度和实施叙述保留原日期范围，不表示旧任务仍在运行；当前任务状态以[维护入口](https://github.com/yuhaoyan04/YuFormer/blob/018d19ddd64cd200913f1fe2684526b237e473c2/report/POSTTRAIN_PREPARATION_STATUS_20261204.md)为准。

当前正式1.5166B八卡pretrain持续运行。后训练仅使用限资源CPU/I/O；所有GPU入口等待真实4K WSD→16K→64K完整训练及能力链PASS和资源交接。正式SFT/RL均未启动。本文保留实施契约，最新计数/时间见[动态状态](https://github.com/yuhaoyan04/YuFormer/blob/018d19ddd64cd200913f1fe2684526b237e473c2/report/POSTTRAIN_PREPARATION_STATUS_20261204.md)，失败及根因见[案例库](../../docs/engineering/INCIDENTS.md)。历史逐小时交接由Git及原回执保留。

## 来源、获取与许可

原扩展流程250个唯一资产及新增科学源2资产已验证，当前252/252 repo/revision/file覆盖，HF官方OAuth账号Yuhao04已获目标Infinity权限；原401/INCOMPLETE不回写，新attempt补齐缺片。Infinity 0625/Core/Gen分别保留source_id和CC-BY-SA-4.0 cohort，不累加不同导出视图当独立样本。SmolTalk仅取README明确Apache覆盖的四个新子集；COIG未知统一许可保留review，LongAlign等许可未确认的来源不直接准入。

新OpenScienceReasoning-2另作候选获取，固定revision和CC-BY-4.0归属，15.71GB单parquet及README，完整字节已验证，47项source控制及真实前8行校准通过，整源1600812行限资源CPU处理进行中；它使扩展资产清单增加，不意味着整源质量、全局混合或训练release已完成。具体边界见[科学源审查](SCIENCE_SOURCE_REVIEW_20261205.md)。

下载器绑定revision、文件列表、字节数、LFS SHA256或Git blob SHA；Range恢复及最终完整hash通过才发布正式文件与receipt。最多两连接、每连接8MiB/s；授权不跨源重定向转发，凭据不写URL、receipt或Git。下载完成只是字节身份，不是质量/训练release。

## 统一schema与保留证据

[源schema](../schemas/posttrain.schema.json)与[治理后schema](../schemas/posttrain_curated.schema.json)分别绑定原始和curated契约。记录包含稳定ID、来源/revision/license、split、完整messages及metadata中的源文件/行/资产SHA、规范任务/提示组、任务/语言/长度、upstream metadata和三态判定。

reasoning_content与最终content分开；工具调用/回复保留ID和合法状态机。SFT保留完整对话，RL只输出prompt，答案/隐藏测试保留grader侧。数学和代码空白不重写，规范化只作用于比较键。分类目前来自来源/规则，zh/en_or_other及字符band不是学得的质量分数或精确语言token比例。

OpenR1完整/正确性数组必须绑定实际选中的generation；上游判对仍标NOT_LOCALLY_VERIFIED。OpenThoughts四段标记、Infinity独立system和用途字段按已测试适配器转换；歧义/未知格式review。sole-length短提示保留review，NUL/控制token、空监督等保持严格。超32K不静默截断，保留review及源行。

代码奖励源保留所有prompt重复变体及完整file/revision/row、reward asset SHA和判定。TACO raw事件25443与SQLite唯一24835分开对账，440组按规则隔离；stdio tests和MBPP assertions/setup分别定义有效契约，reference solution不误当测试定义。跨源canonical题族冲突也先review。详见P038和[奖励变体](../../rl/docs/CODE_REWARD_VARIANTS_20261205.md)。

## 全局治理与关系组件

扩展global池输入5767685条源内保留记录，经跨源exact去重得到5054602条；加重建TACO/APPS/MBPP后实际curation输入5084901。V3全量筛选及独立契约审计完成，选中1558716条；SFT训练1529958、RL训练19150。13类声明基准、规范题目/teacher消息、RL任务保留与完整源reward族复核已执行；全部19519条RL另查原93个受影响ID/blocked族，0残留。

这只关闭P035/P038对新V3候选契约的具体问题。旧V1/V2及旧pack未获准入，更广语义/正确性/内容质量仍待审查。不能把规范题目或声明基准匹配PASS称为无改写污染证明。

全V3词面图48310条review边，1440跨split、470跨branch。独立组件扫描91922成员review，336组件跨split、421跨SFT/RL；未标记补集SFT train1440250、RL train17583也没有训练资格。LSH只检索、完整shingle Jaccard只判断词面，数字/Unicode兼容归一化可能改变题意；热门桶/预算未覆盖成员一并保留unresolved。见[组件审查](COMPONENT_REVIEW_20261205.md)。后续必须物化明确审查决策、新候选重审和重新pack，不自动删题/移动heldout。

## 监督token与课程

真实全池盘点已与curation和独立审计逐文件/聚合对账。8K训练1490432条、1262794705个assistant目标，中文标签记录目标份额6.82%、显式reasoning记录34.01%；32K训练39526条、487412175个目标，相应0.97%/98.35%。这按记录标签汇总全部目标，不等于精确中文/thinking token比例。来源行数、序列token、assistant loss目标分别记账。

最终source/task/language/length配方、32K短样本replay和pilot预算尚未冻结；不能因候选规模大就自动全部训练。先按质量和监督目标构造pilot，再依据base/SFT能力与语言/长度回归裁定。最终pack另行全量重编码及独立审计，旧pack占用率不能继承为新候选PASS。

## 训练与恢复实现

规范packing按完整对话，assistant reasoning/final/tool-call/结束边界参与监督，system/user/tool为IGNORE_INDEX；tool JSON与tokenizer Jinja逐字节对齐。正式65536词表和chat模板保持冻结，不在运行中修改。显式一次causal shift、segment block-causal、每对话position reset、跨microbatch/rank按有效assistant目标归一化，拒绝静默截断或跨对话attention。

TorchTitan候选adapter包含独立model/loader/trainer/validator/config，原生参数名和tied embedding保持。真实双CPU rank Gloo/DDP目标及同步DCP恢复通过，下一次更新参数差0；这不覆盖GPU/FSDP/NCCL或GPU异步保存/SIGKILL。历史tiny20更新为机制/拟合，不是公开heldout能力。

候选入口`scripts/launch_torchtitan_sft.py --config ... --preflight-only`只做门禁；实际base权重、tokenizer、pack、source/config完整身份必须锁定。GPU packed Flex反向/编译、八卡梯度与吞吐、实际native恢复、长短能力回归均待资源释放后资格。框架来源见[SOURCE_PROVENANCE.md](SOURCE_PROVENANCE.md)，RL当前CPU闭环及GPU阻塞见[工业方案](../../rl/docs/INDUSTRIAL_PLAN_20261204.md)。

## 资源与运维

新worker原准入为raw≥16GiB/effective≥32GiB，clean inactive信用最多1/4且上限16GiB，排除active/shmem/dirty/writeback/OOM。限nice15/CUDA隐藏及独立RSS；source worker上限8GiB，当前串并行任务按实际空闲调度，不套用早期四路计划。活跃source/config/输入SHA冻结，失败保留并用新attempt重做，不继承部分旧产物。

仅对已完成、writer退出、无fd/maps且非保护inode的自有posttrain文件逐文件fsync+DONTNEED，保留stat、fincore和失败证据；不清pretrain mmap或系统drop_caches。原始语料、SQLite、token产物、权重和重型日志留在外部data目录；Git只保存代码、冻结清单、轻量回执和报告。
