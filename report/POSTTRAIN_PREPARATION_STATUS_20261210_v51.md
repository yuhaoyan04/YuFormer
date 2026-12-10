# 后训练准备状态：2026-12-10 v51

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
