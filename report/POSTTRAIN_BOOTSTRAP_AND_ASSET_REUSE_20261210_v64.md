# 后训练临时模型生命周期与资产复用 — 2026-12-10 V64

当前Main完整CPU回归 **755项/29子检查通过**；隔离同规模通过后只应用4个文件再复验。282仓库源码pins及外层依赖稳定，无遗留子进程。见[机器资格](metrics/posttrain_cpu_qualification_20261210_v64.json)与[诊断边界](metrics/posttrain_bootstrap_asset_diagnostics_20261210_v64.json)。正式SFT/RL、1.52B/GPU、完整TorchTitan Trainer构造和数据/能力放行未完成。

## 临时模型引用

V63后续源码审查确认：工厂原模型保留在worker长寿命服务函数的局部变量中，`NativeRolloutWorker`同时持有deepcopy；shadow安装再分配replacement时，可能保留第三份模型。修复将工厂构造/验证/复制收进短函数，返回前释放临时原模型，READY哈希由worker自有模型计算。默认协议/身份保留。

真实tiny factory/worker/sampler的弱引用用例确认：服务边界前原模型及参数对象已不可达，sampler引用worker自有模型。既有真实spawned GRPO/DCP/ACK、故障保旧head、恢复和IPC检查随完整套件重跑通过。这证明引用生命周期修复，不是全尺寸RSS/HBM节省量或吞吐实测；启动复制的瞬时峰值、allocator缓存和后续大模型峰值仍须测量。

## 资产与质量审核

新增[纯元数据资产规划合同](../tools/posttrain_asset_reuse.py)：按repo/revision/file归并别名；冲突转review，只有调用方已独立验证的历史回执和稳定当前stat匹配才建议继承身份。15项合成测试通过。工具不自行验证签名、不hash payload、不下载/删除/签发训练资格，尚未接自动下载器。实际旧xLAM复用与新重复副本清理维持V63记录，不重复扫描。

额外3条32K私有QA没有产出有效标签：两次流程分别因精确quote未匹配、交互控制token误入review JSON失败，aggregate未提交；源字段stratum映射未经批准也保持UNBOUND。当前在准备无交互、离线proposal→精确span→合同验证→write-once bundle流程。不能把已读文件、临时判断或校验器通过计成语义truth。原V2错位标签仍作废；V3的10条机械绑定及19条真实mask保留各自旧范围。数据质量与release仍开放。

## GPU后续方案

新增[1.5166B八卡资格设计](../rl/docs/GPU_HANDOFF_DESIGN_20261210.md)及[公式表](metrics/rl_gpu_capacity_design_20261210_v1.json)。4actor+4rollout只作为首先验证的独立资源profile；同步lag0阶段有闲置，不是已选生产吞吐最优点。8卡分时/engine sleep-wake、GPUworker、FSDP2分片读取、实际张量ACK、precision parity、故障恢复和异步staleness均需独立实测。KV表是指定缓存假设下的逻辑量，不是HBM下界或峰值。

PT无新观测，最新仍12月10日12:46UTC的87.0415%/4K decay；下一完整检查12月11日00:46UTC。八卡保持PT→16K→64K→能力/资源交接，正式RL还须合格SFT actor与数据/verifier。V60独立controls未重跑；V63739/25为历史源码资格，本轮新增16项与整套755复验不混计。
