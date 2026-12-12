# 后训练分布式边界与可复现 SFT 后端 — 2026-12-12 V67

当前主线完整 CPU 回归 **782 项/32 子检查通过，265.97 秒，294 仓库源码 pins 稳定，无遗留子进程**。见[机器资格](metrics/posttrain_cpu_qualification_20261212_v67.json)与[独立诊断](metrics/posttrain_deep_diagnostics_20261212_v67.json)。正式 SFT/RL、1.52B GPU 与数据质量放行尚未完成。

## 分布式失败传播

实际双 Gloo rank 反例确认：仅 rank0 optimizer.step 抛错时，rank1 仍可返回 UPDATED。新增 optimizer、optimizer 后 hook、scheduler 及 scheduler 后 hook 四处全 rank 错误汇合。五种注入、十个 rank 结果的独立测试通过。失败发生前可能已有参数局部变化，因此整个 Trainer 必须废弃并从完整 checkpoint 新建；没有原地回滚保证。同步 Python 异常的错误汇合不覆盖 CUDA 异步错误、NCCL 通信组损坏或优化器内部挂起。

## 全 padding rank 的指标

SFT 的全局 update 至少含一个真实 pack，仍允许某 rank 全为 padding。原生 TorchTitan 计算 local max loss 时 0/0 得 NaN；全局 CE 与梯度归一化本身并未因此失效。SFT 专用补丁将 local target 为零时的 MAX 输入设为零。实际双 Gloo/DDP、CE、AdamW 方法级测试确认有限 SUM/MAX、更新前梯度与更新后参数匹配串行参考。测试绕过完整 Trainer 构造，不代表 GPU、FSDP 或真实规模资格。

## 后端准备和集成失败

保留活跃 PT 的安装与源码不变，SFT 在独立目录从锁定 commit 的 374 个 Python 源文件准备专用后端，保存最小 patch、锁、逐文件清单和最后写入的 ready 标记。共享文件系统目录 rename 返回 EPERM，新增独占目录复制、逐文件核对并最后发布 ready；第一次 fallback 草稿又错误地在生成 ready 前要求它存在，已保留失败并修复校验顺序。普通非符号链接 pyc 为非输入缓存，额外源码/payload 和符号链接仍拒绝。ready 只是源码准备完成，不是训练放行。

首次 Main 全套 756/29、3 FAIL 已保留：两份 production 测试 fixture 没有声明新的 vendor 首路径；另一个 spawn 子进程因 RL 测试收集时无条件前插 stock 路径而加载旧代码。fixture 改为显式选取实际 vendor；RL 测试默认跟随实际 import spec，Gloo 子进程校验与父进程的 trainer 路径及 SHA。定向三项及最终完整 772 项复验通过。启动器新增从已展开配置的首个 source root 选择后端，父进程与 fresh worker 都在导入前执行；13 项源码准备/加载边界控制先独立通过，再纳入整套回归。

## 数据与下一阶段条件

候选 SFT 1,608,542 条、assistant targets 2,198,454,191、283,664 packs；此前全量机械核算和 19 条真实 train mask 验证保留原有版本范围。不能继承为当前严格格式、内容正确性或正式数据 release。新的 76 条 train 分层语义抽审将复用已绑定的 locator，以新 exact budget 读取指定片段，不重扫全池；抽取工具的12项完整合成边界与最终只读执行器13项合同测试通过。独立新票据已从31个当前stat绑定源文件精确抽取76条，源片段1929365B，各层元数据355627B，私有输出1883157B，任务树RSS最大42102784B；未重hash完整源、未读旧QA/索引/数组。完整messages保留，内容审核和root裁定仍未执行，不能累计为已审76条。来源使用条件、teacher/答案质量、去污染与最终配方仍须分别放行。

OpenR1 实际 acquisition revision 的官方 YAML 证明 data/*.parquet 选 default configuration，撤回初次调研的配置歧义推断。见[实际revision官方README](https://huggingface.co/datasets/open-r1/OpenR1-Math-220k/raw/e4e141ec9dea9f8326f4d347be56105859b2bd68/README.md)。UltraChat 下载 train_sft/test_sft 不等于训练泄漏：治理源码识别 upstream test 并保留到最终 loader 的 split 约束；这不是新的全池实测；[UltraChat实际revision说明](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k/raw/8049631c405ae6576f93f445c6b8166f76f5505a/README.md)与本地治理路径共同限定结论。来源卡和行级证据不能互相替代。

真实 RL Config.build 已进入原生初始化，但 stock CUDA 构建在隐藏 GPU 的 CPU 环境仍选择 CUDA 设备，因此构造停在设备初始化。未通过完整 constructor/provider/更新/DCP 恢复；不修改活跃环境或伪装设备通过。预训练及长上下文能力门禁释放资源后，执行独立后训练 GPU canary、原生恢复、真实权重 ACK 和吞吐验证，再根据合格数据与合格 actor 决定正式 SFT→RL。

元数据seed准备另有读取预算偏差：wrapper的before/after源码pin快照重复读取实际selector元数据，使总读取672945B超过新票据262144B。只涉及元数据，没有源样本/旧QA/索引/数组读取；进程exit0不计预算符合，原私有结果隔离；修正后独立新票据的worker只读224315B、外层不再hash实际asset，实际通过。原违规不追溯授权，76条真实内容仍未抽取。见P214。

仓库发布审计原先一次性capture全部Git blob，在128MiB下OOM；现按OID逐个请求并以64KiB块、256B跨块carry检查，保留尺寸、路径、凭据、framing及子进程退出规则。10项合成协议控制先独立通过并纳入Main782。实际暂存仓库3282个blob/59169230B已在原128MiB限制下审计通过，任务树RSS最大43798528B。隔离环境Git信任配置缺失的两次拒绝保留；使用只信任本工作区的进程临时配置，不改用户全局设置。最终发布tree另行复核，详见P215。

执行器交付曾发生同目录草稿变更：早先13项测试绑定中间SHA，runner/test原字节未能恢复（README精确恢复），不作为可复现资格。最终版本先复制只读并CAS冻结，再重新13项验证通过，真实抽取仅使用此版本。P216记录该交付竞态，禁止继承中间版本结果。
