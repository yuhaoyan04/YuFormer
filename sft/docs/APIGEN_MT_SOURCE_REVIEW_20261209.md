# APIGen-MT：已下载资产与训练准入边界

2026-12-09，本地完整下载 Salesforce/APIGen-MT-5k 的 `apigen-mt_5k.json`，固定 revision `abc4a517d67c541f85f6470cbd8fd3186b36830e`。实际文件 127,761,256 bytes，SHA-256 `5225b54198c1d4d2ae9ff14ddd98341751677138efe64ded10dcb770276b5841`，与上游 LFS 身份一致。下载与结构扫描各保存独立实际退出码、来源 pin、日志和资源回执；所有新数据仍为隔离 review，未替换 V5。

严格 UTF-8/JSON 完整结构扫描实际观察 5,000 条、92,311 条消息，包含 21,955 个 function_call 和同数 observation。4,977 条同时出现调用和观测；全部调用/观测没有显式 ID。计数相等不证明配对正确，更不证明真实 API 执行。后续适配只允许对明确相邻且无冲突的调用和结果派生 ID，必须保留派生规则，不能冒称上游 ID。

调用参数中 16,929 个已经是对象，5,026 个不是对象；378 个调用名未匹配该行工具定义。两者是待诊断形态，不能直接算答案错误率：需要检查二次 JSON 编码、伪动作、错误恢复及上下文。5,000 条工具字段均为可解析的 JSON 字符串数组，共三种序列化指纹；system 共两种指纹，零未知消息角色。

当前 packer 只编码 `messages`。工具 schema 只放 metadata 会使模型看不到 API 定义，后续适配必须把定义确定地放入模型可见的 system 上下文，同时保存结构化 schema 与序列化哈希，冻结 chat template/tokenizer。system/user/tool observation 不作为目标，assistant 调用和回答才是目标。当前 packer 会监督所有 assistant 轮，因此错误调用保留为上下文时，metadata 中的“不要学习”标记没有实际作用；训练前必须整条隔离，或先实现并验证真正的逐轮目标 mask。

本地 JSON Schema 验证必须限制为已支持的关键字和本地引用；不解析远程 `$ref`、不加载插件、不执行样本工具。schema 通过只证明参数形态，不能证明参数取值、任务完成或 teacher 答案正确。

[上游数据卡](https://huggingface.co/datasets/Salesforce/APIGen-MT-5k)标示 CC-BY-NC-4.0，另有关于 GPT-4 及竞争用途的声明；来源使用条件仍需单独核实，不能仅凭许可标签宣布准入。Retail/Airline 与 τ-bench 的关联要求额外去污染审查，不能把 τ-bench 自动当独立 heldout。实际仅两类 domain，不能构造三个非空且 domain 完全隔离的 split，随机拆行不能弥补这个限制。

结构扫描已知本地 payload 读取 127,761,256 bytes，加此前明确的 64-byte prefix probe，共 127,761,320 bytes。后续完整归一诊断需要另立读取预算并同时生成 byte-span 索引，以便定向复核；此文不把待执行流程记作完成。原 prefix probe 对整份 stat（含 atime）的相等判断为 false，后续 dev/inode/size/mtime/ctime/mode/nlink 对账一致；原 false 回执保留，不据此声称文件损坏。

机器证据随最新[后训练报告](https://github.com/yuhaoyan04/YuFormer/blob/018d19ddd64cd200913f1fe2684526b237e473c2/report/POSTTRAIN_PREPARATION_STATUS_20261209_v42.md)发布。结构、语义质量、来源使用、去污染、监督策略及最终配方分别验收。
