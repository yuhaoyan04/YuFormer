# 后训练数据、工具上下文与严格回归（V68）

当前 Main 完整 CPU 回归 **832 项、32 子检查通过，289.31 秒，304 仓库源码 pins 稳定，无遗留子进程**。见[完整资格](metrics/posttrain_cpu_qualification_20261212_v68.json)与[诊断汇总](metrics/posttrain_deep_diagnostics_20261212_v68.json)。正式 SFT/RL、真实 1.52B/GPU 与数据质量 release 仍未放行。此前 828/32 和 829/32 各自通过，但后续发现边界问题并修改了 helper，保留为历史资格。

## 工具定义确实进入模型输入

独立合成反例经过真实 ToolACE adapter 和默认 `build_packs`：对话中的调用进入训练输入，metadata 中补充的函数定义却没有进入。source 的原 system 文本一直保留；不能推断所有 ToolACE 都缺少定义，真实影响比例未知，现有自然 V5 typed-tool pool 为零。

默认打包器现调用[版本化 normalizer](../sft/src/yuformer_sft/tool_context.py)，[generation](../sft/src/yuformer_sft/generation.py)使用同一入口。定义追加到 system 上下文且不计 loss；非空定义即使已规范化也绑定 recipe，确有消息变化时才作废旧 token/target 计数，普通记录保留原有一致性拒绝。配方 SHA 来自 canonical spec，实际实现由运行源码 SHA 另行绑定。

真实边界负例还检出返回 recipe 字典共享引用、metadata 描述携带聊天控制 token，以及 falsey 非列表 `tool_calls` 被当作空调用。现分别返回独立字典、采用 Recipe V4 的四字符 HTML-safe JSON 转义，并严格限定 list 或 null。转义后 JSON 仍能还原原定义，七个冻结控制 token 不会成为定义内容中的边界。原 tokenizer、特殊 token 和 Jinja 不变。独立 adapter/packer/generation 19 项、字典隔离 1 项和最终控制/类型 3 项通过，回归已纳入上述整套。

支持范围限于 typed function 的 primitive 参数、required 与无额外 key 检查；复杂嵌套、union 等拒绝待审，不能称完整 JSON Schema 支持。新增工具候选须先用同一入口规范化，再计长、审核及物化新 cache；已有候选包不得凭文件存在而继承新配方资格。

## 完整消息盲审与误报校准

新版[盲包 renderer](../tools/semantic_blind_renderer.py)保留 reasoning、工具和未知字段，隐去来源身份。初次联合测试暴露 canonical object 与文件末尾 LF 的哈希差异；修复后独立 14 项通过，76 个选中实际包完成机械渲染。这不构成内容质量结论。

[审阅契约](../tools/semantic_blind_review_contract.py)每次重新核算完整 messages 和实际包格式哈希，绑定外部 case/projection/messages pins；旧候选曾接受 stale-context，后续又检出 bool/int case-number 别名，均以独立反例修复并通过 14 项检查。旧 role/content 契约保留其历史版本，不能替代新版完整消息接口。

实际选中包中，14 条已由审阅者和 root 完整阅读、校验引用；root 暂记 8 correct、3 incorrect、3 unverifiable。首批标签一致 7/12，第二批 2/2。选样偏向可完整审阅的较短包，root 也不是专家 gold；这些数字不是总体错误率或准确率。所有原文、身份、引用及私有控制证据均不公开，未自动改写、删除或放行数据。

[多轴 rubric](../docs/engineering/SEMANTIC_REVIEW_RUBRIC.md)分别检查 FINAL、REASONING、INSTRUCTION、DOMAIN_BOUNDARY、FACTUAL_GROUNDING：虚构续写允许补情节；示例编辑中“未提供”不直接等于“虚假”；固定规模题不能随意泛化；边界约定不明时保留 review；最终答案正确也要检查被监督的推理断言。

## 数据、长阶段与剩余门禁

沿用既有机械盘点：SFT 1,608,542 候选、2,198,454,191 assistant targets、283,664 packs；RL train/validation/test 候选分别 17,571/132/208。这三个 RL 数字是各 split 的记录数，非 rollout groups/packs。本轮没有重复下载或全池扫描。review、quarantine、teacher target、history supervision、split contamination、use rights 六类证据及正式混合仍 OPEN。

长阶段 RNG 诊断新增[纯标准库 descriptor parser 与可重放实验](../ops/posttrain_snapshots/20261212_rng_descriptor_v68/README.md)：已知本地合成格式从 12 项中的 9 OK/3 ERROR，修复为首 legacy header 仅允许精确 magic 常数例外，追加分配前长度和危险 GLOBAL 负例后 15 项通过，128 MiB 限额下峰值约 21.7 MB。其余整数、大小和类型约束不放宽；没有框架导入、`torch.load` 或按声明尺寸分配 tensor。四份 fixture 共 94,277 bytes，未捕获真实训练 RNG、checkpoint 或 GPU。此资格不证明实际 RNG engine 可恢复；P201 的实际阶段/attempt/full-native 检查仍 OPEN。

完整 Trainer 在 CPU 隔离环境仍停于 stock CUDA 设备选择，不能把方法级回归当完整构造成功。八卡继续保留给冻结的 4K→16K→64K 及能力/资源交接；本轮没有新 PT poll，最近完整复核仍为 Dec12 12:48，下一次 Dec13 00:46 UTC。

下一阶段依次补齐保留数据的六类证据与配方，确认 C0/native checkpoint 映射，资源交接后完成单卡、双 rank、八卡数值/内存/吞吐/恢复 canary，再进行 SFT 与真实 actor/verifier 小规模学习 pilot。strict-lag0 正确性不等于高效异步 rollout；分页 KV、连续批处理、非零 lag 和能力增益仍需各自实测。
