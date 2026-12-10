# V62：严格工具参数契约与后训练可达范围

2026-12-10。Main 的两个 SFT 文件完成精确集成，完整复验 **709 PASS / 21 subtests**。本次没有修改 PT、midtrain、RL 运行代码或读取新的真实训练语料。机器指标见 [Main 资格](metrics/posttrain_cpu_qualification_20261210_v62.json)及[候选范围](metrics/posttrain_candidate_boundaries_20261210_v62.json)。

## 已合入的 SFT 修复

`data_contract.py` 的工具参数校验原先使用 Python 默认 JSON 解析器，会接受重复键、NaN/Infinity 和溢出成无穷的浮点文本；`tool_calls` 的 truthiness 回退会把错误的空字符串、False、0、空对象当成合法空调用。现在字符串和对象形式参数均检查 JSON 安全性，重复键和非有限值拒绝；缺省、None、空列表保留既有空调用语义，其他非列表形式返回错误。无效 falsy 值不再与合法空调用共享对话指纹。

合法的缺省 `arguments` 仍使用空对象默认值。新候选首次在既有测试中抛出 KeyError：分支判断用了默认值，实际校验却索引缺失键；已修正为相同默认读取，旧失败保留。没有为通过测试而强制补造真实工具参数。

| 验证 | 结果 | 状态 SHA-256 |
|---|---|---|
| 契约 / packing / ToolACE 定向 | 31 PASS / 11 subtests | `1b2ac643ed4765dc4c1c0045732264edc1f2ee1827231021651b472198b1f361` |
| 隔离完整 SFT/RL | 709 PASS / 21 subtests | `dc0bd93ef1bf2150a963a5ba5cd52a06c81c232fb1416124cbe5d28f59c4427d` |
| 精确两文件应用后 Main 完整 | 709 PASS / 21 subtests | `8c819dd3cd32440c2b88ca30838bd5f747cadb505e5665700c3aa03e85d57adc` |

Main 272 条仓库代码/配置身份固定，外层检查身份和 RSS 见机器指标。Main 树 RSS 峰值 3360575488 B；输入 pins 稳定且无遗留后代。当前 validator SHA 为 `63b365ab770c45ebcedd6693665cd529041fe86b4e6be951885391d276054991`。V60 五组独立 RL controls 保留原始范围，本轮没有重跑，不能写为 V62 fresh controls。

这不等于全池重验。V5 typed tool 计数为 0 是前次快照；本轮未重读 160.85 万条实际语料。V61 的 19 条 mask 匹配也保留其当时源码身份，不改写为新 validator 的实际数据审计。正式混合、使用条件、teacher/语义、去污染和 GPU/能力门禁继续开放。

## 工具调用候选仍需接入来源

隔离 typed-tool 候选 10 项合成检查通过，包含真实 renderer/encode 的 assistant-call 监督与 tool-observation 掩码、并行 ID 配对、非法参数和模型可见 schema。它未安装到 Main，也没有为原始 xLAM/APIGen 宣称真实兼容。测试曾使用 EOS=1 和错误的 tool-result 序列化预期，按固定 EOS=0 和生产格式修正；模型输入中移除了“正在做审核、不执行工具”等预处理过程信息，审核状态只留 metadata。

已有来源适配、模拟 observation 和 call-completion 必须分别记录。缺少结果的调用前缀不能伪造 observation/最终回答后充作完整轨迹。官方卡片中不能证实的调用 ID、并行配对和逐行 teacher 身份仍为 UNKNOWN，来源使用条件未核清前不转为正式训练许可。

## RL 的实际阻塞

Main 的 RL 运行代码保持 C19。新 full-constructor 诊断工具仍在隔离目录：85 项/14 子测试通过，包括正常 production 默认 train/close、显式诊断 stop/summary、CPU 拒绝诊断字段及旧协议版本拒绝。发现并修复候选的超时上限不一致，以及诊断参数误变为所有 production 必填项；诊断三元组现在显式完整提供才启用。扩大测试中的旧 schema fixture、错误相对脚本路径和 fixture 在 patch 前序列化问题均保留。

这些是 CPU 合同与 mock wiring 证据，**没有实际 Config.build、GPU 或生产父 checkpoint 加载**；新候选未进入 Main，production 资源/发布身份仍为空。

更大的可达性阻塞是当前 sampler worker 安装路径硬限 64 MiB，pool 仅 CPU / DP=1。1.5166B 唯一参数的 BF16 权重约 3.03 GB，现有 tiny 资格不能外推。独立分块文件暂存原型未接实际 worker/DCP load/激活/ACK，不算传输修复。下一步需真实可替换或 shadow worker，验证分块失败和 DCP 部分加载失败时旧 actor/head 仍可用，再安排资源交接后的 GPU/规模/吞吐验收。不会用调高 cap 代替这些验证。

PT 最近完整观测仍为 12 月 10 日 12:46 UTC：87.04145%、4K decay，见[半日报告](PRETRAIN_HALF_DAY_REVIEW_20261210T1246.md)。本轮没有新增 PT 观测；下一次完整复核仍为 12 月 11 日 00:46 UTC。
