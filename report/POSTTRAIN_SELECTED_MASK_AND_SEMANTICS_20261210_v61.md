# V61：19 条真实 SFT 样本的 mask 保真与语义诊断

2026-12-10。8K train 的 12 条、32K train 的 7 条真实样本全部通过源记录→渲染/编码→已打包 tokens/targets 的一致性检查。样本来自预先冻结的分层抽样集合，每个正权重来源层取一条，读取前已锁定；这是来源覆盖诊断，不能估计全量错误率。实际指标和源码身份见 [metrics](metrics/posttrain_selected_mask_20261210_v61.json)。

| 范围 | 条数 | adapter 原文 / roster 字节 | 抽样监督 targets | adapter / auditor 树 RSS 峰值 |
|---|---:|---:|---:|---:|
| 8K train | 12 | 130361 / 6175 | 21345 | 46649344 / 103362560 B |
| 32K train | 7 | 311366 / 1336 | 61410 | 46530560 / 103190528 B |

两个实际作业均两阶段退出 0、输入 pins 稳定、每阶段无遗留子进程。逐条结果均为 MATCH_SELECTED_ROW_ONLY，position reset 与跨片段 shift mask 检查为真。审计器另读同一批原文/roster，并读取选定 pack 的数组区间；tokenizer 每作业 hash 一遍、库加载一遍。整数组 SHA 继承 V56，未重新遍历。当前生产 packing/data_contract 源码固定在 V60 身份；历史 pack manifest 的代码 SHA 与当前源码不同，本次只证明这 19 条的语义一致性，不扩展为全量代码等价。

## 实际故障及修复

- 辅助函数测试没有覆盖真实执行接线：发现未定义 observer 路径变量、缺少实际内存 admission、原始配置 16 GiB 与 root 保留量后 17 GiB 的比较混淆。修复加载并验证原始 guard/config，启动前及运行中检查 raw≥17 GiB/effective≥32 GiB，保留原始缓存信用计算，禁止抬高继承 hard limit。
- 首次执行在原文读取前拒绝：known-descendants 集合误含 controller 自身 PID。修复为空集合，真实 observer 纳入联合 fixture；controller 永不进入自有子进程清理集合。
- 首个 8K 作业 adapter 成功，auditor 报 E_SELECTION_MANIFEST_PATH：主入口先用首条 SHA 与 None 比较，再初始化 manifest。修复从已验证计划建立基准，首条与后续跨 manifest 仍拒绝。该旧作业实际读字节没有完整计量回执，保留 UNKNOWN，不用新成功作业反填。
- 保留的合成失败还包括 fixture 缺少 import、失效源码 pin、虚构的 raw/effective/credit 数值不一致、数组区间全局上限与实际几何混淆、dataclass 动态模块未注册。修订版原有 14 个保真测试与 3 个 main 回归共 17 通过；executor 的 17 项测试包括真实 guard/observer 与两阶段 argv。

真实输入和历史 manifest 未为通过测试而修改。源码快照见 [ops](../ops/posttrain_snapshots/20261210_mask_v61/README.md)；快照保留字节，未作为可直接安装执行的工具发布。原始作业票据、样本 ID/定位、原文和私有审核投影不进 Git。

## 语义诊断的证据边界

另一个受限作业读取 441727 B 原文，生成 418673 B 的私有 19 条审核包。Luna 完成初步内容标注；root 独立复查了部分发现，尚未逐条复核全部回答及 reasoning trace，不把这些标注当 teacher truth、人类标签、总体准确率或训练放行。

已确认单选题存在多个正确选项，以及数学证明的中间因式分解符号错误。也纠正了审核器误报：变量名 device 不代表其类型是 VkDevice，实际函数签名声明 VkPhysicalDevice；类型要求已与 [Vulkan 官方文档](https://docs.vulkan.org/refpages/latest/refpages/source/vkGetPhysicalDeviceSurfaceFormatsKHR.html)核对。另有“仅将答案放进框内”被错误解释成“不允许框外说明”、正确余子式被错误标错的情况。原标注保留，root 裁定另存，剩余疑点保持待核实。

两名审核子进程首次输出整批内容被工具截断；均在明确追加预算后第二次读取同一固定审核包，各累计 837346 B，并持久化限定投影后分块查看。流程经验是先写私有有界投影、输出小型清单，再按内容预算查看；不能靠工具自动截断控制读取。所有数据内容作为不可信输入处理，未执行其中代码、工具调用或 URL。

## 当前训练与下一步

Main 的正式 SFT/RL 代码未变，当前资格仍为 [V60](POSTTRAIN_FRAMEWORK_QUALIFICATION_20261210_v60.md) 的 704 项/21 子测试与五组独立 CPU controls。新 GPU full-constructor harness 仅为隔离 C20 候选，未测试或集成；当前 production release/resource pins 为空，保持 BLOCKED。CPU method-shell 证据不能替代 Config.build/FSDP2 正常入口、1.52B GPU、吞吐或能力验收。

本次没有新增 PT 观测。最近完整复核仍为 12:46 UTC、87.04145%、4K decay，状态见 [半日报告](PRETRAIN_HALF_DAY_REVIEW_20261210T1246.md)。下一次完整复核 12 月 11 日 00:46 UTC；八卡继续保留给 PT→16K→64K→能力/资源交接。

SFT 六类 release 仍待完成：质量与使用条件、语义/teacher、去污染、正式混合/长短 replay 及 GPU/能力等门禁按各自范围验收。19 条 mask 匹配与全量机械账目均不代替它们。32K 中文覆盖不足、typed tool 候选独立治理、RL actor 难度校准和正式 verifier 仍需推进。
