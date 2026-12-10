# V59：真实分层抽样与有界审核

在冻结的 **1,608,542 条** SFT hash-only 抽样框上完成 147 条分层选择与定位。实际读 **1,028,122,232 B**，预算 **1,068,595,268 B**；六个 frame 完整 SHA/顺序/人口计数核对，15 个 pointer shard 完整核对，另一个 shard 保留 inherited/unread 身份。最大采样树 RSS **41,967,616 B**，源码稳定、无后代。

| scope | 人口 N | 选择数 | freshly verified pointer shards |
|---|---:|---:|---:|
| 8K train | 1,545,056 | 48 | 10；另 1 个未读 |
| 8K validation | 4,810 | 24 | 1 |
| 8K test | 4,811 | 24 | 1 |
| 32K train | 52,580 | 28 | 1 |
| 32K validation | 641 | 12 | 1 |
| 32K test | 644 | 11 | 1 |

seed 在 frame 冻结后、选择前声明；每来源 stratum 取最低 HMAC priority，人口 N 来自独立冻结的 curation 输出 metadata。ID 与 locator 不在选择后改写。此次只读 frame、catalog、pointer 和小回执，未读原始回答、roster、训练数组、tokenizer 或 SQLite/index。[实际核验](metrics/posttrain_pilot147_20261210_v59.json)。

## 内存失败与修复

V2 首次实跑失败，旧日志只有 `E_INTERNAL`，原异常类型与已读字节未知，未补造。静态排查发现定位器用 Python set 累积全 scope 行号；独立合成诊断在相同 128 MiB AS 下于第 1,258,290 个插入后触发 MemoryError。该合成复现不冒充原失败的异常证据。

V3 改为有上限的 dense bitmap，保留跨所读 shard 的重复行号拒绝；160 万 ordinal 压力测试只需 200,000 B 位图，并覆盖 duplicate/range/cap。新增安全错误记录包含阶段、异常类型和实际累计预算。V3 的 13 项 producer 联合/负例/压力测试及上述实际 147 抽样均通过；未提高 128 MiB guard。旧失败回执保留。

## 掩码审核链路

真实合成 fixture 在 producer 执行前创建自洽 source JSONL、pack、roster、index/binder；随后真实 producer→selector→指定 subset adapter→V3 mask auditor 的三项测试通过。测试没有改 selector 输出的 ID 或 locator。19 条实际训练样本已按最低冻结 priority 预声明：8K 的 12 个来源各一条、32K 的 7 个来源各一条，首遍 source 范围总计 441,727 B、roster 7,511 B。**这些实际 payload/mask 读取尚未执行。**

有界读取保护器九项测试通过，限定 exact subset、路径与 stat、范围、tokenizer 与历史 pack SHA、资源及 argv；禁止整源/整数组重 hash、目录扫描、DB/index 与 GPU。审查中修复了语义字符串误作整数、返回全 scope 而非 subset 数量，以及 fake stat 与 expected pin 共享字典的问题；拒绝语义没有放宽。

身份字段另有重要区分：selector 的 `sample_id_sha256` 是原始 canonical 64-hex sample ID；V3 审核器同名字段是这个文本的 SHA-256。adapter 分别记录两种语义，保持原 ID，并单独计算审核键。fixture 曾出现递归 monkeypatch、producer plan/selector plan 混淆和误读 worker 返回字段，均在合成联合测试中修复，旧失败保留。

## 放行边界

语义标签仍为 **0**，正式 release 未签。后续必须对实际 source→render→token→pack/target/mask 做核对，并单独审核指令、语言、数学/代码答案、来源使用条件、teacher 与去污染。完整来源/roster 与数组机械审核仍分别见[V54](POSTTRAIN_SELECTED_SCOPE_AUDIT_20261210_v54.md)、[V56](POSTTRAIN_PACK_ACCOUNTING_20261210_v56.md)。32K 中文自然候选仅 451/53,865，正式混合仍需语言/领域 floor 和短 replay；V5 pool 的 typed tool calls 为 0，工具专项候选尚未并入正式配方。

源码快照和资格范围见[审核指标](metrics/posttrain_data_audit_20261210_v59.json)。快照用于来源审查，尚不是独立可安装的发布包；147 条定位信息与实际私有样本未上传 Git。上述证据均不能推导 population-wide answer correctness、GPU 资格或 SFT/RL 能力提升。
