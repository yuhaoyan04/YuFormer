# ToolACE 严格解析与跨块来源行哈希修复

修复已在当前主代码完成，完整 SFT/RL 回归实际 **484 passed、14 subtests，85.93 秒**。修复只涉及研究源解析器和测试，不改变 PT 执行闭包、模型或原 V5 数据。

旧 `iter_json_array` 在 JSON 对象跨读取块时，会压缩 buffer 并把 `pos` 归零，却保留旧 `start`。随后提取 `buffer[start:end]` 得到截短的来源字节，虽然对象已正确解析，`source_record_sha256` 仍可能错误。新的实现同步重置行起点。新增反例覆盖首行与后续行、反复压缩、UTF-8、嵌套结构、字符串里的括号及精确原字节 SHA。

一次完整 **37,154,735-byte** 源流同时供冻结旧生产解析器、新解析器和独立 byte framer 使用，未重读旧 review JSONL。实际 11,300 行结果：

| 对账 | 实际结果 |
|---|---:|
| 旧生产实现对原始完整行字节的 SHA 不一致 | 565（5%） |
| 修复实现对独立 byte framer 的 SHA 不一致 | 0 |
| 旧/新解析对象的 canonical JSON 不一致 | 0 |

源完整 SHA、字节数、行数及前后 dev/inode/mode/nlink/size/mtime/ctime 均通过。tee 的 UTF-8 缓冲高水位 98,304 bytes，framer 队列计账高水位 3,040 bytes；它们不是进程 RSS。该运行采样 controller+child RSS 约 37.34 MiB。CLI child 实际 rc0；controller 记录 rc0 且进程退出，但代理未保存工具 transport 的 outer exit-code 字段，不能补称已捕获 outer0。该缺口不通过重读原源来掩盖。[原始审计证据](../../report/metrics/toolace_row_digest_onepass_20261209_v1.json)与[执行记录](../../report/metrics/toolace_row_digest_raw_execution_20261209_v1.json)分别保留。

同时收紧资产解析：拒绝任意层重复 key、NaN/Infinity、指数溢出得到的非有限 float，以及非法 UTF-8。资产异常不继承 `ValueError`，避免被普通行适配分支吞成 review。严格解析的单位控制包含有限 `1e30` 保持可用；未声称任意精度 JSON Schema 真值资格。

最初的严格解析候选实际 14 通过、1 失败，新增精确行哈希反例暴露了原 buffer 缺陷；原失败保留。修复候选 16 项随后通过，这些与新完整 484 套件重叠。独立审计器另有 11 项合成控制，包括实际发布、重复输出拒绝、失败 partial 保留及 CLI 确实调用审计入口，不把只编译当作执行。

**旧 11,300 条 ToolACE review 及其 shadow identity index 尚未重建。** 565 个来源行哈希变化可能改变依赖该哈希的 ID，因此不能将旧 v2 产物重标为已修正。它们保留为历史隔离证据，后续另建 corrected review 和派生索引并独立对账。本次没有把 ToolACE 加入正式训练，也不提供工具执行、答案真值、语义质量或污染清除证明。

## 18:34 UTC 状态补充：派生身份重建已完成

新 v3 review 11,300 行，565 个 sample_id 与 metadata.source_record_sha256 改变，其余投影字段差异为 0。新 JSONL SHA-256 `e6b8a23b99ca94015fba8a32dff9203d01c313989261ca7b5b82e3886f53ee15`，新 index `79cbdc0bc267b069c2d53337b7ab2efa32afaa2534d51edd5ff42933f1a699a3`。actual controller/converter/tool outer 均 0；source pins/stat 前后一致。

[当前显式 selector](../../report/metrics/toolace_current_review_selector_20261209_v3.json) 选择新 review/index；[投影比较](../../report/metrics/toolace_identity_comparison_20261209_v3.json) 与 [执行补充](../../report/metrics/toolace_corrected_identity_result_20261209_v3.json) 保留旧 receipt，不读或修改旧 combined DB。旧一次 raw 审计的 tool outer 字段仍 UNKNOWN，不能用本次 outer 0 回填。此修复只建立来源身份一致性，semantic/execution/contamination/release 仍 OPEN。
