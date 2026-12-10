# 后训练 shadow DCP 与审核绑定回归 — 2026-12-10 V63

主线完整 CPU 回归 **739 项 / 25 子检查通过**，从隔离同规模回归精确应用9个文件后重新运行；源码279个仓库路径及外层依赖pins稳定，无遗留子进程。见[主线资格](metrics/posttrain_cpu_qualification_20261210_v63.json)与[实际尝试和边界](metrics/posttrain_diagnostic_progress_20261210_v63.json)。V60五组独立controls保留原日期/源码范围，未重跑或混算。

## 实际修复与验证

新增显式 `shadow_cpu_v2` 路径；默认 `tiny_inplace_v1` 的身份和协议保留。真实独立CPU worker通过Pipe接收固定journal/DCP请求，将权重加载到替换模型，核对实际canonical actor SHA，激活新sampler并返回结构化ACK。真实tiny GRPO更新后的新head安装通过；确定截断自有测试DCP负载后，旧actor/实际权重/head/RNG/cursor保持，journal处于fence，无新安装ACK和后续窗口claim。

V5把裸模型参数名用于哈希，遗漏真实owner的 `core.*` 命名空间，导致3项安装用例在baseline即拒绝；修复复用已有canonical-prefix digest。重复ACK重新检查当前张量字节，状态诊断区分实际重算值与缓存SHA。此前方法层7项小模型测试不能覆盖这个真实接口差异。

shadow双向收发、startup与status使用同一单调截止时间下的有界帧；半header/半payload、发送背压、迟到status、连续帧、blocking flags与FD释放均有CPU检查。恢复blocking flags失败关闭端点；已有异常保留主要原因。异常阶段和拒绝码只传有界类型元数据。此协议仅在当前固定Python/Linux POSIX Unix-stream范围验证，不宣称跨平台或任意CPython版本兼容。

失败用例原样保留：V6为8/10，两个故障注入未命中目标；V7为23/27，涉及进程READY/截止时间安排；V8为29/30，最后确认是测试READY/request循环等待。V9仅修正测试握手，独立STATUS用例和随后完整套件通过。没有降低被测0.15/0.2秒RPC超时指标来掩盖失败；进程冷启动等待与I/O测量分开。

## SFT审核与现有资产

160.85万条V5候选及19条真实mask的已记录范围不变；本轮没有全池重读、重新签发当前validator的数据资格或开始SFT。第二轮10条私有LLM初审曾把内容附到错误行，旧统计已撤回；修复后的身份机械检查10条通过，语义判断仍是候选，另一个类型过度解读已被root剔除。新增[标注合同](../tools/semantic_review_contract.py)和12项合成测试，绑定file/record/scope/content hash及精确Unicode引用span；通过只证明身份与引文对应，不能证明推理结论或teacher正确。

xLAM同rev/SHA已在[V47](POSTTRAIN_PREPARATION_STATUS_20261209_v47.md)完成60000条隔离review，并有[V50](DATA_PREPARATION_20261210_v50.md)/[V51](DATA_PREPARATION_ADDENDUM_20261210_v51.md)后续有界诊断。root本次顶层lock检索漏掉legacy attempt路径，重复下载96,116,570B并作1MiB格式probe，新增独特行数为0。历史原文件stat与已公布完整扫描记录一致；只删除新副本，未重读原payload或再转换全量，保留回执并新增本地资产索引。新严格mapper会改变重复名、错误策略、输出结构和行号，不继承旧PASS、不覆盖旧review。

## 未完成门禁与资源

新shadow profile仅单worker CPU、模型状态cap256MiB/双actor逻辑cap512MiB；实际用例是tiny模型，未测满cap、1.52B、GPU/HBM或吞吐。默认旧路径仍64MiB；不能把本次修复称为正式大模型RL可用。full production Trainer构造、真实FSDP2分片传输、genericprovider恢复种子、数据/verifier/use/去污染和最终能力仍OPEN。C27独立722/28仅可选诊断合同/方法回归，未进入Main或执行完整GPU构造。

本轮没有新增PT观测。最新完整PT仍为12月10日12:46UTC：87.0415%，4K decay，九域验证CE改善、无运行告警；含未执行16K/64K的剩余预测约4.97天。下一巡检12月11日00:46UTC，八卡继续留给PT→长阶段→能力/资源交接。正式SFT/RL未开始。
