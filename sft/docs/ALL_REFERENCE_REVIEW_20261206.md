# 科学源完整15类参考审查

仅GPQA/HLE的科学源扫描已完成1599056条/6文件，12条训练记录匹配同一个含图像HLE引用的文本stem（4原candidate/8原review）。旧V3的13类参考PASS不覆盖新增科学源，因此必须再对完整科学输出扫描原13类参考，并保留已授权GPQA/HLE修订题面与canary。

`tools/audit_all_posttrain_benchmarks.py`在独立module实例中组合两个已存在的CanonicalBenchmarkIndex，复用原auditor对闭合source、完整文件SHA/bytes/rows、重复ID、全部消息/reasoning、预算review及3GiB RSS的检查。原13类acquisition逐项核验终态、锁、receipt、固定revision、bytes/SHA、reference-only用途与完整source roster；接受原`decontamination_only`及新`benchmark_reference`两个明确参考枚举，拒绝sft/rl，不回写旧锁。

Parquet只投影题干列，关闭pre_buffer/memory_map，1MiB buffer、逐row-group关闭reader。APPS JSONL存在大于64MiB的物理行；新`stream_jsonl_questions.py`以64K字符块校验完整JSON，只保留顶层题干，忽略测试/solution字符串时不整行/整字段分配。仍有1MiB题干、128MiB总索引、1M引用、64层嵌套、4096字符数字token等预算，原raw16/effective32GiB与3GiB RSS不变。JSONL支持LF/CRLF，未接受部分JSON成功；重复/非文本/缺失题干、坏escape/UTF8/尾部、深度与capture超限均拒绝。

当前[63项专项](../../report/metrics/posttrain_all_reference_audit_cpu_20261206_v4.json)2.92秒通过，独立于308核心SFT/RL项；含18新版science audit、19组合/元数据/投影、26流式JSONL控制，旧17/37/38均为历史或子集不累计。构造超过64MiB的无关字段并把题干放在其后，Python tracemalloc峰值小于8MiB；这不是整worker RSS/GPU吞吐结论。真正全数据完成仍须实际终态。

同时修复预算统计边界：检索先保留exact hits再触顶时，matched和budget计数可以同时增加。原实现只在references为空时增加budget，反例17pass/1fail保留；新控制通过。旧V3零overlay、旧科学源12条canonical且无budget状态，已从闭合overlay独立重算，原budget0不受影响，原回执仍绑定旧源码。

前两次新适配尝试均在预检终止并保留：v1漏接legacy用途枚举，v2整行64MiB上限。v3为独立新attempt，父controller819735、child819736/startticks1172640296，00:24启动并通过全部原始参考预检，已进入真实全池扫描。实时状态在data/posttrain/science-all-benchmarks-20261206-v3.controller.json及其audit_status.json；最终必须读取all_reference_status.json与父PASS，startup receipt不是实时健康或终态。

扫描期间冻结本wrapper、stream helper、原auditor、配置、IO/catalog及相关资格/测试、全部sft/src。输出仅sample IDs/reference hashes及review状态，不公开题面、gold或图像URL。匹配仅声明文本策略，不证明语义/像素/复制来源或pretrain无污染；新curation必须消费所有overlay、隔离canonical题族并独立重审全部实际选中数据，之后才可讨论final pack/GPU准入。

真实预检已通过全部原始参考：00:37观测进程VmHWM1421312000 bytes、VmRSS1396441088 bytes，均低于原3GiB守卫。语料当时仅扫描前缀90000条/6320 review，不能据此报全池污染率或最终计数；见[真实预检与前缀](../../report/metrics/all_reference_real_preflight_progress_20261206_v3.json)。
