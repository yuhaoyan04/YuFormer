# V57：可定位的全量抽样框与来源/用途候选

Main运行时仍为[V55](POSTTRAIN_FRAMEWORK_QUALIFICATION_20261210_v55.md)的680项/21子检查与独立CPU控制；[V56](POSTTRAIN_PACK_ACCOUNTING_20261210_v56.md)数组全量机械检查不重跑。本轮未启动正式SFT/RL或GPU训练。

## 实际构建

新hash-only抽样框覆盖六scope、1,608,542 records。worker读取既有408,838,144B family index的一次逻辑prompt投影与六份roster共125,107,652B；不读source payload、训练arrays或旧DB。索引物理SHA沿用已绑定的前次审核证据，并做前后stat；本轮新增逻辑投影digest，不声称单次物理磁盘扫描或重新hash整个索引。

| Scope | records | frame bytes | pointer bytes | pointer shards |
|---|---:|---:|---:|---:|
| 8k/train | 1,545,056 | 314,517,524 | 711,559,284 | 11 |
| 8k/validation | 4,810 | 1,006,470 | 2,194,599 | 1 |
| 8k/test | 4,811 | 977,775 | 2,166,272 | 1 |
| 32k/train | 52,580 | 11,057,539 | 24,134,899 | 1 |
| 32k/validation | 641 | 141,059 | 292,696 | 1 |
| 32k/test | 644 | 137,806 | 290,181 | 1 |

共36个输出文件、1,068,596,194B；controller墙钟100.44秒，采样进程树RSS最大128,438,272B/995点，不是连续峰值。controller/worker/外层均0，源码/输入stat稳定，无后代。新frame实际规模容量已测；frame与pointer内容的SHA由producer写入时流式产生，root只核小回执与输出stat，不进行第二次大文件hash。见[抽样框回执](metrics/posttrain_hash_frame_20261210_v57.json)。

frame采用实际SFT sample ID的SHA，不能把prompt-family digest当sample ID。新pointer ledger保留源文件ID、原行offset/length、pack/sample位置、roster行位置，source-file catalog补文件路径/SHA与来源身份。候选asset集合只说明scope/source可用集合，逐row资产仍须选中payload核对；teacher仍unknown。当前semantic labels=0，尚未执行合格pilot选样或答案审核。

## 来源与用途聚合绑定

metadata bridge的8项fixtures及真实198,279B元数据派生执行通过，输出610,206B。独立核对六scope候选manifest的序列化字节/SHA、78个source asset哈希、328条asset/use/scope汇总、24份数组回执，records总计1,608,542。候选文档加入source_asset_sha256s、complete标记和training_uses，保留原始packed manifest不变。见[来源候选回执](metrics/posttrain_source_use_20261210_v57.json)。

这是已审计来源集合、用途与数组身份的聚合候选，不是逐record到pack的独立归因、许可清权、teacher真值或语义正确性。blocker registry未重建；即使外部gate引用结构匹配，仍须生产verify_sft_release读取并核验实际证据。六类release未签发，正式后训练数据仍未放行。

## 修复与未关闭问题

V8首次实际frame尝试被真实binder格式拦截：scope_roster_bindings每行直接是payload，旧夹具却发明了带plan SHA的envelope。V7依赖binder receipt对整个JSONL的path/bytes/SHA绑定，严格解析真实行，并拒绝错误status/旧虚构包装。V9将control plan补入前后同一source-pin闭包，并只输出可信E_*错误码。旧失败及其未测读取字节保持原记录，不能回填成成功。本轮producer11、adapter4和bridge8 tests分别计数，不加进Main680。

全量frame成功后，准备子进程错误地将大型JSONL当作JSON数组运行jq，导致超范围读取与大量stderr；精确读取量未知，没有文件写入报告。这不是合格pilot、语义审核或独立SHA验收。该路径已停止，后续必须使用先校验role/stat/cap的有界读取器，实际数据访问由root明确预算；guard实现仍待独立测试。见案例P181。

独立cached sampler/schema4候选目前仍隔离：bootstrap字段与摘要编码问题已诊断修正，但正常DCP写入fence使worker误退出，第二次实际更新后的安装失败。Main代码未替换；fresh多步、same-run恢复、多rank、完整Trainer与GPU仍须各自通过。见案例P182。不能把组件通过拼成完整异步RL资格。
