# 科学源读取内存与持久前缀恢复

原完整处理v1于2026-12-05 13:01在观测800400行时触发自身8GiB RSS守卫，退出且未发布数据release。15:58的数据状态检查发现失败；此前沿用12:46快照称其仍运行不准确，已明确更正。旧跨源及基准第二阶段控制器按依赖失败拒绝执行。全量pretrain独立继续，本次不修改其生产闭包或使用GPU。

## 实验定位与修复

固定OpenScienceReasoning-2文件1600812行，9个row group，前8组各200099行，单组未压缩约4.0–5.1GB。原生PyArrow26.0.1独立只读测试，不含tokenizer/SQLite，400200行时RSS已达6173958144 bytes，峰值6196719616 bytes；诊断4GiB守卫在新chunk分配后停止。输出batch=4只限制记录数，并不约束底层列块/预缓冲内存。

[PyArrow ParquetFile官方文档](https://arrow.apache.org/docs/python/generated/pyarrow.parquet.ParquetFile.html)列明当前`pre_buffer=True`默认值。新读取器显式关闭pre_buffer和memory_map，buffer_size=1MiB，每个row group独立打开并关闭reader，转为Python行后不把Arrow batch传给consumer。不增加RSS阈值，也不依赖强制allocator释放。

真实完整1600812行/9组读取210.357095秒，最大RSS241987584 bytes（约230.78MiB），逐组关闭后Arrow live allocation为0。全部800000条已提交前缀的raw SHA逐条对照通过，并重新核验完整原始文件SHA。这只证明真实读取及前缀raw身份；不代替完整tokenization、源重整与全局质量审查。见[读取实测](../../report/metrics/science_reader_memory_resolution_20261205_v1.json)。

## 恢复依据是数据库提交而非遥测

失败v1 SQLite闭合、无WAL/SHM，21750083584 bytes，原文件保留。实际source_reference_contracts仅0..799999共800000条，完整variants800000、failures0、retained records798734；日志中最后400条尚未提交。新attempt必须重放400行，不能把800400作为续处理游标。

恢复资格校验原writer已退出、原文件无fd/maps/保护inode别名、SQLite完整性和连续行号、raw/variant/gold/ID对应、无完成或reconcile标记、原源/tokenizer/review/memory/schema/quality policy；比较原适配/参考/重整函数、常量和逐记录处理AST。真实全前缀raw SHA通过后，只复制闭合SQLite到新本地scratch，核对全文件SHA，接着处理suffix。原attempt和失败源码不回写。完整源处理、重整/schema与后续审计仍须独立终态。

首次前缀诊断发现逐decision按未索引source_row查询导致反复全表扫描。EXPLAIN实际为SCAN source_variants，而稳定id主键为SEARCH USING INDEX。停止自有只读审计及尚未启动source child的等待controller，保留旧诊断目录/源码/状态；改为已先验证的稳定id查询，新增实际query-plan反例，原数据不加索引、不修改。新资格和恢复使用独立attempt。

内存保持raw≥16GiB/effective≥32GiB、clean inactive信用上限16GiB与worker RSS8GiB；CPU nice15/CUDA隐藏。仅对确认闭合且无fd/maps的自有失败/复制文件做逐文件缓存建议，保留字节及stat，不触及生产训练缓存。克隆/哈希期间可能尚无worker preparation_status，父controller单独标记该阶段。

当前主资格以[最新CPU回执索引](../../report/metrics/README.md)为准；16项reader和23项resume控制包含在新主套件292项中，不重复相加。旧22项resume/291主套件回执保留原源码身份。完整source、跨源/新增基准、最终curation/pack与真实GPU后训练尚未完成。

17:04:52新前缀资格实际PASS，800000 durable/400重放，原SQLite完整SHA与stat不变。17:06 science v3 controller801513/child801518已启动前缀clone；cross v2 controller801517与source-only benchmark v2 controller801519等待完整源依赖。clone完成及后续实际进度必须读取新worker marker，不继承旧计数作已恢复证明。

17:08实际新worker已越过原失败位置，source_rows=805000、RSS=233701376 bytes、Arrow live=50412544 bytes；全部source pins重核一致。这仍为前缀进展，非完整源完成。

22:10新source v3实际完整完成1600812行：1599056条保留输出全部schema及文件SHA对账，candidate1585753/review13303，92参考冲突族185条转review。新cross v2于22:20完成V3全池，overlay0，仅声明匹配策略。内存/持久前缀恢复已完成整源验证，最终全局数据release仍待独立门禁。见[整源回执](../../report/metrics/science_source_full_reconciliation_20261205_v3.json)。
