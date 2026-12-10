# V52：真实 V5 source/roster 身份核对

2026-12-10，单次流式核对及独立产物复核完成，实际 outer/controller/child 均为 0。Main 的框架代码保持 V51（595 项/14 子测试）；本次不启动 SFT/RL GPU 训练、不刷新 PT 观测。

## 实测结果

- 90 个源分片：14,540,436,463 bytes、1,626,453 条记录；新算完整 SHA 与冻结 curation 清单一致。
- 六份 SFT pack roster：125,107,652 bytes、283,664 个 pack 行；源记录与扁平 roster 顺序逐项一致，并核 pack 序号和 padding。
- SFT 1,608,542 条（train/validation/test 为 1,597,636/5,451/5,455）；RL 17,911 条（17,571/132/208）。六个 SFT 与三个 RL scope 的 source-asset 身份均完整。
- 163.712751 秒；parent+descendant 采样 RSS 最大 81,014,784 bytes（约 77.26 MiB，非连续峰值），1,623 次采样；退出后无遗留子进程。
- 精确一次源读取、一次 roster 读取；0 token-array bytes、0 旧 SQLite bytes。输出约 293 KB 的元数据；原始样本没有进入公开报告或 Git。

[根复核](metrics/posttrain_data_identity_20261210_v52.json) 和 [失败谱系/源码哈希](metrics/posttrain_data_identity_lineage_20261210_v52.json)；[保留源码](../ops/posttrain_snapshots/20261210_v5_identity_v52/README.md)。21 个 worker 合成测试、12 个 controller 合成边界测试与真实全量核对分别记账，未相加成模型训练资格。

## 拦截和修复

源循环误插 roster 变量在真实扫描前静态拦截。随后合成回归先出现 6 个旧 diagnostic 字段错误，再出现 interleaved generator 将 source SHA 异常误标成 roster 的真实反例；最终保留原异常链、errno、artifact ordinal、计数和已完成 scope 回执，21 项通过。

控制器拒绝优化模式绕过断言、继承 hard limit 提升、输出目录逃逸、walk 静默失败及越界输出；保持原 raw/effective 17/32 GiB 准入，使用独立 512 MiB 数据角色和 7200 秒 wall cap。真实元数据预检又发现六份 manifest 均省略可选 path；只为其使用固定 `pack_records.jsonl` 默认名，显式重定向继续拒绝，bytes/SHA 绑定不变。

## 未完成边界

此结果证明 candidate source 字节身份及有序 roster 覆盖；未重新 hash token/target/boundary 数组，未新建全源 ID 唯一性索引，也未证明监督目标、答案质量、去污染或使用权。六个 SFT scope 各自的六类 release 证据及独立 RL release 继续 OPEN；现有 pack manifest 未改写为 release。下一轮只读审核单独冻结规则、范围和预算。

RL recipe V3 的隔离回归通过 613 项/14 子测试，已修正默认 `load_step=-1`、稳定 origin 与操作性加载模式、绝对 checkpoint folder 与 journal root 一致性。但 tokenizer 有效目录/模板以及真实 loader callback 实现绑定仍待修复，且 trusted origin producer、完整 Trainer/rollout/DCP 联合路径与 GPU 能力尚未闭合，候选未合入 Main。CPU 回归不能代替这些证据。

PT 最近实际复核仍是 2026-12-10 00:46 UTC（196520 updates、85.3051%、4K decay）；下一半日复核 12:46 UTC。本次仅引用既有观测，不重跑 PT review/exporter，不追加 published_reviews。
