# V54：SFT全量机械审核与读取性能修复

Main框架仍为[V53](POSTTRAIN_PREPARATION_STATUS_20261210_v53.md)的651项/14子测试及五项fresh controls；本次没有更改主训练Python代码、启动GPU或新增PT观测。

## 实际结果

单遍核对78份source共14,472,409,475B、六份roster共125,107,652B，共1,608,542条records和283,664行pack roster，用时383.582秒。source尾部SHA/计数、顺序覆盖、canonical schema、source-ID派生和精确prompt/question题族检查通过；没有精确跨划分或同划分重复信号，机械review queue为0。新hash-only family index为408,838,144B，写后quick-check与SHA在worker完成；root只核小回执，未重读该二进制。监督任务树RSS离散采样最大62,803,968B，非连续峰值。

见[完整轻量指标](metrics/posttrain_selected_scope_audit_20261210_v54.json)及[来源/源码](metrics/posttrain_selected_scope_lineage_20261210_v54.json)。六scope的token元数据总量与manifest一致，尚未独立读取最终token/target数组。没有因此签发任何六类release gate。

## 实际性能缺陷

旧worker在无缓冲FileIO上调用readline，出现十亿级read系统调用与约1.3MB/s的阶段进度。root向本任务监督器发SIGINT并确认子任务终止；保留失败回执，未把部分SQLite当可恢复成品。修复仅在JSONL迭代器包64KiB BufferedReader，保留稳定FD、SHA、偏移、行数与line cap。原15项合同测试和新增4MiB读取次数/失败FD关闭测试共17项通过，执行器11项另通过。新票据、新输出目录重新核对全量数据，没有修改运行中的worker或增加原7200秒预算。

最终约38MB/s为source+roster逻辑字节除以整项worker用时，不是物理磁盘吞吐；旧失败尝试与新的完整运行不构成严格配对性能实验。

## 数据覆盖与限制

| SFT来源 | records | 现有许可证注解（未清权） |
|---|---:|---|
| alpaca_zh | 45,451 | cc-by-4.0 |
| belle_zh | 101,021 | gpl-3.0 |
| infinity | 80,997 | cc-by-sa-4.0 |
| infinity_core | 199,857 | cc-by-sa-4.0 |
| infinity_gen | 249,762 | cc-by-sa-4.0 |
| longwriter | 4,543 | apache-2.0 |
| open_science_reasoning_2 | 99,457 | cc-by-4.0 |
| opencoder | 200,711 | mit |
| openr1_math | 55,850 | apache-2.0 |
| openthoughts | 71,067 | apache-2.0 |
| smoltalk | 350,971 | apache-2.0 |
| ultrachat | 148,855 | mit |

2,516,889个assistant turns、中文标记263,287条；task字段明确标记math150,124条、code285,731条，这不是完整语义领域分类。25,078条携带FINAL_INTEGER_MATCH_ONLY，其余1,583,464条携带NOT_LOCALLY_VERIFIED；这些是本地校验状态，不是错误率或teacher准确率。逐行teacher键计数为0，不表示来源卡没有teacher说明，必须补来源级溯源。

V5自然主池typed tool calls为0；xLAM/APIGen/ToolACE候选仍在独立review池，未因此进入训练。32K自然候选53,865条中中文标记451条，正式长SFT混合需独立冻结短replay、领域和语言floor，不能直接把自然尾部当完整配方。

六份旧manifest均缺完整source-asset/use绑定（0/6通过），需派生正确身份后再走准入。待办包括最终数组SHA、token/target/segment/mask一致性、最终配方、分层语义样本、teacher来源级说明、基准去污染和source/use rights。现有许可证字符串不构成允许用途结论；空机械queue不证明1.6M个答案正确。六gate保持OPEN，正式SFT/RL与GPU资源交接仍未开始。
