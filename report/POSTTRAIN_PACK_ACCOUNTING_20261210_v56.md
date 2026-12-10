# V56：SFT 六划分全量数组审计

六个自然候选 scope 的数组、roster 与混合窗口机械核对已通过：1,608,542 records、283,664 packs，单次读取 24,313,035,864 逻辑输入字节，其中四类 binary 数组共 24,187,112,228 B。控制器墙钟 58.07 秒；root 仅复核小回执，没有重新读取数组或新 SQLite。

| Scope | records | packs | assistant targets | padding packs |
|---|---:|---:|---:|---:|
| 8k/train | 1,545,056 | 253,304 | 1,477,128,019 | 0 |
| 8k/validation | 4,810 | 976 | 5,726,726 | 2 |
| 8k/test | 4,811 | 984 | 5,799,003 | 0 |
| 32k/train | 52,580 | 27,672 | 691,930,835 | 1 |
| 32k/validation | 641 | 368 | 9,022,737 | 1 |
| 32k/test | 644 | 360 | 8,846,871 | 4 |

实测控制器/worker/外层返回值均 0；48 个资产 stat、源码前后稳定，无残留子进程。进程树 RSS 离散采样最大 81,313,792 B，不是连续峰值。新 ID-only index 为 68,431,872 B，worker 完成 quick-check 和一次发布后 SHA；旧 SQLite 未打开。见[root 指标](metrics/posttrain_pack_accounting_20261210_v56.json)和[原 worker 轻量回执](metrics/posttrain_pack_worker_receipt_20261210_v56.json)。数据 fixtures 21、监督器 fixtures 29 单独计数，不加进 Main 的 680 项。

## 缺陷与修复

旧 F4 实际运行只记录 KeyError 后失败，原读取字节数与 key 未记录，保持 UNKNOWN；不能据推测补写成功范围。静态检查发现零 padding 时 Counter 导出省略 padding_packs，随后强取五类字段。F6 始终显式导出五类非负计数，并覆盖无 padding 的真实边界；新增有界失败进度、已完成输入回执与安全 key 白名单，避免异常日志泄露样本。异常诊断写入失败不遮盖原异常。

监督器联合测试原先加载旧 worker，改绑当前 F6 源路径/SHA 后又暴露 fixture 对 audit_files.path 的错误假设。V12 使用 canonical basename 与严格 optional-path 校验，真实 metadata shape 的六 scope 联合夹具通过；生产输入始终不改写。已交付候选冻结后发生的修改必须新建目录，历史 SHA 的测试不能继承给新字节。旧 F4 失败和 F5/F6 的独立资格分别保留。

## 尚未证明的内容

这是 token/target 取值、EOS、padding、segment 边界、计数、数组 SHA 与每 scope sample-ID 唯一性的机械审核。混合窗口只核算 packer 的来源统计与实际标签总量，尚未把来源逐 token 独立映射；不能证明每条 assistant span 与原对话语义一致。

六份旧 manifest 的 source-asset/use 绑定、来源许可和允许用途、teacher/答案语义、最终配方、基准去污染和工具轨迹专项放行仍需完成。六类 release gate 未签发，正式 SFT/RL 尚未启动。下一步使用 hash-only 分层 frame 与选中样本定向读取补语义和来源证据；禁止用全量机械 PASS 代替质量结论。
