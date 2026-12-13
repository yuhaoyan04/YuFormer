# 16K 阶段半日运行复核

时段：2026-12-13 00:46 UTC；实际控制/日志观测约 00:47–00:54 UTC。4K 已完成 218,453 updates / 916,258,291,712 labels，进程返回 0，并有最终验证与 native 控制计数审计。16K 实际日志始于 2026-12-12 18:37；本次确认当前 attempt 的 stage/run identity、配置文件 SHA 和八 rank 阶段初始化一致。

最新 **16K 第 1710/7152 步**；全阶段累计 923,430,551,552 / 966,254,395,392 labels（95.5681%）。第1710步 train loss 1.70444；第1700步 grad norm 0.1834、每卡 TPS 40,540、MFU 43.73%、CUDA allocated峰值68.96GiB。八卡实际util均100%，温度58–71°C，volatile uncorrected ECC为0；显存使用73,633–79,667MiB。观察器无告警。

## 验证

同一16K heldout合同：每域64样本、1,048,576目标tokens；14组已完成。Root重读第1/1408/1536/1664步receipt，核对identity文件SHA、observed-during attempt、stage和样本/token合同。最新receipt SHA与live摘要匹配。未在本轮重新扫描全部事件prefix；不把observed-during绑定提升成完整origin provenance资格。

| 域 | 1408 | 1536 | 1664 |
|---|---:|---:|---:|
| academic | 2.094569 | 2.094790 | 2.094495 |
| books | 2.386685 | 2.385498 | 2.384315 |
| chinese | 2.710958 | 2.710988 | 2.710634 |
| code | 0.890979 | 0.890533 | 0.890168 |
| encyclopedia | 2.182585 | 2.182706 | 2.182083 |
| math | 1.259522 | 1.258955 | 1.258638 |
| multilingual | 2.226355 | 2.225787 | 2.222360 |
| qa | 2.166057 | 2.165713 | 2.165457 |
| web | 2.573138 | 2.572051 | 2.572039 |
| 等域宏CE | 2.054538753 | 2.054113434 | 2.053354290 |

九域第1664步均低于1408步。最新exp(等域宏CE)=**7.794000646**，这是各域PPL的几何宏平均，不是全语料加权PPL。第1步宏CE2.308397200仅作该16K合同的阶段内基点；16K与4K的样本/序列口径不同，不作直接能力比较。无逐文档置信区间，最终下游能力仍待验。

## 阶段实现与恢复边界

当前实际配置绑定RoPE base=5,000,000，head64/rot20，其余44维不旋转；18层中15层SWA128、3层全局，flash_flex_swa与编译inductor，BF16，HSDP2×4，microbatch2/accum16，每步4,194,304labels。25%短源replay属于冻结数据合同，本轮未重新读取window payload或采样trace，也未探测GPU RoPE buffer/kernel。

八rank初始化receipt均step/scheduler/cursor=0、weight-only=true，逐rank记录比较165个model state tensors；仅rank0保留parent模型内容digest，不能写成8个独立内容digest。跨阶段重置优化器；同context full-state恢复资格仍需独立范围。

342个LR标量由原观察器全历史检查；root独立复算最新两组余弦值并核对native第1664步的六计数、164个Adam控制数量及下一次LR。当前实际LR约1.77546954e-5，native下一步1665约1.78462466e-5。该scope不等于全模型/Adam moment逐张量finite、335控制项完整RNG描述或engine restore。P201仍OPEN。

## 预算预测与显示修正

按最近100点P10、90%duty，剩余训练更新约**2.196天**，预测2026-12-15T05:34:56.098169+00:00；16K剩0.90666天，64K未启动，按既有资格吞吐约1.28932天。最终能力评测时长尚未独立预算，整条链路结束时间保留UNKNOWN，不把它当作训练更新预测的零成本尾项。

冻结ETA观察器顶层step/loss/age/LR仍取4K行，而stages中已有当前16K。因此本次按seq_len选择当前行，避免把正常结束的4K旧metric age误判为16K停滞；未改hot observer或114训练闭包。其final_capability_evaluation_pending布尔值只反映当前phase，不能解释为未来评测无需时间。P227记录此显示边界。

[机器快照](metrics/pretrain_halfday_status_20261213T0046.json)。原始本地review SHA256 `b3c10874f8d86bb74381cc625cfe6365fffbf41f3d1f1582058d0ccc07560a5f`；仅公开允许字段，未导出lease owner、控制令牌或原始运行环境。下次2026-12-13T12:46:12.619001+00:00；已启动只做到时stage triage的128MiB/nice15守时程序，届时root再做阶段复核。
