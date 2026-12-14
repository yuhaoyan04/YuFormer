# 独立CPU诊断：回放、分布式损失与恢复配置

2026-12-14真实执行，均为隔离合成实验；[机器结果](metrics/postcache_independent_cpu_diagnostics_20261214.json)分别记录计划与状态身份。Main完整资格保持V78的1069项/62子测试，下表不能相加到Main。没有读取完整1.52B权重，也没有执行GPU资格或放行64K。

| 目标 | 实际结果 | 能证明的范围 |
|---|---|---|
| 独立4K回放 | 21 PASS | attention输出/梯度、真实loader游标、tiny Titan的GQA/SWA/gate与绑定/非绑定输出 |
| SFT全局目标 | 2 PASS | 真实CrossEntropyLoss与双rank Gloo SUM全局分母梯度oracle、零目标更新前拒绝；CUDA HSDP仍未验 |
| 恢复配置与兼容 | 11 PASS | renderer、真实Config.build/工厂到tiny ModelSpec、真实SFT packed attention兼容与导入来源；tiny H16/L2/vocab64，非完整模型 |
| 流式审计控制器 | 12 PASS | 真实小CLI、读取预算/过期准入负例、失败与子进程清理 |
| 紧凑摘要键 | 1 PASS | SHA256十六进制TEXT改32字节BLOB后，冲突、split、prompt、状态与无效记录的完整聚合报告对照一致 |

简化10万条压力测试实际完成，128来源，10.8MB输入，耗时约11.27秒，进程树采样峰值78.5MB，SQLite采样峰值至少119.9MB。**这些记录故意全部不符合curated schema且没有assistant**，只能验证机械流程与资源边界，不能表示训练数据质量。

随后完整schema格式的10万条、预期768分组测试触发现有512KiB报告上限，审计器拒绝输出通过报告；采样DB至少99.1MB、树RSS约62.0MB。保留失败，不提高上限，也不把简化测试外推成真实全池容量资格。另一个128分组配置等待原内存准入后独立测量。

## 在正式运行前拦下的问题

- 隔离回放loader耗尽时缺少`DataloaderExhaustedError`导入：原版实际2 PASS/1 FAIL，修正版包含在21项通过中。
- 只替换attention源码而沿用旧模型工厂，会静默忽略回放layout。新候选显式注册`RecoveryCanaryTitanModel.Config`，检查实际构建类型；这是候选审查发现的问题，不是已发生的正式训练事故。
- block始终多传layout参数会破坏SFT现有5参数attention接口。候选在layout缺省时保留5参数调用，实际SFT兼容测试通过。
- 恢复工厂首测9 PASS/2 FAIL均为夹具问题：原生DCP至少保留2个checkpoint，且原生FP64最终LR乘积与十进制常量相差1 ULP。修正夹具后11项通过，运行源码未因此改变。
- 差分夹具遗漏manifest/schema读取额度，随后不同长度目录名又使控制读取计数相差3字节。修正夹具预算和等长名称后比较完整报告，不删除读取统计来制造一致。

## 尚未完成

进一步追踪真实工厂后确认：入口检查`out_dir/step-*`，而原生DCP实际使用`out_dir/checkpoint/step-*`，所以原检查遗漏真实本地checkpoint路径；不能把它描述成必然阻断合法恢复。需要显式绑定同一attempt、配置、源码、数据和本地checkpoint，再验证step/LR、optimizer、cursor及各rank RNG连续性；不能直接删除保护条件。

11项测试确实执行通过，但随后发现其443项计划没有显式覆盖实际导入的midtrain runtime；新的资格计划须补齐实际源码闭包与导入来源检查，不能把旧pins稳定解释为完整运行闭包。该runtime继承YuFormerTrainer的源码已核对，完整恢复仍待实际验证。

八卡保存/重启与梯度数值smoke、两臂受控训练及原能力协议复验仍未执行。真实90文件全池审计、重新编码/打包和六类release仍开放，正式SFT/RL未开始。针对一个只读PT token文件的缓存建议已按用户单次授权用满64GiB上限；这表示建议处理的字节数，不表示实际释放了64GiB。数据未改写，未清全局缓存；资源波动后继续按原17/32GiB门槛排队。
