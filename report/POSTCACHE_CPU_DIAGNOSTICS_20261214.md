# 独立CPU诊断：回放、分布式损失与恢复配置

2026-12-14更新。本页PASS来自隔离合成CPU实验，另记录真实全池未完成与实际控制接线；[机器结果](metrics/postcache_independent_cpu_diagnostics_20261214.json)分别记录计划与状态身份。Main完整资格保持V78的1069项/62子测试，下表不能相加到Main。没有读取完整1.52B权重，也没有执行GPU资格或放行64K。

| 目标 | 实际结果 | 能证明的范围 |
|---|---|---|
| 独立4K回放 | 21 PASS | attention输出/梯度、真实loader游标、tiny Titan的GQA/SWA/gate与绑定/非绑定输出 |
| SFT全局目标 | 2 PASS | 真实CrossEntropyLoss与双rank Gloo SUM全局分母梯度oracle、零目标更新前拒绝；CUDA HSDP仍未验 |
| 恢复配置与原生helper | 37 PASS | 新闭包下的Config/工厂、tiny ModelSpec、恢复策略、原生scalar/handoff/edge调用与SFT兼容；包含旧测试，不能相加；真实双dataset身份接线仍待修复 |
| 启动器接线 | 18 PASS | 规划、bootstrap/PIPE及预检接口接线；预检在这些测试中为stub，未启动GPU |
| 流式审计控制器 | 12 PASS | 新manifest-only控制器的选中分支；真实timeout后来暴露磁盘清理与失败receipt覆盖不足 |
| 紧凑摘要键 | 1 PASS | SHA256十六进制TEXT改32字节BLOB后，冲突、split、prompt、状态与无效记录的完整聚合报告对照一致 |
| 索引FD与问题引用 | 25 PASS | parser/provider、global merge、质量前teacher-free任务引用及空流输出；不是完整生产DAG |
| 训练/生成prompt对齐 | 6 PASS | 真实SFT renderer与WordLevel、七个特殊token、EOS=0及当前gold排除；无能力测量 |
| RL模型权重桥接 | 2 PASS | 真实RL manager保存tiny Linear DCP，再按裸模型键加载并比较张量；trainer仅state方法壳，未执行RL train_step |
| SFT模型权重桥接 | 5 PASS | 真实tiny SFT模型经原生DCP writer保存并加载到原生模型，逐张量一致；另有metadata拒绝与prompt测试，未实例化完整SFT manager |

简化10万条压力测试实际完成，128来源，10.8MB输入，耗时约11.27秒，进程树采样峰值78.5MB，SQLite采样峰值至少119.9MB。**这些记录故意全部不符合curated schema且没有assistant**，只能验证机械流程与资源边界，不能表示训练数据质量。

随后完整schema格式的10万条、预期768分组测试触发现有512KiB报告上限，审计器拒绝输出通过报告；采样DB至少99.1MB、树RSS约62.0MB。保留失败，不提高上限。完整格式128来源/128分组已实际完成：100000条、149179628B、schema-invalid=0，约21.35秒；树RSS约58.4MB、DB采样峰值至少99.0MB，临时库已移除。这仍是合成容量测试。

真实90文件审计随后获得原17/32GiB准入并启动，但600秒内未完成，没有生成聚合报告。名单声明1626453条、14540436463B，不能据此称这些记录已全部解析或通过。实际读取量为授权上限内的未知部分；原范围已耗尽。父控制器完成子进程终止，却未写失败receipt、留下1192493056B临时SQLite；Root记录其元数据后移除，清理未读取输入内容。下一版将按有界阶段继续同一全局索引，保留跨文件重复与split检查；逐文件分别通过不能代替全池审计。

## 在正式运行前拦下的问题

- 隔离回放loader耗尽时缺少`DataloaderExhaustedError`导入：原版实际2 PASS/1 FAIL，修正版包含在21项通过中。
- 只替换attention源码而沿用旧模型工厂，会静默忽略回放layout。新候选显式注册`RecoveryCanaryTitanModel.Config`，检查实际构建类型；这是候选审查发现的问题，不是已发生的正式训练事故。
- block始终多传layout参数会破坏SFT现有5参数attention接口。候选在layout缺省时保留5参数调用，实际SFT兼容测试通过。
- 恢复工厂首测9 PASS/2 FAIL均为夹具问题：原生DCP至少保留2个checkpoint，且原生FP64最终LR乘积与十进制常量相差1 ULP。修正夹具后11项通过，运行源码未因此改变。
- 差分夹具遗漏manifest/schema读取额度，随后不同长度目录名又使控制读取计数相差3字节。修正夹具预算和等长名称后比较完整报告，不删除读取统计来制造一致。

## 尚未完成

进一步追踪真实工厂后确认：入口检查`out_dir/step-*`，而原生DCP实际使用`out_dir/checkpoint/step-*`，所以原检查遗漏真实本地checkpoint路径；不能把它描述成必然阻断合法恢复。需要显式绑定同一attempt、配置、源码、数据和本地checkpoint，再验证step/LR、optimizer、cursor及各rank RNG连续性；不能直接删除保护条件。

早期11项确实通过，但443项计划遗漏实际导入的midtrain runtime。新的37项已补实际来源与依赖检查，并验证原生scalar/handoff helper；它们仍不是完整实际入口或八卡恢复资格。

真实控制文件接线又发现两个独立范围：tokenizer gate对应基础token数据集，长窗口release有独立dataset ID。两者的tokenizer一致、gate与基础release的snapshot一致，父16K identity绑定长窗口ID；候选入口却错误要求两种ID相同。正在分开绑定并使用不同ID的夹具复验。原生产文件无需改名或重标身份。模型配置、父checkpoint交接、tokenizer与原总预算的七项控制绑定已核对一致，但尚未运行实际资产native preflight。

CPU后训练Titan与实际PT Titan的十个关键源码中九个一致，trainer只有zero-local-target日志分支不同；PT仍使用原生产副本。新恢复配方须按实际生产副本重新验收，版本字符串相同不能代替运行源码一致。

权重桥接确认原生完整DCP将模型键展平在顶层，不能猜测存在嵌套model键。SFT加载候选还曾忽略binding中的metadata SHA：实际负例进入了DCP load；修复后在加载前拒绝，独立5项通过。真实SFT producer仍有gate绑定工作：gate引用runtime identity时，不能再将gate自身SHA放入该identity的前像；独立approval绑定须另外核验。完整分片证明、生产manager、CLI与GPU仍开放。

八卡保存/重启与梯度数值smoke、两臂受控训练及原能力协议复验仍未执行。计划在同一256步LR horizon内完成checkpoint提交后的受控停止与续训，相关hook尚待验收。真实全池审计、重新编码/打包和六类release仍开放，正式SFT/RL未开始。针对一个只读PT token文件的缓存建议已按用户单次授权用满64GiB上限；这表示建议处理的字节数，不表示实际释放了64GiB。原17/32GiB门槛保持；本次实际测试由恢复后的资源条件准入。
