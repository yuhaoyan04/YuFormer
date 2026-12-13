# 后训练目标函数、权重交接与数据完整性复核 V72

2026-12-13 UTC。主线完整 CPU 回归 **923 项、54 子测试通过**，287.97 秒；377 个总 source pins / 328 个公开仓库源码 pins，采样峰值 RSS 3,369,799,680 B，无子进程遗留。所有新增权重和训练内容均为已知合成 tiny CPU 输入。预训练观测仍为 [00:46 半日复核](PRETRAIN_HALF_DAY_REVIEW_20261213T0046.md)，下一时段12:46；本轮没有重新轮询 PT/GPU。

[主线资格和源码映射](metrics/posttrain_cpu_qualification_20261213_v72.json)；[范围、失败与数据复核汇总](metrics/posttrain_objective_and_data_integrity_20261213_v72.json)。历史 [V71](POSTTRAIN_FULL_LOOP_AND_DATA_EVIDENCE_20261213_v71.md) 的918/54保留原输入范围。

## 真正验证了什么

- 真实 TorchTitan `ModelWrapper` 和 native DCP 在 tiny CPU PT→SFT→RL 模型之间保存/加载，逐键权重值、形状、dtype、tied embedding 别名一致；PT/SFT logits 和 RL selected-action log-prob 对齐。缺键、错误命名空间由实际 DCP 拒绝。独立3项已纳入923。
- SFT 使用实际配置中的 `ChunkedLossWrapper`，两段独立对话、重置位置、右侧padding、assistant-only **next-token** labels、跨段目标屏蔽及全ignore分块，对独立逐对话 full-logit CE 比较 loss 和所有参数梯度，要求非零梯度。草案同token labels在执行前修正；首轮错误调用普通CE的 `set_lm_head` 得1PASS/1FAIL，改用真实wrapper后2PASS，并纳入923。
- RL 使用真实actor action log-prob与完整logit参考；非零方差组的优势另与手算population-normalized结果对拍。正负优势、双侧clip、有效响应mask、不同长度/右padding、reference KL，对逐token标量oracle比较loss与全部参数梯度。该scope没有证明GPU吞吐或能力提升。

源码：[DCP交接测试](../tools/tests/test_tiny_posttrain_native_dcp_bridge.py)、[目标函数与梯度参考](../tools/tests/test_tiny_posttrain_objective_references.py)。本轮Main仅新增测试，没有修改正式训练运行时代码。

## 完整子集证明：合成资格通过，实际扫描待执行

父/子候选声明1,634,598 / 1,626,453条，差8,145；各90文件已做stat预检，合计29,210,533,559B。本轮实际selected payload读取仍0B，也未冷读旧family/ID数据库。统计声明和stat不等于完整子集证明。

源码审查先截住了草案的三类误拒：真实schema允许40–64位hex revision，HF40位不能误判；global池同时含SFT和RL；测试票据必须使用当前≤1小时窗口。进一步要求每条record的branch/curriculum/split/source与文件路径一致，避免相同record被搬入错误课程或split后仍被当作合格子集。

[独立公开工具](../ops/posttrain_snapshots/20261213_selected_subset_v72/README.md) **18项**合成测试通过，包含真实CLI正例、消息/归属改写、新增、重复、路径搬运、截断、过期窗口、内存/预算拒绝和FD关闭。完整canonical-record SHA包含所有字段，不能忽略metadata后声称数据相同。

worker维持512MiB AS、17GiB raw /32GiB effective门槛，≤64MiB重检，仅向自己打开的selected SFT/RL FD发送cache advice。32GiB逻辑source/control预算保留16MiB给root控制器、代码、元数据及结果读取；SQLite pager IO不属于该计量，另受新DB≤2GiB/scratch≤3GiB限制。实际扫描须使用另行资格的512MiB owned-tree执行器和fresh exact私有票据。通用CPU runner不接受512MiB测试plan，首次配置在child启动前被拒；合成测试使用其既有4GiB外层scope，未放松实际stream worker限制。

机械subset通过也不会自动关闭语义、license/use、teacher/history、去污染、正式配比及数据release门禁。

## 内容审核也核对证据本身

新8条完整消息进行两次独立于彼此标签输入的模型审核，预adjudication标签7/8一致；review-only口径4correct/3incorrect/1unverifiable。含既有控制，选样偏倚；两次模型审核不是独立专家gold，不能据此估计全池质量，也不与旧14条简单相加。

19条证据逐字段、逐字核对：首份3处不匹配，修订仍1处不匹配；root保留旧失败，另生成新私有候选并以更短的原文literal修复，最后19个view-only locator通过。禁止改写语法、猜测Markdown或把reasoning_content当content。数值边界的输入域不明与实测结果缺少依据，继续review；方法论缺陷和结果真实性使用不同轴，不能把无法核实自动判对或删掉。

[独立格式适配器](../ops/posttrain_snapshots/20261213_blind_evidence_v72/README.md) **16项**合成测试通过，覆盖相对JSON Pointer、Unicode codepoint、重复/重叠出现、role/index/非法schema与字面量拒绝。自定义review格式的绝对pointer/1-based occurrence必须显式转换为公开validator的message-relative pointer/0-based occurrence。实际这19项只验证view字节定位，没有伪造source-authority packet或正式schema2放行；私有case、quote、locator、路径、输入/输出哈希均不公开。

## 启动后训练仍需完成

实际完整子集扫描、全部数据release及与base权重身份绑定；预训练4K→16K→64K与能力/资源交接；实际1.52B权重/DCP、完整Trainer构造、八卡数值和恢复canary；真实online sampler、GPU rollout吞吐、同步/异步lag及能力评测。当前正式SFT/RL均未启动。独立18/16与主线923范围分开，不能加总成新的主线数字。
