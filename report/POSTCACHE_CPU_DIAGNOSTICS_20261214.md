# 后训练候选：隔离证据与交接状态

**2026-12-14 独立诊断快照。** Main与独立候选各自记账。不同候选结果不相加；CPU/tiny、metadata-only或源码闭包通过不代表模型能力或生产放行。

## 当前证据

| 范围 | 状态 | 证据与边界 |
|---|---|---|
| Main V78 | 保持不变 | 运行时基线 `64ea2fb6`；运行时1069项、62子测试。独立候选结果不并入Main。 |
| 已完成PT链 | 4K + 16K完成 | 4K完成916,258,291,712 labels；16K完成29,997,662,208 labels、7,152步；累计946,255,953,920。64K计划19,998,441,472 labels，未启动。 |
| PT能力门禁 | STOP | 原short域与RepoQA门禁不通过；原门禁保留。RULER 13×32为0.0821314→0.3891026，non-needle 0.05729→0.11167；Long-BPB 3×8为0.7224048→0.6653043，两项PASS。Short 9 domains×2,816×4,096 macro CE 2.1616080→2.1478608，但academic +0.130630%（delta 0.00280936，CI [0.00250094,0.00311779]）、Chinese +0.081162%（delta 0.00223037，CI [0.00067446,0.00378628]），逐域零回退门禁FAIL。RepoQA official pass@.8两侧均0；192条生成均达768 token上限且没有EOS。尚无已确认的scorer或RoPE bug。 |
| Recovery integrated候选 | 隔离CPU 85 PASS | 含实际双rankGloo tiny AdamW/scheduler、256步时钟、状态扰动、step2保存完整checkpoint、受控退出码86后恢复和RNG恢复；473计划/476运行时pins稳定，树峰值2.695430144GB。不是完整模型、GPU或生产数据资格。 |
| SFT eval隔离worktree | 11 PASS、8个子用例 | R-relative隔离副本，396计划/401运行时pins；含实际tiny SFT manager DCP与原生裸模型加载、协议和NLL预检。两个CLI流程的GPU/accounting/inference为stub，producer fixture基础`Trainer.train`为no-op。无完整Main集成回归或R运行时推广。 |
| Data phased controller/worker | 合成范围12 PASS | 当前合成分阶段流程12项通过。此前10/12检查发现的path-map/hash-map和receipt `charge_next`/第三种pending状态问题在新合成候选中复验通过。真实90文件全池未重新验收，不能据此宣称真实数据release。 |
| Native metadata helper | CORE 5 PASS；metadata profile成功 | 受控合成metadata-profile流程成功，新增测试数为0。随后metadata-only bootstrap核对12个输入、合计1,227,933 bytes：3个已绑定hash匹配、9个新观察hash。没有读取tokenizer/index/token/scalar/weight内容或调用native API；没有GPU、64K、SFT或RL启动。一次性读取授权已耗尽。 |

## 工程问题与状态

1. V11 source-freeze草稿有5个文件被修改；检测时source code已经读过，但尚未读取任何实际asset/scope payload。事件保留；后续新捕获不继承旧资格。公开流程教训：规范绝对输出路径，并在follow-up前先固定基线。
2. source review发现通用包装器曾把`SystemExit(0)`按`BaseException`处理。候选处理仍需独立资格化。
3. metadata scope期限、role、claim path和attempt计数已有候选强化；CORE 5项和metadata-only范围已通过，但这不等于真实native API或内容读取资格。
4. 旧data worker中path/hash映射问题在当前合成12项流程内通过；真实90文件全池不在本次结果内。
5. 旧data worker中receipt计费/pending状态问题也在当前合成12项流程内通过；不得用合成PASS替代真实90文件全池验收。

partial claim与committed claim必须各自保持状态含义；这与NLL几何结果无关，也不能把worker的合成通过扩展到真实全池。

## 未运行的受控canary草案

两个256-update arm，每个update固定4,194,304 labels，新增2,147,483,648 labels。原计划包括未开始64K共966,254,395,392 labels；加两臂后规划总量968,401,879,040 labels。保持RoPE base=5,000,000、head_dim=64、20个旋转维度。比较legacy full-S与short-source独立4K attention，输入与source order相同。新LR：peak 5e-6、warmup 16 updates、cosine、end 5e-7；旧16K：peak 2e-5、end约2e-6。新peak低于旧peak但高于旧end。该计划尚未运行真实1.52B原生预检或GPU canary；表内tiny checkpoint证据保持其原范围。

## Handoff

PT仍因16K能力门禁停止，64K未开。原门禁、评测case和评分协议保持不变。Data worker仍需真实90文件全池重新验收；metadata bootstrap只覆盖授权metadata范围。Main保持V78独立身份，SFT/Recovery/worker/native候选测试不与Main相加。

补充边界：metadata输入role/count/文件名在读取前已正确校验；随后copy loop复用了末次role，导致回执前3项的role/cache标签错误。原回执保留，Root按原scope逐索引复核了字节/hash对应关系，没有重复读取asset。新的V14修复逐项role、runner先导入后验hash及保守计费校验，9项核心测试和原生AS无限地址空间合成进程仍待运行，不继承V12资格。另一次source-only复核越过精确路径/字节范围，已停止并保留UNKNOWN读取账本；未用于资格或真实asset准入。

运行队列：隔离SFT完整A/B回归（预计626/454项，非结果）、V14核心9项及合成原生进程、稀疏大文件SIGTERM过程按依赖串行排队。后两者过程新增测试计数为0。主机内存曾低于原17/32 GiB门槛，未降低门槛或追加缓存回收；真实90文件全池和实际native API仍OPEN。最新数字见[独立指标](metrics/postcache_independent_cpu_diagnostics_20261214.json)。
