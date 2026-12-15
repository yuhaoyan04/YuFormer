> 2026-12-15：Main 仍为 V78 1069／62。SFT 候选完整 1080／70 已发布[草稿 PR #1](https://github.com/yuhaoyan04/YuFormer/pull/1)，未合入 Main。真实 native 预检因物理／阶段活跃源断言停止；真实 90 文件审计首批 COMMIT 23 文件／39,232 行后因遥测计费和失败状态问题停止，未签发全池质量 release。原 PT 能力门禁保持，64K、GPU SFT／RL 均未启动。以[最新独立诊断](../report/POSTCACHE_CPU_DIAGNOSTICS_20261214.md)为准。

# 后训练就绪状态

**2026-12-14 独立诊断快照。** Main V78保持独立基线；PT原能力门禁仍STOP。Recovery、SFT、data worker与metadata-helper结果是独立候选证据，不合并到Main。

## 当前状态

- **Main：** 运行时基线 `64ea2fb6`；V78运行时1069项、62子测试，保持不变。
- **PT：** 4K完成916,258,291,712 labels；16K完成29,997,662,208 labels、7,152步；已完成链累计946,255,953,920。RULER 13×32、Long-BPB 3×8通过；short-domain逐域零回退门禁失败。RepoQA official pass@.8两侧均0，192条输出到768-token上限且无EOS。64K计划19,998,441,472 labels，未启动。
- **Recovery integrated：** 隔离CPU 85项通过，含Gloo双ranktiny AdamW/scheduler、状态扰动、完整checkpoint保存和受控exit86恢复/RNG恢复；473计划/476运行时pins稳定，tree峰值2.695430144GB。未证明完整模型或GPU资格。
- **SFT评估：** R-relative隔离worktree 11项通过、8个子用例、396计划/401运行时pins；含真实tiny SFT manager DCP/native bare-model load。两个CLI流程GPU/accounting/inference为stub，producer夹具对基础Trainer.train使用no-op。尚无Main集成回归或R运行时推广。
- **Data worker：** 新合成phased controller/worker流程12项通过；真实90文件全池尚未重新验收，不能声称真实data release PASS。
- **Native metadata：** CORE 5项通过；合成metadata-profile流程成功且新增测试为0。之后metadata-only bootstrap成功核对12个文件、1,227,933 bytes，3个已绑定hash匹配、9个新观察hash。无tokenizer/index/token/scalar/weight内容读取、native API或GPU/64K/SFT/RL启动。一次性grant已耗尽。
- **NLL几何：** 已计入上述SFT 11项/8子用例，不再另计。partial claim与committed claim保持不同含义。

## 工程问题记录

V11 source-freeze草稿5个文件修改在读取任何实际asset/scope payload前发现；source code已读。事件保留，后续capture不继承旧资格。公开流程教训是使用规范绝对输出路径，并在follow-up前完成基线capture。另有source review发现包装器曾错误捕获`SystemExit(0)`为`BaseException`；候选修复和metadata授权边界增强仍需资格化。

此前dataworker合成测试发现的path/hash映射和receipt charge/pending问题在新12项合成流程内通过；真实90文件范围仍开放。metadata helper通过及metadata-only bootstrap不能代替实际内容/API检查。

## 未运行的PT对照预算

两个256-update arm，每arm每update 4,194,304 labels；新增总量2,147,483,648。原计划含剩余64K为966,254,395,392 labels；合计规划968,401,879,040。保持RoPE base 5,000,000、head_dim 64、20旋转维度；对同一输入/source order比较legacy full-S与独立4K attention。新LR peak 5e-6、warmup 16、cosine、end 5e-7；旧LR peak 2e-5、end约2e-6。未启动GPU canary，也未做真实1.52B原生预检。

## 后续handoff

PT按原short-domain/RepoQA门禁停止；64K未开始。真实90文件全池待重新验收，且没有64K/SFT/RL执行。只在原门禁与既定handoff规则通过后继续后续阶段；所有candidate状态与Main分开记账。

补充边界：metadata输入role/count/文件名在读取前已正确校验；随后copy loop复用了末次role，导致回执前3项的role/cache标签错误。原回执保留，Root按原scope逐索引复核了字节/hash对应关系，没有重复读取asset。新的V14修复逐项role、runner先导入后验hash及保守计费校验，9项核心测试和原生AS无限地址空间合成进程仍待运行，不继承V12资格。另一次source-only复核越过精确路径/字节范围，已停止并保留UNKNOWN读取账本；未用于资格或真实asset准入。

运行队列：隔离SFT完整A/B回归（预计626/454项，非结果）、V14核心9项及合成原生进程、稀疏大文件SIGTERM过程按依赖串行排队。后两者过程新增测试计数为0。主机内存曾低于原17/32 GiB门槛，未降低门槛或追加缓存回收；真实90文件全池和实际native API仍OPEN。最新数字见[独立指标](../report/metrics/postcache_independent_cpu_diagnostics_20261214.json)。
