# 代码奖励源重复变体门禁

实际TACO来源处理了25443行，原始JSONL保留全部事件，但SQLite `UNIQUE(dialogue)`与`INSERT OR IGNORE`只留下24835条。608条差额来自534个完全相同messages的组；440组绑定不同的有效`kind/tests`序列化，44组candidate/review判定不同。原V2候选选中90条RL train和3条validation涉及这些组。所有候选仍未正式训练，原V2不得因独立schema审计通过而绕过P038。

不同测试可能是可兼容的子集或顺序差异，并非全部已经证实矛盾。问题在于原始变体没有传到下游；不能据此只挑首条或直接拼接新测试后沿用旧gold校准PASS。

[`reconcile_code_reward_variants.py`](../../tools/reconcile_code_reward_variants.py)从冻结原始JSONL和只读SQLite重新对账：

1. 逐文件检查SHA/行数/状态、逐记录验证ID及来源、逐asset检查字节与SHA，并核验SQLite保留记录等于某条完整原始记录。
2. 保留所有变体的record SHA、source revision/file/row、decision/split与asset身份。相同测试但reference solution不同仍保留来源，不凭参考解变化认定实际reward测试冲突。
3. `kind/tests`、decision或split/upstream split不同的组一律review；没有review→candidate升级，不合并未经校准的新tests。保留原首条身份便于追踪，metadata显式携带全部原始变体。
4. 输出唯一记录JSONL、同计数SQLite和新源回执，原始JSONL、数据库、asset及失败attempt均保留。后续curation指向新源并重新做基准隔离、题族split和独立契约审计。

独立CPU控制当前14项，通过测试/判定冲突、仅reference差异、完整来源保留、文件身份、路径/行数/字节预算和WAL反例；见[回执](../../report/metrics/code_reward_variant_cpu_20261205_v4.json)。它们与163项SFT/RL、22项既有辅助及21项监督盘点检查分别统计（其中14项SFT source/selected/cross-source反例已包含在163中），不将历史9/10项再次相加。真实源重建完成前不签发实际修复PASS。

原raw16GiB/effective32GiB准入不变，nice15/CUDA隐藏、RSS2GiB、最多10万源事件。JSONL单条8MiB与外部asset64MiB分开约束；实际43个源asset超过8MiB，最大49033960字节，不能误把行限制用于整个外部测试包。源WAL非空则拒绝；已结束只读consumer留下的空WAL必须stat不变且最终源DB SHA一致，不删除或checkpoint原数据库。

真实重建当前新attempt是`data/posttrain/taco-reconciled-20261205-v4`，01/02等旧attempt不覆盖。此前v2在创建输出前拒绝空WAL；v3处理171条后因误用8MiB外部asset上限失败，旧源码SHA/日志/部分输出保留。v4分开预算；没有放宽代码执行超时、沙箱或CPU总内存门槛。

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
nice -n 15 "$YUFORMER_POSTTRAIN_CPU_PYTHON" \
  "$YUFORMER_ROOT/tools/reconcile_code_reward_variants.py" \
  --source "$YUFORMER_ROOT/data/posttrain/taco-reward-prepared-20261204-v1" \
  --out "$YUFORMER_ROOT/data/posttrain/taco-reconciled-20261205-v4" \
  --memory-config "$YUFORMER_ROOT/sft/configs/posttrain_cpu_pipeline_v2.json"
```

已有attempt正在运行或输出存在时不得重跑该命令。未来新代码奖励源也须先完成变体门禁再进curation；原始事件完成不能充当已治理源资格。预训练和完整4K→16K→64K资源交接门禁不受本轮CPU准备改变。


当前实际结果：TACO v4于04:31完成，24835唯一、3122candidate/21713review，440冲突组隔离、99原candidate降review。该次源构建使用Git b316383中的09a971独立工具，保留实际源码身份；当前共享helper的stdio指纹与其一致。APPS/MBPP首attempt漏literal-call assertions/setup而KeyError退出，失败保留；修正后的新v3于04:48完成5464唯一、701candidate/4763review，无重复。当前helper分别编码stdio tests及MBPP assertions/setup，teacher solution不参与有效测试指纹。

正式入口现由`validate_reward_source`强制核验重建marker、完整输出/DB SHA和raw/unique/decision计数。curation以原source决策建立跨源canonical奖励定义索引，避免后续privacy/benchmark review改变隔离判断；已有CONFLICT_REVIEW_ONLY或不同有效奖励的题族整族隔离，不能经另一源重入。独立审计从全部冻结源再次建立索引并实际解码选中asset核对。两处共同绑定raw任务正文映射，防止starter code改变canonical键。完整源25517题族/452个待隔离；这不是语义矛盾数量。

修复版V3 owner758333/curation758335已于04:56启动，原V2独立契约审计虽然完成，P038仍须新curation+独立审计通过后才可更新候选门禁；其它内容/监督配方/GPU门禁独立存在。新raw代码源即使原preparer返回STRUCTURAL，也必须先执行重建工具，不能直接进入curation。
