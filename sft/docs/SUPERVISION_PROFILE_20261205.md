# 候选监督权重盘点

行数cap不能决定实际loss权重。初始8K候选中两份中文来源占14.5万行，却只有约1.41%的assistant目标token；新加入的Infinity各config也不能从目录中英标签推断最终语言比例。正式配方冻结前，必须对已选记录按监督目标重新盘点。

独立工具[`tools/profile_curated_supervision.py`](../../tools/profile_curated_supervision.py)只读扫描已完成的候选池。它要求同一`curation_status.json`字节SHA绑定的独立契约审计PASS，重新核验全部选中分片的字节SHA、行数、stat、路径与记录cohort，并分别对账curation的stage/source计数及独立审计的source计数。它不导入或修改当前被DAG冻结的SFT模块。

输出按branch、stage、split、source、task、metadata language、是否具有非空`reasoning_content`、assistant中文字符band及license cohort聚合。记录数、序列/提示token和assistant目标token分开报告。RL没有监督回答时目标为0，不能混作SFT监督规模。

统计口径必须同时保留：

- assistant目标数是已审计metadata的精确加总，没有再次编码。最终pack仍需用冻结tokenizer全量重算。
- `metadata_language=zh`对应的是这些记录的全部assistant目标，不能把中文用户题、英文teacher推理误称为中文监督token。
- 非空`reasoning_content`对应整条记录，包括最终回答和控制token的目标。它不是精确thinking token份额；字段为空也不证明回答没有隐式推理。
- 中文字符band仅统计assistant的`content`和`reasoning_content`中U+4E00..U+9FFF基本汉字，分母为包含空白的Unicode字符数。它排除CJK扩展字、tool-call JSON和chat delimiter，不能作为语言识别或token比例。tool调用目标仍包含在整条记录的assistant目标数内。
- 数学正确性、许可适用性、语义近重及split关系组件仍需独立判断，统计工具不自动promote/drop记录，不签发训练release。

21项CPU反例检查覆盖中文prompt/英文推理的错位、空reasoning字段、零RL监督、基本汉字与扩展字/工具参数的范围、独立计数错误、旧审计身份、同大小内容变化、扫描后文件再变化、超长行、group上限和路径逃逸。见[资格回执](../../report/metrics/posttrain_supervision_profile_cpu_20261205_v1.json)。这些是工具的合成控制，不是V2真实全池扫描结果。

实际V2全池须等候选DAG及独立审计成功退出后再执行，并保持原raw16GiB/effective32GiB内存准入；命令不等待、不下调门槛，拒绝时留待后续符合原守卫的时刻重试。单worker RSS上限1GiB，最多200万记录/2万个cohort，每行最多8MiB，输出attempt不可覆盖。源码/审计/父状态/内存策略与config SHA在扫描末尾重新核对。

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
nice -n 15 "$YUFORMER_POSTTRAIN_CPU_PYTHON" \
  "$YUFORMER_ROOT/tools/profile_curated_supervision.py" \
  --corpus "$YUFORMER_ROOT/data/posttrain/curated-20261205-v3" \
  --audit "$YUFORMER_ROOT/data/posttrain/curated-20261205-v3.contract-audit.json" \
  --memory-config "$YUFORMER_ROOT/sft/configs/posttrain_cpu_pipeline_v2.json" \
  --out "$YUFORMER_ROOT/data/posttrain/supervision-profile-20261205-v1"
```

下一步根据真实盘点结果选择混合权重，并验证全局assistant目标token窗口、8K→32K课程和短样本replay；不是看到盘点PASS即可开始SFT。GPU仍须等待真实4K WSD→16K→64K完整能力链及生产后训练资格。

P038发现原V2的代码奖励重复变体后，真实全池检查改为等待修复版curated-20261205-v3及同版本独立审计；原V2即使契约审计PASS也不作为正式数据准入。
