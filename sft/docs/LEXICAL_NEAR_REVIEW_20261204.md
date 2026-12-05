# 后训练候选的文本近重复审查

独立工具为完成的V2候选池生成review关系图，不改变原语料或签发训练release。完整候选扫描尚待当前global V2归并、curation和独立契约审计完成。

算法参考[Stanford CS336的数据去重讲义](https://github.com/stanford-cs336/lectures/blob/main/lecture_14.py)：字符shingle、MinHash签名、LSH分带检索，随后复核Jaccard。理想独立minwise假设下，分带碰撞概率为`1-(1-s^r)^b`；本实现的有限仿射哈希与真实语料不保证满足该理想假设，检索仍可能漏掉近邻。下面的实验是固定输入的经验结果。

实现与配置见[审查工具](../../tools/review_posttrain_near_duplicates.py)、[可控检索实验](../../tools/qualify_posttrain_lexical_review.py)、[参数](../configs/posttrain_near_review_v1.json)。使用32个模素数仿射哈希、8组每组4个签名、字符5-gram，默认精确Jaccard阈值0.85。向量化计算按4096个shingle分块；SQLite与shingle LRU各约64MiB缓存，scratch使用独立本机存储，输入最多200万条、每条64KiB。候选bucket、候选总数和RSS均有上限。

NFKC和去空白只用于检索；不做数字占位符替换，保留规范化后的大小写和运算符。NFKC也可能将`x²`和`x2`映射成同样的检索文本，数字/条件改动也可能产生很高的Jaccard。因此即使Jaccard=1，输出仍为review，最终剔除或合并由语义复核和新release决定。

哈希相同只触发候选检索；只有完整规范化shingle集合的实际Jaccard达到阈值才写入边。跨split、跨SFT/RL边单独计数。热门bucket溢出会把此前和随后成员全部列入待审；候选总量、长正文或极短正文超预算也保留unresolved。源文件SHA、行数、字节、stat、配置及实现变化都会阻止生成完整图。检索预算导致未比较的关系需要继续处理，不能把未命中解释为语义无重复。

已通过针对性CPU反例：独立Python大整数哈希对拍、Unicode、数字/运算符差异、哈希碰撞、跨split/branch、LRU上限、热门bucket早期成员、总候选/记录上限、重复ID、完整文件扫描及源变动拒绝。16项近重复测试与6项候选DAG测试分开于145项SFT/RL测试计数。

首次可控实验从固定revision的MMLU和MMLU-Pro各选500个不同参考题，构造单字符局部扰动；1000组独立计算的Jaccard均≥0.85，检回各自原题1000/1000。它使用模拟split标签，不训练模型，不测语义等价、真实改写召回、百万级性能或下游能力。实验计时区间与环境版本在后续回执中明确记录。

待V2独立审计通过并满足原内存准入后运行：

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
PYTHONPATH="$YUFORMER_POSTTRAIN_DATA_DEPS:$YUFORMER_ROOT/sft/src" \
nice -n 15 "$YUFORMER_POSTTRAIN_CPU_PYTHON" \
  "$YUFORMER_ROOT/tools/review_posttrain_near_duplicates.py" \
  --corpus "$YUFORMER_ROOT/data/posttrain/curated-20261205-v3" \
  --config "$YUFORMER_ROOT/sft/configs/posttrain_near_review_v1.json" \
  --out "$YUFORMER_ROOT/data/posttrain/near-review-20261204-v1" \
  --scratch "$YUFORMER_POSTTRAIN_SCRATCH/near-review-20261204-v1"
```

`near_edges.review-only.jsonl`记录相似边，`unresolved.review-only.jsonl`记录未充分比较的成员，`near_review_status.json`绑定输入和实现。scratch SQLite保留可复核检索索引。下一步需要人工/语义判断、近重复关系分量的split隔离、真实assistant目标token配比，以及最终GPU训练资格。

P038发现原V2的代码奖励重复变体后，真实全池检查改为等待修复版curated-20261205-v3及同版本独立审计；原V2即使契约审计PASS也不作为正式数据准入。

共享短提示及奖励source门禁变更后，已重新在新SFT源闭包下运行[新v3检索控制](../../report/metrics/posttrain_lexical_near_retrieval_control_20261205_v3.json)：仍1000/1000组局部扰动配对检回，index/query1.1835秒，完整耗时与环境以回执为准。旧v2保留为历史证据，不将两个1000相加为独立召回结论。真实全池仍等待curated-20261205-v3完成。
