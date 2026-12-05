# 科学源跨来源参考与teacher审查

`tools/review_science_cross_source.py`补充科学源内部ledger之后的全池接口：同题原始参考冲突，以及已保留的非candidate teacher回答，不应通过其它来源、system消息或已知包装绕回候选池。它只生成review overlay，不编辑源、移动heldout、自动drop/promote或签发其余数据可训练。

## 输入与执行

输入为**实际完成并关闭**的科学源、冻结curation及其独立候选契约审计。工具先拒绝BUILDING/未关闭writer/SQLite sidecar/DB SHA错误，再验证tokenizer与curation→audit绑定。源码和所有输入marker在扫描中持续核验，数据库末尾重算SHA。

所有raw参考先入本地有界SQLite索引，包括teacher格式/大小失败的行；逐行核对0-based连续编号、raw rows、retained variants、source failures、unreservable和unique记录数。独立从全部raw参考重算冲突题族，核对源冲突表；源candidate仍落在冲突题族、review payload伪装candidate或teacher prompt/family不一致均拒绝。只读取review回答的完整payload，不把所有长candidate teacher加载到Python。

目标池逐片校验SHA/bytes/rows、split/branch/source/curriculum和candidate决策，SQLite唯一索引拒绝重复sample ID，并与完整独立审计及六类branch/split总数对账。全部用户轮次参与prompt检索；同一user→assistant pair保留reasoning/final完整文本，system变化不会绕过。仅使用既有明确source wrapper规则增加task-body alias，不猜任意前后缀。

匹配基于完整prompt的NFKC/空白规范化及精确teacher pair，**不声称语义等价**。例如x²/x2规范化碰撞也仅review。无法定位的raw prompt、未知包装、改写、reasoning缺失/改写及科学正确性保持未解决；未命中部分也不是训练release。

运行前保持原raw16/effective32GiB门槛、CUDA隐藏/nice15、本地scratch、单进程SQLite32MiB cache和3GiB RSS上限，源/目标各最多4M记录。新输出与scratch必须和输入互不包含；网络scratch拒绝。源DB仅在闭合证据后以readonly+immutable读取，scratch使用DELETE journal，不在NFS写WAL。

```bash
CUDA_VISIBLE_DEVICES='' /path/to/qualified-python tools/review_science_cross_source.py \
  --source /path/to/complete-science-source \
  --corpus /path/to/frozen-curated-pool \
  --audit /path/to/independent-candidate-audit.json \
  --out /path/to/new-review-attempt \
  --scratch /local/scratch/new-review-attempt
```

`members.review-only.jsonl`仅含sample ID、来源/split和审查原因，不公开题目/参考答案。`review_status.json`完成时仍明确`final_data_release_issued=false`；失败保留FAIL marker与已有诊断输出。

## 已验证的范围

[v3合成控制](../../report/metrics/science_cross_source_cpu_controls_20261205_v3.json)：**25项/1.08秒**，独立于当前308项SFT/RL主套件。v1的20项/v2的23项历史控制已包含在25中，不累计。覆盖坏teacher的冲突gold、system和已知包装、好teacher不因另一回答被review而误杀、完整账目/内部状态、篡改文件/审计、重复ID、预算和网络scratch拒绝。

[真实前缀接口](../../report/metrics/science_cross_source_real_prefix_20261205_v2.json)：此前真实完整字节下载的首8行及已关闭prefix DB，重新绑定原始行SHA、原pre-ledger记录SHA、源决策和题族；system变换匹配，改变回答的控制不匹配。8行不是代表性抽样、整源扫描或新增8项单测，也不证明teacher科学正确。

2026-12-05新source v3实际22:10完整1600812行；新cross v2实际22:20完成[全池审查](../../report/metrics/science_cross_source_full_review_20261205_v2.json)：全部1600812原始参考、92冲突族、13303待审teacher，扫描独立审计绑定的V3全1558716条/六类branch-split，新增review overlay0。零匹配仅限声明的完整prompt/参考族/exact teacher策略；不证明语义改写或科学正确，也不发布补集可训练。

旧cross v1因source v1内存失败而依赖拒绝，原attempt/源码和日志保留。新配置`posttrain_science_cross_review_pipeline_v2.json`依赖恢复后的science v3真实终态及原内存门槛；控制器已PASS。27辅助（16近重/11阶段）与25跨源控制独立于主308项，历史6/22等子集不累计。新curation仍须显式消费本review overlay并独立审计；GPQA/HLE科学源扫描、内容/语义组件、监督token配方/final pack及真实GPU后训练继续独立。

工具每300秒或阶段切换发布进度，正常SIGTERM转为失败标记；SIGKILL后仍需外部控制器退出与文件状态核对。25项包含中断及扫描期输入变化控制。排队及运行期间冻结其绑定的代码/config/资格，直到实际终态。
