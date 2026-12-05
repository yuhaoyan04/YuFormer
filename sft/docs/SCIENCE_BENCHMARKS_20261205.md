# GPQA / HLE：授权参考、变体目录与全池审查

用户本人完成两个HF库的访问条件后，现有账号于2026-12-05 15:18分别获得一字节206响应。固定版本7/7资产、282987670 bytes完整校验；09:44的403回执保留，没有覆盖历史或重新登录。它们只作隔离参考/评测，任何题目、答案、专家个人信息或凭据均不进入Git/训练。

| 来源 | 固定revision | 官方数据card许可 | 用途 |
|---|---|---|---|
| [GPQA](https://huggingface.co/datasets/Idavidrein/gpqa) | `83022cefff930aea54f654c0b282e74b9eeda5c6` | CC-BY-4.0及原访问条件 | 题面变体/canary隔离，后续独立评测 |
| [HLE](https://huggingface.co/datasets/cais/hle) | `5a81a4c7271a2a2a312b9a690f0c2fde837e4c29` | MIT及原访问条件 | 文本隔离；图文项保留标记 |

全项目唯一repo/revision/file资产覆盖由252/252扩展到259/259；逐attempt计数含旧401历史，不能当唯一资产数。原始文件、card和receipt均保留在`data/posttrain/science-benchmark-references-20261205-v1`，配置为`posttrain_science_benchmark_references_v1.json`。

## 真实完整参考目录

`tools/prepare_science_benchmark_catalog.py`先验证完整下载、逐文件bytes/SHA/receipt、固定repo/revision/use及原card许可，再解析。

GPQA main/extended/diamond分别448/546/198行，共1192行、546个upstream题目ID；子集重叠不当成更多独立问题。保留`Question`、`Pre-Revision Question`和`Extra Revised Question`的所有非空文本，1146个空可选变体明确计数。`gpqa_experts.csv`是人员资质/统计元数据，验证其header后不读取人员行，也不当成试题。HLE完整2500条包含2158个image字段为空的文本项、342个图像项；不读取answer/rationale/author或在目录中保存图片URL。

所有源canary单独作为metadata引用纳入隔离。实际3692个试题文件原始行产生4930个题面变体、3692个canary来源项；去重后3614个文本引用（GPQA1112题面引用+1 canary，HLE2500题面引用+1 canary），保留8622条文件/行/字段来源。引用数不是语义独立问题数，重复来源5008条全部留在ledger。

每个私有引用带独立schema、来源/许可/revision、上游ID、字段、文本SHA、question/canary类型、图像标记与`training_allowed=false`。ID绑定来源、item、类型、字段及完整文本；SQLite在新本地scratch，所有原始来源不变。输出`text.references-only.jsonl`和`variants.references-only.jsonl`只保存在外部data目录，公开[完整目录回执](../../report/metrics/science_benchmark_catalog_full_20261205_v1.json)只含计数/哈希/来源。

HLE图像项的文本引用不代表像素去污染。本项目当前为文本模型；后续若只评测2158个文本项，必须明确命名为固定revision文本子集，不能宣称完整官方HLE成绩。pretrain对新增基准的污染也未被本次后训练扫描认证。

## 全池审查与调度

`tools/audit_science_benchmark_overlaps.py`复用冻结的exact/canonical/multi-anchor策略，扫描完整记录的user/assistant/reasoning字段，不跨消息拼接命中。完整参考/variant哈希、外键与计数、候选逐片bytes/SHA/rows、重复ID和独立curation审计均对账。对科学源只读取真正完成后的已发布JSONL，包含candidate与review；不打开其活跃SQLite，也不声称覆盖被拒teacher的全部原始文本。

匹配或检索预算触顶均生成`overlaps.review-only.jsonl`；命中只代表需审查，不自动删题、移动split或promote。输出即使零命中仍不是语义/改写/图像无污染证书、benchmark分数或训练release。新增引用必须最终纳入新curation及独立审计，旧13基准/V3/pack的PASS不能扩充为GPQA/HLE覆盖。

`tools/run_science_benchmark_stages.py`在自己的独立module实例中限制既有CPU控制器只允许该auditor，原控制器源码及已运行的科学源/跨源进程均不变。配置`posttrain_science_benchmark_audits_v1.json`先扫描V3全部1558716条选中记录，再等待科学源与跨来源review实际终态后串行扫描全部科学输出；每阶段仍须原raw16/effective32GiB准入。失败保留，不自动重试/物化pack/发release或启用GPU。

V3实际第一阶段于16:15:18.824013 UTC完整完成1558716条/83个文件，matched/budget-review/review均0；见[真实全池回执](../../report/metrics/science_benchmark_audit_curated_full_20261205_v1.json)。这只覆盖声明的文本策略。原整体controller随后因科学源v1已失败而拒绝第二阶段，失败回执保留，不把整链写成PASS。

新`posttrain_science_benchmark_audits_v2.json`只审查恢复后的science v3输出，复用上述V3实际结果，不重复扫描；依赖新source与cross-source review真实终态，再经原内存门槛准入。新source修复/恢复见[说明](SCIENCE_READER_RECOVERY_20261205.md)。任何新controller启动后冻结其全部绑定字节和输入，状态以真实marker为准。

## CPU资格范围

- [目录25项/1.04s](../../report/metrics/science_benchmark_catalog_cpu_controls_20261205_v1.json)：修订/空变体/canary、人员与gold不输出、图文标记、字段/许可/哈希/完整资产、预算与中断。
- [审查17项/2.40s](../../report/metrics/science_benchmark_audit_cpu_controls_20261205_v1.json)：reasoning内修订题/canary、跨消息负对照、reference/variant绑定、重复ID、整池计数、闭合科学JSONL、活源拒绝、内存/网络scratch、输入变化/中断及预算触顶review。
- [调度6项/0.80s](../../report/metrics/science_benchmark_stage_cpu_controls_20261205_v1.json)：真实tiny CPU子进程的状态/源码/依赖/非零退出及原module不变、训练入口拒绝。

三组独立于当前308项SFT/RL主套件、既有跨来源25项及辅助27项，不重复累计。工具和真实目录准备通过不代替实际全池终态；P019公开能力测量、语义/组件、最终监督混合/pack与真实GPU后训练继续待完成。

## 科学源实际全池结果（23:43）

新v2实际完成1599056条/6文件，12条matched/review、budget0；均为train，原candidate4条/review8条，匹配的是同一个HLE规范题面引用，不能说成12个独立问题。见[实际全池回执](../../report/metrics/science_benchmark_audit_source_full_20261205_v2.json)与[准入阻塞及12个sample ID](../../report/metrics/science_benchmark_source_admission_blocker_20261205_v2.json)。匹配仍只限声明的文本规范策略，不推断科学真伪、复制来源或pretrain污染；原题/gold不公开。

源原始candidate标记未回写；新global/curation必须显式消费该overlay、隔离整个受影响canonical题族，并重做全部原13类+GPQA/HLE参考的独立选中数据审计。现有V3零命中、source完整schema或该扫描控制器PASS均不能签发这批science数据训练准入。benchmark controller801519/child815816已实际终态；原始源码/输入/输出SHA继续保留，新实现必须新attempt资格。

匹配的HLE引用包含图像标记（contains_image=true）；本次只比较文本stem，不验证图像、同图同题或多模态正确性。新curation先保守隔离受影响文本题族，不能把文本标记写成图像污染证明。
