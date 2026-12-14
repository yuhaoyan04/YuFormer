# 后训练V78完整回归与接力诊断

日期：2026-12-14。当前源码已完成两组顺序独占CPU回归：SFT/工具615项、46子测试；RL454项、16子测试，合计**1069项、62子测试**。两组420计划pins、各423运行时pins；排除各自计划后422共同身份完全相同，361份待发布公开仓库源码SHA一致，before/after稳定且无遗留子进程。完整指标与源码map见[资格JSON](metrics/posttrain_cpu_qualification_20261214_v78.json)。本结果不构成真实数据或生产GPU放行。

## 修复与实际失败

source producer现在把同sample ID却不同内容作为致命错误，回滚并关闭输出；不同ID的相同对话仍按既有规则去重。基线身份负例1PASS/1FAIL，修复后2PASS；真实候选数据是否包含该冲突尚未由此证明。当前数据必须按新源码身份重建，不能继承旧资格。

新增真实tiny schema4 pool停机端到端回归：优雅停机完成当前reward而不领取下一任务；强制停机保持原10秒deadline、非零退出且不发布partial READY；完整owner重启推进journal epoch并丢弃旧epoch speculative任务，以新task/新draw恢复同prompt。不能把owner重启写成worker-only attempt2。两个早期失败夹具分别错误期待旧任务attempt2、复用全局唯一seed/cursor，均保留失败后修正。独立2PASS已作为Main RL中的两项重跑，不能再加到1069。

RL完整B第一次尝试未进入pytest：队列继承FSIZE hard8MiB，子进程preexec要求64MiB而被拒绝。原runner和测试未改，从新父进程设置soft8MiB/hard64MiB后执行新的a2；未提高继承hard、不降低17/32GiB准入、树RSS8GiB或600秒上限。a1执行0测试；a2真实454/16通过。

## 数值与独立数据链

[可重现数值实验](../experiments/e7_posttrain_numerics/README.md)覆盖tiny模型24条件：两个profile、FP32/BF16、两种prompt长度与三种prefill分块。FP32选中logprob216项满足既有容差；生产flags BF16的最大logit差0.015625，采样LP差0.00847149、teacher LP差0.00837517、KL约1.524e-5、TV约0.00200336。BF16尚未定义验收阈值，未放宽现有容差；tiny CPU与有限误差不代表完整1.52B/GPU数值通过。便携脚本重复与封闭overlay结果相同，仍计24条件。

独立持有FD producer→global链3项合成测试通过，51条输入归为49组/50条输出，SFT/RL train均非空。消费者在创建输出目录前，对同一持有FD完成流大小与SHA预检。该链执行闭包37文件，Main仍为30文件的旧数据链；问题预留、curation、生产issuer/封存及完整DAG尚未接通资格。

## 数据机械审计的实际边界

历史候选池新清单核对为90个JSONL、1,626,453行、14,540,436,463B；这些是metadata核对，不是全池内容验收。新流式审计器V2的合成9例实际为8PASS/1FAIL：同大小快速改写未必改变文件系统时间戳，纯stat身份检查不足；需解析pass再次计算内容SHA。SQLite临时文件还可能unlink后保持打开，目录枚举不能证明所有临时空间受控。实际候选记录未由该审计器读取，等待修复资格；不能生成虚假质量PASS。

真实数据六项release、全链重建/issuer/环境/封存、完整基模GPU parity/八卡吞吐/SIGKILL恢复、online rollout效率与正式能力改善保持OPEN。源审查、合成通过、单项status格式正确，均不能替代这些验收。

## 预训练阻塞

16K已完成，但阶段链在进入64K前因实际能力门禁失败停止；详见[诊断](PRETRAIN_STAGE_DIAGNOSIS_20261214.md)。正在区分微小短域回退与RepoQA生成/提取问题，不覆盖FAIL或绕过门禁。正式SFT/RL仍等待最终基模及资源交接。
