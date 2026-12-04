# 后训练并行准备进度（2026-12-04）

采样时间：2026-12-04T08:53:05.061526+00:00。正式pretrain继续运行；未启动正式SFT/RL，所有准备worker隐藏CUDA。

已校验下载 **207/214** 个文件，约 **13.712 GB**。Infinity7个401文件仍使原attempt保持INCOMPLETE；替代中文源独立完成，不伪造原源成功。

**62项CPU测试通过**（14.39秒）。真实tiny SFT20更新/精确恢复、tiny GRPO80更新的早期结果继续有效；新增全局切分/污染扫描、真实下载代码gold和三类负对照、二进制打包游标与TorchTitan SFT候选adapter对拍。

## 数据处理快照

| 来源尝试 | 状态 | 实际源行数 |
|---|---|---:|
| alpaca_zh | STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE | 48818 |
| belle_zh | STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE | 917424 |
| codeforces | STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE | 10024 |
| coig-review | STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE | 44694 |
| dapo_math | STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE | 1791700 |
| opencoder | STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE | 400404 |
| openr1_math | STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE | 93733 |
| openthoughts-v2 | STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE | 113957 |
| smoltalk | STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE | 624906 |
| ultrachat | STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE | 230975 |

代码奖励补充源实际处理5464行，局部gold/负对照通过候选701条，其余review。这是代码执行校准，尚未完成全局污染与题族切分；不是模型代码能力成绩。

全局归并：BUILDING_GLOBAL_CANDIDATE；已输入309000条源内唯一记录。
基准参考题数：{"apps_eval": 5000, "arc_eval": 4417, "ceval_eval": 13688, "cmmlu_eval": 11917, "gsm8k_eval": 1319, "hellaswag_eval": 10042, "humaneval_eval": 164, "ifeval_eval": 541, "math500_eval": 500, "mbpp_eval": 500}。参考数据从不进入训练集。

## 已实现与实际边界

- SFT使用独立TorchTitan候选adapter，保持原生参数名/权重绑定，支持segment block-causal、位置重置、assistant token归一化、分块CE和有身份的pack游标。CPU前向/SDPA梯度/分块loss对拍通过；Flex CPU只测前向，GPU反向、编译和性能未测。
- 原生KVcache、GRPO目标、严格版本队列及代码执行隔离已做CPU机制测试；完整GPU异步采样/权重传输/断点闭环尚未合格。旧verl/SGLang环境锁保持BLOCKED，未修改活跃环境。
- 首个全局池仍是结构候选。已发现DAPO包装提示与SFT裸问题的题族哈希可能不同；最终curation必须增加已知包装剥离和RL问题全文保留索引，完成前不能签发训练release。
- Codeforces不完整official tests、只有样例的APPS题、未知许可、疑似污染与隐私信息均需review。TACO补充下载/验证继续推进。
- 全部GPU训练入口须等待4K WSD→16K→64K完整链路与能力门禁结束；短暂空闲不等于释放资源。

[完整机器快照](metrics/posttrain_preparation_20261204.json)、[SFT准备说明](../sft/docs/PREPARATION_20261204.md)、[工业RL方案](../rl/docs/INDUSTRIAL_PLAN_20261204.md)。原始数据、权重与重型运行证据留在外部data/posttrain，不入Git。
