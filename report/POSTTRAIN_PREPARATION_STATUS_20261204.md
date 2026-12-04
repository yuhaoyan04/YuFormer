# 后训练并行准备进度（2026-12-04）

采样时间：2026-12-04T12:48:39.660779+00:00。正式pretrain继续运行；未启动正式SFT/RL，所有准备worker隐藏CUDA。

已校验下载 **207/214** 个文件，约 **13.712 GB**。Infinity7个401文件仍使原attempt保持INCOMPLETE；替代中文源独立完成，不伪造原源成功。

**96项CPU测试通过**（24.48秒）。真实tiny SFT20更新/精确恢复、tiny GRPO80更新的早期结果继续有效；新增全局切分/污染扫描、真实下载代码gold和三类负对照、二进制打包游标与TorchTitan SFT候选adapter对拍。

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

全局归并：GLOBAL_STRUCTURAL_POOL_PREPARED_NOT_TRAINING_RELEASE；已输入2464780条源内唯一记录。
基准参考题数：{"apps_eval": 5000, "arc_eval": 4417, "ceval_eval": 13688, "cmmlu_eval": 11917, "gsm8k_eval": 1319, "hellaswag_eval": 10042, "humaneval_eval": 164, "ifeval_eval": 541, "math500_eval": 500, "mbpp_eval": 500}。参考数据从不进入训练集。

RL题目保留索引已完成：58282条源记录、52063道canonical题、6218个别名；1条无法可靠保留的题显式review，禁止进入RL训练。最终全SFT池匹配尚待执行。

CPU流水线：WAITING_FOR_MEMORY_HEADROOM。依赖按顺序为完整global池→curation→独立契约审计→8K train/validation/test打包；最多2个CPU worker。V2内存守卫同时要求raw≥16GiB、effective≥32GiB；仅信用clean inactive file的1/4、上限16GiB，不主动回收缓存。旧V1因raw-only守卫等待被停止，未启动子任务，源码/配置/失败证据已保留。该流水线不签发训练release。

TACO gold校准：BUILDING_CODE_REWARD_CALIBRATED_CANDIDATE，已处理6270/25443行、827条局部候选；全部测试与负对照校准完成后才能合入新的RL候选池。

真实2个CPU进程通过Gloo/DDP全局assistant-token目标对拍及原生同步DCP恢复。模型+AdamW+实际TorchTitan LR scheduler+游标+逐rank Torch/Python/NumPy RNG恢复后，下一次更新参数最大差异0.0；对独立串行目标差异4.66e-10。这不覆盖FSDP/NCCL、GPU异步保存或SIGKILL。

在线GRPO实际CPU闭环：60次AdamW更新、2个独立原生KV rollout worker、G8、每更新2组，策略版本60均获worker确认。版本预算+批事务将旧实现292组过期浪费降至0组；用时3.029秒。合成16题训练任务准确率25.00%→18.75%，接近随机，不能声称能力提升。

独立可学习正对照：固定提示的奖励类别概率0.240243→0.638636，60次更新、0过期组。只证明优化/同步机制可学习，不是数学、自然语言或held-out成绩。

## 已实现与实际边界

- SFT使用独立TorchTitan候选adapter，保持原生参数名/权重绑定，支持segment block-causal、位置重置、assistant token归一化、分块CE和有身份的pack游标。CPU前向/SDPA梯度/分块loss对拍通过；Flex CPU只测前向，GPU反向、编译和性能未测。
- 原生KVcache、GRPO目标、严格版本队列及代码执行隔离已做CPU机制测试；完整GPU异步采样/权重传输/断点闭环尚未合格。旧verl/SGLang环境锁保持BLOCKED，未修改活跃环境。
- 首个全局池仍是结构候选。已实现包装剥离、保留问题全文核验与短中文基准匹配；全量curation执行和独立审计未完成前不能签发release。低频64字符anchor仅加速检索，命中后仍核验完整题目，避免只凭boilerplate误杀。
- V2 metadata保留逐源许可与转换记录，重新计算变更消息的token；source cap的选择哈希与最终全局shuffle哈希独立，K路归并避免按源拼接和早期配比偏移。整数final匹配/Python AST仅是局部检查，不证明推理正确或代码可执行。
- Codeforces不完整official tests、只有样例的APPS题、未知许可、疑似污染与隐私信息均需review。Infinity官方网页device授权码已过期，等待用户准备好后刷新；未登录成功、未绕过访问授权。
- 全部GPU训练入口须等待4K WSD→16K→64K完整链路与能力门禁结束；短暂空闲不等于释放资源。

[完整机器快照](metrics/posttrain_preparation_20261204.json)、[SFT准备说明](../sft/docs/PREPARATION_20261204.md)、[工业RL方案](../rl/docs/INDUSTRIAL_PLAN_20261204.md)。原始数据、权重与重型运行证据留在外部data/posttrain，不入Git。
