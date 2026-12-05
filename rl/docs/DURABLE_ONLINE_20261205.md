# 持续CPU online runner的实际范围

[`durable_cpu_online.py`](../scripts/durable_cpu_online.py)已把持久journal真正接入多轮CPU GRPO，使用独立native缓存rollout副本、整G组、严格lag0、有限补采样、真实Adam与完整native CPU checkpoint。它是可调用的单机CPU runner API，不是已合格的GPU/RPC服务，也没有启动正式后训练。

初始化先完成一次既有CPU更新形成Adam基线，之后每次真正更新都由journal事务绑定。任务ID绑定run、版本、prompt、逻辑worker、游标和ordinal；采样使用显式不可变task seed，本轮runner的原native worker Generator保持未使用，其状态仍由native checkpoint保存。并发wave最多填满所需非零方差组；不无限生成旧策略样本。

零方差任务的完整结果与采样计数保留，和实际参与优化的组一起绑定下一份checkpoint，避免在补采样后故障丢游标或重复算更新。基础设施错误按分类有限重试，不能写成reward=0。该分支的定向资格仍待补齐：当前实际八更新控制中零方差组为0，不能声称已验证全部重采样故障路径。

## 文件和恢复顺序

1. 收齐完整任务结果，journal持久化PREPARED，之后才执行optimizer更新。
2. 安装新权重并核验全部worker SHA ACK，保存完整native CPU checkpoint及task/result绑定。
3. fsync并原子发布`latest.json`指针，再提交journal消费事务。指针是恢复入口，不能先提交消费再写指针。
4. 恢复实际加载指针指向的actor/Adam/reference/RNG/游标。若它仍是旧版本，回滚不确定事务并重放保留结果；若已指向完整新checkpoint，则只补记消费。未发布指针的完整checkpoint作为orphan保留，不自动删除或当最新训练状态。

初始化未完成的目录拒绝冒充可续训run；旧指针/marker SHA、source、配置、reward/reference与完整tensor payload任何不一致均拒绝。只在本机文件系统使用已验证SQLite WAL，不将队列数据库放在仓库NFS。

## 当前实测

[多轮回执](../../report/metrics/rl_durable_online_cpu_20261205_v1.json)于08:59UTC通过，28.2570秒。每个场景从共同基线做8次持久更新到版本9；包括3次更新后的正常重启，和4次真实自有CPU子进程SIGKILL：首个结果已提交、optimizer已更新未保存、完整checkpoint未发指针、指针已发未记journal。所有最终参数最大差0、Adam及采样/更新计数精确一致，16任务DONE、8更新COMMITTED。最后一种恢复只再更新7次，其余中断场景重放后更新8次，没有把已提交更新再step。

[13项专项CPU检查](../../report/metrics/rl_durable_online_unit_cpu_20261205_v1.json)4.54秒通过，验证任务seed/版本/游标、非法预算、CUDA显式隐藏、路径保护、配置身份及真实更新中原native sampler RNG不被使用。它们独立于184项主检查和组件工具控制，不重复累计。

模型仅21696参数，合成reward只用于协议；没有自然语言/STEM能力、GPU吞吐或长期负载结论。GPU/FSDP/native DCP、非零lag/逐token概率校正、RPC/跨设备权重传输、多节点和断电恢复仍未合格；需要完整pretrain能力链及资源交接后另行验证。
