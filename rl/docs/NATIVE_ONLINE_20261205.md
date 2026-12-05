# 原生actor接入在线rollout与持久journal（CPU候选）

`rl/backends/torchtitan/yuformer_rl_ext/online_cpu.py`把已经验证的`RLTitanActor`接入现有cached decoder、strict-lag0队列及`DurableCPUOnline`。新文件位于原运行闭包之外，原rl/src、持久runner、pretrain后端及科学源活跃依赖字节均未修改。

`NativeOnlineCPUActor`用只读属性暴露core的配置、embedding、norm和RoPE供cached decoder使用，不注册第二份module，state_dict仍完整保留`core.*`、tied head及原生结构。rollout继续用完整softmax/temperature1与EOS0，不引入top-k/top-p概率口径差异。`response_actions`对齐prompt+response和右padding，复用S+1动作掩码；更新时使用分块projection及重算，而不是生成整批完整词表logits。

`NativeCPUOnlineGRPO`复用原有credits、版本/全权重SHA ACK、完整group和零方差重采样协议；更新前额外拒绝版本/权重不符、重复rollout ID、缺组/异题及无效概率。整个更新按真实动作token总数归一化，保留原2e-5 fresh logprob阈值、梯度finite/clip与KL规则；零方差组不执行weight-decay step。

native actor/reference/worker的完整配置（含projection chunk/recompute）、wrapper/actor/原生backend源码和模型YAML身份加入运行与checkpoint契约。只允许CUDA明确隐藏、单进程、CPU及≤1M参数的小模型；已初始化process group与显式GPU后端拒绝。这里的checkpoint仍是既有CPU reference torch.save容器，内容为原生权重键；不能称作DCP、GPU/FSDP或服务级恢复。

## 已执行的检查

[当前16项专项](../../report/metrics/rl_native_online_bridge_cpu_20261205_v2.json)在10.12秒通过：tied/untied及跨SWA窗口cached decode；EOS/prompt/padding动作概率与完整core logits对拍；不同prompt/response长度的实际Adam更新对照；错误行为概率/版本/权重/重复ID/零方差不更新；两种prefill开关下真实rollout→journal→3次持久更新→正常恢复→下一步参数/Adam精确一致；chunk配置漂移恢复拒绝，以及构造后改变CUDA可见性/初始化process group的运行期隔离反例。16项不与下一版主套件重复累计。

`tools/qualify_native_rl_online.py`使用原诊断harness的隔离module实例，替换该实例的service builder与子进程入口指向新native actor；原harness文件和其它进程不变。wrapper与原harness均需source pin。实际诊断包括8次连续journal更新、正常重启、无关全局RNG容器fresh对照，以及RESULT_COMMITTED、OPTIMIZER_UPDATED_BEFORE_CHECKPOINT、COMPLETE_CHECKPOINT_BEFORE_POINTER、POINTER_PUBLISHED_BEFORE_JOURNAL_COMMIT四种自有CPU子进程强杀。是否通过必须读取新`native_qualification.json`，不能继承旧研究模型的强杀PASS。

GPU/FSDP2/NCCL、异步原生DCP、跨节点/RPC、非零lag与长负载仍未合格；真实1.52B模型和后训练能力必须等待实际pretrain完整链及资源释放，再做独立资格。当前性能数据不外推GPU吞吐或最终能力。

实际新诊断已通过：[8次连续持久更新及四种强杀](../../report/metrics/rl_native_journaled_online_cpu_20261205_v2.json)，38.3757秒，最终policy version9（bootstrap1+durable8）。正常重启、不同无关Python/NumPy RNG容器fresh对照及4个实际SIGKILL场景全部参数差0、Adam与sampler/update计数精确一致。开启prefill compute reuse，EOS0。不是GPU/native DCP/断电资格；关闭prefill路径目前仅有上述正常恢复专项，不继承开启路径强杀结论。

运行期检查持续验证actor/reference/全部sampler仍在CPU、CUDA保持隐藏且无process group；不能只在构造时验证一次。最初14项/306主套件及其实际强杀回执保留为历史版本，当前新16项和重测以实际最新source pins为准。

[当前主套件v25](../../report/metrics/posttrain_cpu_qualification_20261205_v25.json)308项84.71秒通过，上述16项已包含，3subtests同样已包含。历史v24 306项与v1 14项不重复累计。
