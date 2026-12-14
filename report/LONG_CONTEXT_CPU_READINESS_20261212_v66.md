# 长阶段观察合同与实际RoPE CPU复核：V66

正式PT最近完整检查仍为2026-12-12 00:46UTC，212520步、92.2504%、4K decay，九域宏CE2.162971735且近期九域改善。本轮没有额外巡检、占用GPU或修改114项冻结执行输入。下一检查仍12:46UTC。[最近训练报告](https://github.com/yuhaoyan04/YuFormer/blob/018d19ddd64cd200913f1fe2684526b237e473c2/report/PRETRAIN_HALF_DAY_REVIEW_20261212T0046.md)。

运行时代码保持V64的755项/29子检查、282个仓库source pins；本轮没有新的Main组合回归或GPU资格。新增的是独立阶段合同的38项合成测试，以及调用实际production RoPE函数的CPU观测。[机器摘要](metrics/long_context_cpu_readiness_20261212_v66.json)、[精确源码快照](../ops/posttrain_snapshots/20261212_long_v66/README.md)。

## 阶段合同和真实collector缺口

V5合同严格检查整数类型、外部固定身份、attempt关联、阶段预算、warmup/stable/decay边界、native/LR/validation绑定和失败优先级。38项纯stdlib合成测试通过，采样RSS22,896,640B/1次；不是实际collector集成或训练健康结论。V2–V4是静态审查后修订的未运行草稿，不记作运行失败。

三份现有producer源码映射确认：长阶段观察器检查六标量、164个Adam counter和164个LR group，但不检查8rank RNG或完整张量metadata结构，也不输出权威active stage或attempt/identity完整绑定。固定4K的完整native验收不能填补该缺口。九域validation watcher覆盖三种长度，但`observed_during_attempt_id`允许同run旧attempt事件；转换时必须保留这个语义，不能写成事件均源自当前attempt。未来实际collector还需权威阶段选择、外部identity、完整long-native验收与同阶段validation关联，P201保持OPEN。

旧源码清单存在一条bytes误记和三条过期绝对路径。root按显式清单重建13个源码副本，实际SHA全部与原声明一致；这次修正的是路径/大小元数据，不是训练代码漂移。旧错误清单及失败尝试保留，后续资格只认新manifest。

## RoPE真实生产函数的CPU观测

生产调用链使用base5M、head dim64、实际rotary dim20（10对），其余44维不旋转，Float32角度表。旋转布局为split-half。V1探针的shape问题在执行前发现、未运行；V2实际执行后与参考偏差约3.8–5.2，核对发现参考把输出错误写成交错布局，配对norm检查也沿用该错误。该现象不能作为生产实现错误的证据，原始观测保留。

V3使用独立Complex128复数乘法参考，验证零相位、四分之一转、shape和pair norm四项不变量，并在CPU实际调用production函数。source SHA未变，Torch2.14.0+cu126，CUDA未初始化，outer/child=0、pins稳定、无残留子进程。采样进程树RSS561,901,568B/21次；script模式passed字段为0，四项检查由输出独立复核，不能伪称pytest计数。

| 上下文容量 | Float32角度表最大绝对误差 | Float32 Q/K最大绝对误差 | BF16 Q/K最大绝对误差 |
|---|---:|---:|---:|
| 4096 | 1.46596e-5 | 2.16997e-5 | 0.00795782 |
| 16384 | 4.66463e-5 | 0.000103102 | 0.0126233 |
| 65536 | 0.000170018 | 0.000395764 | 0.0117110 |

误差相对未round的Float64/Complex128参考；所测Q/K有限、44维suffix逐位不变，连续前129位置implicit/explicit结果逐位一致。选定位置覆盖至65535，不是所有训练position轨迹。没有预注册数值误差准入阈值，因此这些是测量结果及不变量通过，不是笼统数值/64K能力PASS。未运行完整TorchTitan模型、attention kernel、GPU长序列或checkpoint读取；长距离检索、位置敏感性、短能力回退和实际窗口/replay轨迹仍须独立验证。

## 信息与审核边界

只读源码也可能含本地运维控制字面量。一次root源码读取使这类值进入内部工具输出；未复制到报告、Git或CAS，不把“源码路径”视为自动可公开。后续运维helper先做不输出值的AST筛选，只提取允许的依赖路径；不重复打印原内容，也不为清理输出而修改正在使用的lease。事件记录只保留发生范围和处置，不保留控制值。

SFT/RL数据与正式门禁未因本轮改变：SFT1,608,542条候选、2,198,454,191监督targets，RL17571/132/208；语义、来源/use/teacher、去污染、正式混合、fullconstructor、真实1.52B dtype/DCP/GPU/HBM、异步rollout吞吐与最终能力仍OPEN。CPU验证不能替代这些验收。P203–P205新增为可复用工程经验，原失败不覆盖。
