# 重复prompt的组内prefill计算复用

实验模型820,480参数，4层/H128/GQA8Q2KV，部分RoPE/QK norm/门控SWA+全局层，FP32、单CPU线程。实际测量10.9968秒；[完整回执](../../report/metrics/group_prefill_reuse_benchmark_cpu_20261205_v1.json)。

| G | prompt长度 | prefill耗时比：旧/复用 | 含32输出token生成耗时比 |
|---:|---:|---:|---:|
| 8 | 32 | 2.821 | 1.076 |
| 8 | 128 | 6.605 | 1.458 |
| 8 | 512 | 6.773 | 2.463 |
| 16 | 128 | 11.306 | 1.755 |
| 16 | 512 | 12.495 | 3.361 |

每个prefill路径5次、整段生成3次，交替先后顺序、报告中位数；包含重复检测和私有KV提升/拷贝。实际embedding hook验证prompt前向token工作量从G×S降到S；只复用同一group内完全相同prompt的prefill计算。异prompt或G1回退原路径。
固定seed回答token/EOS一致；各设置prefill及独立decode最大logit差5.96046448e-07，最大behavior logprob差4.76837158e-07。14项专项CPU检查2.50秒通过，包含窗口1、分块1/3/128、不同decode token、权重变更和KV跨回答不能别名。

基类全局层为每个回答分配完整容量并原地写后续KV；不能直接把单份KV用zero-stride expand给所有回答，否则回答之间别名/写冲突。候选只复制已初始化prefix到每回答私有buffer，未初始化tail不复制且使用前由decoder覆盖；SWA历史单独clone。没有paged KV、跨请求prefix cache或KV存储节省。

代码位于[实验policy](../experiments/group_prefill_reuse_v1.py)。已接入持续CPU runner的显式prefill_compute_reuse选项，源码/布尔配置纳入run及native checkpoint身份；恢复时切换选项拒绝。当前15项runner专项6.03秒通过，含实际前向工作量和恢复开关拒绝；开启后8更新/普通重启及4次真实自有CPU强杀资格通过，参数/Adam/采样计数与同路径不中断控制精确一致。见[当前实测](../../report/metrics/rl_durable_online_cpu_20261205_v2.json)。旧13项及旧4次不与新版本累加。

这些CPU数值不是1.52B/H800吞吐结论，也没有测BF16 GPU kernel与权重传输。GPU后训练仍等待完整pretrain能力链/资源交接，再做logprob/吞吐/显存和恢复实测，默认开关保持关闭。

当前实现进一步用独立sampling_seed修复容器身份耦合：21项runner控制/7.02秒、开启复用8更新的fresh容器与4次强杀重新通过（v3/30.5078秒）；旧15项/v2为历史范围，不重复累加。见[当前持续runner](DURABLE_ONLINE_20261205.md)。
