# RL source provenance

当前可验证实现是仓库自研CPU机制路径，包含原生YuFormer缓存生成、GRPO目标、策略队列、verifier及持久任务/checkpoint事务；没有vendoring外部RL框架。实际CPU证明及边界见[持久投递说明](DURABLE_DELIVERY_20261205.md)和[动态报告](https://github.com/yuhaoyan04/YuFormer/blob/018d19ddd64cd200913f1fe2684526b237e473c2/report/POSTTRAIN_PREPARATION_STATUS_20261204.md)。

外部工业backend仍待资格。唯一版本状态源为[`backend.lock.json`](../backend.lock.json)，当前明确BLOCKED，不能把历史计划当可安装配方。固定verl commit `1876b06d0a3e4e71e06230be10af14492ca8a75b`的pyproject观察为Torch2.11/cu130、SGLang extra0.5.12；旧记录的SGLang0.5.20和Torch2.13/CUDA12.6不是已核验兼容组合。宿主R535及运行中pretrain环境不变。

选用新backend时须固定实际implementation commit、所有wheel/CUDA依赖、容器digest及宿主要求，在独立环境中完成资格后新建锁。verl latest V1文档不能覆盖v0.9.1/V0实现；`verl-recipe`当前REQUIRED_VERL与严格DAPO论文复现旧commit也分别记录，禁止混用后称严格复现。

YuFormer的QK norm、部分RoPE、门控SWA/全局层、QGKV布局与tied embedding须显式适配，不能伪装为标准Llama。adapter、配置、launcher保持独立文件及明确外部checkout路径；每次attempt绑定上游与本地源码、模型/tokenizer、实际SFT checkpoint、prompt/grader release、采样参数和全权重SHA。概率一致性、权重安装ACK、吞吐及恢复分别实测。

官方来源：

- [已锁定verl pyproject](https://github.com/verl-project/verl/blob/1876b06d0a3e4e71e06230be10af14492ca8a75b/pyproject.toml)
- [已锁定verl-recipe](https://github.com/verl-project/verl-recipe/tree/ba2464188fb3e5afc36f9ec4b0da8046881a075f)
- [verl V1异步设计](https://verl.readthedocs.io/en/latest/advance/v1_async_trainer.html)
- [SQLite WAL约束](https://www.sqlite.org/wal.html)

原生候选新增独立online_cpu适配文件，复用RLTitanActor和既有cached decoder/queue/journal，未改旧rl/src/driver或生产pretrain后端。原生配置、core.*权重及sampling/概率契约绑定完整CPU checkpoint，实际多步与自有子进程强杀资格见[原生在线说明](NATIVE_ONLINE_20261205.md)。诊断harness以隔离module实例复用，wrapper和原harness字节均绑定；原进程命名空间不变。CPU reference torch.save包含native keys不等于原生DCP/GPU资格。


2026-12-10 V63新增自研shadowCPU单worker DCP替换与有界POSIX Pipe；默认tiny v1 identity保留。主线739/25实际回归，含真实tiny GRPO更新、实际字节ACK与坏负载保旧head，未资格1.52B/GPU/fullconstructor或高吞吐。协议依赖当前固定Python/Linux实现，不声称公开跨版本framing标准。源码与失败链见[V63](https://github.com/yuhaoyan04/YuFormer/blob/018d19ddd64cd200913f1fe2684526b237e473c2/report/POSTTRAIN_SHADOW_DCP_AND_REVIEW_BINDING_20261210_v63.md)。

V64新增owned-worker工厂临时模型释放，真实tiny weakref及Main755/29通过；元数据资产复用是独立纯函数提案。GPU方案仅[后续设计](GPU_HANDOFF_DESIGN_20261210.md)，未改变外部backend锁和现有GPU未资格状态。
