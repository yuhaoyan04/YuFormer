# SFT候选框架来源与资格

运行栈沿用当前锁定TorchTitan v0.3.0与已合格的Torch2.14环境，不修改其安装或生产源码。
`backends/torchtitan/yuformer_sft_ext`是新增独立package，复用项目已有的
YuFormerTitanModel、FSDP2 parallelize、GuardedOptimizers、durable DCP writer和RNG函数；
通过`YUFORMER_PRETRAIN_ADAPTER_ROOT`声明外部来源。研究模型通过`YUFORMER_MODEL_SRC`声明。
这些路径的所有Python内容进入SFT运行身份，旧checkpoint身份不能随路径同名而复用。

新增部分包括segment-aware packed attention、二进制pack/mmap reader、全局pack游标、
SFT assistant-target计数、逐rank RNG与游标/scheduler对账、逐cohort heldout NLL/PPL。
保留pretrain的`core.*`权重名称、QGKV布局、QK-RMSNorm、部分RoPE、SWA门控及权重绑定。
初始base只加载模型；SFT自身断点恢复全部训练状态，拓扑变化目前拒绝。

CPU已验证候选Config/owner/loader/model可构造、SDPA packed logits与梯度、
TorchTitan ChunkedLossWrapper与完整CE/梯度等价、打包S+1单次shift与EOS=0、
padding packs和严格游标恢复。Flex CPU仅前向对拍，PyTorch不支持其CPU反向。
CUDA分支显式compile Flex而不是依赖eager调用；GPU kernel/AC/FSDP组合仍未运行。

正式门禁仍包括H800八卡数值/持续吞吐、真实DCP SIGKILL恢复、完整base准入、
独立数据质量release与冻结下游baseline协议。`qualification`配置和PASS_CONFIG_PREFLIGHT
都不是正式训练PASS；尚无SFT模型能力成绩。

数据CPU额外依赖pyahocorasick2.3.1安装在独立target目录，官方PyPI wheel SHA见
`configs/posttrain_data_environment.lock.json`；没有安装进活跃pretrain环境。
官方接口依据：[TorchTitan](https://github.com/pytorch/torchtitan)、
[PyTorch FlexAttention](https://docs.pytorch.org/docs/stable/nn.attention.flex_attention.html)、
[pyahocorasick](https://pyahocorasick.readthedocs.io/en/latest/)。

2026-12-04 11UTC：新增V2curation/任务保留索引/全局shuffle reader/真实二进制物化及独立审计，运行来源见动态后训练机器快照。2CPU rank原生DCP资格包括实际TorchTitan LRSchedulersContainer，逐rank RNG/游标及下一更新精确恢复；不是GPU异步资格。初始8K候选流水线对源码与配置冻结；隔离依赖仅安装到`/opt/yuformer-posttrain-data-deps`，wheel SHA见data环境锁，活跃pretrain环境未变。HF官方device flow尝试遇到SOCKS依赖和授权码过期，未成功登录，凭据不入仓库。
