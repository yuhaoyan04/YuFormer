# 后训练缓存解码数值诊断

使用项目原生模型和真实 TensorCachedSampler，在两个 tiny 架构 profile 上比较 full-prefix 与 cached decode。矩阵为 FP32/BF16 × prompt17/31 × prefill1/8/32，共24条件；另有独立固定logits模型验证 EOS=0首步结束、mask、logprob和终止标记。正式模型的 QK normalization、SWA gate 和 tied embedding 开关映射到第二个profile，几何仍为6L/H256/4Q1KV/SWA16。

在已有合格的CPU测试环境中，从仓库根目录运行：

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 15 python experiments/e7_posttrain_numerics/diagnose_cached_bf16_cpu.py > cached-numerics.json
```

程序隐藏CUDA、将Torch CPU线程数设为1，不读取训练数据或checkpoint。正式训练资源租约期间由受限控制器执行，并沿用17/32GiB内存准入、child AS16GiB/tree RSS4GiB及600秒限制。脚本中的128MiB仅为tiny张量估算，不是进程内存限制。

输出包含24格的logit/选中token logprob误差、FP64诊断KL(full-prefix||cached)、TV、argmax变化和KV几何。采样参考保持batch=2；T=1、采样及训练目标函数不变。两处首次安装ACK使用sync_epoch=1，构造epoch=0。退出0只表示结构/EOS/finite检查完成，**不表示BF16容差、完整1.52B/GPU吞吐或模型能力通过**。FP32选中logprob仍用项目已有rtol=1e-5/atol=2e-6作外层校验；BF16门限和GPU验收须单独制定。

来源：独立Root CPU诊断同代码主体，源版本SHA3d254e8743a72cd723e1a42b0f836f0725236ec54a7ba6b50dafd20a5e9cf005；此处只移植仓库相对路径和说明文字，须独立执行核验后发布。
