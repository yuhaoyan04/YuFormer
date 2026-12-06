# Pack 必须绑定实际原始对话

V5自然32K train于2026-12-06T18:45:14UTC真实全编码exit0：52580条、703561559 serialized tokens、691930835 assistant目标，27671 real packs+1 padding pack，超长0。随后8K train已启动；这仍不是完整六split或最终混合的PASS。

现有内部审计覆盖二进制SHA、input/label一致性、边界、EOS、padding、映射与producer自有sample_ids.sqlite集合、监督窗口守恒。新增真实小样本反例中，同时改写合法assistant token及label并重绑文件SHA，或同时改写mapping ID与自有SQLite ID后重绑SHA，这些内部关系仍成立。它们无法单独证明与原始选中对话相等；既有旧审计回执保留原执行版本和范围。

[新独立审计](../../tools/audit_candidate_pack_origin.py)从manifest绑定的原始V5 corpus读取同一stage/split，以原独立shuffle的K路归并顺序逐条重新编码。实际比较：

- 每个pack内的原始sample ID及完整顺序，不以producer自有DB充当原始来源。
- 每条完整对话的全部input和assistant label span、原始元数据token数、真实对话边界和EOS/padding。
- 原source分别贡献的serialized/assistant目标，以及从原记录顺序重新构建的每个1048576-target窗口。
- 所有原始cohort文件SHA、packed二进制与audit_files SHA，扫描前后manifest原字节及文件stat。

仍复用已冻结的chat encoder定义与最终tokenizer，不称为第二套独立tokenizer算法。此版本专用于自然8K/32K基线；最终带短回放的混合需要新recipe identity和对应原始记录迭代器，不能绕过身份守卫直接继承当前自然stage证明。

原审计新增可选read-only mmap页表驻留释放，新审计每256 pack也释放自身token/target映射驻留；防止顺序扫描大映射后RSS随整个文件增长。使用[Linux MADV_DONTNEED](https://man7.org/linux/man-pages/man2/madvise.2.html)对自身只读映射操作，无文件写入、无POSIX_FADV_DONTNEED文件缓存回收请求、无系统drop_caches。小样本测试完整重核验所有字节不变；实际32K worker早期观测RSS593588224bytes、VmHWM784646144bytes。该早期观测不是全程峰值证明，外层每30秒核对VmHWM并以3GiB拒绝。

新14项CPU控制2.68秒通过，包含两个真实自洽重绑反例、原source增删/重排/回答/计数/归属/heldout/RL变更、tokenizer/manifest身份及映射释放字节不变。先前v1的13项被v2覆盖，不累加两次。实际全六stage/split独立审计在`data/posttrain/v5-full-pack-origin-audits-20261206-v1`运行；每项只在producer真实exit0、manifest SHA吻合及原raw16GiB/effective32GiB准入后启动。一个审计child与一个encoder合计最多两个重CPU worker，nice15/CUDA隐藏/OMP/OpenBLAS1。

单项调用（必须使用新的out回执，先核对实际encoder终态及原内存准入）：

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
TOKENIZERS_PARALLELISM=false PYTHONPATH="${YUFORMER_POSTTRAIN_DATA_DEPS}:sft/src:rl/src" \
nice -n 15 "${YUFORMER_DATA_PYTHON}" tools/audit_candidate_pack_origin.py \
  --manifest "${YUFORMER_POSTTRAIN_SCRATCH}/v5-full-reencoding-baselines-20261206-v1/32k_train/manifest.json" \
  --corpus data/posttrain/curated-20261206-v5 \
  --tokenizer tokenizer/tokenizers/m3_20261020/yf-64k-bpe/tokenizer.json \
  --out "${YUFORMER_NEW_ORIGIN_AUDIT_RECEIPT}"
```

该检查证明精确来源保真与监督计数，不判断回答科学正确性、配方质量或模型能力。最终完整记录配方/32K短样本、完整训练release及GPU SFT/RL资格仍未签发。


19:11实际更新：自然32K train完整原始来源审计真实exit0，全部52580条/703561559序列tokens/691930835目标精确一致；其余阶段尚未全部审计。P059原Git a4e9374的内部auditor也已实际复跑两个重绑fixture，均接受，当前来源检查均拒绝，fixture字节未变；[精确历史源码反例](../../report/metrics/posttrain_p059_historical_pack_scope_negative_20261206_v2.json)记录Git/SHA/输入。初次辅助glob误将pytest current软链作第二fixture，预检退出且未进入数据检查，原失败保留；v2显式排除软链再唯一绑定。


20:29全六阶段实际完成：producer及独立auditor外层均已实际exit0，1608542 SFT原始records、全部split2198454191目标、train2169058854。所有原始record到packed ID/order/input/label/边界/source窗口精确一致；P059整套实际保真验证完成。完整当前core319/3 subtests随后通过。最终带短回放混合仍需新的recipe与对应审计，不把自然stage资产直接当正式训练batch或科学正确性release。见[完整实证](../../report/metrics/posttrain_v5_all_sft_encoding_origin_full_20261206_v1.json)。
