# 科学推理补充源：当前准备范围

[NVIDIA OpenScienceReasoning-2固定revision](https://huggingface.co/datasets/nvidia/OpenScienceReasoning-2/blob/174b02c9cdf231f220765b2a1d5ece4550921894/README.md)为多领域合成问答/推理，条款CC-BY-4.0。实际单parquet15706815309字节及README均已完整验证，科学源加入时由250扩展至252唯一资产，新增GPQA/HLE后为259/259。Parquet metadata为1600812行/9 row groups，三列input/output/expected_answer；repo名称不代表每行都是science或已经正确。

## 已通过与实际完整输出

[适配器](../scripts/prepare_science_addon.py)严格分离think/final，正式65536 tokenizer按完整对话编码、一次shift计assistant目标；超32K不截断，未知/超预算字段保留review和原始来源。47项source控制已在当前308主CPU中重新通过，实际前8行完成tokenizer/schema/ledger校准，非代表性质量抽样。

每个raw行先登记最小prompt/reference契约；teacher坏格式/超预算失败仍可能揭示gold冲突。全部变体及失败行分别保留，prompt族参考不一致、exact dialogue判定不一致先review；普通不同回答质量差异不误杀另一条好teacher。SQLite位于本地scratch、独立8GiB RSS、原raw16/effective32GiB守卫、CPU1/CUDA隐藏、16MiB/s发布。原v1在观测800400行触发8GiB RSS失败；durable800000与400重放经独立资格后，新v3于22:10完整1600812行并完成重整/schema/文件字节核验。详见[故障与恢复](SCIENCE_READER_RECOVERY_20261205.md)。

最终boxed值与上游reference一致，只记MATCH_UPSTREAM_REFERENCE_NOT_CORRECTNESS。逻辑/科学正确性、问题无歧义和domain标签仍需审查。前缀中一条teacher解释自述另一个可行选项，已用[独立review配置](../configs/posttrain_science_content_review_v1.json)绑定原始row SHA保留review，不判断哪个科学答案正确；此review也传播到同内容重复项。

源只是结构候选，不自动合入V3、pack或签发训练release。完成后仍须全局SFT参考/内容review跨源传播、冻结基准、语义/组件split、监督token配方及真实GPU资格。语言/学科分类来自规则，不将行数或来源标签解释为精确监督token比例。

## 科学评测隔离进度

[GPQA官方](https://huggingface.co/datasets/Idavidrein/gpqa)固定83022cefff930aea54f654c0b282e74b9eeda5c6，CC-BY-4.0；[HLE官方](https://huggingface.co/datasets/cais/hle)固定5a81a4c7271a2a2a312b9a690f0c2fde837e4c29，MIT。用户本人接受两库访问条件后，现有账号实际均206且7/7完整资产验证，仅作为隔离参考、不进入训练。新参考目录及V3全1558716条文本扫描已完成，科学源全输出扫描单独运行；旧13类声明PASS不能继承为新增两库范围，见[科学基准说明](SCIENCE_BENCHMARKS_20261205.md)。历史403保留，不代接受条件或提交个人信息。

另调查的OpenCSG Fineweb-Edu-Chinese-V3许可标other，尚未下载；不能把多导出视图累加当独立数据量，也不能仅凭repo名或代码许可推断源文档可训练。

## 保留的异常

Hub SDK曾因既有ALL_PROXY SOCKS配置缺socksio失败；未安装/修改训练依赖，改用已有urllib HTTPS元信息路径成功。viewer first-rows返回501；有界64KiB Range页脚仅作元信息，随后仍等待完整文件与SHA验证才检查真实前8行。

source空记录反例实际40pass/1fail，Counter缺unique_records键；保留失败/source后补明确0，当前47项通过。它不是正式数据处理失败。完整异常和复用规则见P042/P043及[案例库](../../docs/engineering/INCIDENTS.md)。

## 2026-12-05实际整源终态

[完整源重整回执](../../report/metrics/science_source_full_reconciliation_20261205_v3.json)：1600812个raw refs/variants全部保留，1756条drop不输出；1599056条保留输出逐条schema核验。原raw判定candidate1585938/review13118；92参考冲突族185条原candidate转review后，最终candidate1585753/review13303。不能把重整前raw counter当最终候选数。最终SFT train candidate1569633、validation8064、test8056，剩余review均独立保留；不是全局训练准入。

新科学源仅candidate train已有9015674239个assistant目标，其中按记录zh标签加总44433005，约0.49284%。记录zh依据prompt+teacher的CJK阈值，不是精确中文token识别；该源直接全量合入会显著改变先前候选的语言/长度权重，须按实际目标token重新选配与重编码，不能按条数平衡。学科标签仍是source/rule，reference-final一致不保证推理正确。

独立跨来源审查22:20完成V3全1558716条，已读全部1600812原参考、92冲突族及13303待审teacher，0条新增overlay；仍未覆盖任意改写/科学真伪。科学源GPQA/HLE扫描在原守卫恢复准入后22:24启动、23:43实际终态：1599056保留记录中12条规范题面匹配同一HLE引用（4原candidate/8原review），budget0。新curation必须消费overlay并独立重审，不能直接训练。

匹配的HLE引用包含图像标记（contains_image=true）；本次只比较文本stem，不验证图像、同图同题或多模态正确性。新curation先保守隔离受影响文本题族，不能把文本标记写成图像污染证明。
