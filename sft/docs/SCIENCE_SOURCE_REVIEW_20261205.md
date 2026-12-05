# 科学推理补充源：当前准备范围

[NVIDIA OpenScienceReasoning-2固定revision](https://huggingface.co/datasets/nvidia/OpenScienceReasoning-2/blob/174b02c9cdf231f220765b2a1d5ece4550921894/README.md)为多领域合成问答/推理，条款CC-BY-4.0。实际单parquet15706815309字节及README均已完整验证，原扩展250加新2资产当前252/252唯一覆盖。Parquet metadata为1600812行/9 row groups，三列input/output/expected_answer；repo名称不代表每行都是science或已经正确。

## 已通过与正在运行

[适配器](../scripts/prepare_science_addon.py)严格分离think/final，正式65536 tokenizer按完整对话编码、一次shift计assistant目标；超32K不截断，未知/超预算字段保留review和原始来源。47项source控制已包含当前231主CPU，实际前8行完成tokenizer/schema/ledger校准，非代表性质量抽样。

每个raw行先登记最小prompt/reference契约；teacher坏格式/超预算失败仍可能揭示gold冲突。全部变体及失败行分别保留，prompt族参考不一致、exact dialogue判定不一致先review；普通不同回答质量差异不误杀另一条好teacher。SQLite位于本地scratch、独立8GiB RSS、原raw16/effective32GiB守卫、CPU1/CUDA隐藏、16MiB/s发布。全1600812行处理已启动，只有实际终态和计数/字节核验后才记完成。

最终boxed值与上游reference一致，只记MATCH_UPSTREAM_REFERENCE_NOT_CORRECTNESS。逻辑/科学正确性、问题无歧义和domain标签仍需审查。前缀中一条teacher解释自述另一个可行选项，已用[独立review配置](../configs/posttrain_science_content_review_v1.json)绑定原始row SHA保留review，不判断哪个科学答案正确；此review也传播到同内容重复项。

源只是结构候选，不自动合入V3、pack或签发训练release。完成后仍须全局SFT参考/内容review跨源传播、冻结基准、语义/组件split、监督token配方及真实GPU资格。语言/学科分类来自规则，不将行数或来源标签解释为精确监督token比例。

## 科学评测隔离待办

[GPQA官方](https://huggingface.co/datasets/Idavidrein/gpqa)固定83022cefff930aea54f654c0b282e74b9eeda5c6，CC-BY-4.0；[HLE官方](https://huggingface.co/datasets/cais/hle)固定5a81a4c7271a2a2a312b9a690f0c2fde837e4c29，MIT。现有HF账号读取文件均实际403，已请用户本人接受各自访问条件，未代为接受/提交个人信息。只有获得访问后才获取作为去污染/评测参考，不进入训练；当前13类V3声明扫描不能冒充覆盖这两库。

另调查的OpenCSG Fineweb-Edu-Chinese-V3许可标other，尚未下载；不能把多导出视图累加当独立数据量，也不能仅凭repo名或代码许可推断源文档可训练。

## 保留的异常

Hub SDK曾因既有ALL_PROXY SOCKS配置缺socksio失败；未安装/修改训练依赖，改用已有urllib HTTPS元信息路径成功。viewer first-rows返回501；有界64KiB Range页脚仅作元信息，随后仍等待完整文件与SHA验证才检查真实前8行。

source空记录反例实际40pass/1fail，Counter缺unique_records键；保留失败/source后补明确0，当前47项通过。它不是正式数据处理失败。完整异常和复用规则见P042/P043及[案例库](../../docs/engineering/INCIDENTS.md)。
