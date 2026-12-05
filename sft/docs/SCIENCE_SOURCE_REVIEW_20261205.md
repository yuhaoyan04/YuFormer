# 科学推理补充源的独立候选

真实V3任务标签下，science监督目标相对少，但目前来源/关键词规则不是独立学科分类器，不能把该标签数量直接解释为全部科学内容覆盖。中文和长reasoning权重也需按真实目标token校准。先独立调查候选，不回写当前V3数据。

[NVIDIA OpenScienceReasoning-2固定revision数据卡](https://huggingface.co/datasets/nvidia/OpenScienceReasoning-2/blob/174b02c9cdf231f220765b2a1d5ece4550921894/README.md)描述多领域合成问答/推理，治理条款为CC-BY-4.0。上游规模与质量说明只是来源声明，不能当作本地实际行数或正确性；具体任务并非全部science。新[下载配置](../configs/posttrain_science_sources_v1.json)固定revision、唯一parquet及README，实际parquet声明15706815309字节并有LFS SHA，限总17GB。08:36UTC开始限速下载，仅候选获取，不自动处理/合并/release。

准入依次检查实际schema、完整来源与行数、学科和语言标签、reasoning/final分隔、独立正确性证据、长度与许可；保留不确定字段为review。再做完整冻结基准、SFT/RL任务保留和词面/语义组件隔离，不能继承V3旧审计。数据卡声明改善GPQA/MMLU-Pro/HLE不能当作不存在这些评测污染的证明。

另调查[OpenCSG Fineweb-Edu-Chinese-V3数据卡](https://huggingface.co/datasets/opencsg/Fineweb-Edu-Chinese-V3)：其许可标other，三种导出格式描述为同一批QA视图。尚未下载；必须先固定revision、核验具体许可及文档来源，不累加视图充作独立量。

环境异常也保留：元信息调查直接使用当前Hub SDK时，既有ALL_PROXY的SOCKS配置触发缺socksio；未安装依赖或修改pretrain环境，改用已有urllib HTTPS路径成功获得固定revision/尺寸/LFS SHA。HF viewer first-rows接口返回501，未拿到行样例；等待实际完整parquet后才设计/验证adapter，不猜列名或把失败写成解析成功。

受限Range页脚检查成功：只取64KiB并构造本地稀疏元信息文件（实际分配73728字节），声明三列input/output/expected_answer、1600812行/9 row groups。此信息未验证完整parquet SHA或实际行内容，不作为下载完成/源适配通过；完整下载仍独立运行。
