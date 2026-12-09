# 中文、多轮指令遵循参考集：冻结来源与评分前置检查

本次只冻结参考资产并做结构检查，没有运行模型、官方 evaluator 或外部 API，也没有安装依赖。配置见 [reference manifest](../configs/multi_if_reference_20261209_v1.json)。它尚不是已获资格的评测端点；C0→C1→C2 的能力门禁仍待实际模型输出。

## 来源与隔离

[Meta 官方 Multi-IF](https://github.com/facebookresearch/Multi-IF)扩展 IFEval 来考察多语言、多轮指令遵循。[数据卡](https://huggingface.co/datasets/facebook/Multi-IF/blob/0ab97ce0b45c7f57772e8ba2ac1616f4b00bd3aa/README.md)声明数据许可为 CC-BY-NC-2.0；[代码 LICENSE](https://github.com/facebookresearch/Multi-IF/blob/1cdb53ed18499ad729e0766e5d3099dd5344406f/LICENSE)为 Apache-2.0。两者分别记录，不能把代码许可当成数据许可。

数据 revision 固定 `0ab97ce0b45c7f57772e8ba2ac1616f4b00bd3aa`，代码固定 `1cdb53ed18499ad729e0766e5d3099dd5344406f`。九份资产共 7,539,726 bytes；下载时按上游 Git blob ID 校验并计算 SHA-256，没有使用浮动 main 作为运行身份。原始数据和第三方源码留在隔离目录，不随项目上传；只发布小型来源与审计元数据。该参考集不进入 SFT/RL。

## 实测可用性和统计口径

CSV 实测 4,501 行、八种语言、7,402,992 bytes。前两轮均有 4,501 条有效结构，第三轮只有 4,445 条：English 缺 13、French 缺 30、Hindi 缺 13。Chinese 454 条三轮结构均完整。所有已提供的 instruction ID 均在固定源码 registry 中；这证明结构兼容，不能证明自然语言约束、翻译或 checker 语义正确。详见[完整结构 profile](../../report/metrics/multi_if_reference_schema_profile_20261209.json)和[各语言 cohort](../../report/metrics/multi_if_reference_language_cohorts_20261209.json)。

源 key 全部唯一，但首轮 prompt 的精确内容只有 3,673 组，存在 828 组重复首轮输入。不能从唯一 row key 推导独立原始任务；同一首轮的后续约束变体也不能被一赢家去重删除。所有轮次比较须声明各轮可用 cohort；比较跨轮退化时另报固定三轮完整 cohort，避免样本可用性变化混入能力差异。C0/C1/C2 必须使用相同 case、语言、模板、解码、seed 和预算，且每个模型沿用自己的历史回答，不使用 teacher 或其他模型的历史。

本次还建立了只含 case/prompt 哈希的参考索引。它不是语义家族标注；跨翻译原始任务对应关系仍未知，不能据此把多语言行当成完全独立 bootstrap 单位。

## 官方源码的静态审阅发现

[固定 ifeval.py](https://github.com/facebookresearch/Multi-IF/blob/1cdb53ed18499ad729e0766e5d3099dd5344406f/ifeval.py)为中文句子、字符计数提供了专用逻辑，也会先对生成文本做语言检测。检测异常时部分 checker 回退到 English 路径。引入本项目之前，需要用短中文、混合文字、中文标点、空回复和 detector 错误做独立控制；尚无本地 runtime parity 结果，不能直接宣布评分可比。计数字段的含义以固定实现为准，不能把这些计数称作 YuFormer tokenizer tokens。

[API runner](https://github.com/facebookresearch/Multi-IF/blob/1cdb53ed18499ad729e0766e5d3099dd5344406f/multi_turn_instruct_following_eval_api.py)会返回重试失败/exception 字符串，并在部分分支按 response 前缀决定是否跳过已处理行。[metrics.py](https://github.com/facebookresearch/Multi-IF/blob/1cdb53ed18499ad729e0766e5d3099dd5344406f/metrics.py)存在跳过不可解析 instruction 列的路径。以上是源码路径观察，不是本项目发生过的模型评分事故。本项目接线时必须按显式逐 case 状态拒绝把基础设施失败文字当模型回答、禁止用输出损坏缩小分母，并核完整恢复及三轮历史。若修订官方语义，结果必须另命名，不能沿用“官方可比”标签。

上游 requirements 没有版本锁，还包含多种 API client。没有在活跃训练环境安装它们。独立依赖锁、checker 语义控制、生成/恢复完整性、模型 adapter/模板数值对拍、去污染与最终 GPU handoff 均仍是前置条件。

## 本轮自身的失败也保留

首次 AST 审计误以为 registry key 都是单一字符串常量，实际还包含固定 prefix 与字符串相加，在读 CSV 前即失败。第二次审计把每条第三轮都当作必有 JSON，遇到预先声明为空的第三轮而失败。新 v3 只做完整 schema profile：安全解释 AST 中字符串常量/已绑定前缀的加法，不执行源码；为缺失轮次记录可用性，不把未知内容修成合法题目。前两次脚本与失败元数据保留，不刷新成成功。v3 精确读取完整 CSV并核 SHA/stat，峰值 `/proc` VmHWM 约 28.69 MB；这不是 evaluator、模型能力或节点安全资格。

与新候选的窄匹配已完成：[first-user family 对照](../../report/metrics/multi_if_new_candidate_family_overlap_20261209.json)复用现有 NFKC＋删除 Unicode 空白的 family 定义，4,501 条参考对 ToolACE/UltraIF 均零命中。该口径下参考自身有 3,661 个 family、840 组重复，与前述精确文本口径不同。只查询新建 metadata-only overlay 的索引，没有读取 V5 或证明语义无污染；零命中不能解除后训练去污染门禁。


## 后续实际参数静态盘点

[逐 checker 参数 profile](../../report/metrics/multi_if_static_grader_argument_profile_20261209.json)实际覆盖 4,501 行、32,070 个约束；25 个 registry checker 均解析出 build_description 签名，全部给定 kwargs 静态相容，没有未知 ID、未知参数或缺少必填参数。含 random.* 调用的 14 个 checker 的 None-default 参数在对应实际约束中均已提供且非 null；这只排除该特定 fallback 的输入缺口，不证明所有执行路径确定性。

LANGUAGE_CODES 是 MappingProxyType 包裹的 30-key literal mapping，没有 zh/zh-cn；但固定数据只有 English cohort 的144个 response_language 约束，144个值都受支持，Chinese cohort 对此约束为0。因此**没有证据由缺少中文 code 推导这份 Chinese cohort 会触发 KeyError**。源码内有 LangDetectException 分支返回 True，故 detector 失败也不能统一解释为失败或 English fallback；发生率与评测影响尚未实测。未执行官方 grader、安装依赖或评分模型，运行时中文/空文本/异常及恢复控制仍待完成。

本次参数 profile 的独立 v1/v2 都先读完资产才在 AST 假设处失败，重复消耗两次 CSV pass。root 实际查明 MappingProxyType 表达式后，v3先完成真实 code-only preflight和3项合成控制，明确 csv_opened_or_read=false，再执行唯一额外 CSV pass。累计 CSV22,208,976B、grader源码267,150B；失败未刷新为成功。原始 csv_controller_status 的 source_pins 混入一个 size-only sentinel；后续绑定保留原回执，并把它与真正的路径/SHA引用分开，不能将其当64位文件hash。完整读与源身份核验是结构证据，不是能力分数。
