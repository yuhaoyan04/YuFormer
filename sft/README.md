# YuFormer SFT

> 当前 Main V84 完整 CPU **1217项／74子测试**通过；[同源资格](../report/metrics/posttrain_cpu_qualification_20261215_v84.json)。完整1.5166B八卡SFT99更新及必需加载／完整恢复通过。原生SFT→RL[父模型完整性](../report/metrics/native_sft_parent_integrity_20261215.json)已实测，转接工具放在RL目录，保持旧SFT源码身份。新排除5个错误family后保留2037train／507val，尚未重打包或质量release，见[就绪状态](../docs/POSTTRAIN_READINESS.md)。

SFT 使用锁定的 TorchTitan v0.3.0 独立源码副本，包含全padding rank的max-loss诊断补丁；活跃pretrain安装保持原样。训练入口在 YuFormer BaseModel adapter、
正式 tokenizer 与 base checkpoint 通过门禁后开放。候选实现已经包含离线二进制pack、DP游标、
segment-aware attention及独立TorchTitan model/loader/trainer/validator/config；真实子集GPU诊断已通过，正式数据及能力门禁仍独立验收。

候选入口是 `scripts/launch_torchtitan_sft.py --config ... --preflight-only`，
配置模板见 `configs/sft_torchtitan_candidate_v1.json`。外部依赖经
`YUFORMER_SFT_SRC`、`YUFORMER_MODEL_SRC`、`YUFORMER_PRETRAIN_ADAPTER_ROOT`、
`YUFORMER_SFT_ADAPTER_ROOT`显式声明；同名路径也纳入runtime source closure。
模型配置、最终tokenizer、pack manifest、base DCP metadata和代码内容参与运行身份，
完整4K/16K/64K链路结束前launcher拒绝GPU点火。来源与限制见
[SOURCE_PROVENANCE.md](docs/SOURCE_PROVENANCE.md)。

SFT v2 release gate 现在贯通 `materialize_curated_packs.py`、`build_packs` 与 `PackedSFTDataLoader(qualification_only=False)`。Loader 会核验 pack identity、release manifest、blocker registry 与完整 packed-record roster；缺少正式 release 证据时拒绝 production-mode 加载。v2 release要求八类typed evidence：review、quarantine、teacher target、history supervision、split contamination、use rights，以及label correctness和instruction adherence；后两项必须覆盖每个监督assistant轮次，包含多轮历史，并绑定选中 population、方法、coverage 与源回执。Gate 验证证据契约和输入身份；语义判断及许可签收仍由证据签发方负责。当前测试使用合成 receipt，不代表实际语料已取得 release。

本地 UltraIF blocker registry 仅包含两个已知 sample-ID hash，并绑定冻结的 normalized asset SHA；packer 和 loader 按这两个 ID hash 阻挡已知反例。当前实现不逐条重验 registry 中的 normalized line bytes。它不是全池质量结论或 allowlist；未知行、其他来源及全池错误率仍需独立审查。

正式样本采用 JSONL，每行必须包含：

- `sample_id`：全数据集唯一稳定 ID；
- `source`、`source_revision`、`license`：来源与不可变版本；
- `split`：`train|validation|test`；
- `messages`：OpenAI 风格多轮消息，允许 `system/user/assistant/tool`；
- assistant 的 `reasoning_content` 可选且与最终 `content` 分开；tool call 必须有唯一 id，
  `function.arguments` 必须是 JSON object 或编码 object 的合法 JSON 字符串，每个 tool
  response 必须引用尚未消费的 call id。

```bash
python sft/scripts/audit_dataset.py \
  --input data/sft/corpus.jsonl \
  --out data/sft/corpus.audit.json
```

审计要求 ID 唯一、消息状态机合法、至少有一个非空 assistant 监督目标、来源 revision 为
40–64 位十六进制 commit/content hash，并拒绝跨 split 的规范化对话重复。正式训练还必须把
tokenizer/chat-template hash、逐 split 内容 hash、去污染结果和人工签收写入 SFT release manifest。

`yuformer_sft.packing` 是规范渲染与打包实现：tool call 使用与 tokenizer 内嵌 Jinja
`tojson` 模板逐字节一致的排序、ASCII/HTML-safe JSON；tool response
保留 `tool_call_id`；`reasoning_content`、最终内容、tool call 与 assistant 结束边界参与监督，
system/user/tool 全部为 `IGNORE_INDEX=-100`。它按完整对话做 greedy packing，并输出
`tokens/targets/cu_seqlens`；超长完整对话单列为overlength；没有有效pack时拒绝，不静默截断。正式tokenizer已包含 `<|think_start|>/<|think_end|>` 与
`<|tool_call_start|>/<|tool_call_end|>`；保持冻结的65536词表及chat模板身份，不在运行中修改或重训。

TorchTitan SFT 使用 assistant-only loss mask 与 packed block-causal attention；每个
`cu_seqlens` 区间重置 position id 且禁止跨对话注意。训练验收同时报告每来源/任务 loss、
有效 assistant token 比例、packing 利用率、长度截断率和 base 能力回归。


全池词面关系和监督盘点分别见[组件审查](docs/COMPONENT_REVIEW_20261205.md)与[监督权重](docs/SUPERVISION_PROFILE_20261205.md)。新增科学源仅独立下载候选，不直接合入V3或继承其PASS。

实际global batch、padding尾部与LR执行端点协议见[启动几何与LR](docs/UPDATE_GEOMETRY_AND_LR_20261207.md)。当前模板需要显式optim.schedule，20步warmup不能直接用于只有16次更新的长阶段；门禁前置拒绝，不自动缩短。


启动前先准备独立后端；`--output-root` 必须是不存在的新目录，ready 标记仅代表源码准备完成。共享文件系统不支持目录 rename 时采用校验后复制并最后写 ready。

```bash
python3 sft/backends/torchtitan/prepare_source.py \
  --upstream-root "$TORCHTITAN_SOURCE" \
  --output-root "$YUFORMER_POSTTRAIN_TORCHTITAN_ROOT" \
  --patch sft/backends/torchtitan/patches/0001-zero-local-target-max-loss.patch
```

`YUFORMER_POSTTRAIN_TORCHTITAN_ROOT` 是配置 `source_roots` 的首项。launcher 与 fresh worker 在导入前主动选择它，校验器核对374个源码文件、锁/清单/ready及实际导入路径；不用额外手工调整PYTHONPATH。此步骤不加载权重或占用GPU，不签发正式训练资格。


### Supplemental tool definitions

`tool_context.prepare_record(record, input_identity)` is the shared preprocessing step used by default `build_packs`. `metadata.source_tool_schemas` is rendered into a leading system context, then encoded by the frozen chat contract. Normalize before calculating curated token counts; a newly changed message invalidates old counts, while an already normalized or ordinary message retains its count checks. Nonempty schemas always bind the exact recipe spec. Existing unbound tool caches do not inherit this identity.

At inference, call `generation_prompt(messages, tokenizer, tool_definitions=definitions)` with the same supported declarations. Definitions are escaped JSON text and system tokens remain unsupervised. The supported primitive schema subset is explicit in `tool_context.py`; unsupported nested/union/reference schemas raise `UnsupportedToolSchema` for review rather than silently losing definitions. This is not full JSON Schema support or a release of the ToolACE/xLAM candidate pools.

### 显式启动配置与分域评测

`train.seq_len`如有声明，必须与pack manifest一致；不支持的optim选项（包括未实现的warmup_ratio）提前拒绝。正式运行必须显式给出`checkpoint.async_mode`；模板使用已实测的`disabled`同步全状态保存。全1.52B的pinned异步保存仍需独立验收。

`yuformer_sft.domain_target_view`提供仅评测用的来源target视图：保持input/segment/position及原始pack不变，只把其他来源的labels设为ignore。完整来源映射和各域target计数必须先校验；分域加权NLL需重组回总体NLL。真实子集结果与限制见[GPU报告](../report/POSTTRAIN_GPU_QUALIFICATION_20261215.md)。
