# YuFormer SFT

> 2026-12-07：V5完整候选与全部自然stage编码/来源审计已完成，SFT训练1,597,636条、RL训练17,571条；三套约250M监督目标实验pack及六phase独立来源审计完整通过。当前主CPU369项/3subtests（含新增50项SFT geometry/LR/optimizer控制）通过，54项定向包含于主套件；双CPU-rank native DCP恢复有当前源码实证。正式数据配方、完整模型GPU/八卡恢复与能力仍待资格，训练入口继续等待完整PT context/能力/资源交接。最新事实以[动态报告](../report/POSTTRAIN_PREPARATION_STATUS_20261204.md)为准。

SFT 与 pretrain 共用已锁定的 TorchTitan v0.3.0 后端。训练入口在 YuFormer BaseModel adapter、
正式 tokenizer 与 base checkpoint 通过门禁后开放。候选实现已经包含离线二进制pack、DP游标、
segment-aware attention及独立TorchTitan model/loader/trainer/validator/config；正式八卡资格尚未完成。

候选入口是 `scripts/launch_torchtitan_sft.py --config ... --preflight-only`，
配置模板见 `configs/sft_torchtitan_candidate_v1.json`。外部依赖经
`YUFORMER_SFT_SRC`、`YUFORMER_MODEL_SRC`、`YUFORMER_PRETRAIN_ADAPTER_ROOT`、
`YUFORMER_SFT_ADAPTER_ROOT`显式声明；同名路径也纳入runtime source closure。
模型配置、最终tokenizer、pack manifest、base DCP metadata和代码内容参与运行身份，
完整4K/16K/64K链路结束前launcher拒绝GPU点火。来源与限制见
[SOURCE_PROVENANCE.md](docs/SOURCE_PROVENANCE.md)。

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
`tokens/targets/cu_seqlens`；超长对话直接报错，不静默截断。正式tokenizer已包含 `<|think_start|>/<|think_end|>` 与
`<|tool_call_start|>/<|tool_call_end|>`；保持冻结的65536词表及chat模板身份，不在运行中修改或重训。

TorchTitan SFT 使用 assistant-only loss mask 与 packed block-causal attention；每个
`cu_seqlens` 区间重置 position id 且禁止跨对话注意。训练验收同时报告每来源/任务 loss、
有效 assistant token 比例、packing 利用率、长度截断率和 base 能力回归。


全池词面关系和监督盘点分别见[组件审查](docs/COMPONENT_REVIEW_20261205.md)与[监督权重](docs/SUPERVISION_PROFILE_20261205.md)。新增科学源仅独立下载候选，不直接合入V3或继承其PASS。

实际global batch、padding尾部与LR执行端点协议见[启动几何与LR](docs/UPDATE_GEOMETRY_AND_LR_20261207.md)。当前模板需要显式optim.schedule，20步warmup不能直接用于只有16次更新的长阶段；门禁前置拒绝，不自动缩短。
