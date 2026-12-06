# 监督目标权重与长阶段供给诊断

2026-12-06新V4完整来源/消息/原始split/family审计16:20实际通过，监督盘点16:23完成1634598条、source/stage/契约计数对账。以下均为**新near/component剪除之前**的候选基线，不是最终训练配方。

SFT train共1605665行、2193792033 assistant目标；目标数是已审计元数据的精确加总，最终pack仍须全部重新编码。

| 统计口径 | 8K | 32K | 合并 |
|---|---:|---:|---:|
| SFT train行数 | 1552077 | 53588 | 1605665 |
| assistant目标 | 1487626789 | 706165244 | 2193792033 |
| zh标签记录的全部目标 | 88991556 | 4788635 | 93780191 |
| zh标签条件目标份额 | 5.982116% | 0.678118% | 4.274799% |

science100000行仅占约6.23%行数，却占581806410目标、26.520582%目标权重；Alpaca/BELLE共145000行仅14061586目标、0.640972%。code任务标签占285010行、159849593目标（7.286452%）；math30.640755%、reasoning28.684748%、science4.679593%、instruction28.708453%。这些分类是现有metadata任务标签，不是新的能力或正确率测试。

具有非空reasoning字段的记录贡献61.047543%的整条目标，包含final和控制token，不能称thinking-token份额。zh标签同样覆盖整条回答/推理，不是精确中文token；CJK字符band只是U+4E00..U+9FFF字符条件，排除了扩展字与工具参数。

长阶段仅按两个自然池混合时，设短池目标份额为r，标签条件份额为p8=0.0598211572、p32=0.0067811819，则p=(1-r)p32+rp8。要达到**假设**p=5%，需r约81.48348%；假设10%超出两个自然池的范围。r是assistant目标比例，不是样本数、序列数或输入token比例。5%/10%仅为诊断情景，不是已批准的质量阈值、推荐配方或重复低质量数据的指令。

不重复任何候选时，zh标签目标供给93780191意味着假设10%份额下总目标预算最多937801910；code任务供给159849593意味着假设15%份额下总目标最多1065663953。只是必要上界，未证明语言/任务/来源/许可/长度及完整记录边界联合可行，不能直接据此物化训练集。

下一步先处理新near/component review，以显式不提升review的候选子集重新盘点，再制定按实际目标计数的来源/语言/任务/长度约束及32K短回放。固定source行cap、增加science行数或只设置replay百分比，都不能替代窗口级监督目标守恒、完整重新编码/packing和真实GPU能力验证。

证据：[实际完整family审计](../../report/metrics/posttrain_selected_family_full_20261206_v2.json)、[实际完整监督盘点](../../report/metrics/posttrain_v4_supervision_profile_full_20261206_v2.json)、[分组与供给诊断](../../report/metrics/posttrain_v4_supervision_target_analysis_20261206_v1.json)。未签发最终数据或GPU后训练release。


V5实际完整更新（17:39）：全8145 review成员剪除后，1626453总候选，新鲜契约/重盘点及完整零词面review/未决复扫均PASS，两外层实际exit0。SFT train1597636行/2169058854目标，8K1545056行/1477128019目标，32K52580行/691930835目标；zh标签条件目标整体4.310514%、8K6.005502%、32K.692068%。code标签7.346618%、math30.670710%、reasoning28.367484%、science4.665508%、instruction28.949679%；reasoning字段整条目标60.700333%，仍不等于thinking-token份额。两自然stage混合达到假设5%标签条件目标需81.076226%短目标回放，10%仍不可达；假设10% zh标签且不重复时总目标必要上界934975910，联合记录/任务/来源/阶段约束仍须单独求可行。见[V5实际盘点](../../report/metrics/posttrain_v5_supervision_profile_full_20261206_v1.json)、[V5供给诊断](../../report/metrics/posttrain_v5_supervision_target_analysis_20261206_v1.json)、[完整候选检查汇总](../../report/metrics/posttrain_v5_complete_candidate_checks_20261206_v1.json)。最终配方、全量编码/pack与GPU资格未完成。


20:29后续：V5自然stage六split完整重新编码及原始来源→packed所有span/ID/order/source窗口独立审计均实际exit0，train2169058854目标已真实全量核对，不仅元数据加总。正式目标混合、整记录pilot与短回放尚未冻结；以上假设比例和连续供给上界不变，不自动成为配方。
