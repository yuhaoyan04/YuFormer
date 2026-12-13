# 异常案例库

`data/` 与 `report/history/` 路径是外部运行证据；公开源码、轻量指标和对应SHA见 `ops/` 与 `report/metrics/`。保留证据引用不表示原始权重或日志已上传。

已索引 44 条历史记录与 261 条近期案例。原始 E 编号存在重复，H 编号按原文顺序消歧；历史状态和适用版本不改写。机器数据见 [incidents.json](incidents.json)。

| ID | 阶段 | 案例 | 状态 |
|---|---|---|---|
| P001 | data | 校准样本与筛选哈希相关 | FIXED_AND_REVALIDATED |
| P002 | dataloader | 全量配比正确但时间切片漂移 | FIXED_AND_REVALIDATED |
| P003 | qualification | 旧前缀不能证明生产数据质量 | FIXED_AND_REQUALIFIED |
| P004 | attention | Flex自动decode tile不兼容GQA | FIXED_IN_QUALIFICATION |
| P005 | long_context | 64K重计算与保存策略失效 | SUPPORTED_PATH_QUALIFIED |
| P006 | checkpoint | CPU保存线程在GPU0建多余context | FIXED_FOR_LONG_STAGES |
| P007 | long_data | 短replay的books供给不足 | FIXED_RELEASE_V2 |
| P008 | lr | 下一步LR与调度器虚拟终点差一 | FIXED_OBSERVER_CONTRACT |
| P009 | monitoring | TensorBoard事件快照名称未被识别 | FIXED_BEFORE_FORMAL_ADMISSION |
| P010 | monitoring | step1验证和scalar reservoir边界 | FIXED_OBSERVERS |
| P011 | evaluation | RULER资产未展开LFS或上下文不足 | FIXED_CASE_COHORT |
| P012 | evaluation | RepoQA gold不能被原评分器正确识别 | FIXED_CASE_COHORT |
| P013 | evaluation | CRLF被审计器误归一化 | FIXED_AUDITOR_FALSE_ALARM |
| P014 | storage | 共享存储rename或hardlink被拒绝 | FIXED_FALLBACK |
| P015 | operations | 外围SIGKILL而八卡仍在训练 | RECOVERED_SAME_LIVE_ATTEMPT |
| P016 | validation | books短窗小幅回升 | OPEN_OBSERVATION |
| P017 | repository | 旧归档进入待提交集合和远端写权限不足 | RESOLVED_CLEANUP_AND_REMOTE_SNAPSHOT_VERIFIED |
| P018 | validation | 多域短窗回升与比较基准不一致 | OPEN_OBSERVATION |
| P019 | evaluation | 低验证PPL尚不能证明公开下游能力达标 | OPEN_EVALUATION_COVERAGE_GAP |
| P020 | posttrain_download | 受限数据源401与候选下载完成量混淆 | AUTHORIZED_PINNED_SOURCE_DOWNLOADED_ORIGINAL_FAILURE_PRESERVED |
| P021 | posttrain_schema | 上游system与thinking标记、逐回答正确性数组边界 | ADAPTER_FIXED_CPU_TESTED_SOURCE_REPROCESSING |
| P022 | rl_backend | RL锁版本与真实上游依赖/CUDA不一致 | BLOCKED_PRODUCTION_BACKEND_UNQUALIFIED |
| P023 | rl_verifier | 容器子挂载与代码grader基础设施状态伪造边界 | FIXED_WITH_LOCAL_ISOLATION_TESTS |
| P024 | rl_rollout | 非方形decode因果对齐与旧策略KVcache边界 | CPU_PARITY_BOUNDARIES_QUALIFIED_GPU_PENDING |
| P025 | sft_attention | Flex CPU反向不支持与SFT候选资格边界 | CPU_FORWARD_AND_SDPA_GRADIENT_PARITY_GPU_BACKWARD_PENDING |
| P026 | posttrain_split | RL包装问题与SFT裸问题的哈希隔离缺口 | FIXED_DECLARED_WRAPPER_FULL_BODY_POLICY_SEMANTIC_PARAPHRASE_REVIEW_OPEN |
| P027 | rl_verifier | 下载的代码测试覆盖不足与gold校准失败边界 | FILTERED_LOCAL_GOLD_CALIBRATED_POOL_GLOBAL_GATES_PENDING |
| P028 | online_rl | 零滞后预取产生大量必弃旧组 | FIXED_CPU_PROTOCOL_GPU_QUALIFICATION_PENDING |
| P029 | sft_base_handoff | 同形权重的RoPE语义交接风险 | GUARDED_NEGATIVE_FIXTURE_NOT_ACTUAL_PRODUCTION_INCIDENT |
| P030 | rl_task_reservation | 保留索引的短题解析失败与有界全文匹配 | ROSTER_COMPLETE_ONE_UNRESERVABLE_REVIEW_FULL_SCAN_PENDING |
| P031 | posttrain_cpu_resources | 把全量page cache当成不可用内存导致新任务一直等待 | RAW_PLUS_BOUNDED_CLEAN_INACTIVE_CREDIT_TESTED_NEW_ATTEMPT_REQUIRED |
| P032 | sft_source_quality | 统一字符长度阈值误丢有效短中文指令 | FIXED_SHARED_LENGTH_ONLY_REVIEW_LEGACY_RECOVERY_REMAINS_REVIEW_ONLY |
| P033 | rl_checkpoint | 静止边界在线RL恢复与原子完成marker故障注入 | CPU_DURABLE_PROTOCOL_QUALIFIED_GPU_AND_INFLIGHT_PENDING |
| P034 | rl_verifier_test | 全套CPU测试中一次代码校准返回review，单项暂未复现 | OPEN_INTERMITTENT_CALIBRATION_CAUSE_UNDETERMINED |
| P035 | posttrain_benchmark_coverage | 原基准清单缺少MMLU/MMLU-Pro，候选训练题与新增heldout重叠 | RESOLVED_FOR_REPAIRED_V3_CANDIDATE_CONTRACT_ONLY |
| P036 | posttrain_near_review | 近重复哈希碰撞、数学表示归一化与预算截断的审查边界 | GUARDED_CPU_LEXICAL_REVIEW_FULL_POOL_AND_SEMANTIC_PENDING |
| P037 | repository_document_generation | 半日导出覆盖手工追加的后训练实验索引 | FIXED_SHARED_GENERATOR_AND_CROSS_EXPORT_LINK_CHECKS |
| P038 | rl_reward_source_variants | 代码奖励源按prompt去重遗漏测试及判定变体 | RESOLVED_FOR_REPAIRED_V3_CANDIDATE_CONTRACT_ONLY |
| P039 | rl_durable_delivery_qualification | 真实故障诊断脚本重复消费resume确认被框架拒绝 | QUALIFIER_FIXED_REAL_CPU_CRASH_CONTROLS_PASS_PRODUCTION_INTEGRATION_PENDING |
| P040 | posttrain_component_split_review | 全池词面近邻出现跨切分及跨SFT/RL关系 | COMPONENT_REVIEW_FENCES_COMPLETE_SEMANTIC_AND_NEW_RELEASE_PENDING |
| P041 | rl_group_prefill_compute_reuse | 重复prefill优化必须保护每个回答的可写KV与运行身份 | PREVENTIVE_CPU_PARITY_PRIVATE_CACHE_AND_RECOVERY_CONTROLS_PASS_GPU_PENDING |
| P042 | rl_sampling_reproducibility | 任务seed受未参与采样的checkpoint容器身份影响 | FIXED_EXPLICIT_SAMPLING_SEED_FRESH_CPU_TRAJECTORY_AND_RECOVERY_VERIFIED |
| P043 | science_source_reference_and_empty_pool_contract | 坏teacher仍须保留参考契约，零记录汇总不能缺键 | SOURCE_REFERENCE_CONTROLS_REPASSED_CURRENT_MAIN_FULL_SOURCE_RECOVERY_PENDING |
| P044 | native_rl_actor_cpu_qualification | 原生RL actor的移位target别名与全局目标资格 | RESOLVED_CANDIDATE_CPU_SCOPE_GPU_AND_ONLINE_INTEGRATION_OPEN |
| P045 | science_parquet_memory_and_durable_resume | 小输出batch未约束Parquet预缓冲，失败遥测不是提交游标 | REAL_FULL_RESUMED_SOURCE_SCHEMA_PUBLICATION_AND_CROSS_REVIEW_PASS_GLOBAL_RELEASE_PENDING |
| P046 | science_resume_audit_query_plan | 恢复审计按无索引source_row重复扫描全variant表 | FIXED_INDEXED_QUERY_ACTUAL_DURABLE_PREFIX_AND_FULL_SOURCE_RECOVERY_COMPLETE |
| P047 | technical_report_generation | 跨函数漏传新增census_text使报告导出NameError | FIXED_EXPLICIT_ARGUMENT_NINE_REPORT_MAINTENANCE_CHECKS_PASS |
| P048 | science_new_benchmark_admission | 新增科学源12个回答版本匹配同一个HLE规范题面 | BLOCK_NEW_SCIENCE_MERGE_UNTIL_FAMILY_QUARANTINE_AND_INDEPENDENT_REAUDIT |
| P049 | all_reference_science_review | 有命中后检索预算触顶未计budget | FIXED_CPU_CONTROLS_PASS_ACTUAL_FULL_ALL15_SCAN_PENDING |
| P050 | all_reference_science_review | 参考用途枚举旧值未被新适配器接受 | FIXED_CPU_CONTROLS_AND_ACTUAL_ALL15_FULL_REVIEW_PASS_NOT_RELEASE |
| P051 | all_reference_science_review | APPS参考JSONL物理行超过64MiB | FIXED_CPU_CONTROLS_AND_ACTUAL_ALL15_FULL_REVIEW_PASS_NOT_RELEASE |
| P052 | science_reference_canonical_curation | 严格参考族PASS不覆盖较宽canonical选择身份 | DETECTED_FULL_SOURCE_CANONICAL_INDEX_PASS_NEW_CURATION_ADMISSION_BLOCKED |
| P053 | benchmark_matching_specificity | 短规范题干子串命中集中不能解释为真实污染率 | IDENTIFIED_KEEP_EXISTING_HOLDS_NO_OPTION_AWARE_RECOVERY_RELEASE |
| P054 | family_policy_curation_entrypoint | 新selector动态导入缺tools路径导致资格收集中止 | FIXED_21_CPU_CONTROLS_AND_REAL8_CANARY_PASS_FULL_CURATION_RUNNING_NOT_RELEASED |
| P055 | selected_payload_fidelity | 有真实源SHA回指仍可接受改写回答或许可 | FIXED_29_CONTROLS_PASS_WAITING_V2_ACTUAL_SELECTED_AUDITS_NOT_RELEASED |
| P056 | operations | 维护helper混用终态controller与launch回执字段 | FIXED_AUXILIARY_PREFLIGHT_AND_ACTUAL_RETRY_COMPLETED |
| P057 | data-audit | 新独立来源审计误拒已关闭空WAL代码源 | FIXED_AND_ACTUAL_COMPLETE_INDEPENDENT_REAUDIT_PASS |
| P058 | data-audit | 零关系near图Counter序列化后component直接索引缺省计数 | FIXED_AND_REAL_FULL_ZERO_RELATION_RESCAN_PASS |
| P059 | sft_pack_source_identity | Pack内部一致性和自有ID数据库未独立证明原始对话保真 | FIXED_REAL_ALL_SIX_ORIGINAL_SOURCE_AND_BINARY_AUDITS_PASS_NOT_RECIPE_RELEASE |
| P060 | report_generation | 后训练导出metrics列表多余右括号且旧测试未覆盖入口 | FIXED_DUAL_EXPORTER_COMPILE_AND_ACTUAL_EXPORT_PASS |
| P061 | rl_verifier_diagnostics | Grader裁掉sandbox失败原因，calibration失败裁掉negative_controls | FIXED_CURRENT_CORE319_AND_CURRENT_NATIVE_DURABILITY_REQUALIFIED_P034_CAUSE_OPEN |
| P062 | qualification_result_collection | 将prefill --out目录当JSON文件且假设测量终态以PASS开头 | FIXED_EXPLICIT_RESULT_CONTRACT15_AND_ACTUAL_ARTIFACT_COLLECTION_NO_EXPERIMENT_RERUN |
| P063 | experimental_packing_audit_cleanup | 异常路径挂起游标掩盖原始审计错误 | FIXED14_EXPLICIT_GENERATOR_CURSOR_CLOSE_BEFORE_IMMUTABLE_DB_CLOSE_FULL_DATA_AUDITS_SEPARATE |
| P064 | qualification_test_discovery | 直接运行无unittest.main的文件导致误填通过计数 | FIXED_EXPLICIT_UNITTEST_LOADER_ACTUAL10_PRIOR_CLAIM10_ACTUAL7_INVALIDATED |
| P065 | cpu_worker_memory_admission | 父准入通过后子进程导入期间余量变化导致审计启动被拒绝 | FIXED_SERIAL_RECOVERY_ACTUAL_ALL_SIX_ORIGIN_AUDITS_AND_THREE_PACK_VARIANTS_COMPLETE_ORIGINAL_FAILURE_RETAINED |
| P066 | sft_update_geometry | SFT改小global batch后尾部形成完整padding更新却通过配置 | FIXED_CURRENT_CORE369_AND_REAL_CANDIDATE_REPLAY_NO_PRODUCTION_GPU_RELEASE |
| P067 | sft_actual_lr_and_resume_contract | 短SFT阶段没有显式区分实际末次更新与虚拟末步LR | EXPLICIT_ACTUAL_UPDATE_SFT_POLICY_CURRENT_CORE369_NATIVE_RESUME_VERIFIED |
| P068 | posttrain_qualification_and_data_publication | 本机fixture未覆盖共享文件系统hardlink不支持 | RESOLVED_COOPERATIVE_PUBLICATION_ACTUAL_WORKSPACE_SCOPE_NOT_MODEL_RELEASE |
| P069 | posttrain_test_collection | py_compile不能验证参数化decorator顶层名称 | COLLECTION_IMPORT_FIX_VERIFIED_BY_V30_EXECUTION_SEPARATE_RUNTIME_FAILURES_OPEN |
| P070 | posttrain_verifier_runtime | 新增生产verifier运行路径缺少math导入 | RESOLVED_CURRENT_CPU_VERIFIER_AND_INTEGRATION_SCOPE_NOT_GPU_RELEASE |
| P071 | sft_native_distributed_objective_harness | 增强双rank诊断误将iterable dataloader当iterator | RESOLVED_CURRENT_TWO_RANK_CPU_OBJECTIVE_OPTIMIZER_DCP_SCOPE_NOT_GPU_RELEASE |
| P072 | rl_native_durable_prefill_reuse | KV容量接口变更未同步内部共享prefill适配器 | RESOLVED_CURRENT_CPU_REUSE_AND_DURABLE_FAULT_SCOPE_NOT_GPU_RELEASE |
| P073 | posttrain_bounded_sample_review | sed仅限制输出行数未限制输入读取 | PROTOCOL_VIOLATION_RECORDED_INITIAL_READ_NOT_BOUNDED |
| P074 | posttrain_cpu_sample_resource_measurement | 受限诊断RLIMIT_AS与ru_maxrss报告矛盾 | UNKNOWN_RESOURCE_ACCOUNTING_CAUSE_NO_RSS_BUDGET_PASS |
| P075 | posttrain_report_fixture_and_publication | 报告fixture为共用父目录重复mkdir导致测试失败 | RESOLVED_CURRENT_19_REPORT_CONTROLS_AND_REAL_METADATA_EXPORT |
| P076 | report_export_current_link_scope | 动态报告链接变量定义在调用者而非渲染函数 | RESOLVED_CURRENT_19_REPORT_CONTROLS_AND_REAL_EXPORT_SCOPE |
| P077 | repository_maintenance_staging | 显式force-stage归档后普通维护add仍被ignored目录阻断 | RESOLVED_NORMAL_STAGING_AUDIT_AND_VERIFIED_REMOTE_PUBLICATION |
| P078 | posttrain_research_data_fixture_contract | 规范化metadata迁移后fixture仍访问旧顶层字段 | FIX_VERIFIED_ACTUAL_CURRENT_COMPONENT_TESTS_REAL_DATA_EXPORT_PENDING |
| P079 | posttrain_report_bundle_fixture | fixture把配置控制布尔值当native记录遍历 | FIX_VERIFIED_ACTUAL_CURRENT_COMPONENT_TESTS_REAL_DATA_EXPORT_PENDING |
| P080 | posttrain_component_proof_reuse | 全树源码pin被误当成RL控制的实际依赖闭包 | NARROW_DRIVER_21_VERIFIED_DATA_RECOVERY_BLOCKED_BY_P081 |
| P081 | posttrain_research_ultraif_row_schema | 前缀schema抽样未覆盖UltraIF连续user历史，完整转换中止 | ROOT_CAUSE_CONFIRMED_QUARANTINE_IMPLEMENTATION_PENDING |
| P082 | posttrain_report_composition_fixture | 新增失败回执日期守卫后fixture未构造真实updated_at字段 | FIX_VERIFIED_32_CURRENT_REPORT_CONTROLS_AND_REAL_V37_EXPORT |
| P083 | posttrain_hash_budget_fixture_isolation | fake-reader测试修改全局os.fstat和Path.stat，污染pytest捕获器 | FIX_VERIFIED_ACTUAL_SMALL_AND_CORE451_DATA_BUDGET_STILL_BLOCKED |
| P084 | posttrain_review_serialization_budget | metadata按记录扩张使固定source倍数低估序列化输出预算 | FIX_VERIFIED_EXACT_FULL_DRYRUN_AND_V37_ACTUAL_BYTES |
| P085 | posttrain_diagnostic_controller_startup | 诊断controller局部赋值遮蔽同名source_pins函数 | FIX_VERIFIED_FRESH_CONTROLLER_ACTUAL_FULL_DRYRUN |
| P086 | posttrain_report_manifest_producer_integration | helper fixture存在stage但实际报告manifest漏必需stage引用 | FIX_VERIFIED_32_REPORT_CONTROLS_AND_REAL_V37_EXPORT |
| P087 | repository_publication_scope | 重复使用半天PT报告发布器处理独立后训练提交被业务门禁拒绝 | RESOLVED_DEDICATED_POSTTRAIN_AUDIT_AND_REMOTE_VERIFIED |
| P088 | posttrain_multi_if_reference_schema | 官方评测静态提取假设与缺失第三轮字段未被前置覆盖 | SOURCE_SCHEMA_PROFILE_RESOLVED_GRADER_AND_MODEL_QUALIFICATION_OPEN |
| P089 | posttrain_stratified_semantic_review | 抽样助手分层数量错误、长上下文截断及过强结论 | TWO_SELECTED_FULL_CONTEXT_DEFECTS_CONFIRMED_POOL_ERROR_RATE_UNKNOWN |
| P090 | posttrain_identity_shadow_sql | shadow index INSERT字段与placeholder数量不符 | FIX_VERIFIED_SYNTHETIC_AND_ACTUAL_NEW_CANDIDATE_SHADOW_ONLY |
| P091 | rl_sampling_distribution_observability | 诊断候选保存所有zero-variance rollout payload有界内存设计不足 | DESIGN_RISK_FIXED_BEFORE_APPLY_CURRENT_CPU_QUALIFIED |
| P092 | rl_observability_fixture_contract | 大payload测试fixture与结束条件矛盾触发正确生产守卫 | TEST_FIX_VERIFIED_CURRENT_FULL_AND_FRESH_RECOVERY_SCOPE |
| P093 | sft_pack_candidate_release_boundary | review_only用途与显式隔离字段未独立进入packer拒绝条件 | PACKER_ALLOWLIST_AND_EXPLICIT_MARKERS_FIXED_REGISTRY_RELEASE_OPEN |
| P094 | posttrain_component_snapshot_helper_import | 组件报告helper猜测不存在的模块导致启动失败 | IMPORT_FIXED_ACTUAL_COMPONENT_BINDING_EXPORT_PASSED |
| P095 | repository_source_snapshot_whitespace | 原样测试源码快照因行尾空格被staged审计拦截 | LOSSLESS_SOURCE_ARCHIVE_AND_V7_REMOTE_PUBLICATION_VERIFIED |
| P096 | sft_actual_trainer_zero_global_targets | 实际TT方法体允许全空监督批次改变参数和学习率计数 | FIX_VERIFIED_ACTUAL_TT_METHOD_CPU_AND_CURRENT_FULL479_NOT_GPU_RELEASE |
| P097 | sft_cpu_canary_scheduler_wiring | canary辅助函数把调度器类当作模块访问 | HARNESS_CLASS_MODULE_FIX_VERIFIED_LATER_ACTUAL_EXECUTION |
| P098 | sft_cpu_ddp_chunked_tied_head | DDP同步模式不兼容chunked loss共享head的重入backward | CPU_HARNESS_FIXED_WITH_EXPLICIT_SUM_PRODUCTION_FSDP_UNQUALIFIED |
| P099 | diagnostic_attempt_name_substring_replacement | 过宽attempt替换将历史baseline v40误改为v50 | EXACT_PATH_FIX_VERIFIED_ORIGINAL_PRELAUNCH_FAILURE_RETAINED |
| P100 | multi_if_generation_binding | 多轮评测的响应、评分和内存run身份绑定不完整 | FIXED_CURRENT_REPO16_SYNTHETIC_NOT_OFFICIAL_GRADER_OR_MODEL |
| P101 | evaluation_manifest_validation_cost | 逐case全量验证manifest造成二次复杂度 | PREPARED_RUN_SYNTHETIC_METADATA_MEASURED_NO_GENERATION_SPEED_CLAIM |
| P102 | hf_metadata_http_client | SOCKS可选依赖缺失被误当成数据访问问题的风险 | STDLIB_FALLBACK_VERIFIED_PINNED_APIGEN_DOWNLOAD_XLAM_ACCESS_STILL_PENDING |
| P103 | source_read_identity | 读取atime变化使整份stat相等判断误报 | ORIGINAL_FALSE_RETAINED_CONTENT_IDENTITY_FIELDS_MATCHED |
| P104 | bounded_group_protocol_research | 有限协议事件预留算错及通过后源码变化导致资格失效 | FINAL19_FROZEN_SERIAL_ONLY_HISTORY_RETAINED |
| P105 | toolace_research_asset_integrity | ToolACE标准JSONDecoder接受重复键与非有限数 | STRICT_ASSET_PARSER_FIXED_CURRENT_FULL484_AND_COMPLETE_RAW_STREAM_VERIFIED |
| P106 | toolace_cross_chunk_raw_row_identity | JSON跨块压缩后行起点未同步导致来源哈希截短 | PARSER_FIXED_FULL484_AND_ONEPASS11300_VERIFIED_REVIEW_ID_REBUILD_PENDING |
| P107 | posttrain_fixture_publication_and_receipt_wiring | 辅助审计接口仅编译通过仍遗漏真实调用契约 | CONCRETE_FIXES_VERIFIED_FAILURES_RETAINED_NOT_MODEL_BUG |
| P108 | bounded_sample_review_context_and_tool_transport | 上下文预算与传递链失败不能升级为样本语义审核 | BOTH_ATTEMPTS_UNREVIEWED_NO_REREAD_OR_CONTENT_CLAIM |
| P109 | dataset_acquisition_auth | HF child environment was missing the authorized token binding | AUTH_FAILURE_AND_PATH_CORRECTION; LATER_SOURCE_SHA_MATCH_REPORTED; SEMANTIC_REVIEW_OPEN |
| P110 | dataset_publication | ESTALE publication failure has unknown syscall and recovery cause | ACTUAL_A4_FAILURE_CAUSE_UNKNOWN; SEPARATE_RECOVERY_VERIFIED |
| P111 | candidate_runtime_import | Python dotted import resolved a package attribute instead of the module | ACTUAL_CANDIDATE_IMPORT_FAILURE_PRESERVED; FOLLOWUP_CPU_SCOPE_PASS |
| P112 | qualification_supervision | Launcher timeout cleanup left a synthetic child process alive | SYNTHETIC_SUPERVISOR_FAILURE_THEN_FIXTURE_PASS; NO_MODEL_FAILURE |
| P113 | training_state_snapshot | TorchTitan optimizer state snapshot materializes virtual Adam state | ACTUAL_CPU_WRAPPER_SIDE_EFFECT_AND_CLOCK_CONTROLS; GPU/FSDP_SCOPE_OPEN |
| P114 | distributed_checkpoint_state | Rank-local action totals cannot be durably stored as same-name DCP scalars | ACTUAL_SCALAR_DCP_METHOD_PASS; FULL_CHECKPOINT_SCOPE_OPEN |
| P115 | distributed_method_canary | CPU adapter fixture lifetime caused an incomplete method canary attempt | V4_FAILURE_PRESERVED; V4_1_AND_JOINT_V5_METHOD_SCOPE_PASS |
| P116 | qualification_fixture_design | Malformed numerical fixtures failed before exercising model behavior | FIXTURE_DEFECTS_CAUGHT_PRE_MODEL; FOLLOWUP_CLOCK_CONTROLS_PASS |
| P117 | qualification_execution | Qualification caller used the wrong interpreter and omitted metadata state | V44_CALLER_FAILURES_PRESERVED; V46_1_CURRENT_CPU_QUALIFICATION_TERMINAL_PASS |
| P118 | source_patch_integrity | Patch applicability did not guarantee exact qualified source bytes | STALE_V44_PATCH_FAILURE_PRESERVED; V46_1_EXACT_SOURCE_FRESH_7_STAGE_PASS; GPU_RELEASE_OPEN |
| P119 | qualification_process_tree_supervision | PGID-only supervision missed setsid descendants in resource and cleanup coverage | V46_1_FULL_CURRENT_CPU_QUALIFICATION_PASS; 153_DISCRETE_TREE_SAMPLES; NO_OOM_EVIDENCE; GPU_AND_CONTINUOUS_RSS_SCOPE_OPEN |
| P120 | data_source_accounting | One-pass source read exceeded the authorized diagnostic budget with incomplete outer status | EXTRA_READ_RECORDED; OUTER_AND_CHILD_EXIT_UNKNOWN; NOT_A_QUALIFICATION |
| P121 | artifact_identity_validation | A same-size six-byte content change was invisible to the recorded stat identity | SIX_BYTE_SYNTHETIC_DIAGNOSTIC_PASS; HISTORICAL_A4_CAUSE_UNKNOWN |
| P122 | sft_release_gate_qualification | SFT gate progressed from fixture corrections to CPU loader and targeted v5 checks | V2_FIXTURE_FAILURES_PRESERVED; V4_STDLIB_AND_LOADER_SEPARATE; V5_TARGETED_5_PASS; V47_MAIN_512_14_PASS; REAL_DATA_RELEASE_OPEN |
| P123 | candidate_source_freeze | A sampler candidate changed after it had been described as frozen and the earlier bytes were not locally preserved | V2_REVISIONS_NOT_RUN; ORIGINAL_7E44_BYTES_UNAVAILABLE_TO_AGENT_ELSEWHERE_UNKNOWN; V3_15_TESTS_ATTEMPTED_BUT_ERRORED_BEFORE_MODEL; PRODUCTION_DCP_ONLINE_BRIDGE_OPEN |
| P124 | rl_durable_protocol_design | Two-head recovery and RPO invariants were narrowed with pure state-machine fixtures | V4_PURE_IN_MEMORY_20_FIXTURES_PASS; SQL_DCP_WORKER_AND_GPU_INTEGRATION_OPEN |
| P125 | xlam_schema_review | Nested tool-call JSON follows a flat parameter map and integrity failures must not be quarantined as row defects | 10_SYNTHETIC_FIXTURES_PASS; REVIEW_ADAPTER_ONLY; NO_SOURCE_ASSET_SCAN_OR_EXECUTION |
| P126 | candidate_source_freeze | SFT v4 staging was transiently edited and restored from content-addressed receipt bytes | NINE_FILES_CONTENT_HASH_RESTORED_FROM_CAS; MTIME_CTIME_CHANGED; ORIGINAL_EXECUTION_RECEIPT_PRESERVED |
| P127 | rl_sampler_fixture_qualification | Sampler v3 tiny fixture configuration prevented all model-backed tests from reaching the model | V3_FIXTURE_CONFIGURATION_FAILURE_PRESERVED; V4_CORRECTED_CONFIG_16_PASS; NO_GPU_OR_PRODUCTION_INTEGRATION |
| P128 | rl_sampler_fixture_qualification | Sampler v4 tiny CPU model/cache fixtures passed after correcting the vocabulary geometry | TINY_CPU_MODEL_CACHE_16_PASS; GPU_REAL_WEIGHT_INSTALL_JOURNAL_AND_SERVICE_OPEN |
| P129 | data_conversion_contract | Census limits, derived timestamps and fixture caps disagreed with the execution contract | V5_V6_METADATA_FAILURES_AND_V7_11_OF_14_PRESERVED; V8_14_SYNTHETIC_AND_METADATA_PASS; DATA_QUALITY_OPEN |
| P130 | data_conversion_entrypoint | A real worker refused execution because its controller omitted the required plan attestation | V8_REAL_ENTRY_FAILURE_AND_V9_16_OF_17_FIXTURE_FAILURE_PRESERVED; V10_17_FIXTURES_AND_60000_REVIEW_CONVERSION_PASS; QUALITY_RELEASE_OPEN |
| P131 | artifact_and_authorization_provenance | Candidate directory copying carried older execution tickets into a new version | OLD_V8_COPIED_BYTES_PRESERVED_NOT_V10_AUTHORIZATION; UNIQUE_V10_TICKET_ISSUED_AND_EXECUTED |
| P132 | publication_resource_contract | Publication child could not raise an inherited address-space hard limit | ACTUAL_V47_PUBLICATION_PREEXEC_FAILURE_PRESERVED; ATTEMPT2_PREPARED_NOT_YET_RUN |
| P133 | RL_initial_optimizer | TorchTitan virgin Adam materialization advances a real step | ACTUAL_OR_STATIC_SCOPE_AS_STATED; FULL_DATA_GPU_CAPABILITY_GATES_OPEN |
| P134 | RL_LR_restore | Finite negative restored LR reverses a known positive-gradient update | ACTUAL_OR_STATIC_SCOPE_AS_STATED; FULL_DATA_GPU_CAPABILITY_GATES_OPEN |
| P135 | RL_LR_dtype | Converting Tensor base LR before multiplication rejects valid float32 schedule | ACTUAL_OR_STATIC_SCOPE_AS_STATED; FULL_DATA_GPU_CAPABILITY_GATES_OPEN |
| P136 | RL_worker_contract | Worker protocol and stale fixture messages diverged across journal revisions | ACTUAL_OR_STATIC_SCOPE_AS_STATED; FULL_DATA_GPU_CAPABILITY_GATES_OPEN |
| P137 | data_classification_bounds | Classification projection and final index identity exceeded draft assumptions | ACTUAL_OR_STATIC_SCOPE_AS_STATED; FULL_DATA_GPU_CAPABILITY_GATES_OPEN |
| P138 | data_classification_recovery | Classification publication OSError lost precise cause and left partial artifacts | ACTUAL_OR_STATIC_SCOPE_AS_STATED; FULL_DATA_GPU_CAPABILITY_GATES_OPEN |
| P139 | source_freeze | Manifest changed after LR candidate freeze announcement | ACTUAL_OR_STATIC_SCOPE_AS_STATED; FULL_DATA_GPU_CAPABILITY_GATES_OPEN |
| P140 | qualification_harness | Root CPU harness preparation confused Python import path and overlay stub | ACTUAL_OR_STATIC_SCOPE_AS_STATED; FULL_DATA_GPU_CAPABILITY_GATES_OPEN |
| P141 | data_recovery_contract | Prepared recovery fixture/schema keys disagreed before execution | ACTUAL_OR_STATIC_SCOPE_AS_STATED; FULL_DATA_GPU_CAPABILITY_GATES_OPEN |
| P142 | sft_checkpoint | SFT空Adam状态的零LR物化仍推进step | ACTUAL_CPU_OR_STATIC_SCOPE_AS_STATED; PRODUCTION_DATA_GPU_CAPABILITY_OPEN |
| P143 | rl_checkpoint | 合法clock与LR不能阻止NaN矩污染 | ACTUAL_CPU_OR_STATIC_SCOPE_AS_STATED; PRODUCTION_DATA_GPU_CAPABILITY_OPEN |
| P144 | dcp_recovery | 完整DCP拒绝不等于内存回滚 | ACTUAL_CPU_OR_STATIC_SCOPE_AS_STATED; PRODUCTION_DATA_GPU_CAPABILITY_OPEN |
| P145 | dcp_failure | except Exception漏接CheckpointException | ACTUAL_CPU_OR_STATIC_SCOPE_AS_STATED; PRODUCTION_DATA_GPU_CAPABILITY_OPEN |
| P146 | scheduler_recovery | DCP专用defer破坏standalone LR公开语义 | ACTUAL_CPU_OR_STATIC_SCOPE_AS_STATED; PRODUCTION_DATA_GPU_CAPABILITY_OPEN |
| P147 | numerical_fixture | 零方差边界fixture误判float32实际分支 | ACTUAL_CPU_OR_STATIC_SCOPE_AS_STATED; PRODUCTION_DATA_GPU_CAPABILITY_OPEN |
| P148 | data_recovery | 恢复计划与SQL列提取未绑定实际schema | ACTUAL_CPU_OR_STATIC_SCOPE_AS_STATED; PRODUCTION_DATA_GPU_CAPABILITY_OPEN |
| P149 | tool_data_quality | 源类型别名与同名工具歧义不能自动正规化 | ACTUAL_CPU_OR_STATIC_SCOPE_AS_STATED; PRODUCTION_DATA_GPU_CAPABILITY_OPEN |
| P150 | evidence_reporting | 测量状态与测试PASS不应使用统一假设 | ACTUAL_CPU_OR_STATIC_SCOPE_AS_STATED; PRODUCTION_DATA_GPU_CAPABILITY_OPEN |
| P151 | async_checkpoint | Async stage等待旁路导致rank更新分歧 | ACTUAL_CPU_OR_STATIC_SCOPE_AS_STATED; PRODUCTION_DATA_GPU_CAPABILITY_OPEN |
| P152 | checkpoint_diagnostics | 保存的scheduled状态与durable及硬件资格混淆 | ACTUAL_CPU_OR_STATIC_SCOPE_AS_STATED; PRODUCTION_DATA_GPU_CAPABILITY_OPEN |
| P153 | component_contract | 跨组件配置与fixture取错运行对象 | ACTUAL_CPU_OR_STATIC_SCOPE_AS_STATED; PRODUCTION_DATA_GPU_CAPABILITY_OPEN |
| P154 | dcp_schema | 初始checkpoint自引用及可变DCP key树 | ACTUAL_CPU_OR_STATIC_SCOPE_AS_STATED; PRODUCTION_DATA_GPU_CAPABILITY_OPEN |
| P155 | distributed_lifecycle | 协调者锁与局部installer进入训练collective | ACTUAL_CPU_OR_STATIC_SCOPE_AS_STATED; PRODUCTION_DATA_GPU_CAPABILITY_OPEN |
| P156 | durable_recovery | 回滚少选权重列及恢复fence与历史状态混同 | ACTUAL_CPU_OR_STATIC_SCOPE_AS_STATED; PRODUCTION_DATA_GPU_CAPABILITY_OPEN |
| P157 | checkpoint_publication | marker残留临时文件与原字节pin未被保护 | ACTUAL_CPU_OR_STATIC_SCOPE_AS_STATED; PRODUCTION_DATA_GPU_CAPABILITY_OPEN |
| P158 | artifact_inventory | 只查repo导致遗漏已有V5 scratch pack | ACTUAL_CPU_OR_STATIC_SCOPE_AS_STATED; PRODUCTION_DATA_GPU_CAPABILITY_OPEN |
| P159 | rl_recipe_identity | 完整未来更新配方未进入旧RL身份 | ISOLATED_CPU_QUALIFIED_NOT_MAIN_OR_PRODUCTION |
| P160 | rl_resume_origin | 按当前加载操作重算run origin | ISOLATED_CPU_QUALIFIED_NOT_MAIN_OR_PRODUCTION |
| P161 | rl_config_compatibility | 默认latest-step与相对checkpoint目录边界 | ISOLATED_CPU_QUALIFIED_NOT_MAIN_OR_PRODUCTION |
| P162 | data_progress | 源循环误插roster进度变量 | FIXED_BEFORE_REAL_DATA_SCAN |
| P163 | data_diagnostics | 旧诊断schema与交错generator误归因 | ACTUAL_SYNTHETIC_REPRO_FIXED_AND_REAL_SCAN_PASSED |
| P164 | data_resource_controller | 流式角色门禁可被优化模式和路径边界破坏 | QUALIFIED_BOUNDED_REAL_IDENTITY_SCAN_NOT_DATA_RELEASE |
| P165 | data_metadata_contract | 误要求manifest提供可选roster path | ACTUAL_METADATA_PREFLIGHT_REPRO_FIXED |
| P166 | rl_asset_source_closure | CPU回归通过仍漏实际tokenizer与loader实现 | OPEN_CANDIDATE_BINDING_FIX_IN_PROGRESS |
| P167 | rl_tiny_fixture_contract | Reject invalid dispatch limits before training starts | ACTUAL_FIXTURE_FAILURE_BEFORE_UPDATE |
| P168 | rl_dcp_worker_ack | Use the installer canonical digest for worker ACK checks | ACTUAL_FIXTURE_FAILURE_BEFORE_UPDATE |
| P169 | rl_typed_loader_fixture | Inspect the resolved loader callback contract | STATIC_FIXTURE_MISMATCH_LATER_EXERCISED |
| P170 | rl_typed_config_identity | Normalize equivalent typed optimizer configuration at the binding seam | ACTUAL_RUNTIME_BINDING_FAILURE_THEN_TARGET_PASS |
| P171 | rl_resume_scheduler_fixture | Use a changing schedule to test restored next-update LR | COVERAGE_GAP_CLOSED_BY_TINY_TARGET |
| P172 | rl_tiny_scope_and_recovery | State method-shell, synthetic-origin, and controlled recovery scope | CPU_METHOD_TARGET_PASS_WITH_PRODUCTION_BOUNDARIES_OPEN |
| P173 | qualification_evidence_protocol | Close fixture-owned checkpoint and journal handles on failure | FIXTURE_LIFECYCLE_HARDENED_AND_TINY_TARGET_PASS |
| P174 | rl_config_rank_identity | 启动随机HMAC误进入跨rank运行身份 | CPU_CANDIDATE_FIXED_PRODUCTION_GATES_OPEN |
| P175 | rl_typed_config_snapshot | 真实ModelSpec回调突破普通JSON快照 | CPU_CANDIDATE_FIXED_PRODUCTION_GATES_OPEN |
| P176 | posttrain_io | 无缓冲readline造成十亿级小read | FIXED_ACTUAL_FULL_PASS |
| P177 | posttrain_metadata | 镜像夹具漏掉真实元数据契约 | FIXED_BEFORE_SUCCESSFUL_FULL_PASS |
| P178 | posttrain_quality | 空机械review queue不能替代答案质量 | OPEN_SEMANTIC_AND_RIGHTS_EVIDENCE |
| P179 | sft_recipe | 工具与长序列语言覆盖不能从总量推断 | OPEN_EXPLICIT_MIXTURE_AND_TOOL_RELEASE |
| P180 | sft_release | 旧pack manifest缺完整来源与用途绑定 | OPEN_DERIVED_MANIFEST_RIGHTS_SEMANTIC_RELEASE_ARRAY_ACCOUNTING_PASSED |
| P181 | posttrain_audit_io | JSONL误作JSON数组导致越界读取 | BOUNDED147_HASH_ONLY_PILOT_VERIFIED_RAW_SEMANTIC_MASK_PENDING |
| P182 | rl_async_worker_lifecycle | 正常DCP fence导致采样子进程退出 | TINY_CPU_RECOVERY_SNAPSHOT_CLAIM_VERIFIED_GPU_ASYNC_OPEN |
| P183 | posttrain_audit_provenance | 旧worker导入与手写receipt合同漂移 | CPU_SCOPE_VERIFIED_PRODUCTION_GATES_OPEN |
| P184 | rl_sampling_identity | initial/refill不可变任务ID冲突 | CPU_SCOPE_VERIFIED_PRODUCTION_GATES_OPEN |
| P185 | posttrain_streaming_memory | hash-only定位的Python行号set耗尽有界内存 | BITMAP_STRESS_AND_ACTUAL147_PASS_OLD_ERROR_DETAILS_UNKNOWN |
| P186 | posttrain_audit_executor | 辅助测试遗漏执行接线与进程集合语义 | FIXED_REAL_CONTROLLER_AND_SELECTED19_PASS |
| P187 | posttrain_audit_main | 首条manifest与未初始化值比较 | FIXED_17_SYNTHETIC_AND_REAL19_PASS |
| P188 | posttrain_semantic_review | LLM审核误报与整包输出截断 | PARTIAL_ROOT_ADJUDICATION_NO_POPULATION_RELEASE |
| P189 | repository_agent_cwd | 相对复制覆盖共享仓库README | RESTORED_CLEAN_MAIN_TRAINING_UNTOUCHED |
| P190 | sft_tool_json | 宽松JSON与truthiness掩盖非法工具参数 | FIXED_ISOLATED709_AND_FRESH_MAIN709 |
| P191 | rl_qualification_hook | 诊断stop参数误变为所有production必填 | CANDIDATE_CPU85_14_PASS_NOT_MAIN_OR_GPU |
| P192 | rl_model_scale | tiny采样器64MiB资格不能支持1.52B | OPEN_STATIC_BLOCKER_NO_LARGE_MODEL_RUN |
| P193 | rl_shadow_digest | 裸模型哈希遗漏真实actor参数命名空间 | FIXED_FRESH_MAIN739_25_CPU_ONLY |
| P194 | sft_review_binding | LLM内容结论附错样本身份 | BINDING_CONTRACT12_AND_MAIN739_PASS_SEMANTIC_RELEASE_OPEN |
| P195 | posttrain_asset_inventory | 遗漏legacy资产回执导致重复下载 | DUPLICATE_REMOVED_ORIGINAL_PRESERVED_NO_SECOND_FULL_SCAN |
| P196 | rl_ipc_deadline | Pipe同步发送和半帧接收越过RPC超时 | FIXED_FRESH_MAIN739_25_CPU_ONLY |
| P197 | rl_bootstrap_model_lifetime | worker保留工厂原模型与deepcopy形成额外驻留 | FIXED_TINY_WEAKREF_AND_FRESH_MAIN755_29_CPU_ONLY |
| P198 | posttrain_semantic_review | 临时查看通道不完整及物理文件名误当逻辑身份 | FIXED_MECHANICAL_PIPELINE_NOT_QUALITY_RELEASE |
| P199 | posttrain_review_memory | 总wire上限晚于输出积累，资源拒绝迟到 | FIXED_11_SYNTHETIC_AND_ACTUAL_BOUNDED_VIEW |
| P200 | posttrain_review_resource_observer | durable发布后外围资源断言失败不能重写成整体成功 | FIXED_NEW_OWNED_QUALIFICATION_OLD_CAUSE_UNKNOWN |
| P201 | long_context_monitoring | 4K半日观察器不能验收16K/64K | OPEN_STAGE_AWARE_OBSERVER_REQUIRED |
| P202 | agent_read_scope | source-only搜索意外纳入运行证据与广泛build路径 | CONTAINED_NO_RUNTIME_QUALIFICATION |
| P203 | source_identity | 源码摘要一致但清单大小和绝对路径过期 | FIXED_METADATA_REBASED_SOURCE_HASHES_UNCHANGED |
| P204 | rope_diagnostics | 独立参考误用交错布局导致虚假RoPE大偏差 | FIXED_REFERENCE_CPU_RECHECKED_NOT_GPU_ADMISSION |
| P205 | source_output_scope | 运维源码中的控制字面量进入内部工具输出 | CONTAINED_PRIVATE_TOOL_OUTPUT_NO_PUBLICATION |
| P206 | distributed_update_failure | 单rank更新抛错而peer仍返回UPDATED | CPU_FIX_VERIFIED_GPU_FAILURE_CANARY_OPEN |
| P207 | sft_padding_metric | 全padding rank的local max loss出现NaN | CPU_FIX_VERIFIED_GPU_PARITY_OPEN |
| P208 | backend_source_publication | 共享文件系统目录rename失败及ready检查顺序错误 | ACTUAL_SOURCE_PREPARATION_VERIFIED_NOT_TRAINING_RELEASE |
| P209 | full_constructor_qualification | 真实Trainer构造诊断受fixture与CUDA设备选择阻塞 | BLOCKED_CUDA_SELECTION_PENDING_RESOURCE_HANDOFF |
| P210 | test_source_closure | 测试收集改变sys.path导致spawn子进程加载旧后端 | FULL_CPU_REGRESSION_VERIFIED |
| P211 | sft_launcher_source_selection | 配置声明vendor但启动器没有优先加载 | LAUNCH_PATH_CPU_TESTED_GPU_START_OPEN |
| P212 | semantic_extraction_fixture | 抽审工具的receipt形状及负控fixture先决条件遗漏 | SYNTHETIC_TOOL_VERIFIED_ACTUAL_DATA_NOT_RUN |
| P213 | source_card_research | 来源调研的配置歧义与split泄漏推断撤回 | INFERENCE_WITHDRAWN_PINNED_METADATA_AND_SOURCE_REVIEW |
| P214 | metadata_read_accounting | 外层源码pin快照重复读取实际selector元数据 | METADATA_SCOPE_BREACH_CONTAINED_NO_SOURCE_OR_QA_READS |
| P215 | repository_maintenance_memory | 仓库审计全量捕获Git blob stdout导致128MiB下OOM | STREAMING_FIX_MAIN782_AND_ACTUAL128MIB_AUDIT_VERIFIED |
| P216 | source_handoff_identity | 交付SHA后同目录继续修改导致中间测试源码无法复原 | FINAL_IMMUTABLE_SOURCE_REQUALIFIED_INTERIM_SOURCE_RETENTION_GAP_RECORDED |
| P217 | source_read_scope | 源码读取预算必须计入重复读取和先决 stat | CONTAINED_SOURCE_ONLY_PROCESS_DEVIATIONS_NOT_RETROACTIVE_PASS |
| P218 | semantic_file_binding | 逻辑JSON哈希不能替代实际带LF文件哈希 | FIXED_SYNTHETIC14_AND_ACTUAL76_RENDER |
| P219 | semantic_review | 有引用和高置信度仍可能误判任务语义 | CALIBRATED_ACTUAL14_NOT_POPULATION_RELEASE |
| P220 | sft_tool_conditioning | 工具调用进入loss而补充函数定义留在metadata | FIXED_MAIN832_CPU_NOT_ACTUAL_TOOL_RELEASE |
| P221 | native_rng_diagnostics | 只测假Tensor不能证明实际RNG序列化可解析 | FORMAT15_SYNTHETIC_PASS_ACTUAL_STAGE_FULLNATIVE_OPEN |
| P222 | native_control_diagnostics | 无状态metadata与八卡location格式假设 | SYNTHETIC30_PASS_ACTUAL_NATIVE_OPEN |
| P223 | test_fixture_calibration | 手写pickle和oracle表示导致夹具误报 | FIXTURES_CORRECTED_FAILURES_RETAINED |
| P224 | sft_review_registry_consumption | 隔离清单绑定在CLI丢失且新旧schema共享字段误判 | FIXED_CURRENT_MAIN_CPU914_ACTUAL_DATA_RELEASE_OPEN |
| P225 | rl_factory_and_resource_handoff | 真实factory拒绝bare module依赖且资源交接有租约窗口 | FIXED_CPU_ENTRY_CHAIN_GPU_AND_PRODUCTION_PENDING |
| P226 | bounded_native_metadata_ticketing | stage摘要字段、raw与normalized字典键及FD生命周期不一致 | FIXED_SYNTHETIC_READ_ONLY_SCOPE_ACTUAL_P201_OPEN |
| P227 | stage_aware_observability | 长阶段已运行但冻结ETA顶层仍显示4K指标 | CONTAINED_IN_NEW_STAGE_AWARE_PUBLIC_REVIEW_FROZEN_OBSERVER_UNCHANGED |
| P228 | posttrain_constructor_protocol | typed Config通过但真实DCP manager拒绝tiny loader | FIXED_MAIN918_SCOPE_FULLCTOR_GPU_OPEN |
| P229 | posttrain_data_evidence_contract | 父池证据校验使用手写fixture形状，遗漏真实producer字段差异 | ACTUAL_FAMILY_SUBSET_NOT_READY_AUTHENTIC_CLI_HELPER8_2_PASS |
| P230 | native_metadata_control_budget_join | builder预算输出未被collector消费，遗漏跨层读取衔接 | FIXED_SYNTHETIC33_9_ACTUAL_P201_OPEN |
| P231 | test_harness_device_scope | CPU测试设备边界和meta工厂封装互相干扰 | FIXED_SYNTHETIC_GLOO_LOOP_AND_META_GUARD_SCOPE_FULLCTOR_GPU_OPEN |
| P232 | posttrain_numerical_oracle | 数值测试自身的next-token标签和loss接口不正确 | FIXED_TEST_ORACLES_MAIN923_SYNTHETIC_CPU_ONLY |
| P233 | selected_parent_subset_contract | 完整父池的revision、branch和课程路径被草案错误假设 | SYNTHETIC18_PASS_ACTUAL_FULL_SUBSET_NOT_RUN |
| P234 | semantic_evidence_byte_binding | 审核标签看似一致而原文引用、字段与索引约定不一致 | VIEW_LITERAL19_FIXED_ADAPTER16_PASS_SOURCE_AUTH_RELEASE_OPEN |
| P235 | reward_verification | stdout 与提前退出可以伪造函数返回奖励 | BLOCKED_UNSAFE_CAPABILITY_TRUSTED_EVALUATOR_OPEN |
| P236 | sft_context_and_pack | 规范化丢掉非文本上下文且打包可绕过review | SOURCE_CHAIN_FIXED_ACTUAL_DATA_REBUILD_OPEN |
| P237 | recipe_and_source_closure | 新配方没有贯穿scoped producer与CLI源码镜像 | FIXED_CURRENT_SOURCE_SYNTHETIC_CHAIN |
| P238 | artifact_implementation_lineage | 外层源码pins没有完整随数据产物移交 | OPEN_ARTIFACT_IMPLEMENTATION_LINEAGE |
| P239 | artifact_lineage_dependency | 只绑定本阶段无法在祖先实现变化后使下游产物失效 | SYNTHETIC_SOURCE_CHAIN_FIXED_ACTUAL_REBUILD_OPEN |
| P240 | short_target_quality | 最短回答长度误删合法单数字数学标签 | FIXED_SYNTHETIC_QUALITY_BOUNDARIES_ACTUAL_COVERAGE_OPEN |
| P241 | qualification_launcher | 测试启动器缺main guard导致spawn子进程递归跑pytest | FIXED_QUALIFICATION_HARNESS |
| P242 | data_controller_budget | 执行票字段和日志溢出探测字节未对齐读取预算 | SYNTHETIC_CONTROLLER14_PASS_PRODUCTION_DISABLED |
| P243 | owned_input_read_budget | 重复扫描先读取后报预算不足且不同role可借用额度 | SYNTHETIC_IO17_PASS_AUTHORITY_PARSER_OPEN |
| P244 | qualification_reporting | 计划pins与运行时注入控制的计数口径混淆 | FIXED_REPORTING_SCOPE_NO_CODE_COVERAGE_CHANGE |
| P245 | publication_worker_environment | 隔离审计环境没有交互Git的信任配置 | ISOLATED_GIT_AUDIT_FIXED_FINAL_INDEX_RECHECK_REQUIRED |
| P246 | half_day_monitoring_contract | 零回执覆盖与文件身份/逻辑身份混淆 | FIXED_READONLY_MONITORING_NO_TRAINING_MUTATION |
| P247 | posttrain_fixed_worker_cli | 固定路由builder与真实worker parser及角色数量不一致 | FIXED_ISOLATED_CLI_10_PRODUCTION_AUTHORITY_OPEN |
| P248 | native_control_observer | DCP控制项envelope与纯解析器迁移中的前置拒绝及类型错误 | FIXED_SYNTHETIC_22_PLUS4_ACTUAL335_ENGINE_OPEN |
| P249 | bounded_DCP_metadata | 惰性metadata对象语义与规模预算未覆盖真实线格式 | FIXED_SYNTHETIC_GRAPH_PROFILE_ACTUAL_HEADER_OPEN |
| P250 | SFT_positive_fixture | 生产器正例全部丢弃仍被测试判为通过 | FIXED_NONEMPTY_SYNTHETIC_9_ACTUAL_REBUILD_OPEN |
| P251 | RL_training_objective_audit | rollout审计与float32训练目标的有效组判定相反 | FIXED_MAIN1002_56_DATA_REBUILD_REQUIRED |
| P252 | RL_diagnostics | 有限可选指标的均值在中间求和溢出 | FIXED_MAIN1026_62 |
| P253 | SFT_base_admission | 容量声明缺失或非整数被默认值和比较运算掩盖 | FIXED_MAIN1026_62 |
| P254 | posttrain_source_bridge | 模拟回调掩盖真实接口差异及提前失败的撤销假阳性 | FIXED_SYNTHETIC_REAL_WORKER4_PRODUCTION_OPEN |
| P255 | posttrain_sealer | 持有式输入、真实producer与封存提案的边界 | FIXED_SYNTHETIC_PROPOSAL_PRODUCTION_OPEN |
| P256 | posttrain_node_admission | TorchElastic新进程组与SFT父子进程节点准入 | FIXED_CPU_DISTRIBUTED_FIXTURES_GPU_OPEN |
| P257 | rl_cached_sampler | 采样终点取消和子模块训练态漂移 | FIXED_CPU_MAIN_QUALIFIED_GPU_OPEN |
| P258 | rl_async_settlement | 重复cancel可使等待线程结算的协程提前退出 | FIXED_CPU_MAIN_QUALIFIED_POOL_POLICY_OPEN |
| P259 | rl_node_source_loader | RL共同节点准入与目录fstat失败FD泄漏 | FIXED_CPU_MAIN_QUALIFIED_GPU_OPEN |
| P260 | posttrain_stage_io | 路径式adapter尚未具备持有式输入读取 | ZIP_FIXED_SYNTHETIC21_ACTUAL_DAG_OPEN |
| P261 | posttrain_review_workflow | 准备拒绝、旧夹具与源码输出截断不得混入产品缺陷 | FIXED_WORKFLOW_CURRENT_MAIN_RETESTED |

## P001 校准样本与筛选哈希相关

**症状：** warmup全量web中fineweb-edu约19.59%，校准前缀33.60%；全阶段配比掩盖偏差。

**根因/未知项：** 筛选、tie-break、截断和校准复用doc_id顺序，样本非独立。

**处置：** 用独立文档rank覆盖完整已选集合，核对实际域计数并绑定同一打开FD。

**验证与范围：** 独立校准及完整实际消费配比验收通过；pilot区间不替代全流审计。

**可复用规则：** 校准抽样与训练排序使用独立随机化，估算和实际消费分别对账。

证据：`report/E133_E134_DATA_ORDER_REMEDIATION_20261114.md`。

## P002 全量配比正确但时间切片漂移

**症状：** warmup连续十段web由72.70%降至49.90%，目标60%。

**根因/未知项：** 质量选择与训练顺序相关，总计数无法发现时间漂移。

**处置：** 保留token/ledger和因果目标集合，独立B8块置换；绑定完整双射及manifest SHA。

**验证与范围：** 首末样本、阶段转换、拓扑恢复、换索引拒绝和实际时间切片审计通过。

**可复用规则：** 配比要同时检查全程守恒、实际前缀与时间切片；恢复必须绑定排序身份。

证据：`report/E133_E134_DATA_ORDER_REMEDIATION_20261114.md`, `pretrain/backends/torchtitan/yuformer_ext/block_permutation.py`。

## P003 旧前缀不能证明生产数据质量

**症状：** 旧研究前缀约92.53% web、1.58%中文，不能代表生产warmup。

**根因/未知项：** 研究配置、样本前缀与当前正式配方身份不相同。

**处置：** 从真实生产配置派生数值/恢复/持续控制，绑定最终模型、seed、batch、数据和源码。

**验证与范围：** 最终同样本0.530B/1.5166B控制及扩大验证通过；旧实验保持原范围。

**可复用规则：** 资格必须覆盖实际生产执行闭包，不能按名称复用旧PASS。

证据：`experiments/e2_architecture/results/model-scale-scientific-assessment.json`, `pretrain/scripts/qualification_identity.py`。

## P004 Flex自动decode tile不兼容GQA

**症状：** 短GQA路径AUTO decode在tile128与BLOCK_M512之间失败。

**根因/未知项：** 自动kernel选择与实际GQA布局不匹配。

**处置：** 显式采用经过验证的TRITON路径，对实际head/layout执行输出与梯度对拍。

**验证与范围：** 八卡operator及集成模型资格通过；这不替代最终模型能力。

**可复用规则：** attention优化同时验证语义、梯度、短长序列和真实布局。

证据：`experiments/e2_architecture/results/flex_swa_20261114`, `pretrain/backends/torchtitan/flex_module_parity.py`。

## P005 64K重计算与保存策略失效

**症状：** 整层重计算出现非有限梯度，另一MLP配置在最终保存出现NCCL/CUDA错误。

**根因/未知项：** 64K显存、重计算与异步保存组合超出已验证执行路径。

**处置：** 采用实际通过的MLP重计算、32路loss chunk、GC策略及rank-bound stager。

**验证与范围：** 真实16K/64K训练、验证、最终保存和两阶段全状态SIGKILL恢复通过。

**可复用规则：** 必须测到最终保存与恢复，4K smoke不能外推64K。

证据：`midtrain/README.md`, `data/health/midtrain-actual-eight-gpu-stage-qualification.json`。

## P006 CPU保存线程在GPU0建多余context

**症状：** NVML观察15个context，GPU0多占约3.55GiB。

**根因/未知项：** 异步DCP CPU进程反序列化CUDA状态，默认设备未按rank绑定。

**处置：** 长阶段使用显式rank-bound eager stager；不热改正在跑的4K源码。

**验证与范围：** 真实HOST PID/UUID核对15→8，长阶段保存和恢复通过。4K额外context作为已知且容得下的限制保留。

**可复用规则：** CPU路径也检查CUDA反序列化和rank设备映射；用NVML核对实际进程。

证据：`midtrain/docs/SOURCE_PROVENANCE.md`, `midtrain/src/yuformer_midtrain/checkpoint.py`。

## P007 短replay的books供给不足

**症状：** V1完整窗口准入发现短books可用文档不足。

**根因/未知项：** 将短replay源限制在不够的anneal集合。

**处置：** V2采用有界稳定短文档和已记录的配比调整，不动主4K数据。

**验证与范围：** 两长阶段完整窗口release独立审计PASS；V1失败保留。

**可复用规则：** 先以唯一文档/窗口容量证明供给，再发布阶段配方。

证据：`data/health/long-production-window-release-v2.json`。

## P008 下一步LR与调度器虚拟终点差一

**症状：** 按表面cosine公式推导的保存LR可能与上游实际next-update不符。

**根因/未知项：** 已完成step、下一次更新、total+1虚拟终点与日志时机混用。

**处置：** 用独立公式与锁定TorchTitan实际调度器边界、真实标量及原生LR对拍。

**验证与范围：** warmup/stable/decay边界与四个实际长阶段资格轨迹通过；正式LR持续校验。

**可复用规则：** 恢复验收分别对账scheduler step和保存的next optimizer LR。

证据：`pretrain/backends/torchtitan/lr_schedule_contract.py`, `report/PRETRAIN_HALF_DAY_REVIEW_20261117T0046.md`。

## P009 TensorBoard事件快照名称未被识别

**症状：** 已复制的events-0前缀不能被EventAccumulator识别。

**根因/未知项：** 读取器依赖events.out.tfevents命名约定。

**处置：** 用标准命名保存不可变前缀并独立重读。

**验证与范围：** 第2000步原始及复制事件十个tag逐值匹配；旧失败证据归档。

**可复用规则：** 文件格式契约也包含发现/命名规则，复制成功不等于可读取。

证据：`report/FIRST_FORMAL_VALIDATION_2000_20261115.md`。

## P010 step1验证和scalar reservoir边界

**症状：** 验证观察器误拒绝实际step1；有限reservoir可能使最近100点P10口径失真。

**根因/未知项：** 未完整对应真实验证日程，默认scalar缓存上限不能代表全部记录。

**处置：** 保留step1/final边界并完整加载scalars；以真实轨迹验证观察器。

**验证与范围：** 完整日程检查和实际多运行事件回放通过；reservoir问题在正式超过上限前修复。

**可复用规则：** 监控也要用真实事件和终点/默认缓存反例验证，不能只测训练器。

证据：`report/history/operations-consolidation-20261123/ACTIVE_PRETRAIN_OPERATIONS.md`。

## P011 RULER资产未展开LFS或上下文不足

**症状：** LFS pointer被当词库，原始案例存在低于75%context长度的输入。

**根因/未知项：** 下载成功不等于真实资产，tokenizer改变目标长度。

**处置：** 核对真实LFS对象、原始文件和tokenizer，固定候选顺序取满足长度的案例。

**验证与范围：** 13任务×32案例×3长度的1248条诊断案例审计通过，非官方完整benchmark。

**可复用规则：** 评测资产验证内容和几何尺寸，不能把smoke子集包装成公开成绩。

证据：`eval/docs/CONTEXT_STAGE_PIPELINE.md`, `eval/results/frozen_context_stage_cases_20261115.json`。

## P012 RepoQA gold不能被原评分器正确识别

**症状：** C++ nested-function等gold自测可仅约0.5757 BLEU，未过0.8标准。

**根因/未知项：** 提取器和真实函数边界/注释格式相互影响。

**处置：** 保留原评分器阈值，对gold做自一致性eligibility检查后冻结案例。

**验证与范围：** 48个gold实际自测和288个带/不带context案例审计通过；模型能力尚待测。

**可复用规则：** 先证明评分器能识别gold，再解释模型分数；不靠降低阈值过门禁。

证据：`eval/docs/CONTEXT_STAGE_PIPELINE.md`, `eval/src/yuformer_eval/stage_scores.py`。

## P013 CRLF被审计器误归一化

**症状：** 长文原始正文核对出现字节不一致告警。

**根因/未知项：** 审计脚本read_text转换CRLF，而冻结文本保留原字节。

**处置：** 审计使用read_bytes().decode，不修改冻结案例。

**验证与范围：** 独立raw重编码、UTF8字节分母与目标排除EOD检查通过。

**可复用规则：** 查差异先区分生产资产变化和审计器自身转换。

证据：`eval/docs/CONTEXT_STAGE_PIPELINE.md`, `report/history/operations-consolidation-20261123/ACTIVE_PRETRAIN_OPERATIONS.md`。

## P014 共享存储rename或hardlink被拒绝

**症状：** 目录rename或跨目录硬链接可能EPERM，首检查点归档不能假定POSIX支持。

**根因/未知项：** 实际共享存储权限/操作语义与本地盘不同。

**处置：** 按实际错误使用受支持的逐文件复制、fsync与SHA核对。

**验证与范围：** 首250步9文件独立复制及完整字节校验通过；原失败路径保留。

**可复用规则：** 存储原语先在目标文件系统验证，完成标记必须最后持久化。

证据：`docs/research/工程经验记录.md`, `data/health/first-formal-checkpoint-250-admission-20261115.json`。

## P015 外围SIGKILL而八卡仍在训练

**症状：** 2026-11-18主协调、租约owner和辅助守护成为zombie，旧JSON仍为RUNNING。

**根因/未知项：** SIGKILL已确认，发送来源未知；cgroup oom_kill=0，不能归因为OOM。

**处置：** 确认原bash/torchrun/八worker身份，归档证据，显式接管原generation/token并恢复守护。

**验证与范围：** 八卡未重启，92份历史控制状态、实际LR及验证重读通过，后续半日复核持续运行。

**可复用规则：** 检查实际进程和启动时间；活训练不能被新租约generation误fence。

证据：`report/PRETRAIN_OUTER_SUPERVISOR_RECOVERY_20261118.md`, `data/health/live-pretrain-supervisor-recovery-admission-20261118.json`。

## P016 books短窗小幅回升

**症状：** 第56000→60000步books 2.617864→2.621027，+0.120791%；其他八域及总体改善。

**根因/未知项：** 尚未确定原因；固定64样本点估计不能证明是噪声。

**处置：** 保留关注状态，核对配方、source、游标、LR与恢复计数，继续冻结训练并观察。

**验证与范围：** 243份检查点控制记录、6080个LR标量通过，stable游标正确；不声明该质量项已恢复。

**可复用规则：** 小幅单域取舍要量化并留痕，不通过改数据或抹告警制造单调曲线。

后续测量（2026-11-23T12:51:56.040119+00:00）：62000/64000 books loss为2.613039732/2.610648870，均低于56000的2.617864370；原回升事实保留，根因未定，不称为代码修复。

后续测量（2026-11-24T00:46:27.565310+00:00）：68000 books loss为2.604212284，低于64000的2.610648870及56000的2.617864370；66000曾小幅回升。只记录后续测量，原事故与未知根因保留。 见 `report/PRETRAIN_HALF_DAY_REVIEW_20261124T0046.md`。

后续测量（2026-11-26T00:46:28.827005+00:00）：80000→82000→84000 books loss为2.586742878→2.588207722→2.588283300，累计+0.059551%；小幅连续回升保留观察，未改配方或确定根因。 见 `report/PRETRAIN_HALF_DAY_REVIEW_20261126T0046.md`。

证据：`data/health/books-domain-regression-followup-20261123T0046.json`, `report/PRETRAIN_HALF_DAY_REVIEW_20261123T0046.md`。

## P017 旧归档进入待提交集合和远端写权限不足

**症状：** 初次整理时约13.65GB旧检查点/归档进入待提交集合，远端仅早期代码；当时SSH和聊天连接器账号均无写权限。

**根因/未知项：** 重型运行档案未完全排除，远端账号与仓库写权限不匹配。

**处置：** 排除重型运行资产并核验391份冻结依赖未变，保留本地提交与bundle。用户完成GitHub官方设备授权，以隔离CLI登录yuhaoyan04；仅配置本仓库HTTPS pushurl及credential helper，非强制推送后核对远端main。

**验证与范围：** 清理961文件/13,661,559,135字节；实际账号yuhaoyan04、push=true；2026-11-23T04:46:22.980598+00:00远端main核验等于b41084f4d14565b1449f59f482d63c507ea12b8b。聊天连接器与原SSH身份未改；后续提交需单独核验。

**可复用规则：** 分离重型资产与轻量结果；提交身份、SSH身份、连接器身份和CLI身份分别核验，仓库级隔离凭据避免改全局环境；以实际远端SHA确认发布。

证据：`docs/engineering/REPOSITORY_MAINTENANCE.md`, `report/REPOSITORY_MAINTENANCE_20261123.md`, `report/metrics/repository_publication_20261123.json`。

## P018 多域短窗回升与比较基准不一致

**症状：** 64000相对60000的code/math/multilingual分别回升0.179529%/0.112315%/0.046690%；聚合相对60000下降0.106300%，却相对62000上升0.123285%。

**根因/未知项：** 质量变化根因未定。不同窗口参照导致方向不同；已检查source pins、LR、游标及断点控制状态，未找到对应配置错误，不能凭此排除真实质量变化或宣称只是噪声。

**处置：** 保留原attention状态，同时报告前一次点和三点窗口参照；展示所有九域近期曲线，继续冻结训练并在下一12小时复核重新评估。

**验证与范围：** 259份原生控制记录、6482个实际LR标量和最新三次固定heldout事件前缀通过；九域64000均低于54000，books已低于56000，但短窗域回升仍为开放观察。固定64样本无此处置信区间，最终能力未测。

**可复用规则：** 趋势报告必须写明参照step；总均值改善不能消除单域退步，后续点变好不等于根因已修复。

后续测量（2026-11-24T00:46:27.565310+00:00）：68000九域和聚合均低于64000/66000；相对64000聚合-0.565465%，code/math/multilingual分别-1.048489%/-0.585728%/-1.379715%。本次半日运行复核PASS，原attention不改写；未进行配方干预，不宣称因果修复。 见 `report/PRETRAIN_HALF_DAY_REVIEW_20261124T0046.md`。

后续测量（2026-11-25T12:46:37.393748+00:00）：76000→78000→80000 multilingual loss为2.502657413→2.508134604→2.524358034，累计+0.867103%；相邻四窗实际输入份额1.986%–2.000%，未见粗域供给大幅下降。323份控制记录/8078个LR标量通过；域内组成与质量变化根因仍未知，原attention保留。 见 `report/PRETRAIN_MULTILINGUAL_VALIDATION_FOLLOWUP_20261125T1246.md`。

后续测量（2026-11-26T00:46:28.827005+00:00）：84000 multilingual loss2.497805357，较80000下降1.051859%；code较80000回升0.362229%，聚合下降0.234692%。339份控制记录/8478个实际LR标量通过。原multilingual回升事实保留，未宣称因果修复；本次books/code仍为开放观察。之前72000..80000的只读粗域计数不外推为新窗口的实测。 见 `report/PRETRAIN_HALF_DAY_REVIEW_20261126T0046.md`。

后续测量（2026-11-27T00:46:29.572923+00:00）：88000→90000→92000 code loss为1.080573082→1.087672710→1.082257390，multilingual为2.479354143→2.484278679→2.479458809。最新均低于90000，但相对88000分别+0.155872%/+0.004221%；聚合相对88000下降0.100136%。370份断点控制记录、9276个实际LR标量、稳定阶段游标及固定验证前缀通过，未找到配置/恢复错误；固定64样本不提供此处置信区间，原因仍未知。保持原attention，继续冻结训练并在下一12小时复核，不变更最终质量门禁；旧窗口语料计数不外推为新窗口实测。 见 `report/PRETRAIN_HALF_DAY_REVIEW_20261127T0046.md`。

后续测量（2026-11-29T00:46:27.907831+00:00）：104000→106000→108000 code loss为1.073017836→1.070905805→1.073350906，最新相对104000回升0.031041%；聚合持续下降到2.250511646，相对104000下降0.095308%。434份原生控制记录、10872个实际LR标量和stable游标/固定验证前缀通过，未发现对应配置/恢复错误。固定64样本未给出此处置信区间，不宣称只是噪声；原因仍未知，保持attention、冻结配方和后续最终能力门禁，下一半日复核继续跟进。 见 `report/PRETRAIN_HALF_DAY_REVIEW_20261129T0046.md`。

后续测量（2026-11-29T12:46:34.080447+00:00）：108000→110000→112000 multilingual loss为2.452869892→2.451836109→2.466279507，最新相对108000回升0.546691%。聚合相对108000下降0.067325%，相对110000上升0.010846%；两个参照分别保留。450份原生控制记录、11272个实际LR标量、stable游标和固定验证前缀通过，未发现对应配置/恢复错误；旧72000..80000输入计数不能证明新窗口域内组成。固定64样本无此处置信区间，根因仍未知，保持attention及冻结配方，下一半日复核继续跟进，最终质量门禁不变。 见 `report/PRETRAIN_HALF_DAY_REVIEW_20261129T1246.md`。

后续测量（2026-11-30T12:46:27.623783+00:00）：120000相对116000，academic/code/multilingual分别回升0.043167%/0.014047%/0.215487%；code和multilingual最新均低于118000。聚合2.243932009→2.244335890→2.242680550，最新相对窗口起点下降0.055771%。482份断点控制记录、12070个实际LR标量、stable游标及固定验证前缀通过；未发现对应配置/恢复错误，根因仍未知。固定64样本不提供此处置信区间，保持attention和冻结配方，不把旧域计数当作新窗口实测，下一半日复核跟进；最终质量门禁不变。 见 `report/PRETRAIN_HALF_DAY_REVIEW_20261130T1246.md`。

后续测量（2026-12-01T00:47:22.110502+00:00）：124000相对120000，code/math/qa回升0.046285%/0.358989%/0.060931%；math120000→122000→124000 loss为1.816120386→1.818130374→1.822640061，连续两次回升。聚合2.242680550→2.241503716→2.241186857持续下降。498份断点控制记录、12470个实际LR标量、stable游标与固定验证前缀核验通过，未找到对应配置/恢复错误。质量变化根因未知，固定64窗口没有此处置信区间；保持attention、冻结配方和最终门禁，下一半日继续跟进。P019公开下游评测缺口仍未补齐，不用低PPL代替任务成绩。 见 `report/PRETRAIN_HALF_DAY_REVIEW_20261201T0046.md`。

后续测量（2026-12-01T12:46:31.094903+00:00）：128000相对124000，books/chinese/code分别回升0.153755%/0.136560%/0.014362%。books2.550963163→2.551352978→2.554885387连续两次回升；math1.822640061→1.818475723→1.816257954连续改善，原math回升事实保留。聚合2.241186857→2.238706589→2.240053654，相对窗口起点改善但相对前一次回升。514份断点控制记录、12868个实际LR标量及stable游标/source/固定验证前缀通过；未识别配置/恢复错误，根因未知，不归为噪声，不用原窗口计数推断新窗口混合；保持attention、冻结配方和最终能力门禁，下一半日继续观察。P019下游成绩/逐文档CI缺口仍在。 见 `report/PRETRAIN_HALF_DAY_REVIEW_20261201T1246.md`。

后续测量（2026-12-02T12:46:40.588249+00:00）：132000→134000→136000 encyclopedia loss为2.291595459→2.292120457→2.292372704，连续两次回升、累计0.033917%。聚合2.235051632→2.234683514→2.233671427持续下降，其余八域最新低于132000。546份断点控制记录、13668个实际LR标量及stable游标/source/固定验证前缀通过；未识别配置/恢复错误，质量变化原因未知。保留attention，不归因噪声；64窗口点估计无逐文档CI，公开下游仍未测，继续冻结配方和最终门禁，下一半日跟进。 见 `report/PRETRAIN_HALF_DAY_REVIEW_20261202T1246.md`。

后续测量（2026-12-03T12:46:41.519398+00:00）：140000→142000→144000聚合loss为2.230554104→2.231183052→2.230868816，最新低于前一次但相对窗口起点回升0.014109%，不能写聚合持续改善。books/code/encyclopedia/multilingual分别相对起点回升0.044787%/0.027171%/0.049355%/0.365009%；multilingual2.422598600→2.426549435→2.431441307连续回升。578份断点控制记录、14466个实际LR标量与stable游标/source/固定验证前缀通过，未识别配置/恢复错误；根因未知。保留attention，不把固定64窗口的点估计归因噪声；下一半日跟进，配方和最终门禁保持冻结。P019公开下游和逐文档CI仍未补齐。 见 `report/PRETRAIN_HALF_DAY_REVIEW_20261203T1246.md`。

后续测量（2026-12-04T00:46:39.544154+00:00）：144000→146000→148000聚合loss为2.230868816→2.229171038→2.229172707，最新相对起点改善0.076029%，相对前一次略高，不写逐次单调改善。multilingual2.431441307→2.418074131→2.421377897，最新低于144000，旧回升事实保留；code1.059831262→1.059846878→1.061350346连续回升，累计0.143333%；books/encyclopedia相对起点回升0.023608%/0.030510%。594份断点控制记录、14866个LR标量及stable游标/source/固定验证前缀通过，未识别配置/恢复错误，根因未知。保留attention、固定64窗口点估计限制和P019下游缺口，继续冻结配方及最终门禁，下一半日跟进。 见 `report/PRETRAIN_HALF_DAY_REVIEW_20261204T0046.md`。

证据：`report/PRETRAIN_HALF_DAY_REVIEW_20261123T1246.md`, `report/PRETRAIN_DOMAIN_VALIDATION_FOLLOWUP_20261123T1246.md`, `report/metrics/domain_validation_followup_20261123T1246.json`。

## P019 低验证PPL尚不能证明公开下游能力达标

**症状：** 正式训练超过500B labels，固定九域CE/PPL长期改善，但未完成当前生产模型的公开下游任务评测及逐样本CI；不能判断相对同规模模型的能力水平。

**根因/未知项：** 周期验证只输出64窗口/域聚合CE；公开任务adapter/数据准入和独立计算尚未完成，不能用预启动资格或未来长阶段计划填补真实能力结果。

**处置：** 以OLMo2/SmolLM2/DCLM原文对照，计算真实CE→PPL及日志尖峰代理；明确局部回退和8个梯度标记，提出保留100000/120000checkpoint的同协议独立补测。未抢占GPU、未改配方或冻结门禁。

**验证与范围：** 61个固定验证点重算等域宏平均；120000 CE2.24268055/PPL9.418544，九域相对100000均改善。日志前缀绑定SHA、去除rank重复，训练loss7sigma代理0/4498，梯度8/4498；两个裁剪前梯度点>1并后续回到范围，根因未定。公开任务成绩和逐文档CI仍未测。

**可复用规则：** 分别核对优化、语言建模、下游任务和系统可靠性；PPL是exp自然对数CE，跨tokenizer不可直接排名；使用真实文本bytes计算BPB。记录空缺，不用loss替代准确率或代码通过率。

证据：`report/INDUSTRY_TRAINING_QUALITY_COMPARISON_20261130.md`, `report/metrics/industry_quality_comparison_20261130.json`, `report/metrics/downstream_diagnostic_plan_20261130.json`。

## P020 受限数据源401与候选下载完成量混淆

**症状：** 首批67文件中Infinity的7个数据文件401；元数据/README可读不能证明数据文件可下载。

**根因/未知项：** 源要求获授权的HuggingFace账号。

**处置：** 保留原attempt INCOMPLETE与7条错误，继续其他60文件并单独锁定中文替代4文件；未接受账号条款或索取聊天token。

**验证与范围：** 其余60文件与替代4文件完整校验尺寸及源hash；原缺失7文件不计入完成数。

**可复用规则：** 同时核对清单/字节/hash和授权；替代源使用新版本清单，不通过删失败行制造原始成功。

证据：`report/POSTTRAIN_PREPARATION_STATUS_20261204.md`, `sft/docs/PREPARATION_20261204.md`, `rl/docs/INDUSTRIAL_PLAN_20261204.md`, `report/metrics/posttrain_preparation_20261204.json`。

## P021 上游system与thinking标记、逐回答正确性数组边界

**症状：** OpenThoughts独立system和四个思考/解答标记不等同常见think标签；OpenR1正确性是generation数组，数据源名称220k不等于当前子集行数。

**根因/未知项：** 不同数据源的元信息和回答选择语义不同。

**处置：** 保留system，严格拆分思考/答案；逐字匹配选中generation并绑定对应完整/正确性；归档旧adapter，停止仅OpenThoughts旧worker并以v2重做。

**验证与范围：** 新增反例测试通过；所选OpenR1数据子集全93733行处理完成，64913结构候选，28619明确drop，201adapter review。不称为本地已验证正确。

**可复用规则：** 先查看真实schema/行，再实现适配；数组验证标记必须绑定实际回答，旧source worker/源码快照保留。

证据：`report/POSTTRAIN_PREPARATION_STATUS_20261204.md`, `sft/docs/PREPARATION_20261204.md`, `rl/docs/INDUSTRIAL_PLAN_20261204.md`, `report/metrics/posttrain_preparation_20261204.json`。

## P022 RL锁版本与真实上游依赖/CUDA不一致

**症状：** 旧记录Torch2.13/SGLang0.5.20，实际锁定verl commit pyproject规定Torch2.11/cu130/SGLang0.5.12；README还存在CUDA12.6说法。

**根因/未知项：** 手工锁未按同一上游源码闭包核对，latest异步文档也不自动适用旧V0。

**处置：** 锁标BLOCKED，保存旧记录及实际pyproject SHA；独立设计原生CPU验证与后续GPU环境，不改活跃驱动/训练环境。

**验证与范围：** 已读取锁定commit pyproject并存证；当前没有签发正式RL GPU兼容PASS。

**可复用规则：** 锁定版本名称不是资格，环境/框架/推理engine/driver要实际统一验证。

证据：`report/POSTTRAIN_PREPARATION_STATUS_20261204.md`, `sft/docs/PREPARATION_20261204.md`, `rl/docs/INDUSTRIAL_PLAN_20261204.md`, `report/metrics/posttrain_preparation_20261204.json`。

## P023 容器子挂载与代码grader基础设施状态伪造边界

**症状：** 普通bind /usr失败，随后setpriv因受限root缺少proc信息失败；仅检查stderr/退出99会被待测程序伪造infra_error。

**根因/未知项：** 源目录含锁定子挂载，capability工具依赖运行环境；不可信输出不能充当trusted readiness。

**处置：** 递归bind并逐子挂载只读；bootstrap直接清空并核对caps、设no_new_privs及seccomp；通过独立就绪pipe判定setup，进入用户代码前关闭该FD。

**验证与范围：** 正常stdin、宿主文件/环境隔离、禁网/禁fork、只读runtime、超时/输出上限与stderr/退出码spoof测试通过。只测试本地Python stdlib隔离，不声称正式安全认证或下载题目正确率。

**可复用规则：** grader infra与答案错误分开，可靠状态不能来自待测代码的输出；先测环境本身再跑候选代码。

证据：`report/POSTTRAIN_PREPARATION_STATUS_20261204.md`, `sft/docs/PREPARATION_20261204.md`, `rl/docs/INDUSTRIAL_PLAN_20261204.md`, `report/metrics/posttrain_preparation_20261204.json`。

## P024 非方形decode因果对齐与旧策略KVcache边界

**症状：** 增量decode的query长度1、key为历史长度，直接复用is_causal可能对齐到首key；权重更新后复用旧cache会混合策略。

**根因/未知项：** prefill与decode几何、全局/SWA缓存和策略版本语义不同。

**处置：** 原生cached policy使用绝对位置mask、分块prefill、SWA有限历史及参数version守卫；group queue要求所有worker确认权重SHA/version。

**验证与范围：** 真实tiny YuFormer full-prefix对逐次decode、window1、GQA/QKnorm/部分RoPE/门控SWA与采样behavior logprob均通过CPU对拍；更新权重后cache拒绝。正式H800速度/worker权重传输未测。

**可复用规则：** 同权重逐token概率对拍先于性能优化；异步计算不等于严格online，必须定义滞后与旧group处理。

证据：`report/POSTTRAIN_PREPARATION_STATUS_20261204.md`, `sft/docs/PREPARATION_20261204.md`, `rl/docs/INDUSTRIAL_PLAN_20261204.md`, `report/metrics/posttrain_preparation_20261204.json`。

## P025 Flex CPU反向不支持与SFT候选资格边界

**症状：** 对packed Flex做CPU梯度对拍时报NotImplementedError；不能把CPU前向PASS当成GPU训练合格。

**根因/未知项：** 所锁PyTorch明确不支持Flex CPU backward。另一个测试fixture初始使用untied模型却用embedding作lm_head，已改为按实际权重绑定选择。

**处置：** CPU对拍真实SDPA梯度和分块CE；Flex只做CPU前向。GPU路径显式compile，八卡反向/吞吐/恢复保留独立门禁。

**验证与范围：** 62项CPU测试通过，含真实TorchTitan候选model/loader/config和分块CE对拍；GPU未运行。

**可复用规则：** 分别证明设备/精度/前向/反向/编译/吞吐；测试头部权重必须对应实际tied/untied配置。

证据：`report/POSTTRAIN_PREPARATION_STATUS_20261204.md`, `report/metrics/posttrain_cpu_tests_20261204_v2.json`, `report/metrics/posttrain_preparation_20261204.json`。

## P026 RL包装问题与SFT裸问题的哈希隔离缺口

**症状：** DAPO在问题前后添加Solve.../Answer...指令，整个first-user哈希与同题SFT裸问题不同。

**根因/未知项：** 第一用户题族哈希只防system和答案变体，不能覆盖已知提示包装或完整问题嵌入。

**处置：** 全局v1保持结构候选；最终curation强制增加已知包装规范化与RL完整题目保留索引，完成前不发训练release。

**验证与范围：** 真实2470244输入完成curation，1018347条选中记录独立schema/hash/message/split/任务保留审计通过；995000条SFT train在声明的完整正文/包装策略下不命中保留题。21332条SFT回答内命中已review。该具体包装哈希缺口在声明策略下已修复；任意语义改写/更宽近重复仍OPEN，不能称无污染证明。

**可复用规则：** 跨SFT/RL隔离要绑定真实任务正文，不能只哈希完整聊天请求；不凭单个split字段认定无泄漏。

证据：`report/POSTTRAIN_PREPARATION_STATUS_20261204.md`, `report/metrics/posttrain_cpu_tests_20261204_v2.json`, `report/metrics/posttrain_preparation_20261204.json`。

## P027 下载的代码测试覆盖不足与gold校准失败边界

**症状：** Codeforces official_tests_complete常为false，generated_tests可能只是整数；APPS大量题仅一个样例或不受当前stdio适配支持。

**根因/未知项：** 来源名称和测试字段存在不能证明测试完备/可评分；特殊checker、交互、函数调用和stdlib约束各不相同。

**处置：** 要求3..256实际独立输入与至少两类输出，完整gold通过并拒绝三类负对照；Python命名空间隔离，期望答案留父进程，基础设施错误不给负奖励。

**验证与范围：** APPS5000+MBPP464共5464行，701条局部候选、4763条review；这不是模型成绩，仍待全局污染/题族扫描。TACO补充已启动。

**可复用规则：** reward可用性须实跑gold和攻击/负对照；例子数/生成测试计数不能冒充完整测试。

证据：`report/POSTTRAIN_PREPARATION_STATUS_20261204.md`, `report/metrics/posttrain_cpu_tests_20261204_v2.json`, `report/metrics/posttrain_preparation_20261204.json`。

## P028 零滞后预取产生大量必弃旧组

**症状：** 旧60更新在线CPU实验丢弃292组旧版本rollout。

**根因/未知项：** strict lag0下actor更新期间无版本预算的异步生产无法被下一版本消费，仅队列容量不能限制累计浪费。

**处置：** 每版本generation credits、整batch原子领取/完成、全部worker实际权重SHA ACK及线程取消等待；最终版本预算0。

**验证与范围：** 60更新2worker/G8/2组每更新，过期组0、ACK60；合成多任务准确率25%→18.75%近随机，正对照类别概率.240243→.638636，仅协议/优化机制合格。

**可复用规则：** 按版本发生产预算并计过期组与实际端到端耗时；吞吐与能力分别证明。

证据：`report/POSTTRAIN_PREPARATION_STATUS_20261204.md`, `report/metrics/posttrain_cpu_qualification_20261204_v3.json`, `report/metrics/posttrain_preparation_20261204.json`。

## P029 同形权重的RoPE语义交接风险

**症状：** 只核对张量形状和runtime hash，仍可能以错误RoPE base解释预训练权重。

**根因/未知项：** RoPE/窗口/层分布等配置未必持久化在权重张量里；同形模型可有不同语义。

**处置：** 生产准入比较完整模型语义、容量、tokenizer、checkpoint metadata与最终训练链回执SHA。

**验证与范围：** 错误RoPE同形模型负对照被拒绝，88CPU测试通过；没有在生产发生错误加载。

**可复用规则：** 权重交接绑定已训练配置及产物链，不能仅凭state_dict shape。

证据：`report/POSTTRAIN_PREPARATION_STATUS_20261204.md`, `report/metrics/posttrain_cpu_qualification_20261204_v3.json`, `report/metrics/posttrain_preparation_20261204.json`。

## P030 保留索引的短题解析失败与有界全文匹配

**症状：** 首轮task roster在Codeforces一个过短description失败，未签发成功回执。

**根因/未知项：** 去除adapter包装后该题正文少于8字符，无法可靠作为全文保留键。

**处置：** 保存失败attempt和源码，v2显式review不可保留题；所有其它源行逐条对账。低频64字符anchor定位后验证完整题，限制规范文本总量512MiB。

**验证与范围：** 58282行=52063 canonical题+6218别名+1不可保留review；该题不得进入RL训练。未实际发生OOM，不把内存预防写成故障恢复。

**可复用规则：** 索引失败必须计入完整源行守恒；无法安全隔离的题不进入训练，不能忽略后宣称全量成功。

证据：`report/POSTTRAIN_PREPARATION_STATUS_20261204.md`, `report/metrics/posttrain_cpu_qualification_20261204_v3.json`, `report/metrics/posttrain_preparation_20261204.json`。

P028跟进：队列capacity只计pending而非leased，不能据此推断batch容量死锁；真实capacity1、每更新2组完成3次更新。小数/布尔组数几何在启动前拒绝。静态怀疑经实测否定后撤销多余限制，不能记为已发生事故。

## 2026-12-04增量跟进

- P001：后训练复用：source cap选择哈希与最终shuffle哈希独立，K路归并全部cohort并统计assistant token窗口，避免采样阈值与顺序相关。
- P020：官方HF device网页流程未成功：隔离auth子进程剔除SOCKS代理以绕过缺失SOCKSio，未改活跃环境；5分钟code过期，等待用户准备好刷新。下载器只向官方HF源发bearer，跨源重定向剥离授权；损坏partial隔离后重新下载，3项本地HTTP/缓存反例通过。
- P021：最终curation对所有instruction/output来源再次规范thinking/CRLF并留转换记录；变更后重算token；reasoning-only、残留控制标记和未闭合Python fence进入review。88项CPU测试覆盖。

## P031 全量page cache计入不可用内存使新任务一直等待

**症状：** global池完成后CPU pipeline仍WAITING_FOR_MEMORY_HEADROOM，尚无子任务。

**根因/证据：** cgroup v1 limit约1.95TB、usage约1.93TB，cache约1.85TB、clean inactive file约244GB。oom_kill0、failcnt4未变，并未实际OOM；raw-only 32GiB门槛使后续一直等待。

**修复：** 保存并停止旧owner/配置/源码；新attempt保留raw16GiB与effective32GiB，只取clean inactive file的1/4、至多16GiB信用，扣除dirty/writeback/shmem，不计active file，不主动清缓存。

**验证：** 5项边界测试通过，实际raw19.859GB、effective37.039GB。新attempt以动态报告为准，不把guard测试当全量数据完成。计数定义参考[Linux内核文档](https://docs.kernel.org/admin-guide/cgroup-v1/memory.html)；信用比例/上限为本项目保守策略，并非内核保证。

**复用：** 同时约束raw margin、缓存边界和OOM状态；不要把所有cache当可用，也不要将其全部视为不可回收。

## 半日观察跟进 2026-12-04T12:46:41.290133+00:00

P018：148000→150000→152000聚合loss为2.229172707→2.229192019→2.227047682，最新相对窗口起点下降0.095328%，相对前一次亦下降；不是此前窗口的单调趋势证明。multilingual2.421377897→2.435774326→2.422115088，最新低于150000但较148000回升0.030445%；qa2.245948315→2.245728970→2.245984316，较148000回升0.001603%。此前code连续回升后，152000降至1.057604551，保留历史事实，不宣称原因已修复。610份原生控制记录、15264个实际LR标量及stable游标/source/固定验证前缀通过；未识别配置/恢复错误，根因未知。固定64窗口无逐文档CI，P019公开下游缺口保留；保持attention、冻结配方与最终能力门禁，下一半日继续跟进。

证据：[2026-12-04 12:46复核](../../report/PRETRAIN_HALF_DAY_REVIEW_20261204T1246.md)。

## 2026-12-04后训练真实混合与缓存跟进

P001：995000条SFT train的两主要中文源有145000条，但目标tokens13987317，仅8K监督量1.4143%、全候选0.95385%。行数不能替代assistant token配比；中文5%/10%为待pilot情景，并未冻结或宣称实测退化。

P031：curation完成后raw约12GB使audit等待。验证curator退出0后，仅对其本机18.46GB临时SQLite fsync+POSIX_FADV_DONTNEED，文件保留且stat不变，usage观测约1937.85→1918.99GB，包含并发影响；failcnt4/oom_kill0未变，audit随后按原门槛启动。没有系统清缓存或pretrain mmap处理。[Linux手册](https://man7.org/linux/man-pages/man2/posix_fadvise.2.html)说明该提示为best effort，未写回的脏页不能保证释放。

独立有限内容抽检只完整看5条，另外2条长记录明确未审；物理题粗分类和小说连贯性需要复核，不把机械候选数当质量PASS。见[抽检记录](../../report/metrics/posttrain_limited_content_review_20261204_v1.json)。

P031实际v5仅对已完成curator本地35.077GB selection SQLite逐文件fsync+DONTNEED：fincore24.672GB→0，stat和父SHA不变，无fd/mapping/保护inode，全部文件保留。未碰selected JSONL/pretrain缓存；原门槛下独立审计04:03启动。[实际回执](../../report/metrics/posttrain_completed_cache_advice_20261205_v5.json)。

## P032 字符长度门槛误丢有效短中文指令

**症状与根因：** LongWriter6000行首轮有6条有效短中文请求仅因不足8字符被drop；旧7源发现1932条length-only drop。字符数量不能代替语言和语义有效性。

**修复：** 先在独立wrapper将sole-length drop改review并保留脏文本drop；V2 DAG实际退出0后迁移共享quality，未知许可理由保留，NUL/control/空回答等其它问题仍drop。不自动promote短请求或旧恢复记录。

**验证：** LongWriter真实重做5971candidate/22drop/7review，6条转review，既有candidate三分片SHA完全一致；旧opencoder3/Alpaca1374/BELLE555共1932条完整来源/revision/行号回放并schema校验，仅保留review。最终163项CPU v15通过，包含新增4项共享规则反例及3个中英提示subtests（不另加数量）。

**复用：** 语言相关启发式先做最小中文反例；保留原始drop与来源证据，以语义/上下文复核决定后续准入。

证据：[真实回放](../../report/metrics/posttrain_short_prompt_length_fix_20261204_v1.json)、[旧源计数](../../report/metrics/posttrain_short_prompt_drop_census_20261204_v1.json)、[当前CPU资格](../../report/metrics/posttrain_cpu_qualification_20261205_v15.json)。

## 历史案例索引

完整症状、根因和处置保留在 [原始工程经验记录](../research/工程经验记录.md) 与 JSON 的 `record` 字段；按原文行号查阅。

| 唯一 ID | 原始标题 | 原文行 |
|---|---|---:|
| H001 | E-1 多进程 Pool 的静默挂死 | 8 |
| H002 | E-2 停滞守卫的生命周期 bug（修复者引入的新 bug） | 14 |
| H003 | E-3 流式写出器的隐形内存积累 | 20 |
| H004 | E-4 数据静默丢失的字段回退语义 | 24 |
| H005 | E-5 内存护栏三级撞顶：阈值问题 vs 病理实现 | 30 |
| H006 | E-6 防护阈值设定规则（由 E-5 总结） | 37 |
| H007 | E-11 全局物化操作的隐藏内存翻倍（2026-09-20 OOM killer 实录） | 41 |
| H008 | E-7 断点幂等是所有激进修复的前提 | 49 |
| H009 | E-8 防御性守卫反向抓实现 bug | 53 |
| H010 | E-9 共享存储是全文扫描的隐形瓶颈 | 57 |
| H011 | E-10 工具命令的自我保护 | 61 |
| H012 | E-16 静默失败比崩溃更危险：S1 的 76% 分片失败潜伏两天（2026-09-22，本项目最严重流程事故） | 65 |
| H013 | E-17 知道什么时候该止损：web 近重聚类的 40 天陷阱（2026-09-22） | 71 |
| H014 | E-17b/E-18 止损被逆转之后：把 40 天的坑改成一天内的活（2026-09-26，ndv2） | 76 |
| H015 | E-20 行组粒度放大：布局决定点查成本（2026-09-26，ndv2 实测） | 82 |
| H016 | E-19 fasttext 训练 NaN 三连击的根因链（2026-09-26 全解密） | 88 |
| H017 | E-20 打分器的生产/研究分工裁定（2026-09-26，用户标准驱动） | 92 |
| H018 | E-21 goldset 采样单线程瓶颈（2026-09-26） | 97 |
| H019 | E-21 RSS 高水位 ≠ 活动集：分配器驻留在 cgroup 口径下是计费内存（2026-09-26，ndv2 实测） | 101 |
| H020 | E-22 词缓存 clear 时序 bug：decontam 4,689 分片确定性失败（本日最大事故） | 109 |
| H021 | E-23 S5 长文域批处理病态：行数驱动 batch 的 33 倍内存爆炸（压测抓出） | 115 |
| H022 | E-24 顺序敏感的派生物：S5/S6 对 ndv2 的隐性过期（护栏补齐） | 121 |
| H023 | E-25 打分器质量门的三个连环坑（2026-09-27，S4 收尾复盘） | 127 |
| H024 | E-26 问答域的隐形 HTML 残留（2026-09-27 质量抽检） | 133 |
| H025 | E-27 分位表与打分补齐的竞态（2026-09-30 审计发现，未爆发即修复） | 138 |
| H026 | E-28 tokenize 物化的随机序 IO 灾难（2026-09-30 审计发现，未爆发即修复） | 143 |
| H027 | E-23 GPU 显存僵尸泄漏锁死训练窗口（2026-10-15） | 148 |
| H028 | E-24 ndv2 阶段性止损（2026-10-15；已于 2026-10-18 撤销） | 153 |
| H029 | E-30 ndv2 的可运行终局：压缩验证、精度门与直接边决策（2026-10-18） | 158 |
| H030 | E-23b 假死诊断与险些双开（2026-10-15 续） | 164 |
| H031 | E-25 SFS 目录 rename 禁令：8 连崩的终极根因（2026-10-16，本项目最昂贵的一行代码） | 168 |
| H032 | E-75 E0-Q2 点火实录：调度器同卡堆叠竞态 + E-23 残配置 9 天工期（2026-10-16 接手首跑） | 174 |
| H033 | E-76 unigram 臂数据性 NaN：前向有限、反向全员 NaN 的确定性样本中毒（2026-10-16，E0-Q2 首跑实抓） | 185 |
| H034 | E-77 val 评估的显存永久驻留：每轮 +14~28GB、四轮 OOM（2026-10-16 16:12 实抓） | 192 |
| H035 | R-1 web 域近重候选密度超预期 | 204 |
| H036 | R-2 fasttext 小数据退化 | 208 |
| H037 | E-12 纯 Python 归并 × 全局物化 = 慢死 + OOM（2026-09-21 实录，S3 内存病理 round 3） | 211 |
| H038 | E-13 聚合内存 = 任务上限 × 并发数（2026-09-22 实录） | 216 |
| H039 | E-14 page cache 是 cgroup OOM 的隐形杀手（2026-09-22 实录，S3 第四次） | 220 |
| H040 | E-15 S3 内存病理全景（存档，教训密度最高的一个阶段） /  爆点  /  根因模式  /  修复模式  /  | 225 |
| H041 | E-29 双 IO 大户互抢是双输：S4 打分 × ndv2 verify 的调度账（2026-10-01） | 234 |
| H042 | E-30 账本作者踩了账本里的规则：b_cache 扩容忘了乘并发数（2026-10-01，未爆发即回滚） | 239 |
| H043 | E-31 code verify 的二次止损：预算估算必须用"最慢桶 × 总对数"而非平均（2026-10-01） | 243 |
| H044 | E-33 监控者的第一课：处置动作必须有双判据 + 最小间隔（2026-10-04，watchdog 首跑误杀 S4） | 248 |


## 2026-12-04在线恢复、HF授权与新增失败记录

P020：用户完成官方HF OAuth，固定revision补充7分片及README共1,235,209,015bytes下载验证；原401/INCOMPLETE不改写。首次403与稍后显式token访问成功的因果尚未分离。凭据不入仓库。

P033：CPU静止边界在线RL持久恢复通过；实际自有子进程SIGKILL验证不完整marker拒载、完整保存可恢复并继续，控制下一更新差0。只覆盖固定LR/lag0/无在途CPU协议，GPU/native分片/在途任务未合格。详见[实际恢复回执](../../report/metrics/online_rl_durable_cpu_20261204_v2.json)。

P034：新增全套首次140通过/1失败，简单MBPP校准返回review；单项及五次直接重复通过，根因仍未知。补断言诊断并保留[失败回执](../../report/metrics/posttrain_cpu_failure_20261204_v10.json)，不降低sandbox门槛或冒称根因修复。完整重测结果另列CPU资格回执。


## P035 原基准清单缺少MMLU/MMLU-Pro，候选训练题与新增heldout重叠

**症状：** 新增27960条MMLU/MMLU-Pro含dev/validation/test参考；旧候选池前2万记录已发现52条重叠（50RL训练DAPO、2SFT训练OpenR1），之后全池扫描继续。

**根因：** 去污染只覆盖清单内基准；原11类清单未含MMLU/MMLU-Pro，契约计数和packing PASS不能证明更宽评测无泄漏。

**处置：** 下载固定revision7文件，仅benchmark_reference；新增question adapter与负对照测试。全1018347选中记录独立只读扫描，保存命中来源/样本ID/参考ID，禁止旧pack准入。V2源归并/curation配置纳入两基准及TACO，再做独立完整审计；原candidate产物不回写伪造旧门禁。

**验证范围：** 5条跨RL/SFT的命中逐一从原parquet行与curated JSONL重读，所有参考完整规范问题都出现在实际消息内，不只anchor误判。145SFT/RL CPU测试55.25s通过，新增两参考question反例；全池扫描尚未完成时只报前缀计数，不称已修复。独立CPU候选controller6项实际子进程/错误门禁测试通过。

**复用规则：** 冻结训练release同时冻结完整heldout覆盖清单；新增评测任务必须回查全训练候选，已pack不等于可训练。扩展覆盖发现命中要新建候选并复审，不能仅更新参考清单后继承旧PASS。

P035完成扫描：49文件、1018347条已选记录全量对账，11506条保守策略命中需隔离/复核，其中SFT train11411、RL train50、heldout45；并非全部已确认语义污染。V2治理和独立审计仍待执行，旧pack不得准入。详见[完整扫描回执](../../report/metrics/posttrain_additional_benchmark_audit_20261204_v1.json)。


P031运行边界跟进：16:52确实对已关闭、无打开fd且不在保护inode集合的旧posttrain pack和0625输出做逐文件fsync+DONTNEED；fincore目标页驻留降至0、stat不变，文件均保留。18:20再遇内存准入等待，额外helper在执行前发现consumer已经自然准入启动，立刻拒绝且未发信号/未做cache advice；[SKIPPED回执](../../report/metrics/posttrain_cache_advice_skipped_20261204_v3.json)与实际完成回执区分。不能沿用旧“没有consumer”的观察去处理正在消费的输入。

来源计数跟进：Core原始1483097行、candidate判定1478651次，但规范对话去重285594条后仅1193058个唯一candidate。源内去重、跨源去重、候选筛选及最终assistant目标token分别记账，不把原始量写成可训练量。见[全源完成回执](../../report/metrics/infinity_core_gen_preparation_complete_20261204_v1.json)。


## P036 近重复哈希碰撞、数学表示归一化与预算截断的审查边界

**预防性反例：** 新增负对照：LSH签名碰撞不能证明相似；仅一个数字改变的题可有很高Jaccard，NFKC也能把x²与x2映射相同；热门bucket触顶后仅审当前记录会漏掉此前成员。是预防性资格反例，并非已发生GPU训练事故。

**处置：** 独立只读review graph用32模素数仿射hash/8x4分带找候选，原始规范shingle集合精算Jaccard。所有边只review，保留源数据；热门bucket全部前后成员及长/短/候选预算异常输出unresolved，绑定完整语料SHA/行数/stat/源码和配置。

**验证：** 16项near反例+6项候选DAG测试通过，和145SFT/RL主测试分开计数。固定MMLU/MMLU-Pro各500文本构造1字符扰动，独立Jaccard合格1000/1000均检回；全资格3.4059s，索引/检索1.1907s，Python3.12.16/NumPy2.5.4/SQLite3.53.1。只是该控制集经验召回，无语义/真实改写或百万级性能保证；全V2池图与语义/分量split门禁未完成。

**迁移：** 候选哈希与最终文本度量分层，热门桶的历史成员也要追溯。保守review优先于自动去掉条件不同的题；评测检索效率与LLM下游能力分开。

P031新增[实际v4缓存回执](../../report/metrics/posttrain_completed_cache_advice_20261204_v4.json)仅涉及与新consumer输入树完全分离的旧curated-v1文件；之前v3 SKIPPED保持无动作记录。文件保留、stat不变、fincore约9.11GB→0，不清当前归并或pretrain输入。


### 2026-12-05T00:46:29.871053+00:00 — 半日复核继续保留P018观察

156620步/656911892480 labels（总预算67.9854%），同attempt/sourceAF54，仍stable。152000→154000→156000聚合CE为2.227047682→2.223893166→2.223504543，最新较窗口起点下降0.159096%。math1.805971622→1.808230042→1.806513667：最新低于154000，但较152000回升0.030014%，根因未知；不称噪声或已修复。code1.057604551→1.058155060→1.056575537、multilingual2.422115088→2.404734135→2.406203985、qa2.245984316→2.245414257→2.245041370，窗口首末均降低，保留此前历史回升及未明原因。固定64窗口缺逐文档CI，P019公开下游缺口仍在。

626份原生完整控制记录（250..156500）、15664条实际LR标量、最新stable游标、源SHA及固定验证prefix独立重读通过；并非重扫全部checkpoint浮点。TPS48030/card、MFU46.31%、GPU峰值67.46GiB，八卡util均100%、ECC0、failcnt4未增。八卡显存分布与前次复核完全相同，无新增漂移。总工期预测30.6803天、剩11.0817天、ETA2026-12-16T02:44:00.077450UTC；包含WSD/16K/64K和90%duty，仍需实际长阶段与能力门禁。下一复核2026-12-05T12:46:12.619001UTC。

证据data/health/assistant-half-day-pretrain-review-20261205T0046.json，SHAc47bc92fd05b7a6a09dcb949b8e808df8248aef1ebb09da071540d1eeef710dc；对应[半日报告](../../report/PRETRAIN_HALF_DAY_REVIEW_20261205T0046.md)。


## P037 半日导出覆盖手工追加的后训练实验索引

**症状：** 半日发布8db350c后，metrics/README由导出模板重建，之前手工添加的后训练CPU/数据/近重复回执入口被覆盖；实际实验文件未丢失。

**根因：** 将手工追加内容写进自动生成文件，未将新模块链接纳入同一生成源。

**修复：** export_pretrain_report.py按存在的后训练回执及实际时间生成模块索引；按时间选v12而非字典序v9。export_posttrain_progress.py复用同一函数，只替换模块段并保持原预训练索引，不触发新训练检查。

**验证：** 真实预训练导出后包含CPUv12/近重复v2入口；模块索引重复生成结果相同。随后真实后训练导出后同一模块段只出现一次，保留预训练入口。仓库现有链接/体积/凭据形状审计验证全部目标。低影响文档修复，没有重跑训练或修改冻结输入。

**复用规则：** 生成文件的新增内容应写入生成规则，模块共用文档明确唯一生成来源；链接版本按实际回执时间选择，避免v9/v12字典序陷阱。


## P038 代码奖励源按prompt去重遗漏测试及判定变体

**症状：** TACO25443条处理事件对应SQLite24835条唯一对话，相差608条/534组。440组有效kind/tests不同、44组candidate/review混合。以完整source_file+row及asset联接原V2，影响90条RL train/3条validation，其中19/1条混合判定。尚无正式RL训练，不同tests也不全等于已证实语义矛盾。

**根因：** 原preparer按messages UNIQUE进行INSERT OR IGNORE，原始JSONL仍逐行输出；下游只读SQLite首条，未传递全部来源、reward及判定变体。原计划5085509输入混用raw事件；实际5084901=5054602global+5464APPS/MBPP+24835TACO唯一记录，独立对账闭合。

**修复：** 重建源显式保留每个变体的record/asset SHA、file/revision/row和判定；有效测试或decision/split不同则review，不拼接未经重新校准的tests、不自动promote。TACO实际440组隔离、99原candidate降review，最终3122candidate/21713review；APPS/MBPP5464唯一、701candidate/4763review保持不变。新consumer强制marker、输出和DB SHA、raw/unique/decision计数；stdio绑定tests，MBPP literal-call绑定assertions与setup，reference solution不误计为实际测试。

跨源同canonical题也不能隐去差异或让已隔离题族重新进入候选：curation依据原source判定构建奖励族风险，独立审计从完整冻结源重建索引、解码选中asset核验。两处共同绑定raw任务正文，避免starter code改变比较键。完整25517题族/452个按规则隔离，不宣称452个语义矛盾。

**实际验证及失败保留：** 163项SFT/RL v15通过，内含14项source/selected/cross-source门禁；14项独立重建工具控制另计，不再加旧9/10/12或subtests。源TACO构建旧09a971源码及12控制在Git b316383；当前共享helper保留相同stdio指纹并支持MBPP。早期本地影响v1错误地按file-local row联接，超过组数上界后作废，v2补全file/asset得到正确93条。首次worker在输出前拒绝空WAL，旧源码/日志保留；空WAL现在stat绑定并复核完整源DB SHA，非空WAL仍拒绝。随后v3在171条处误将8MiB行限制用于32.4MB外部asset而失败；全源发现43个asset超8MiB、最大49033960字节，新版本分开64MiB外部asset与8MiB记录预算，RSS2GiB/原raw-effective准入/执行限制不变。APPS首重建漏MBPP assertions/setup而KeyError退出，原始数据及失败输出均保留，格式修复后新源已完成。

**当前门禁：** 新V3于07:43完成筛选、08:03完成独立13类声明基准契约审计，共1558716条选中记录；全部19519条RL另行重读，原93条受影响ID及blocked代码族剩余命中0。P035/P038这两个具体问题仅对新V3候选契约关闭，旧V1/V2与旧pack仍未获准入。全池词面/语义/组件split、监督配方、最终pack与GPU门禁继续OPEN。见[修复复核](../../report/metrics/repaired_v3_code_reward_resolution_20261205_v1.json)。

**复用：** raw事件/唯一记录/最终选中记录分开核对；RL去重维护prompt与奖励定义/判定/来源。跨分片以完整file/revision/row联接并核验组数上界。外部测试包与JSONL行分开预算，不能以重跑抹去异常。

证据：[真实影响](../../report/metrics/taco_duplicate_reward_variants_20261205_v2.json)、[当前工具控制](../../report/metrics/code_reward_variant_cpu_20261205_v4.json)、[TACO重建](../../report/metrics/taco_reward_variant_reconciliation_20261205_v4.json)、[APPS/MBPP重建](../../report/metrics/code_reward_variant_reconciliation_20261205_v3.json)、[完整题族索引](../../report/metrics/reconciled_code_source_family_index_20261205_v1.json)、[外部asset盘点](../../report/metrics/taco_external_asset_byte_inventory_20261205_v1.json)、[说明](../../rl/docs/CODE_REWARD_VARIANTS_20261205.md)。

## P039 真实故障诊断脚本重复消费resume确认被框架拒绝

**症状及根因：** 首次持久任务强杀诊断v1的restore helper已经完成权重ACK，更新helper又调用resume，被框架保护拒绝。不是正式RL或pretrain故障。保留失败目录及旧源码SHA dd97013d9e96a5aef26ec627f96e060bb3bf7cd9548a49e5ef8b9d80e09a1f22，仅修正诊断调用，不放宽恢复API。

**实际验证：** v2两种actor故障边界，共6次真实自有CPU子进程SIGKILL；每种含worker提交前/后及actor故障。实际native旧checkpoint恢复后重放一次更新，新checkpoint已完成时只补记消费。对不中断控制参数差0、Adam状态精确一致，最终版本2。耗时28.8156秒，tiny控制并非能力/生产吞吐。主CPU184项59.37秒通过，目标52项是其子集。见[说明](../../rl/docs/DURABLE_DELIVERY_20261205.md)和[实测](../../report/metrics/rl_durable_delivery_cpu_20261205_v2.json)。

**边界及复用：** SQLite WAL要求本机文件系统及已验证版本，当前3.53.1，拒绝NFS。任务持久化、actor checkpoint与消费日志必须绑定；恢复/ACK由唯一调用者消费。长期online producer、GPU/native DCP、非零lag、多节点和断电恢复尚未合格。

P031补记：实际v6只对已关闭旧V2选中JSONL逐文件advice，驻留11506757632→0、文件/stat不变；[回执](../../report/metrics/posttrain_completed_cache_advice_20261205_v6.json)。v7 helper错误引用旧V2 controller，在SHA断言即拒绝，未fsync/fadvise或发信号；自然余量随后满足原16/32GiB门槛，不把此失败记成完成缓存回收。


## P040 全池词面近邻出现跨切分及跨SFT/RL关系

1558716条候选全池词面审查完成，3705379次候选比较、48310条review边，其中1440跨切分、470跨SFT/RL。规范题目去重和声明基准扫描有明确覆盖范围，词面边不自动证明语义相同或污染；忽略传递关系也可能留下组件切分风险。

新增独立[组件审查工具](../../sft/docs/COMPONENT_REVIEW_20261205.md)已通过22项CPU反例0.36秒，实际全池组件待执行。所有相连成员与检索预算未覆盖成员先review，不自动删除/改split或签发补集训练资格。之后须明确审查决策、新候选独立审计及重新pack。见[真实全图回执](../../report/metrics/posttrain_lexical_near_full_20261205_v1.json)。

P031新增实际v8：新组件测试被原16/32GiB守卫拒绝后，正确核对新V3 controller终态、curator退出与scratch参数，确认本地SQLite无任何fd/maps且非保护inode，再逐文件advice；驻留28589981696→0、文件/stat保留。与v7在错误controller SHA处拒绝且未动作的失败严格分开。未清当前JSONL/近邻索引或pretrain缓存，未放宽门槛。

P031回执命名纠正：v8 helper沿用旧public `_v7` 文件名，private v8及实际动作身份正确；发布前将同字节公开回执移为[实际v8](../../report/metrics/posttrain_completed_cache_advice_20261205_v8.json)，保留原helper SHA和单独更名回执。真实v7在动作前失败，没有被覆盖或改写成成功。后续工具应从同一attempt ID生成私有/公开路径，避免手工复制版本号漂移。

P039持续runner补测：普通8更新轨迹没有零方差，额外定向夹具在4更新实际触发10组；结果提交后及optimizer更新后2次真实自有CPU SIGKILL恢复参数差0、Adam/采样计数相同。预算1耗尽保留READY、verifier三次失败保留FAILED，均无step及模型/Adam/采样计数变化；见[定向回执](../../report/metrics/rl_durable_zero_infra_cpu_20261205_v1.json)。不能以随机控制没触发分支代替定向覆盖，也不把预期拒绝算生产故障。


## P041 重复prefill优化必须保护每个回答的可写KV与运行身份

这是预防性工程边界，未发生GPU生产事故。原生全局KV会原地写未来token，直接把单份cache expand为G条回答会别名/重叠写；候选只复用prompt计算，再复制有效prefix到私有KV，SWA单独clone。不同decode token、窗口1与多分块、权重变更均反例验证。

14项policy CPU控制2.50秒、当前15项driver专项6.03秒通过；820480参数FP32单CPU实测5设置prefill耗时比旧/复用2.82–12.49、32token生成1.08–3.36，回答token一致、最大logit差5.96e-7/logprob差4.77e-7。开关与source纳入run/native checkpoint、参数冻结，换开关恢复拒绝；开启复用8更新/普通重启/4次真实自有CPU强杀精确恢复。关闭路径另做4更新/10零方差/2次强杀及两类预期不step反例。旧版本不累加，非1.52B/GPU/BF16/长期负载资格。

详见[实现和实测边界](../../rl/docs/GROUP_PREFILL_REUSE_20261205.md)。


## P042 任务seed受未参与采样的checkpoint容器身份影响

**实际反例：** 同一原生actor SHA、prompt SHA、worker seeds20261204/20261205和游标[1,1]，仅Python/NumPy基线RNG从11变22，两份完整checkpoint/run身份不同，下一task seed变为8355170976747533463与1618985308436149221。未影响正式RL或pretrain。原因是task seed派生混入完整run SHA，而run SHA包含完整base marker/tensor容器身份。

**当前状态：** 反例保留，先提交当时合格的CPU实现与证据以保留精确源码，再改用显式sampling_seed派生采样随机性；task ID继续绑定run。需新增不同无关RNG容器的实际fresh-run对照、错误seed恢复拒绝及全部当前恢复资格后才关闭此项。见[反例](../../report/metrics/rl_task_seed_container_counterexample_20261205_v1.json)。


P042完成：旧源码/反例在Git c417c62。显式sampling_seed20261205与逻辑上下文派生采样，task ID继续绑定完整run；换seed/source/backend恢复拒绝。当前21项driver7.02秒；开启复用的8更新普通重启/4次强杀，以及不同无关全局RNG容器fresh对照均参数差0/Adam/采样计数精确一致。关闭路径另4更新/11零方差/2次强杀与预算/verifier不step控制重新通过。见[修复证据](../../report/metrics/rl_task_seed_container_resolution_20261205_v1.json)。

## P043 坏teacher仍须保留参考契约，零记录汇总不能缺键

合成unreservable参考/空records反例实际40pass/1fail：Counter仅在有records时建unique_records键，零记录返回缺键。失败回执及当时源码保留，修复明确0值，未放弱断言。另在启动前把参考索引前移到每个raw行，坏格式/超预算teacher仍记录可定位prompt/gold；source_failure和variant两账对齐，不能因坏回答隐藏同题参考冲突。

同prompt参考分歧全族review；同对话判定差异也review，但不同teacher的普通质量差异不误杀另一个好回答。独立content-review配置绑定raw行SHA，实际前缀中一条teacher解释自述另一个可行选项先review，不判断科学真伪。最终reference匹配只是上游答案一致，不代表推理/科学正确。

47项source反例0.40秒及完整231主CPU59.84秒通过（47已包含），真实8行tokenizer/schema/ledger校准通过。完整1600812行处理已启动，未完成/未全局合并/未签发训练release。见[当前source控制](../../report/metrics/science_adapter_cpu_controls_20261205_v4.json)、[真实前缀](../../report/metrics/science_real_prefix_controls_20261205_v3.json)。

跨来源接口后续：新增独立review工具25项合成CPU控制1.08s及已关闭真实8行prefix的原始/记录SHA、prompt family、system/回答变换控制通过。源candidate落入冲突题族、内部review payload/题族不一致均拒绝；失败teacher的gold仍参与冲突统计。当前活跃整源DB未读，真实全池传播尚未执行；已用完成依赖和原内存门槛排队（新11项阶段控制已计入27辅助），未自动合入或发release。见[跨源审查说明](../../sft/docs/SCIENCE_CROSS_SOURCE_REVIEW_20261205.md)。

## P044 原生RL actor的移位target别名与全局目标资格

**状态：RESOLVED_CANDIDATE_CPU_SCOPE；GPU与在线整合仍OPEN。** 新增候选actor v2反例中，原地给移位target填`-100`会改坏input，词表校验正确拒绝（20pass/1fail），未发生生产训练。根因是`tokens[:,:-1]`与`tokens[:,1:]`为重叠view；target改为独立存储并加输入不变反例。首轮fixture词表48被模型64倍数约束拒绝（11pass/10fail），修正为64；新资格脚本basetemp缺父目录另导致主v20的150pass/103setup errors，修正建目录。全部失败回执和原源码快照保留，不用随后PASS覆盖。

当前专项v3 **22项9.41s**、主v21 **253项66.98s**通过；22已包含，3subtests不重复累计。真实双CPU Gloo/DDP原生actor按整个累积窗口有效动作token归一化，一rank无有效样本仍参与全参数图，全局零不执行weight-decay step。DDP mean与现有FSDP sum必须显式区分。串行目标最大参数差3.725290298e-9，microbatch划分差4.603061825e-7，低于事先2e-6门槛；同步原生DCP恢复后下一步参数差0且Adam精确一致。未验证GPU/FSDP重算collective、rollout/journal整合或完整RNG/游标事务。

见[实现与范围](../../rl/docs/NATIVE_ACTOR_20261205.md)、[当前主回执](../../report/metrics/posttrain_cpu_qualification_20261205_v21.json)、[真实两rank证据](../../report/metrics/rl_native_actor_two_rank_cpu_20261205_v1.json)。复用规则：移位labels不得共享可变输入存储；分块projection须实测重算和梯度；局部零与全局零、token总和与梯度归约分别处理。

P031资源跟进：11:07原始余量15313444864 bytes/effective32493314048 bytes，原raw16/effective32GiB门槛拒绝actor测试，未启动torch worker。确认V3 curation/audit/near/component终态、无fd/maps且非391保护inode后，仅对71个已关闭SFT JSONL做逐文件fsync+DONTNEED。驻留12244885504→0 bytes，文件stat和全部内容保留；原守卫重新准入。未触及科学源活文件、pretrain缓存或系统drop_caches。见[缓存建议v9](../../report/metrics/posttrain_completed_cache_advice_20261205_v9.json)；cgroup差额包含并发影响。

P031追加：新阶段控制测试再次被原守卫拒绝（raw16569077760/effective33748946944 bytes），未启动测试。只对已完成且无fd/maps的近重/审计本地SQLite作逐文件缓存建议，2073518080→0驻留bytes；近重索引SHA、审计writer的真实scratch/退出及391保护inode均核对，文件stat保留。原守卫随后准入27项辅助控制；见[缓存建议v10](../../report/metrics/posttrain_completed_cache_advice_20261205_v10.json)。

### 2026-12-05T12:46:45.960533+00:00 — 半日复核保留P018多域回升及P019能力缺口

同attempt/sourceAF54、stable不变；160600步/673605222400 labels（69.713031%）。156000→158000→160000验证宏CE为2.223504543→2.222704411→2.224107265；相对156k +0.027106856%，相对158k +0.063114776%。对156k回退6域：books +0.234453%、中文 +0.081515%、code +0.066466%、encyclopedia +0.052695%、math +0.052336%、multilingual +0.035106%；对158k最新7域回升，books +0.238185%、code +0.224574%较明显。基准必须分别写清，不能只选更有利的起点。exp(宏CE)=9.245225587，是域PPL几何平均，不是token加权corpus PPL。固定64样本/域仍为点估计，不能声称有置信区间、统计显著性或最终能力。

642份250..160500原生控制状态与16062 LR标量重读通过，当前LR1e-4；六计数/164 Adam计数及8rank RNG/source/cursor绑定通过，不是新全浮点finite扫描。train单batch loss2.28182/gradnorm0.2703有限，TPS48451每卡/MFU46.72%/CUDA峰值67.46GiB；八卡100%、60–74C、ECC0，memory.failcnt历史4未增，GPU0 NVML74309MiB/其余70609MiB保持历史差额。本轮没有新的已消费域窗口普查，旧72000..80000不能覆盖156000..160000；绑定通过不能证明域内混合/数据质量无异常。根因尚不明，不归因为噪声，不临时改配方/LR或门槛；P018与P019继续OPEN。

总预算966254395392 labels含全部长阶段，90%duty预测总30.627619天、剩余10.528906天、ETA2026-12-16T01:28:05.988599+00:00。真实长阶段/最终能力及GPU后训练门禁未完成，预测不代替完成回执。证据data/health/assistant-half-day-pretrain-review-20261205T1246.json，SHA2a89930dd3fd17966343b0e36bffdd96c1fcd9ec20cbca5547ff573d64aaf6a9；下一完整复核2026-12-06T00:46:12.619001+00:00。

后训练12:46源快照：科学源已处理727000/1600812行，其中source candidate714618/review11146/drop1236；这是前缀结构判定，不是全局选中或科学正确率。原源writer继续，跨源控制器787074仍WAITING_FOR_DEPENDENCIES且当前内存门槛未准入；未启动review子进程，不放宽raw16/effective32GiB，不发训练release。

P014/P017仓库操作跟进：12:08:19观察自有git-add PID787183处于D/rpc_wait_bit_killable，12:10:53确认其及staged审计自行完成。精确阻塞起止、共享服务原因及pretrain影响未测，未删除活锁或发信号。一次发布脚本被提前触发，因审计文件尚未生成而在commit/push前拒绝；保留失败回执，待审计真实PASS后串行重核391保护项并发布71be42d。不能把依赖未就绪当成功，也不按等待时长删除活动Git锁。

## P045 科学Parquet输出小批量仍累积GB内存，失败遥测不是提交游标

**状态：真实整源恢复验证通过；全局数据release仍OPEN。** 原science v1于13:01在800400观测行触发自身8GiB RSS限制，未OOM-kill归因，也未发布训练数据。15:58状态检查发现；此前沿用12:46快照声称源仍运行不准确，已更正。旧cross/benchmark下游依赖失败正确拒绝，V3实际第一阶段新增基准扫描结果独立保留。

独立PyArrow26.0.1只读native IO排除tokenizer/SQLite，400200行峰值6196719616 bytes；输出batch4未约束底层列块/预缓冲，跨row group Arrow live bytes累积。修复显式pre_buffer=False、buffer_size1MiB、memory_map=False、每row group关闭reader；真实1600812行/9组210.357秒，峰值241987584 bytes，全部800000 durable raw SHA匹配且完整原始文件SHA通过。原8GiB worker上限与raw16/effective32GiB守卫不变，未使用allocator强制释放或GPU。

闭合21.75GB SQLite实际只提交800000行，尾部400行必须重放。恢复只复制旧文件到新scratch，绑定原owner退出、无fd/maps/sidecar/保护inode别名、连续source refs/variant/gold/ID与原策略/逐记录AST、tokenizer/schema/锁/review/memory及真实全前缀raw SHA；旧attempt/DB/源码/日志保留。读取实测不代替完整编码/重整、全局治理及训练release。新主v23 292项79.11秒包含16 reader/23 resume控制，3subtests亦已包含，不重复相加。

复用：真实最大row group与完整文件压测底层IO；CPU RSS和Arrow live bytes分开看。已处理与已提交分开记账。每次对外报告后台仍运行先读轻量终态marker，不能用半日完整PT巡检节奏豁免数据失败检查。证据：[读取实测](../../report/metrics/science_reader_memory_resolution_20261205_v1.json)、[恢复设计](../../sft/docs/SCIENCE_READER_RECOVERY_20261205.md)、[当前CPU](../../report/metrics/posttrain_cpu_qualification_20261205_v23.json)。

## P046 恢复审计按未索引字段逐行查账导致反复全表扫描

首次只读prefix qualifier在审计待审事件时`WHERE source_row=?`，原variant表只有id主键和dialogue/expected索引；实际EXPLAIN为SCAN source_variants。17:00附近进程rchar已超1TB，而read_bytes约21.24GB，主要是重复读缓存，不能把rchar说成实际磁盘流量或宣称生产训练受损。自有只读进程798076与尚无source child的等待controller798418被停止，状态/未完成输出/精确源码保留；未修改原失败SQLite或生产任务。

先完整验证每条variant的稳定id，再按该主键核对decision；实际EXPLAIN为SEARCH USING INDEX。新增query-plan回归控制，避免小fixture逻辑正确掩盖百万行重复全扫。新23项resume控制包含在当前292主项中；新恢复资格独立attempt，不用旧中止回执宣称PASS。见[源码](../../sft/scripts/science_resume_prefix.py)及[恢复控制](../../sft/tests/test_science_resume_prefix.py)。

P018补充只读诊断（2026-12-05 17:26，原12:46复核状态不改）：新实测156000–158000及158000–160000，各8388608000训练labels，完整矩阵/实际permutation SHA及source offset/游标几何绑定通过。相对全stable参考，各域最大绝对差0.046284个百分点；books实际0.375936%→0.404018%，相对参考分别−5.694954%/+1.349497%，中文3.485629%→3.486889%，code12.053617%→11.992058%，multilingual1.996632%→1.991437%。不能用很小的绝对百分点掩盖小域相对变化；没有事后设混合PASS，也没有验证域内语言/文档/质量或因果关系。新计数不只是旧72000..80000窗口，但仍不解释P018/P019，冻结配方和原半日节奏不变。见[实际计数](../../report/metrics/live_domain_window_census_20261205T1246.json)。

## P047 报告新增段落未跨函数传递导致导出失败

新增已消费域计数段落时，census_text仅定义在export内，write_docs中引用但未传参；现有6项报告测试4通过/2个NameError，后续实际导出也在同处失败。失败源码及回执保留，未修改训练输入或远端。修复为显式keyword参数，9项报告/仓库维护检查0.035秒通过；之后必须顺序检查退出码再重新生成、审计和发布。不能让同一shell后续命令在前序验证失败后继续依赖它，局部报告写出也不是整套导出成功。

P045/P046整源恢复结束：22:10新v3实际1600812行/全部raw refs/variants，1599056保留输出全schema及文件SHA通过，400未提交尾行已重放。92参考冲突族185条原候选转review，最终candidate1585753/review13303。22:20跨来源V3全1558716条扫描overlay0，仅声明参考/teacher匹配范围；全局新数据release仍OPEN，故障原文件/源码/日志保留。

P031资源跟进v12：新的科学源GPQA/HLE扫描被原守卫拒绝，raw约5.0GB/effective22.2GB。已确认source801518真实退出、本地44,436,283,392-byte clone闭合且无fd/maps/sidecar/保护inode，完整SHA匹配终态源；published NFS为不同inode，且是后续输入。仅对不再被下游使用的local clone做fsync+DONTNEED，驻留44,436,283,392→0 bytes，文件/stat保留。raw观测约50.6GB重新准入，22:24 benchmark child815816实际启动；未放宽门槛/触及生产缓存/系统drop_caches，cgroup差额含并发影响。见[缓存建议](../../report/metrics/posttrain_completed_science_clone_cache_advice_20261205_v12.json)。

## P048 新科学源的HLE规范题面匹配不能继承旧V3零命中

**状态：新science准入阻塞；尚无对应后训练。** 新GPQA/HLE实际全源扫描23:43完成1599056条/6文件，12条训练记录匹配同一个HLE题面引用，原candidate4条/review8条，budget0。是规范文本匹配证据，不推断语义/科学真伪、复制来源或pretrain污染，更不是12道独立题。源内teacher判定、格式schema、cross参考族检查及旧V3零命中覆盖不同范围，不能替代新增基准审查。

保留原源与12条ID/引用SHA的review overlay，候选原标记不回写。新增global/curation须显式消费overlay并隔离整个受影响canonical族，再对全部原13类+GPQA/HLE的实际选中输出独立审计；未完成之前新science不得进入final pack或训练。公开证据不含题面/gold。见[完整结果](../../report/metrics/science_benchmark_audit_source_full_20261205_v2.json)、[阻塞及ID](../../report/metrics/science_benchmark_source_admission_blocker_20261205_v2.json)。

P048边界补充：匹配的唯一HLE引用contains_image=true，扫描只比较文本stem；不证明同图、完整语义同题或复制/图像污染。先保守review受影响文本题族，HLE像素及完整多模态评测继续未覆盖。

## P049 检索已命中后预算触顶的统计漏项

合成已保留reference IDs且status=BUDGET反例实际17pass/1fail：review仍保留，但budget_review_records为0而非4。旧代码把budget等同于references为空。修复按budget状态或空引用计数，允许matched与budget重叠；新版science18项已包含全参考工具63项。旧V3零overlay及科学源12条canonical无budget已从闭合overlay独立重算，原0预算统计未受影响，原源码身份保留。首次直接测试命令漏依赖PYTHONPATH且未使用guarded nice15入口（10fail/8pass），不作资格；修正启动器后复现真实反例并通过新资格。见[反例](../../report/metrics/benchmark_known_match_budget_negative_20261206_v1.json)、[旧结果边界](../../report/metrics/benchmark_budget_counter_scope_20261206_v1.json)。

## P050 只覆盖新枚举的合成样例漏掉历史reference-only用途

全15类扫描v1预检拒绝原锁的decontamination_only，未进入语料扫描。新适配器只接受benchmark_reference，而旧117个数据资产仍使用合法的reference-only旧枚举。显式接纳这两个参考用途，训练用途仍拒绝，不改原锁、固定revision或SHA。加入真实历史枚举反例，38项中通过。失败attempt/source/log保留；父控制器后续显式追踪子进程退出，不用startup receipt称仍运行。

## P051 参考JSONL大行不能靠整行缓冲扩预算

全15类扫描v2在预检解析APPS参考时触发64MiB整行上限并退出，原数据保留。新stream reader64K字符块校验整个JSONL对象，只捕获题干、跳过未使用的大测试/solution字段，重复问题键/坏尾部也不能部分成功。题干1MiB、索引128MiB、RSS3GiB及原raw/effective门槛未放松；另有capture/深度/数字token预算。超过64MiB辅助字段且题干在末尾的实际合成控制，Python heap小于8MiB；63项2.92秒通过。v3重新独立预检后已扫描，完整15类结果仍待终态。见[实现与范围](../../sft/docs/ALL_REFERENCE_REVIEW_20261206.md)。

P047/P014发布工具跟进：一次自有publisher误读审计的source_pins字段（实际source_and_input_pins），在commit/push前KeyError拒绝；旧helper与失败回执保留，v2逐一校验实际必需字段全部SHA后正常推送dbf49b8，未弱化检查。startup/qualification/result回执字段不可凭相似名称猜测。

### 2026-12-06T00:47:01.164876+00:00 — 半日复核：聚合改善，多语连续回升与学术回退仍OPEN

同attempt/sourceAF54、4K stable；164600步/690382438400 labels（71.449345%）。160000→162000→164000验证宏CE2.224107265→2.222748280→2.222387552，本窗口逐次下降；相对160k −0.077321505%，相对162k -0.016228887%。multilingual2.407048702→2.410502195→2.412941933连续回升，较160k +0.244832206%；academic2.259590149→2.259014606→2.260557175，较160k +0.042796511%。最新较162k还包括math +0.052014177%、web +0.022593517%，但二者仍低于160k；不能混用参照点。P018根因未知，不称噪声、不改配方/LR或事后门槛。exp(宏CE)=9.229340113为域PPL几何平均，不是token加权corpus PPL；固定64样本/域仍无逐文档CI，P019公开能力/最终门禁继续OPEN。

658份250..164500原生控制回执、16462个实际LR标量重读，LR1e-4；六计数/164 Adam计数/8rank RNG及source/cursor/metadata SHA通过，不是新全浮点扫描。train单batch loss2.26936、gradnorm0.258有限；TPS48427每卡/MFU46.69%/CUDA峰值67.46GiB。八卡100%、61–76°C、ECC0、memory.failcnt历史4未增；GPU0 NVML74309MiB/其余70609MiB保持历史差额。

额外一次只读输入对账覆盖160000–162000、162000–164000，各8388608000 labels，绑定并重新哈希原矩阵/runtime permutation及source offset；academic份额3.479684%→3.528775%、multilingual1.981872%→1.974420%、Chinese3.506819%→3.499963%、math4.002603%→3.927214%。各域相对全stable参考最大绝对差0.059577366pp；不把绝对差小写成混合PASS，不解释域内语言/质量或因果关系。原12:46旧窗口记录保留，新输入测量见[实际计数](../../report/metrics/live_domain_window_census_20261206T0046.json)。

总预算966254395392 labels包括4K WSD/16K/64K，90%duty预测总30.596636天、剩余9.997571天、ETA2026-12-16T00:43:29.081507+00:00，不是长阶段/最终能力完成回执。证据data/health/assistant-half-day-pretrain-review-20261206T0046.json，SHA4560648cdcf6cd9135c7f42ec99768f04051f67bce08221af2e5ec80b6b6f758。下一完整复核2026-12-06T12:46:12.619001+00:00；后台科学源全15类审查仍为前缀/无训练release，与本PT巡检独立。

## P052 严格参考题族通过不覆盖curation的canonical冲突

完整原始参考索引于2026-12-06T02:37:27UTC实际完成1600812行，对已关闭源reference ledger逐行验证、原92个strict冲突集合完全复现。使用既有curation同一canonical任务身份后，得到1599739题族、599个包含多个strict题面的alias族；283个参考分歧族涉及578行，比旧strict层多191族。这是case/Unicode/空白/LaTeX归一化后的保守review证据，不等于283个科学错误或语义同题证明。

按稳定sample ID对源records主键精确点查：578行均在保留输出中，当前最终candidate383、review195；185行已经属于原strict冲突，另393行处于旧strict冲突之外。189个canonical冲突族仍有candidate。这里使用重整后records决定，未使用重整前source_variants决定；查询计划SEARCH且无逐行全表扫描。旧源candidate标记保持原始证据，但新science准入继续BLOCKED，不能继承源内strict检查PASS。

新工具只投影原始input/expected_answer，teacher丢弃/失败行仍计入参考；不将普通坏teacher传播到同题的独立好回答。20项独立CPU控制1.18秒通过，真实整源结束及两端完整raw/DB SHA匹配，不是仅合成工具PASS。索引/overlay须明确送入新curation隔离完整题族，连同全15基准与组件/RL/held-out约束独立审计、配方和pack完成后才能关闭准入阻塞。不能静默提升旧剩余候选或称后训练已开始。

可复用规则：每一层去重、split、reservation与选择用的identity都应对同一完整原始参考账本验证冲突传播；较窄身份的PASS不能继承给较宽归一化。

证据：[完整原始参考](../../report/metrics/science_canonical_reference_full_20261206_v1.json)、[20项控制](../../report/metrics/science_canonical_reference_cpu_20261206_v1.json)、[实现边界](../../sft/docs/SCIENCE_CANONICAL_REFERENCES_20261206.md)。

P047文档工具跟进：一次自有更新器误用结构化案例顶层incidents（实际recent），在Markdown追加后KeyError停止；已核对实际schema继续剩余更新，9项报告/维护控制通过，未发生生产或Git写入。失败轻量回执保留，复用规则是先检查实际schema、分清部分文档更新与数据任务失败。


P048完整范围跟进（2026-12-06T03:40UTC）：全原13类+GPQA/HLE实际1599056条/6文件完成，111094规则review（110487原candidate/607原review），budget0，294记录引用IDs；旧12条仅HLE子范围仍有效，不替代最新全范围。03:45已生成203262题族完整待审ledger（283参考分歧+111070基准族+91922组件族，原因可重叠），仍须新curation显式消费并独立审计，未签发release。P050/P051的新版适配/stream解析已完成真实全部参考及整源验证，失败历史保留。详见[全量结果](../../report/metrics/science_all_benchmark_source_full_20261206_v3.json)及[ledger](../../report/metrics/posttrain_family_review_ledger_full_20261206_v1.json)。

## P053 短基准题干的canonical子串命中集中，不能当真实污染率

全111094条overlay的出处/特异性重算发现96879条只记录到8–31规范字符的参考，全部canonical fallback状态；其余14215条记录32–159字符exact匹配。本次32-ID截断行0。最集中MMLU引用仅8字符，却命中59679条。原primary短题整消息约束不能自动约束canonical fallback；后者为捕获短包装任务采用8+完整规范题干子串查找。短/通用题干、独立存放的选择项及case/空白归一化可能形成保守误命中，单靠长度尚不能逐条证明false positive，当前全部隔离维持。

动作：公开只记录hash/长度/来源/计数，不输出原题、答案或teacher。明确111094是review规则命中而非真实污染或错误率；不为降低计数临时改阈值。当前数据足够可先显式排除全部待审族，若后续希望恢复，须先补题干+选项/上下文契约、短题匹配特异性合成与真实对照，再独立重扫新选中集。该风险不影响pretrain原始数据/运行，不把source候选原标记当最终release。

证据：[引用性质](../../report/metrics/science_benchmark_reference_specificity_20261206_v1.json)、[策略边界](../../sft/docs/ALL_REFERENCE_REVIEW_20261206.md)。


## P054 新selector动态导入路径漏tools目录

新selector第一次联合资格在pytest收集阶段报ModuleNotFoundError: posttrain_family_policy，尚未执行数据筛选。CLI通常自带脚本目录，但importlib从仓库根加载新脚本时没有tools搜索路径；只加入sft/src不足。旧源码/收集错误日志/失败资格保留，不把0项实际执行当通过。

修复新脚本显式加入自己的tools目录，未修改旧selector或共享sft/src，也不靠测试启动器补PYTHONPATH掩盖。v2的21项通过1.99秒；v3进一步独立断言选中JSON schema和全部SFT重编码，仍21项2.00秒（18政策子集+3联合，不重复累计）。真实8条原始source接口后续通过：原7candidate/1review保持7candidate/1review，8条schema、完整输入/assistant labels及raw canonical身份全部对齐，进程VmHWM1668669440 bytes。源/配置/资格从真实canary至V4全池终态冻结。

新V4于2026-12-06T04:32:14UTC启动，完整原global/code输入加science合计预计6683957条处理，子828132/startticks1174128964，只有运行前置检查回执，尚未整池终态或数据release。所有原始science参考先保留最大split，包括drop teacher；选样前消费203262族holds、原RL/代码reward契约。science100000行cap仅筛选上限，仍需独立实际选中all15/contract/family/raw split/near/目标token配方与pack，不能用接口PASS跳过整池验证。

可复用规则：新入口同时测试CLI与importlib/库调用的真实依赖搜索路径；合成流程、真实小接口、完整数据任务及独立release分别绑定来源和终态。

证据：[收集失败](../../report/metrics/posttrain_family_curation_cpu_20261206_v1.json)、[当前21项](../../report/metrics/posttrain_family_curation_cpu_20261206_v3.json)、[真实8条](../../report/metrics/posttrain_real_family_curation_prefix_20261206_v1.json)、[新筛选设计](../../sft/docs/FAMILY_POLICY_CURATION_20261206.md)。


P031后续（2026-12-06原门槛拒绝与v13缓存建议）：新all15选中审计入口资格启动前测得raw16959291392/effective34139160576 bytes，比原raw16GiB/effective32GiB均少220577792 bytes，under_oom=false；pytest尚未启动，不能报测试失败或OOM。完整V4筛选继续，无降门槛。

真实SQL canary结束后重新核对实际及排队引用图：已发布science SQLite已不在全池/代码/科学JSONL、canonical/hold、selection或后续新契约/family/all15审计的SQL输入集。它此前作为source/canary输入时不得处理；现在确认producer结束、无FD/maps/sidecar/别名/保护inode，完整44436283392-byte SHA匹配后，仅此文件fsync+DONTNEED，驻留44436283392→0、stat/文件保留。raw/effective随后58785427456/75965296640 bytes，原守卫重新准入且实际12项0.31秒通过；cgroup差额含并发工作，不把缓存存在当唯一根因或内存泄漏。未触及活跃source JSONL、代码/索引或pretrain缓存，未发系统drop_caches或信号。

可复用规则：完整诊断的SHA扫描会把已闭合的大文件重新变热；缓存资格依实际/排队读取图与当前FD/maps确定，不能只看producer已退出，也不能永久沿用数小时前“仍为下游输入”的判定。资源维护可做有界只读校验与单文件缓存建议，但新重CPU worker必须重新通过原准入。证据：[v13](../../report/metrics/posttrain_closed_published_science_cache_advice_20261206_v13.json)、[审计链](../../sft/docs/SELECTED_AUDIT_CHAIN_20261206.md)。


## P055 源哈希回指存在仍未证明选中回答与许可不被改写

**真实合成反例：** 新审计器v1的24项通过后补两条攻击性数据变换：改assistant正文并按真实BPE重算counts；或把MIT改为Apache-2.0并同步cohort。均重跑实际旧schema/token/reservation契约得到新鲜PASS；v1仍接受，本应拒绝的两测试均DID NOT RAISE（2 failed/2.01s，预期负对照）。原源哈希仍存在只证明能引用输入，不证明输出消息/归属相同。没有发现实际生产语料被改写，也尚未启动GPU后训练。

**根因/修复：** 原payload索引仅存sample/source_sha/family/branch。加入输入canonical消息SHA与不可变归属投影SHA，选中实际消息、source/revision/license/行asset/split/language/use/upstream/global lineage/reward等必须匹配；SFT只允许已冻结canonical_messages转换，RL消息完全不变，license cohort另查等于许可。允许的schema/split/质量/curation派生字段明确分离，不靠来源指针或声明NO_HOLD当内容证明。

**闭包处置：** 两个v1等待父830715/830764 PID/ticks核验且stages空，仅向它们发SIGTERM，均实际exit130。未停止V4 828132或PT，未改活跃selector/shared源码。原code/test/config/log/负对照保留，旧配置全SHA拷贝归档后更新canonical路径。当前29项11.39秒通过（含旧24），重新绑定的all15入口12项.27秒/调度15项.54秒通过，新v2父832193/832228重新排队，仍无实际整池审计PASS。新增合法think转换与RL原消息不变反例，未放松已有断言。

**可复用规则：** provenance back-reference、schema、token数都可同时真实而内容仍不保真；必须独立复现允许转换后的实际负载与不可变归属。补充变形测试应重跑前级真实契约，避免仅靠伪造PASS构造无效反例。修复已有等待闭包需显式停止自己的队列、保留旧证明、重新资格并用新attempt，不能热改排队源码。

证据：[旧漏检反例](../../report/metrics/selected_family_fidelity_negative_20261206_v1.json)、[当前29项](../../report/metrics/posttrain_selected_family_audit_cpu_20261206_v2.json)、[独立审计链](../../sft/docs/SELECTED_AUDIT_CHAIN_20261206.md)。

P055源码可复现性：原checker及两条旧反例已从资格capsule按精确SHA捕获为历史Git对象 `7dc38ecf53fd787084b18c782e6ce6ceddf9adaf`，将作为修复提交的父提交一并发布；运行工作树从未checkout旧源码。Git历史保留故障而不向当前目录添加重复旧实现。使用隔离worktree和同一tokenizer资产可重跑旧两例观察DID NOT RAISE；不能在活跃训练工作区切换旧代码。


半日独立解读（2026-12-06T12:46:26.033604+00:00）：本次运行复核PASS，168580步/707075768320labels（73.176978%），同c5bc attempt/sourceAF54、4K stable、原source/config/环境/游标未变。674份原生结构/完整控制验收及16860个实际LR标量重新检查通过，不是新全浮点finite扫描。训练单batch loss2.3062较上次不同，不用不同batch端点判断能力退化。固定九域宏CE164000→166000→168000为2.222387552→2.220750093→2.218900442；相对164000所有九域端点降低（宏CE-0.156908%，multilingual-0.614775%，academic-0.066013%，中文-0.086817%）。books在166000单点2.533056259仍高于164000的2.532018185，168000降至2.531390905；不能说每域所有点单调改善。此前多语言/academic回升事实保留，P018未知根因仍OPEN，未改LR/配方/质量阈值，不把后续降低称作因果修复。exp宏CE=9.197212437为九域PPL几何平均，非token加权corpus PPL；每域64样本无逐文档CI，P019最终/公开能力仍OPEN。八卡98–99%/59–75C/ECC0，CUDA峰67.46GiB、GPU0历史NVML差额3700MiB未扩大，failcnt历史4未增。90%duty预测总30.510653天、剩余9.412215天，ETA2026-12-15T22:39:40.152043+00:00，包含尚未实际完成16K/64K，非工期保证。没有新增域回退，不重复运行粗域census；旧census160000–164000不外推新窗口。机器证据SHA a1b0aaca4a652bc50cb340aa01250519214baf7140d70f9d9b6b607a83e901fb。

证据：[本次半日复核](../../report/PRETRAIN_HALF_DAY_REVIEW_20261206T1246.md)。下一完整检查2026-12-07T00:46:12.619001UTC；后训练CPU数据准备继续，GPU后训练未准入。


P031后续（2026-12-06 V4整池结束后的原内存准入）：6683957输入实际完成、90输出1634598条后，契约审计等待原raw16GiB/effective32GiB门槛，未启动worker，under_oom=false。producer/controller均exit0，独立审计从原完整输入/选中JSONL重建，不消费selector私有candidate_selection.sqlite；核对launch PID/ticks/argv、终态result SHA、保护391 inode及无FD/maps/sidecar/别名后，对74512543744-byte已闭合自有scratch建立完整SHA、fsync+DONTNEED，驻留74512543744→0，stat/文件保留。原producer未为该内部scratch发布manifest摘要，此次SHA仅建立维护时稳定身份，不冒充数据独立审计。raw/effective随后78081978368/95261847552 bytes，原门槛恢复，实际契约worker843976/startticks1177526100于13:58:25UTC启动；未删除字节、未改阈值、未动PT/活跃源缓存或发系统drop_caches。cgroup差额含并发，缓存非泄漏/OOM因果证书。

证据：[v15缓存建议](../../report/metrics/posttrain_closed_v4_selection_cache_advice_20261206_v15.json)、[实际筛选终态](../../report/metrics/posttrain_family_curation_full_20261206_v4.json)。

## P056 缓存维护helper误以为终态controller包含启动命令

首次v14 helper从已结束的V4 controller读取command，真实marker没有该字段而KeyError退出。完整argv在独立curated-20261206-v4.process.json launch receipt；helper复用了此前source-controller的字段假设，没有先检查本次回执结构。失败发生在目标closed_index/完整SHA/fsync/fadvise之前，未执行缓存建议或修改字节，也未修改原producer、等待队列或PT。

保留原helper精确SHA与失败capsule/回执，新v15 helper绑定launch child PID/startticks、资格与真实canary摘要、launcher SHA及终态result SHA后再提取scratch；随后实际单文件维护成功，原守卫重新准入契约worker。此处是实际辅助脚本重试验证，未改训练算法或宣称新增核心测试。

可复用规则：launch receipt、progress heartbeat和terminal admission分别消费真实schema，不能因为同为JSON就互换字段；先绑定身份与结果再使用路径。故障在预检退出也要记录，不能把此前成功流程的回执结构继承到新控制器。

证据：[v14预检失败](../../report/metrics/posttrain_cache_helper_preflight_failure_20261206_v14.json)、[新v15实际执行](../../report/metrics/posttrain_closed_v4_selection_cache_advice_20261206_v15.json)。


## P057 新独立审计将已关闭的空WAL代码源一律拒绝

真实V4契约1634598选中通过后，family审计14:38在完整5054602 global输入后、首个code SQLite前失败：readonly_database拒绝任何-wal/-shm。两实际来源主DB完整SHA分别与原curation manifest一致、无活跃FD/maps，均为WAL0/SHM32768；代码既有reward-source reader已支持该checkpointed边界，本次独立新reader遗漏这一合法状态。原full-input重新扫描尚未覆盖code/science与选中集，不能把5054602前缀当PASS；两后续诊断父因依赖失败实际退出，全15 lane继续原闭包运行。

先保留失败attempt/源代码与所有输入，不删WAL、不改数据。新独立closed_sqlite_input.py的22项7.87秒通过：真实WAL模式checkpoint后保留空WAL/SHM的闭合副本可只读，活writer/任意FD/无FD映射、非空WAL/journal、路径/sidecar别名、SHA/stat变化均拒绝；显式close复核stat与关闭，绝不checkpoint或打开可写。再对两个原始代码DB实际只读计数5464+24835=30299，原reader的拒绝重现、新reader接口通过且主DB/sidecar stat保留。仅工具与真实接口资格，不是full audit成功；必须等仍运行的all15闭包真实结束后才能集成原auditor、重新资格并用新attempt完整重审。

一次辅助诊断首次漏配声明PYTHONPATH，import既有helper时ModuleNotFoundError: yuformer_sft，在目标哈希/修改之前退出；按声明依赖路径重发后实际诊断完成，作为P054后续记录保留在诊断回执。

可复用规则：独立审计须复现真实输入的合法持久化边界；空WAL不是仍有未提交页，也不证明writer已退出。同时绑定主文件SHA/stat、无活跃FD/maps、sidecar/路径无别名；只读immutable与最终完整输入复核并用。修复已被另一运行任务绑定的reader时等待其实际终态，保留原失败并新建闭包，不能以修复为由热改活跃源码。

P057后续（2026-12-06T15:46UTC）：原all15实际15:30终态1634598条/90文件，matched/review/budget全0，原A/B/C/D四个父实际退出1/0/1/1并核验旧source SHA后才集成；契约原实际代码/config5项和all15实际22项均未变，原完整结果保留，无重跑或继承失败family前缀。原checker代码/测试/四旧配置与失败回执已存capsule，修复前Git940a536可还原该reader。新checker绑定closed_sqlite_input源码，并在发布成功marker前关闭/验证held/raw源连接；30项38.10秒含旧29+真实checkpointed WAL整合路线，reader22项7.87秒独立、未重复计入30。入口12项.25秒/调度15项.59秒按变化闭包重新资格，review16源未变而复用。新family-only完整重扫父847106/子847107已RUNNING，两个新诊断父847119/847133 WAITING；新80/81项绑定冻结，尚无真实full family PASS。


## P058 零关系的真实near→component成功路径遗漏计数字段

准备V5剪除后复扫时主动跑实际near.main→component.review：两条无共同shingle的candidate、以及无关系但有一个超body预算singleton两例，near正常输出稀疏Counter JSON（records2，review_edges键未存），旧component直接near.counts[review_edges]而KeyError。原组件22项只覆盖有边review图，未覆盖完全干净的最常见成功分支；两真实失败负对照保留。一次初始pytest basetemp父目录漏建产生2 setup errors、目标代码未执行；单独v1日志/capsule保留，修正目录后新v2才真实复现2 failed，不混为算法失败或PASS。

确认原near/component父实际exit0、当前V5物化/byteaudit/旧契约/profile不导入或绑定component.py后，修复消费者缺省关系数0并显式输出组件/关系/review成员等零计数；非空边文件的声明行数/SHA/总计仍须一致，未放宽关系或预算判断。除review函数外，全部IO/身份/hash/path/RSS函数AST逐一相同，原正关系图/8145成员及来源/全部输入审计数据证明保持其历史版本与SHA，不伪称新全池重跑。

component24项.61秒通过（旧22+两新实际整链路）。由于完整module SHA变化，所有相关当前来源闭包重新资格：allrefs63/2.89s、selector21/2.09s、family30/36.51s、all15入口12/.11s、审计调度15/.80s、诊断调度16/.70s、辅助near/controller27/.94s；不叠加历史版本，不重复未变化的core308、关闭SQLite reader22或字节子集22。17:10新V5 near复扫已在修复源码与新闭包上启动，尚待真实零review终态。

可复用规则：Counter默认值在dict/JSON序列化后可能不再存在；成功的零命中/空集合分支应实际串起producer→consumer测试，既覆盖无风险，也覆盖“无边但有未决singleton”。来源闭包变化就重验当前来源，已有完整数据证据只保留其原执行版本与实际范围，不用新单测时间改写旧全池时间。

证据：[原真实两失败](../../report/metrics/posttrain_component_zero_edge_negative_20261206_v2.json)、[当前24项](../../report/metrics/posttrain_component_review_cpu_20261206_v2.json)、[严格V5子集](../../sft/docs/REVIEW_PRUNED_CANDIDATES_20261206.md)。

P058真实全量后续（17:39UTC）：V5完整1626453条、2277512候选pair复核，无review关系/未决成员；component完整扫描后显式零组件/跨split/跨branch，实际子/父exit0。独立byte-subset早已完整排除8145，新契约17:27/重盘点17:30均PASS。新源码零分支真实复验完成，原setup错误/2 FAILED不回写；不宣称词面规则穷尽语义或token配方/pack/GPU已合格。


## P059 Pack内部一致性证明不能代替原始选中对话保真

**症状/证据：** 实际合成pack同时重绑合法assistant token+label与二进制SHA，或同时重绑mapping sample ID+producer自有SQLite ID与audit文件SHA，内部accounting默认路径仍通过。新增控制真实调用内部审计并断言通过，再验证新原始来源检查拒绝。未发现实际V5产物被改写；旧内部审计回执保留其原范围与执行源码。

**根因：** pack二进制、mapping、窗口和自有ID数据库均由同一producer生成，内部相等无法独立证明等于原始curated记录。来源归属证明和内部几何证明需要分别执行，不能从“source ID index”名称推断原始内容已比较。

**修复/当前边界：** 新auditor重新读取原始V5自然stage/split，逐条最终tokenizer编码，与所有packed ID/顺序/input/label span、边界、EOS/padding及每个来源监督窗口精确比较；原始cohort SHA、全pack/audit文件SHA与扫描前后stat绑定。14项2.68秒v2控制通过，旧v1的13项不累加。真实全六split独立审计已启动，32K train首先执行，尚不能称全部完成或最终release。共享的是已冻结chat编码定义，不宣称第二套tokenizer实现。最终32K带short-replay的混合仍需新recipe identity和原始记录迭代器。

**内存预防：** 大型只读mmap顺序扫描可能累积读者RSS；内部审计新增可选自身mmap页表驻留释放，来源扫描同样每256 pack释放自身映射驻留。无POSIX_FADV_DONTNEED文件缓存回收请求或系统drop_caches，测试核对全部字节不变，实际worker早期VmHWM784646144bytes。此为预防性处理，没有在本次声称已发生OOM；全程外层30秒VmHWM采样3GiB拒绝。

**可复用规则：** 用自洽重绑反例验证“内部一致”和“独立来源相等”的边界；完整输入与监督span、身份、窗口都从原记录重建。实际执行范围和CPU控制范围分别记录，原始payload相等不等于科学正确或模型能力。

证据：[14项控制](../../report/metrics/posttrain_pack_origin_cpu_20261206_v2.json)、[实际审计队列](../../report/metrics/posttrain_v5_pack_origin_lane_20261206_v1.json)、[已结束结果集合](../../report/metrics/posttrain_v5_pack_origin_results_20261206_v1.json)、[原始来源审计说明](../../sft/docs/PACK_ORIGIN_AUDIT_20261206.md)。


P059实际后续（19:11UTC）：自然32K train的完整二进制accounting及原始52580条重新编码审计真实exit0，703561559序列tokens/691930835 assistant目标，所有ID/顺序/input/labels/边界/来源窗口一致。六split尚有其余阶段等待8K编码或独立审计，不能把这一项写成整套PASS。运行期间已采样VmHWM最大784646144bytes，采样及进程计数不等于退出时独立全程峰值测量。

P031 v16后续（19:19UTC）：全编码持续写新基线资产，维护前原守卫计算已拒绝新准入，raw/effective16482611200/33662480384bytes、under_oom=false；当时8K编码已在运行，后续尚无上游终态，不另启未准入worker。无新OOM证据。确认实际exit0的旧V4 family和V4/V5 near三个producer已退出，三个自有临时SQLite不为当前全编码/来源审计活跃或排队输入，无FD/maps/sidecar/别名/391保护inode，完整维护SHA后逐文件fsync+DONTNEED；驻留4964245504+1614479360+1598156800=8176881664bytes→0，字节/stat保留。新raw/effective25794150400/42974019584，原门槛未变；并发差额不当因果证明。private索引无producer manifest摘要，维护SHA只证明维护时稳定身份，不冒充数据正确性。不重新读热已冷却索引作核验，原始JSONL、当前candidate packs和生产缓存均排除。见[维护回执](../../report/metrics/posttrain_closed_audit_index_cache_advice_20261206_v16.json)。


P059历史原实现实际复验：从Git a4e93748dd6cf54851e5e0761662cf080d1231fe提取原auditor，精确SHA f735b00c615be2fb43c91f78b45efadcd3ad2ce7f1b03a0cdf1d7f97e7d75d11；原默认内部审计对两个真实重绑fixture均PASS，当前origin对payload/ID分别拒绝，所有fixture字节前后未变。源Git对象、私有源码capsule、fixture SHA及helper SHA可复现，非仅推理旧版应当失败。

P054辅助命令后续：初次P059历史复现helper的glob同时选中pytest numbered目录与current软链，唯一性预检AssertionError/exit1，尚未开始任何fixture哈希或legacy/current审计，只复制了绑定的旧源码capsule。原helper/失败回执保留；v2拒绝软链、限定scratch内正规目录并要求唯一匹配，复用旧capsule精确SHA后实际两例成功。辅助预检失败不归为编码器/来源审计失败，不隐藏重试或降低真实数据守卫。证据：[历史反例](../../report/metrics/posttrain_p059_historical_pack_scope_negative_20261206_v2.json)、[辅助失败](../../report/metrics/posttrain_p059_helper_alias_preflight_failure_20261206_v1.json)。


## P060 后训练报告导出列表括号错误与入口覆盖缺口

**症状/证据：** 扩展原始来源审计的public metrics列表时多写一个右括号，实际执行export_posttrain_progress.py报SyntaxError/exit1；编译阶段退出，未执行任何报告写入或触及训练/数据worker。此前6项pretrain导出测试+3项维护测试虽通过，但未编译/执行这个posttrain入口，不能把9项结果当其语法资格。失败源码精确capsule/摘要及原9项回执保留。

**修复与验证：** 删除多余括号，在报告套件加入同时编译两个真实exporter的用例；当前7项导出+3项维护共10项，历史9项不累加。修复后实际后训练CLI在全部本地真实证据上成功导出，当前32K来源审计1/6与8K编码进度保持partial，未伪称整套完成；pretrain导出继续只消费原12:46复核，不新增训练轮询。见[原失败](../../report/metrics/posttrain_report_export_syntax_failure_20261206_v1.json)、[当前控制](../../report/metrics/posttrain_report_generation_controls_20261206_v3.json)。

**可复用规则：** 按真实入口验证语法/import/实际执行，而非从邻近模块的测试总数推断覆盖。保存失败及其源码版本；报告代码修复不得更改运行数据、冻结训练参数或把旧测试时间改成新资格。


## P061 Grader与校准失败路径丢失底层证据

P034排查时发现stdio/callable grader将已有sandbox退出码/耗时/stderr裁成status/reward/case；calibrate在gold通过但负对照失败时，其except又只留下gold_trials。实际Git6f4e006历史模块对三个明确合成infra链路复现证据丢失，当前模块保持原status/reward并保留诊断。该复现不等于原P034主机故障已复现或根因已确定。

修复在失败结果保存原status、已有returncode/wall_seconds/reason、stderr SHA和最多1024字符摘要及截断标志，不保存stdout，不按stderr前缀更改分类。INFRA仍None、运行错误/timeout仍0；成功记录、权限和时间/资源预算不变。calibrate保留已实际执行的全部负对照结果，没有执行的不虚构。摘要留私有review校准metadata，公开报告仅放合成反例。

当前21项定向9.65秒通过，含新11项及真实sandbox/gold/三负对照；旧19项不累加。完整新CPU套件与受source pin影响的持久online/零方差/prefill/原生actor等资格待实际SFT审计全部退出后重验，原始数据证明保留原执行版本。P034历史原因仍OPEN。详见[证据传递与资格边界](../../rl/docs/VERIFIER_FAILURE_EVIDENCE_20261206.md)。


P059最终实际更新（20:29UTC）：六阶段producer与独立原始来源auditor全部真实exit0，共1608542 SFT rows/全部split2198454191监督目标，train2169058854。所有原始对话重新编码后与完整packed input/labels/IDs/order/边界/source窗口精确一致；自然stage基线保真完整通过，最终混合/短回放/科学正确性和GPU另行准入。

P061当前完整复验：319项85.64秒及3 subtests通过，新11项已包含，定向21不再相加。native8更新/4SIGKILL37.443秒、research online4SIGKILL31.514秒、zero/infra2SIGKILL13.080秒和runner21项7秒通过；2-rank报告来自该次319真实运行。P034历史原因仍未知。prefill为820480参数FP32单CPU线程测量，prefill比2.53–12.61、32输出生成比1.09–3.50，不外推1.52B/H800。

## P062 汇总器误读CLI输出种类与终态

prefill实际child exit0，--out由mkdir创建目录，文件名为benchmark_status.json。原helper把prefill.json目录直接read_text而IsADirectoryError/outer exit1；其尚未执行的后续判断还错误要求所有终态以PASS开头，实际为MEASURED_CPU_GROUP_PREFILL_REUSE_NOT_GPU_OR_RUNTIME_RELEASE。原失败owner/代码/日志保留，已通过的四项实验与native2-rank实际报告不回写、不重跑。

新增显式输出合同工具和15项0.37秒控制，绑定output_root/direct filename/exact status/actual exit0/source SHA/stat/4MiB上限，拒绝目录/越界/别名/坏退出码或终态。实际恢复读取原benchmark_status.json，与原stdout status/elapsed、source pins及五组seeded tokens互证，MEASURED原样保留；原outer1与child0并列，不冒称全流程第一次成功或新实验。证据：[15项](../../report/metrics/posttrain_cpu_result_contract_controls_20261206_v1.json)、[原失败](../../report/metrics/rl_closure_collector_failure_20261206_v1.json)、[原产物恢复收集](../../report/metrics/rl_current_closure_collection_recovery_20261206_v2.json)。

P054文档维护后续：索引helper假设所有旧记录有title，实际P044缺title，KeyError前结构化JSON已更新、Markdown尚未写。补入已有P044正文原标题，先完整校验待生成内容再分别原子替换，保留本次部分写入失败回执；不影响训练或实验数据。


P062维护helper跟进：v18维护helper再次错误假设替代候选汇总状态以PASS_开头，真实为ACTUAL_COMPLETE_V5_BYTE_SUBSET_CONTRACT_PROFILE_AND_ZERO_LEXICAL_CHECKS_NOT_RECIPE_PACK_GPU_RELEASE。预检exit1发生于目标full SHA/fadvise之前，未动目标。原helper字节另存-preflight-failed.py及失败回执；修复精确状态、实际两owner exit0、行数和V5 SHA后才维护闭合旧失败index。旧child RUNNING/无structured returncode及outer code1保持，缓存维护不冒充数据PASS。

## P063 异常路径挂起游标掩盖原始审计错误

新整样本pack工具首次14项CPU控制有2失败：自洽重绑mapping原应报告identity/order，但finally只关闭SQLite connection时，挂起query仍持FD，闭合检查抛出live FD并掩盖原始异常；另一fixture中文字符串替换没有改变JSON的转义字节，未真正构造源变更。

原始记录generator被TargetWindows包装，审计在首次yield之后异常退出；持有游标的generator仍由异常traceback引用，connection.close不能保证它已释放。fixture未验证实际字节变化。

selected_records显式finally关闭query、归并generator和上游streams；包装器传递close，run在DB.close前先关闭records。篡改fixture改用可见ASCII字节并断言字节真实改变；不修改冻结SFT/RL core或活跃PT。

保留pilot-record-packing-controls-20261206-v1.json：2失败/12通过；v2实际14项17.72秒全部通过。自洽重绑mapping现在保留原身份/顺序异常，失败后重新按闭合SQLite协议打开成功；完整实际3候选/6phase打包与审计另由controller记录，不由单测宣称完成。

异常路径按依赖逆序显式关闭包装generator、底层迭代器/游标、connection；不要依赖GC或with connection隐式关闭。负对照先断言输入真的改变，再要求审计拒绝，避免JSON转义导致无效变形。 见[整样本候选](../../sft/docs/WHOLE_RECORD_PILOTS_20261206.md)。

## P064 直接运行无unittest.main的文件导致误填通过计数

pilot-report-controls-v1对两个test文件分别用python执行；第一个真实7项通过，第二个缺少unittest.main，仅导入定义即exit0。helper仍硬填passed10。

将进程returncode0视为测试已发现执行，未检查实际Ran计数、逐case输出及runner入口；测试通过数是手填预期值而非实际runner结果。

原v1完整保留且在新回执明确invalidated，不作为当前资格。改用python -m unittest -v显式加载两个模块，检查实际非零计数10和最终OK，完整保留10个case结果；报告只优先新v2，另暴露旧回执无效说明。

2026-12-06T22:41:58.987308UTC实际unittest loader运行10项，输出10个case及Ran10/OK；.183秒含启动。双exporter compile和7项报告+3项维护控制真实通过。原v1实际7/声明10并列。未改变核心319、pack14项pytest、数据样本、PT或GPU。

runpy/直接python运行文件不保证发现测试。统一显式runner并解析实际计数和终态，空结果/零发现必须拒绝；不要用预期case数替代实测，不以之后通过抹去旧资格误报。

## P065 父准入通过后子进程导入期间余量变化导致审计启动被拒绝

两套8K producer及全部独立来源审计PASS、两套32K producer exit0；随后两个32K audit在main原内存守卫拒绝并各exit1，外层队列22:53:10 exit1。尚未进入run，未产生audit窗口或终态。

父进程通过准入不保证数秒后子进程通过；worker在main前导入Torch等依赖，两child导入与同时发生的cgroup变化可消耗边际余量。子进程拒绝时未记录具体headroom，因此不宣称唯一归因或OOM；保护守卫实际正常阻断。

保留原FAIL/两个child1和全部真实PASS产物。新独立serial recovery每次只开一个worker，父准入额外保留1GiB导入余量，child仍执行原raw16/effective32门槛；严格验证旧artifact/source/hash后复用，只有同源且无任何新输出的精确preflight refusal可新attempt等待重试，实际数据错误不自动重跑。

原外层exec32470已取回exit1。新recovery exec60603已启动；完整剩余audit/code20实际终态单独记录，未从调度修复宣称完成。主worker/source/14项资格和core319未改。v19最后三个selector实际exit0后registry不再有排队SQL消费者，现pack只读index_status身份且fresh原source；该916201472bytes闭合registry按完整producer SHA→fsync/DONTNEED，文件/stat保留，原planned exclusion仅对该确切文件重新审定。

准入有父子时差并含运行时导入开销；预留自身启动余量或握手后再发第二job。将preflight拒绝、数据处理失败与OOM分开；不降低原门槛，不以缓存维护重写旧失败。新的实际消费图可改变旧scratch的缓存资格，但须有最终consumer退出、无FD/maps/sidecar/别名/保护inode及完整SHA证据。

v19维护helper一次把JSON中的str路径传给要求Path的sha函数，在目标full hash/建议前AttributeError退出。原helper字节与预检失败回执保留，转Path后才完成registry维护；没有修改原数据、失败状态或准入门槛。

P065实际完成跟进：2026-12-06T23:52:54.853099UTC串行recovery全部完成，外层exec60603实际取回exit0。三套候选六phase producer/independent origin audit全部actual0，overlength0，最大实测worker RSS834981888bytes<3GiB；原outer1/two child1以及6个真实旧PASS复用记录保留。v20另在实际producer/family/candidate消费者已退出后，闭合raw canonical reference DB完整producer SHA→fsync/DONTNEED，1162608640→0bytes，当前所选DB/source/pack/PT输入排除，不变动原或新增导入余量准入。局部目标窗口波动及最终batch/LR/模型能力仍不因基础设施完成而合格。 [六phase完整实测](../../report/metrics/posttrain_v5_whole_record_pilot_packs_full_20261206_v1.json)。


### P018半日跟进 2026-12-07T00:46:39.553664+00:00

半日独立解读（2026-12-07T00:46:39.553664+00:00）：运行控制/数值观测通过，验证质量状态为ATTENTION，不能统称全部符合预期。实际172580步/723852984320labels（74.913293%），同c5bc attempt/sourceAF54、4K stable、实际LR1e-4；690份原生结构/完整控制及17260个实际LR标量通过，六计数/164Adam/8rank RNG/source/cursor一致，非新全浮点finite扫描。单batch loss2.28533/gradnorm.2937不能同不同batch端点比较整体能力。固定九域宏CE168k→170k→172k=2.218900442→2.217616796→2.222693443，相对168k+0.170941%、相对170k+0.228924%；多语言2.398107767→2.398614168→2.439335108，连续两个点回升，较168k+1.719161%（PPL相对+4.208899%）；code+0.217233%、math+0.022375%。另外六域相对168k端点降低，但books/encyclopedia/qa等相对170k也回升，不能以较早参照掩盖最近上升。exp宏CE9.232163717为域PPL几何平均，非corpus PPL；固定64样本/域，无逐文档CI或新公开能力成绩，P019继续OPEN。新一次只读实际消费域计数已完成：168000–170000及170000–172000各8388608000labels，完整重新绑定实际permutation/count矩阵及warmup/sourceoffset，3项显式unittest loader边界控制真实通过。多语言目标份额1.994516%→1.981221%，对应全stable参考差+0.001347/-0.011947个百分点；code12.091745%→12.012340%，math3.939973%→3.991780%。九域窗口对stage参考最大绝对差约0.062969个百分点，未发现粗域大幅错配；该统计不能解释域内语言/质量或验证回升因果，也不构成事后放宽混合准入阈值。P018根因仍UNKNOWN_OPEN，不称随机噪声、已修复或据此热改LR/配方。八卡100%/61–75C/ECC0，CUDA峰67.46GiB、GPU0历史NVML差额3700MiB未增，failcnt历史4未增。90%duty预测总30.453162天、余8.854469天、ETA2026-12-15T21:16:52.941986UTC，包含尚未执行16K/64K，非工期保证。正式后训练三套pack/六来源审计已完整结束，但模型能力、最终batch/目标LR/课程与GPU资格仍独立OPEN。下一完整复核2026-12-07T12:46:12.619001UTC，期间不继续轮询训练/GPU。机器证据SHA bb4d5a741d5da3bd5c84cb123cdfa347f3cd0a8f4483a3c3814d865deb794fef。 [本次完整报告](../../report/PRETRAIN_HALF_DAY_REVIEW_20261207T0046.md)，[实际消费域计数](../../report/metrics/live_domain_window_census_20261207T0046.json)。

P054本次文档维护跟进：独立解读和案例历史已正确写入后，inline helper在AGENTS计算前缺少import re而NameError退出；原失败及已写范围保留，仅恢复尚未写入的guide并验证P018本次时间唯一，没有回滚或重复追加实测记录。正式训练/数据/源码未动。

## P066 SFT改小global batch后尾部形成完整padding更新却通过配置

真实已审计natural32K候选128-pack对齐，共2048packs/1968real/80padding；改global32后原build_config接受64次更新，真实最后64pack labels全ignore，最后两次更新global targets为0。原生ChunkedLossWrapper紧凑CPU重现loss=NaN；未实际执行LLM训练或optimizer更新。

配置只检查num_packs可被world×micro×accum整除，未检查对齐尾部是否覆盖完整global更新。更大离线alignment可以被较小runtime batch整除，但包含全padding更新；这会在末尾触发非有限loss。已有GuardedOptimizers有限梯度守卫仍会在参数更新前拒绝非有限梯度，不能把loss重现误报为已发生生产模型损坏。

只在独立SFT builder增加严格整数DP/micro/accum、真实/填充计数总和与padding<globalbatch门禁，保留合法的更大alignment/短dummy尾部；不静默丢尾、不跳更新、不热改原pack。实际要换较小batch时须新身份重打包并重审。拒绝bool warmup/坏计数，数值optimizer字段有限性也在参数更新前验证。活跃PT及原upstream安装未改。

原负对照实际exit0，真实target文件完整SHA与尾部label核对，native CPU loss非有限；修复后同一真实metadata在加载数据/模型前按正确padding原因拒绝。54项定向已通过，并包含于当前完整369项/3subtests/87.73秒，不额外相加。新source双CPU-rank SFT原生DCP next-update delta0，RL actor2-rank也来自该次主套件。当前原global128三候选仍安全，6个完整data/origin审计的冻结依赖未变。

pack数可整除实际global batch不足以保证每次更新有监督目标。让完整padding尾部小于一个实际optimizer更新；检查源计数/类型与全部真实预算，不通过静默跳过改变LR、cursor和预算。模拟真实拓扑改变，并核对实际mask与全局归一化分母。

## P067 短SFT阶段没有显式区分实际末次更新与虚拟末步LR

16-update/warmup1诊断按原SFT构造stock TorchTitan cosine：首更新2e-5，末次真实更新2.1966715933957493e-6（factor .10983358），随后未被使用的下一LR才为2e-6。此为stock有意设置virtual extra step的语义，不能称upstream算法本身错误；短阶段原配置没有显式声明采用哪种执行端点政策。

min_lr_factor是stock调度下限，不自动等于有限离线数据最后一次实际optimizer更新的LR。只看scheduler事后state/日志或恢复last_epoch，不能证明实际首/末更新、warmup/decay边界与optimizer group LR符合意图。

独立SFT新增sft-actual-update-warmup-cosine-v1策略：warmup末真实更新到peak、有限预算最后真实更新到min，不隐含stable/virtual step；零warmup首更新peak，单更新不同peak/min拒绝。配置显式选择策略并绑定实际pack-derived horizon，不自动clamp；checkpoint保存schedule/horizon/warmup/min身份和counter，恢复时验证并写回实际optimizer group LR。拒绝NaN/Inf/boolean等非法optimizer字段。未改pretrain或TorchTitan安装。

原stock16-step标量CPU实测完整记录；修复后真实候选global128/16steps与假设warmup1上实际native scalar AdamW首2e-5/末2e-6。原模板warmup20用于16updates仍启动前拒绝，未替用户静默缩短。真实AdamW中断/恢复参数与moment精确相同、当前双Gloo-rank native DCP optimizer/LR/cursor/RNG next update delta0；54项定向包含于369项/3subtests，不夸为GPU或模型质量资格。

明确LR在optimizer更新前使用还是更新后记录，比较每次真正使用的值与warmup/首衰减/最后端点；horizon由实际完整数据更新数推导。断点续训同时校验策略身份、counter、实际optimizer LR和参数下一更新；保留upstream默认与项目显式政策的区别。

### P018半日跟进 2026-12-07T12:46:42.425683+00:00

半日独立解读（2026-12-07T12:46:42.425683+00:00）：运行控制通过，验证质量继续ATTENTION。176580步/740630200320labels（76.649607%），同c5bc attempt/sourceAF54，4K stable/LR1e-4。706份原生结构/完整控制、17660实际LR标量及六计数/164Adam/8rank RNG/source/cursor一致，非新全浮点扫描。九域宏CE172k→174k→176k=2.222693443→2.218169689→2.217945099，相对172k−0.213630%；Chinese相对172k+0.068297%，encyclopedia+0.090826%。多语2.439335108→2.405721903→2.401052475，虽相对172k−1.569388%，仍高于168k的2.398107767，历史回升不称因果修复；code/math/qa等相对174k仍回升，不能混用参照。exp宏CE=9.188430138仅为域PPL几何均值，非corpus PPL；固定64/域，无逐文档CI或新公开能力成绩，P019继续OPEN。额外census首次被原raw16/effective32GiB门槛拒绝，未启动NumPy child；轻量队列等待后仅在原guard准入才运行，未降低门槛或回收训练/当前/计划输入cache。新实际172000–174000及174000–176000各8388608000labels，重新绑定实际permutation/count矩阵与warmup/sourceoffset；3项offset/bounds控制来自未改source的00:46实际执行，此次只重验SHA、不声称新测试。中文目标份额3.507169%→3.501380%，百科0.501242%→0.500931%，多语1.992529%→2.005785%；九域对全stable参考最大绝对差0.023402个百分点。粗域计数不证明域内语言/质量正常或解释验证因果，不事后签混合PASS。P018根因UNKNOWN_OPEN，配方/LR/门槛未改。八卡99–100%/55–69C/ECC0，CUDA峰67.46GiB、历史failcnt4及GPU0 NVML差3700MiB未增。90%duty预测总30.402115天、余8.303524天、ETA2026-12-15T20:03:22.439292UTC，含尚未完成16K/64K，非保证。SFT三套250M完整记录数据/六phase来源审计及当前369 CPU检查已完成，最终配方/模型能力/完整1.52B GPU资格与PT全链交接仍OPEN；GPU后训练未开始。下一完整复核2026-12-08T00:46:12.619001+00:00，之前不轮询PT/GPU。机器证据SHA 33f3c18a42b8720e29705041d17204d3193e165f0b32f365a2ece13bbb33550e。 [本次完整报告](../../report/PRETRAIN_HALF_DAY_REVIEW_20261207T1246.md)，[实际消费域计数](../../report/metrics/live_domain_window_census_20261207T1246.json)。

### P018半日跟进 2026-12-08T00:46:51.743502+00:00

半日独立解读（2026-12-08T00:46:51.743502+00:00）：运行控制通过，验证质量继续ATTENTION。180580步/757407416320labels（78.385922%），同c5bc attempt/sourceAF54，4K stable/LR1e-4。722份原生结构/完整控制、18060实际LR标量及六计数/164Adam/8rank RNG/source/cursor一致，非新全浮点扫描。九域宏CE176k→178k→180k=2.217945099→2.216269493→2.216385603，相对176k-0.070313%，相对178k+0.005239%，不能称持续单调下降。相对176k回升域%={"books": 0.0580978551108835, "qa": 0.0008417786463210675, "web": 0.002169004035446065}。中文/百科/代码本窗口端点降低，原回升历史与未知因果保留；相对178k仍回升%={"validation_metrics/domain/academic/loss": 0.042925172298202696, "validation_metrics/domain/books/loss": 0.09833650168153962, "validation_metrics/domain/chinese/loss": 0.024435284550894387, "validation_metrics/domain/math/loss": 0.0647350229001864, "validation_metrics/domain/qa/loss": 0.04431386110286262, "validation_metrics/domain/web/loss": 0.04716272835147972, "validation_metrics/loss": 0.0052389769558125465}，不能混用参照。exp宏CE=9.174111986仅为域PPL几何均值，非corpus PPL；固定64/域，无逐文档CI或新公开能力成绩，P019继续OPEN。本次额外census在原raw16/effective32GiB guard未准入时只排队，不启动NumPy child；准入后才运行一个低优先级单线程CPU child，未降阈值或回收训练/当前/计划输入cache。新实际176000–178000及178000–180000各8388608000labels，重新绑定实际permutation/count矩阵与warmup/sourceoffset；3项offset/bounds控制复用未改source的12-07T0046实际执行，此次只重验SHA、不声称新测试。books目标份额0.390152%→0.389867%，QA0.100071%→0.099128%，web73.958467%→74.070728%；九域对全stable参考最大绝对差0.064617个百分点。小绝对差不能掩盖小域相对变化；粗域计数不证明域内语言/质量正常或解释验证因果，不事后签混合PASS。P018根因UNKNOWN_OPEN，配方/LR/门槛未改。八卡99–100%/60–74C/ECC0，CUDA峰67.46GiB、历史failcnt4及GPU0 NVML差3700MiB未增。90%duty预测总30.350952天、余7.752112天、ETA2026-12-15T18:49:42.016893+00:00，含尚未完成16K/64K，非保证。SFT三套250M完整记录数据/六phase来源审计及当前369 CPU检查已完成，最终配方/模型能力/完整1.52B GPU资格与PT全链交接仍OPEN；GPU后训练未开始。下一完整复核2026-12-08T12:46:12.619001+00:00，之前不轮询PT/GPU。机器证据SHA da3b47088e0e601dfe50eb3fafba8cba5ad5d6be59b2a688c023caa7bbb7d898。 [本次完整报告](../../report/PRETRAIN_HALF_DAY_REVIEW_20261208T0046.md)，[实际消费域计数](../../report/metrics/live_domain_window_census_20261208T0046.json)。

### P054发布准备跟进 2026-12-09：历史索引范围与等待队列过期

46 cached reviews but canonical publication list has29 entries and omits15older legacy records. Set difference alone misclassifies legacy reviews as current backlog. Preparation check caught this before finalizer, metadata writes, staging or push. Own waitingv1 publisher was intentionally SIGTERM with childnull; actual outer1/FAIL marker/trace retained; v2 additionally requires tag>latest canonical published cutoff and skips already published reports. Current cutoff20261208T0046 yields exactly2new pending reviews. Original12-08 waitingpublisher also intentionally superseded before new12hreview; neither signal touched PT or diagnostics.

复用规则：Publication indexes may describe only part of historical provenance. Validate temporal boundary and actual backlog before any writes; preserve intentional cancellation evidence and do not count it as a model experiment failure.

### P018半日跟进 2026-12-08T12:46:34.771025+00:00

独立半日解读（2026-12-08T12:46:34.771025+00:00）：184560步/774100746240labels，4Kdecay、实际LR9.93954672595e-05与原曲线一致；738结构/完整控制及18458LR标量/六计数/164Adam/8rank RNG/source/cursor通过，非新全浮点扫描。固定九域宏CE[180000, 182000, 184000]=[2.21638560295105, 2.215562343597412, 2.2144503593444824]，相对窗口起点-0.087315%；回升域%={"validation_metrics/domain/code/loss": 0.8062887846730371, "validation_metrics/domain/encyclopedia/loss": 0.04856085434337132, "validation_metrics/domain/multilingual/loss": 1.107914612425076, "validation_metrics/domain/web/loss": 1.3800149008260432}，相对最近点回升%={"validation_metrics/domain/code/loss": 0.6469508674057156, "validation_metrics/domain/encyclopedia/loss": 0.043160540302755734, "validation_metrics/domain/multilingual/loss": 1.0835940678073808, "validation_metrics/domain/web/loss": 1.4044776426811012}，不混用基准。exp宏CE9.156375012仅域PPL几何均值非corpus PPL；64/域无逐文档CI/新公开能力，P019 OPEN。实际域计数覆盖[180000, 182000, 184000]，每窗8388608000labels，在182691真实sample边界拆分，每phase独立SHA-bound矩阵/permutation/sourceoffset，对实际segment labels加权reference最大绝对差0.054800个百分点。7项新CPU边界/完整auditor控制实际通过，后一次仅复用未改源；两外层exec11286/15173已取回actual0，不能把计数或很小百分点差当域内质量/因果或事后混合PASS。web份额在stable约74%→跨阶段窗口约64.54%→anneal约59.56%，code约12.02%→13.41%→14.1%，multilingual约2%保持；这是实际计划内阶段变化，但不能直接解释验证回升。P018根因UNKNOWN_OPEN，不称噪声/修复或热改LR/混合。八卡ECC0，历史failcnt4/NVML差3700MiB未增（只指该review观测）；预测总30.334606天余7.235833天ETA2026-12-15T18:26:09.682210+00:00，含未执行长阶段不保证。后训练3Luna已获授权并改动源码，原369/旧RL与编码源回执仅历史范围，当前fresh资格待实际执行；正式SFT/RL/GPU能力仍OPEN。下一PT/GPU复核2026-12-09T00:46:12.619001+00:00，本次解读不新增PT/GPU轮询。

### P018半日跟进 2026-12-09T00:47:05.098359+00:00

独立半日解读（2026-12-09T00:47:05.098359+00:00）：188540步/790794076160labels，4Kdecay、实际LR9.41912730923e-05与原曲线一致；754结构/完整控制及18856LR标量/六计数/164Adam/8rank RNG/source/cursor通过，非新全浮点扫描。固定九域宏CE[184000, 186000, 188000]=[2.2144503593444824, 2.2158873081207275, 2.2149410247802734]，相对窗口起点+0.022157%；回升域%={"validation_metrics/domain/code/loss": 0.3098053383973509, "validation_metrics/domain/multilingual/loss": 1.3824782014794756, "validation_metrics/domain/web/loss": 1.1289613804448928}，相对最近点回升%={"validation_metrics/domain/multilingual/loss": 0.43031375637543334, "validation_metrics/domain/web/loss": 0.3209926602872226}，不混用基准。exp宏CE9.160868831仅域PPL几何均值非corpus PPL；64/域无逐文档CI/新公开能力，P019 OPEN。实际域计数覆盖[184000, 186000, 188000]，每窗8388608000labels，在182691真实sample边界拆分，每phase独立SHA-bound矩阵/permutation/sourceoffset，对实际segment labels加权reference最大绝对差0.035139个百分点。7项新CPU边界/完整auditor控制实际通过，后一次仅复用未改源；两外层exec11286/15173已取回actual0，不能把计数或很小百分点差当域内质量/因果或事后混合PASS。web份额在stable约74%→跨阶段窗口约64.54%→anneal约59.56%，code约12.02%→13.41%→14.1%，multilingual约2%保持；这是实际计划内阶段变化，但不能直接解释验证回升。P018根因UNKNOWN_OPEN，不称噪声/修复或热改LR/混合。八卡ECC0，历史failcnt4/NVML差3700MiB未增（只指该review观测）；预测总30.268857天余6.669762天ETA2026-12-15T16:51:28.970639+00:00，含未执行长阶段不保证。后训练3Luna已获授权并改动源码，原369/旧RL与编码源回执仅历史范围，当前fresh资格待实际执行；正式SFT/RL/GPU能力仍OPEN。下一PT/GPU复核2026-12-09T12:46:12.619001+00:00，本次解读不新增PT/GPU轮询。

## P068 本机fixture未覆盖共享文件系统hardlink不支持

2026-12-09 v28原guard准入，23个小数据/AST测试实际PASS1.06s，随后actual Rust compatibility child在写receipt时os.link返回EPERM、child2/outer1，正式receipt未生成，未进入完整SFT/RL或下载阶段。

根因：writer假设同目录hardlink处处可用；本机scratch测试通过不等于workspace文件系统支持link。工具轨迹output/receipt writer也有相同环境假设。

处置：原v28controller/source/log和23测试receipt保留；修共享publication helper：所有本项目producer使用同一持久排他发布锁，拒绝已有目标/别名，unsupported link时锁内重查后atomic replace并fsync；明确cooperating-writer协议，不夸称绕过锁的writer也受保护。增加模拟EPERM和实际workspace probe，修后新版本执行，不覆盖v28失败。

验证边界：原23只覆盖原source，不代表新writer或当前RL/SFT源码。新helper/模拟/实际FSprobe及真实tokenizer重跑均待执行；没有真实模型/GPU/数据release PASS。

复用规则：文件系统原语属于运行合同。先在实际目标FS验证小文件发布与不覆盖语义，再运行大转换；临时目录测试不能签发共享存储资格，失败必须保留真实exit/log与部分写入范围。

P068实际复核：v29新31项1.15秒通过；actual workspace publish/no-overwrite与actual Rust窄兼容分别child0，真实发布方法replace_fallback，适用cooperating-writer协议。原v28失败保留；后续full collection的独立错误不抹掉该窄验证，也不构成模型PASS。

## P069 py_compile不能验证参数化decorator顶层名称

v29 full SFT/RL pytest在收集rl/tests/test_verifiers.py时math.nan/math.inf NameError，child2/outer1；1error6.54s，测试体未执行，原31数据/AST/publication与actual FS/Rust步骤已先真实通过。

根因：新增参数化测试用了math但遗漏import；语法编译不求值module decorator，不能代替collection或运行。

处置：Luna只添加import math与空行，其他code未改；源码重建去除此精确前缀后与v29 prior hash一致。保留原v29脚本/失败日志/marker，v30完整重跑；31/FS/Rust窄依赖无改动，显式source recheck复用原实验/原时间，不额外重跑或伪刷新。

验证：import修复已compile，完整suite与模型机制仍待v30实际运行；没有新GPU/1.52B能力结果。

复用规则：语法检查、模块导入/collection、测试执行是不同资格。状态必须标记实际失败阶段；不将通过的独立窄证据重写或把未运行的suite当通过。

P069后续：v30已真实完成collection并执行417项，391 passed / 26 failed / 3 subtests，actualchild1、pytest82.25s。只关闭原测试导入/collection问题；新运行失败分别保留，未签发完整suite资格。

## P070 新增生产verifier运行路径缺少math导入

现象：v30完整suite可收集并执行，但grade_stdio/grade_literal_calls在_time_budget调用math.isfinite时NameError，传播到代码校准和故障证据测试。

根因：只补测试模块的math导入不能补生产模块的名字绑定；py_compile并不执行函数体。

处置：Luna检查生产verifier导入与各实际失败，保留v30失败；新source闭包下重跑完整suite及native/durable资格。

验证：v30实际391pass/26fail中有该类失败，尚无修后runtime PASS；native prefill-reuse retry单独排查，不能全部归此根因。

复用规则：生产模块与测试模块各自显式导入依赖；语法、collection、真实函数路径分别验证，不以修复一个NameError推定所有失败消失。


## P071 增强双rank诊断误将iterable dataloader当iterator

现象：v30两个真实rank都在next(loader)抛TypeError，尚未达到梯度/optimizer/DCP对照；另一个EOS负例正确拒绝但测试regex不匹配实际tokenizer守卫。

根因：PackedSFTDataLoader提供__iter__返回持有cursor而无__next__；脚本增强时改变了调用协议。

处置：修为next(iter(loader))，继续同一有状态PackedCursor消费；EOS测试匹配正确tokenizer原因，model EOS使用独立原因；不改梯度或数值容差。

验证：Luna修复已compile并冻结，尚待新完整suite实际双rank运行。原v30日志/source保留。

复用规则：诊断harness也要按真实数据接口运行；未到达数值检查不能称梯度失败或梯度通过；负例应验证正确拒绝原因，不能仅匹配任意ValueError。


## P072 KV容量接口变更未同步内部共享prefill适配器

现象：v30普通native durable恢复通过，prefill_reuse=True同一用例却耗尽task retry，journal仅记录WORKER_ERROR每task三次。

根因：静态调用链定位：基类generate新增prefill(max_tokens=...)，GroupPrefillReusePolicy覆写未接收该参数；其4位置参数CacheState构造也未同步必需容量字段。错误被worker重试抽象掩盖，尚待修后实际路径复验。

处置：显式将max_tokens贯穿内部子类与base prefill；CacheState改用关键字构造并保留真实容量；不加入signature introspection/临时隐藏属性兼容层。新增同seed真实adapter生成/logprob与global/SWA容量检查。保留v30失败与journal。

验证：仅compile/static；完整suite与native/durable故障资格待新source执行，不能以普通不复用分支通过签复用分支。

复用规则：优化路径必须与普通路径分别跑实际端到端；更新内部接口时盘点所有子类与状态构造者，使用显式参数和source闭包。泛化重试状态不能替代真实异常根因，保留可定位证据。


P070–P072实际复核（2026-12-09）：v31整个integration actual0、owner与子树终态，完整当前418项/3subtests89.61s通过；native/research durable各4次SIGKILL、zero/infra另2次。SFT真实双rank累积目标[[12,9],[6,3]]/global30，preclip梯度最大差1.1920929e-7、CE差2.9802322e-8、AdamW差2.3355824e-8、DCP下一更新参数差0。仅关闭对应CPU机制/接口问题；原v28-v30失败/source/evidence保留，GPU、最终数据release及能力仍未准入。

## P073 sed仅限制输出行数未限制输入读取

现象：ToolACE审查命令对新review JSONL执行sed -n '1,8p'而未quit，输出含原始会话且被截断；实际读入字节未instrument，不声称准确数值或bounded。

根因：把打印前8行误当只读取前8行；没有在输入层落实字节/记录上限，也未先聚合成无原文诊断。

处置：停止该review文件重读，保留事故；独立raw reader按bytecounter/recordcap执行100条726507B，结果不抵消初次违规。后续使用精确受限binary reader、只输出结构/哈希，并保留脚本与机器回执。

验证：初次read资格不通过；独立raw前缀结果只按自身命令和scope引用，未触及PT输入。

复用规则：输出截断不是输入上限；sed -n/head式展示不可代替显式累计字节预算。样本内容先在本地转成结构统计再报告，异常保留，不重新包装为bounded PASS。


## P074 受限诊断RLIMIT_AS与ru_maxrss报告矛盾

现象：额外ToolACE raw诊断实际exit0、100条726507B输入，但记录RLIMIT_AS134217728bytes、ru_maxrss747388KiB，后者高于128MiB任务目标。

根因：UNKNOWN；当前回执没有启动时RSS/VmHWM或父监测器连续/抽样树RSS，不能从RLIMIT_AS或ru_maxrss单独推定真实本次分配、历史峰来源或OOM。

处置：保留原脚本/JSON与异常数字，不覆盖、不继续读raw；结构计数作为范围受限的诊断，不能签RSS资格。下次独立资源核查应先在零数据tiny process记录当前/proc VmRSS/VmHWM与rusage并由独立父监测树RSS，不能拿旧数值刷新。

验证：第二次诊断字节/记录上限和exit可引用，RSS目标未验证通过；不是已证实OOM、PT事故或因果修复。

复用规则：地址空间限制与RSS/rusage是不同量；采样树RSS、单进程高水位及继承/exec历史须分清。保留异常、用独立观测验证，不以资源阈值配置代替实测。


## P075 报告fixture为共用父目录重复mkdir导致测试失败

现象：parallel-report-v1实际18passed/1failed，历史pack fixture第二次为同一个report/metrics父目录mkdir(exist_ok=False)抛FileExistsError，未进入真实export。

根因：两个不同输出文件共享父目录，fixture把文件互斥创建错误地施加到可复用父目录。

处置：仅父目录mkdir允许exist_ok，原receipt/source/文件写入不覆盖合同不变。v1日志保留；v2实际19项通过且真实metadata export child0。后追加最新报告链接检查，当前source另排v3按原guard执行。

验证：v2 actual19/realexport0仅覆盖当时source；v3新链接/source尚待，未把旧19直接刷新为当前资格。SFT/RL418与raw资产不受此fixture影响。

复用规则：可复用目录与不可覆盖产物是不同合同；fixture按实际目录布局构造，运行失败前未生成的产物不要声称已验证。


## P076 动态报告链接变量定义在调用者而非渲染函数

现象：parallel-report-v3实际17passed/2failed；write_docs引用posttrain_report却只在export局部定义，NameError；publication-v1看见FAIL主动停止，未进入全391、stage/commit/push。

根因：新增动态报告路径时遗漏write_docs函数边界，Python局部变量不跨函数可见；compile不能捕获此运行时名称错误。

处置：将两行动态路径选择移到write_docs自身作用域，保留最新链接反例；启动新v4资格，原v3与publication-v1实际失败/source/log不覆盖。

验证：v4尚待当前19项及真实export；SFT/RL当前418与原v31资产资格未改。

复用规则：模板渲染依赖应在渲染函数内解析或显式参数传递；新增变量沿真实调用链执行，编译通过不是运行时合同。发布必须被当前测试失败拦截。


P075实际复核：v4当前source19项报告/发布维护控制与真实metadata export均child0；最新日期报告链接反例已包含其中，不与418或其他资格相加。原v1失败保留。

## P077 显式force-stage归档后普通维护add仍被ignored目录阻断

现象：publication-v2已通过当前report19/core418/phase7 source和完整391保护检查，维护命令在普通git add遇到.gitignore:58 report/history/，actual1，未运行staged audit/commit/push。此前单独git add -f成功不保证后续普通add支持同一路径。

根因：归档放入明确忽略目录，流程假设先force-stage便可被后续普通add重新遍历；最终发布链未覆盖该目录合同。

处置：将未改变字节的归档git mv到report/operations_archive/并更新链接，正常git add已actual0；不修改忽略规则或为全仓库启用force。新publisher-v3只重验/复用已完成的公共receipt拷贝，不覆写旧失败记录，重新全391与staged审计。

验证：归档路径正常add已验证；publication-v2保留actual1/子日志，v3远端仍待实际成功。未改活跃PT来源、配置或资产。

复用规则：发布路径需按最终维护命令真实执行验证。force-stage局部成功不能证明完整链路；证据归档放入正常跟踪目录，保留字节，已完成拷贝用SHA重验而非重复写入。


## P078 规范化metadata迁移后fixture仍访问旧顶层字段

现象：data-v32 small实际43pass/1fail/14subtests，test_preserves_source_history_order在record[source_turn_map]抛KeyError；未进入完整core和任何新大文件转换。

根因：UltraIF已按统一canonical envelope把turn map放metadata，fixture三处断言仍沿用旧非规范顶层；生产adapter符合新契约。

处置：只改三处测试读取metadata.source_turn_map，不向生产记录添加重复顶层字段，也不弱化角色/顺序/哈希断言。保留v32实际1/日志/source，准备全新v33目录重验。依赖native collector-v5在无core时实际1退出，无新实验/产物。

验证：修后仅compile，等待v33实际44 small与完整SFT/RL；新原始资产尚未转成当前source合格集。

复用规则：更改规范字段时同步正反例和调用者；编译不能验证dict字段布局。小型真实fixture先于大数据转换，失败应归fixture合同而非凭空归因原始数据坏行。


## P079 fixture把配置控制布尔值当native记录遍历

现象：report-v5实际20pass/3fail，fixture初始化对native_current所有values赋pytest_basetemp，遇到must_reference_current_core_receipt布尔值TypeError；尚未执行对应bundle验证路径。

根因：配置对象混有具名sft/rl lane和控制flag，fixture误当同型record映射。生产validator已显式只读取sft/rl。

处置：fixture显式遍历两个已声明lane；不以类型过滤跳过坏lane、不放松生产源绑定。保留v5实际1/日志，准备report-v6实际重跑；新增真实fixture export/不可覆盖及generated_at最新索引检查仍纳入当前测试。

验证：修后仅compile；不能从20项部分通过签当前报告资格，也不把fixture setup失败算成新真实数据质量结论。

复用规则：配置的控制元数据和记录集合要区分；遍历显式契约键，不能把.values默认当同型集合。报告回执按实际发现与运行数量，不从compile或部分pass推整套成功。


## P080 全树源码pin被误当成RL控制的实际依赖闭包

现象：v33 small44/14subtests、完整SFT/RL431/17subtests85.49s真实通过，后续复用检查因旧driver21回执包含变化的ToolACE module/test两SHA而停止；parentactual1、未进入转换。freshnative-v5已从真实通过子进程提取actual0。

根因：旧driver21回执使用整个集成树pin，而其实际只依赖RL/model/helper。四份真实RL在线/故障/zero-infra/prefill回执自己的source pins全部未变；只有driver-v2的过宽集合不匹配。不能假装旧driver-v2覆盖当前源码，也不能因此废弃已通过且当前源码仍完全匹配的431。

处置：保留v33整体FAIL与core431原时间/源码/日志；v34只重跑21 driver控制，用四份已核RL/model依赖加unit自身42项精确子集，并继续数据转换。单独workflow pins绑定新恢复代码，model source pins保持原core33；composite逐stage绑定原v33与新sealed execution，失败parent不改PASS。

验证：431/17、44/14与fresh双rank native为实际已通过；driver重跑/数据转换/composite/新报告均待实际结果。未重新运行或刷新原SIGKILL/Rust/CPU耗时。

复用规则：源码覆盖与运行证据按组件记录，区分模型/算法依赖和控制器workflow代码；依赖过宽应通过新精确资格修复，不能删旧失败或放宽hash。复用已通过子阶段必须核源码、真实exit/log/artifact并保留父失败及原测量日期。



P080实际复核：v34 fresh窄依赖driver21真实通过，ToolACE v2完整11,300条review通过；随后UltraIF行级角色异常导致parent actual1（P081）。只关闭driver依赖问题，不称composite或报告export成功，保留四原RL测量日期。

## P081 前缀schema抽样未覆盖UltraIF连续user历史，完整转换中止

现象：v34 UltraIF v1转换actualchild1，E_HISTORY_ROLE_ORDER；v1.partial保留65357205bytes，最后完成source_row8104，未生成sealed输出或receipt。ToolACE v2与driver21各自已actual0，不把parent标PASS。

根因：早期100条schema抽样为human/gpt交替，不代表全资产。只读定位raw source_row8105历史from=[human,human]，offset37313371、1086bytes、SHA8a8e0ae0c923eb9a7982d7db39f3a62824fc3b9550c8bbcd843f9f578bbf1e1e；target-only复现同错误，相邻8104/8106为human,gpt。不得重排/补造上下文。

处置：保留v34实际失败、partial与source。候选v2将明确枚举的row schema异常写独立无正文quarantine ledger，合法交替样本保持review；资产SHA/IO/编码/JSON损坏及未知程序异常仍failfast。不改全局canonical validator或现有V5。实现与新source资格待后续实际结果。

验证：只读诊断exit0，guard前后准入；raw总读取37317476bytes，未全资产重hash，source/partial stat前后一致。worker current采样peak20357120bytes，procHWM与rusage24444928bytes；128MiB目标通过，采样非连续峰值。候选修复未运行、无全量行数或训练准入结论。

复用规则：schema前缀探测是候选接口证据，完整流式统计才提供资产覆盖；将可定位的行级模式异常与资产/程序故障区分，隔离账本保留原序号/偏移/字节/哈希及计数守恒。隔离不是语义修复或训练release。


## P082 新增失败回执日期守卫后fixture未构造真实updated_at字段

现象：report-v7 actual1/23passed2failed，均在读取fixture v33 failedcontroller日期时被拒；真实数据export未启动。

根因：生产validator显式要求保留failedcontroller原updated_at，真实v33有该字段；composition fixture未提供。不能放松生产日期校验以通过测试。

处置：只补fixture的失败时间，增加重新绑定hash后仍缺日期必须拒绝的负例；保留v7实际失败，report-v8另目录当前source实际重验。

验证：当前仅源码编译通过，等待v8实际终态；无模型或数据源码变化，不刷新431资格或GPU结论。

复用规则：增强来源/日期验证时正例应构造真实合同；负例重新绑定hash以独立覆盖语义守卫，避免只因更早hash检查失败而误以为目标分支受测。


P082实际复核：report-v8当前26项报告/发布维护控制actualchild0、outer0已取回，缺日期负例通过。真实新增数据bundle export仍待完整当前组件。


## P083 fake-reader测试修改全局os.fstat和Path.stat，污染pytest捕获器

现象：v35 small child1/outer1；日志31个进度点后pytest capture teardown在os.fstat(fd6)命中fixture只允许fd991的断言，无有效pytest pass summary。完整suite、native新提取、driver与数据转换均未运行。

根因：adapter.os与解释器其他模块共享同一os module对象，monkeypatch adapter.os.fstat影响pytest自己的捕获描述符；同样不能通过修改共享Path.stat隔离目标path。mock目标名称不是替换共享module成员。

处置：保留v35真实exit/log/marker；只修fixture为module-local adapter.os独立namespace及adapter.Path fake factory，保留精确读取预算/身份检查断言。不改生产hash守卫，不禁用pytest capture规避。新v36目录重新small/full current资格。

验证：原guard准入；v35实际exit1且无当前core/data产物，不把31dots当31passed。修复仍待实际测试；未碰PT或GPU。

复用规则：patch共享标准库对象会污染测试框架与其他调用者；在被测module的名称绑定层注入局部proxy，保持外部os/pathlib真实接口。运行时框架崩溃也须保留真实终态，不从进度点推通过数量。


P083实际复核：v36 small与完整451/7 CPU suite实际通过，pytest capture不再被fixture污染；随后独立输出预算失败保留parentactual1，不改变本fixture修复已通过的范围。


## P084 metadata按记录扩张使固定source倍数低估序列化输出预算

现象：v36 core451/native/driver/ToolACE均实际通过，UltraIF v2在1074437206B review预算处E_REVIEW_BYTE_CAP退出；保留1074436812B review.partial和5698B quarantine.partial，无成功数据receipt。

根因：预算按2×source+64MiB估计，没有充分计入181147条记录的共同metadata/turn-map开销。完整只读dryrun实测review1083397819B，比原上限多8960613B；不是OOM、坏JSON、训练不稳定或原始文件身份变化。

处置：guard原raw17GiB/effective32GiB与128MiB任务RSS下dryrun完整503664171B，不写样本；实测181147=181138review+9quarantine。仅输出预算改1.25GiB，新attempt-v37目录写一次，必须实际bytes/SHA精确等于dryrun，不覆盖原partials。

验证：dryrun child/outer0、source SHA与前后stat不变；current RSS采样/worker VmHWM/rusage各约20.59MB分别报告。v37七stage/outer0，full451/7/94.96s，实际review1083397819B SHA106b66b3640f7bb1c63f740c8553c894893719e7406d57581d5bd7bf4f2156d8；quarantine9/5698B SHA848d67def01489b4321a93e4dee1fff718eda72b11d0d28a70658ecf8b8b3194。

复用规则：JSONL/metadata预算同时取决于source bytes、row count、字段/turn-map固定开销与转义；预先做同serializer精确流式计量并锁定输出SHA，写入另受物理容量上限保护。增预算不放松坏行/资产/IO门禁，也不等同数据质量通过。


## P085 诊断controller局部赋值遮蔽同名source_pins函数

现象：首次dryrun controller在source_pins = source_pins()抛UnboundLocalError，未到guard/worker、未读raw、无status/log成功产物。

根因：函数内赋值使source_pins被解释成局部变量，右侧调用在绑定前发生；语法编译不能发现。

处置：原失败版本/plan在事后按记录SHA复原并存档，startup-failure receipt说明reconstructed原始SHA匹配；新v37_1文件/目录改变量名，真实guard/worker执行。不能把失败计为数据读取或吞吐测量。

验证：v37_1 actualchild/outer0、完整503664171B dryrun及before/after source stat验证通过；首次失败单独保留而不overwrite为PASS。

复用规则：控制器函数名、局部状态映射与序列化字段使用不同名字；编译、函数启动和真实worker执行分别验证。事后恢复源码要明确reconstruction及原记录SHA，不能冒充事前快照。


## P086 helper fixture存在stage但实际报告manifest漏必需stage引用

现象：report-v10 current32 unit通过，但real v37 export实际1，在toolace_recheck[stage] KeyError；无成功report输出，发布被拦。

根因：ToolACE helper fixture提供stage，真实v36/v37 manifest遗漏；tiny build/export fixture使用research stub，只证明拼接与dispatcher，没有覆盖真实各producer子合同。

处置：仅补两个manifest toolace_recheck.stage=TOOLACE_V2_EXISTING_REVIEW_RECHECK；不改变真实component验证、日志或数据source。保留v10实际32/realexport1与parentFAIL，新v11重新运行。

验证：report-v11 current32/real v37export均actualchild0、outer0已取回，成功输出新v37 metrics/markdown；无新GPU/能力资格。

复用规则：部分stub端到端测试须准确标注覆盖范围；实际run receipt+manifest的metadata集成export是发布门禁。配置漏键不要用默认猜测跳过来源验证，保留失败并补足唯一配置。


P082后续：v9四项fixture合同不符actual28/4保留；修正真实producer日期/读写计数、候选root-relative路径与raw source布局后，v11当前32项及真实v37 export actual0。测试fixture通过不能替代真实source与receipt集成。


## P087 重复使用半天PT报告发布器处理独立后训练提交被业务门禁拒绝

现象：publisher-v4完整391实际通过；调用maintain_pretrain_repository在stage/audit/commit/push之前被already published review has new changes拒绝，outer1。

根因：maintain_pretrain_repository主流程限定每次新的半天PT观测只发布一次；当前PT观测已于08时发布。后训练代码/数据的新提交不等于新PT观测，不应伪造review或移除published_reviews绕过。

处置：保留v4实际失败与391结果、保持原半天发布器业务门禁不变；独立后训练发布器核当前451/32与真实v37输出/source、重新完整391、同一staged size/secret/boundary/link审计，再核账号/分支/远端旧SHA后正常commit/push/remote verify。不新增PT/GPU轮询。

验证：v4 protected391 child0、publication child1且未提交；专门后训练发布链仍待实际结果。

复用规则：复用通用校验而不跨业务语义绕过幂等门禁；后训练发布绑定自己的实验与数据证明，保留已发布PT观测身份。共享账户/路径/保护审计可复用，发布事件类型与真实来源必须明确。


P087实际复核：专门posttrain publisher-v5 fresh391、staged审计、账号/旧远端SHA守卫、正常commit/push/remote核验全部actual0，远端9cff18b4d02b2df940f63157374f058751f3a033；原PT published_reviews不变。原v4拒绝保留，未放宽半天门禁。


## P088 官方评测静态提取假设与缺失第三轮字段未被前置覆盖

现象：v1 registry仅接受literal key而拒绝官方字符串前缀组合；v2随后在缺失第三轮prompt处失败，无模型或grader执行。

根因：静态结构与可选字段形状被误当成固定合同；56个第三轮缺失是原资产可观测availability，不能静默改变共同评测分母。

处置：保留v1/v2失败；安全AST仅组合常量字符串、不eval；v3按显式turn availability完整盘点4501行，4445完整三轮。

验证：v3实际0、Chinese454三轮均完整；kwargs/language grader静态审计另行进行，未宣称grader或模型通过。

复用规则：先在小型合成fixture覆盖实际AST与可选列，再读全资产；缺轮是预注册availability，不能当模型失败或成功。


## P089 抽样助手分层数量错误、长上下文截断及过强结论

现象：首次helper按每源12条而非每源6条选择，完整读完两源后失败；v2的12条投影有11条被截断，且history桶聚合重复累加；旧v2审稿对两条问题表述过强。

根因：样本选择、完整上下文与聚合计数未分开验证；缺offset导致不能直接seek补齐。

处置：原失败保留，v3将截断判断降为suspected；唯一获准UltraIF完整流建立持久offset索引，再核两条完整context与lineSHA，得到数学/代码静态确证。history错误计数弃用不重标。

验证：v4 actual0，index1449112B/181139 offsets；两条6821B未截断，累计probe输入3367758823B；仅选定反例不能估计全池错误率，rusage/procHWM矛盾保留。

复用规则：先输出稳定ordinal/offset/lineSHA及truncation标志；完整上下文前只报告疑点，私有样本不发布，不能把2个定向case当总体错误率。


## P090 shadow index INSERT字段与placeholder数量不符

现象：v1三项合成测试在15列/16placeholder错误处失败，尚未读候选资产。

根因：新增SQL schema与INSERT语句未保持同一字段数。

处置：保留v1原错误；新v1.1修正placeholder并先通过3项合成控制，再完整流处理新两源。

验证：v1.1实际0，192438行/1142180502B，38exact duplicate groups/52excess rows；family变体全部保留，非split或train release。

复用规则：SQLite schema和insert先用最小实际数据库验证；identity/family用途分离，不能按first-user family只留一个winner。


## P091 诊断候选保存所有zero-variance rollout payload有界内存设计不足

现象：pre-apply v1候选为统计raw/accepted保留全部rollout对象，内存随replacement×group×length增长；未发生真实OOM，也未作为生产修复发布。

根因：只关注统计正确性，未把被拒绝组token/logprob生命周期纳入空间上界。

处置：改为逐组streaming scalar/短ID累计，立即释放payload；补重复partition、EOS/cap与弱引用释放控制，reward/eligibility/replacement/journal不变。

验证：v39实际targeted35、full456/7及四fresh CPU在线恢复/prefill实验0；CPU资格不替代GPU吞吐/async资格。

复用规则：诊断代码也必须计算空间复杂度；区别发现的设计风险和真实运行事故，raw可评分组分母与失败尝试总成本分别定义。


## P092 大payload测试fixture与结束条件矛盾触发正确生产守卫

现象：v38实际34pass/1fail：accepted response仅3tokens但标记unfinished，max_new_tokens4096，违反budget/EOS合同；full suite未运行。

根因：用于弱引用释放测试的accepted fixture忘记将短响应标为EOS。

处置：保留v38实际失败；只改fixture terminated=True，不削弱生产守卫或数值奖励，v39新attempt重新完整资格。

验证：v39 targeted35/full456/7、native/durable各4SIGKILL及zero-infra2SIGKILL、driver21均实际通过，计数不累加。

复用规则：内存/故障fixture仍须满足真实协议；正确拦截不能通过放宽生产验证修复。


## P093 review_only用途与显式隔离字段未独立进入packer拒绝条件

现象：静态可达：quality.decision被误改candidate后，review_only或隔离metadata样本可通过旧packer；当前实际ToolACE/UltraIF仍decision=review，没有证据表明已进入训练。

根因：旧判断只拒rl_前缀和非candidate，未严格使用canonical use enum或独立审核标记。

处置：精确允许sft/sft_math/sft_code/sft_bilingual，出现隔离审核键或reference-only=true即拒；不修改review数据、不补造release、不冒称sidecar registry已接通。

验证：v40 targeted19及full471/7、93.61s actual0；四种合法用途、十一种拒绝反例和双rank CPU原生控制实际通过。完整Trainer/FSDP2/NCCL和独立registry release接口仍OPEN。

复用规则：quality标签、用途、source隔离状态与独立blocker receipt须各自形成门禁；单字段promote不能等于质量发布。


## P094 组件报告helper猜测不存在的模块导致启动失败

现象：新v40 helper实际exit1 ModuleNotFoundError:posttrain_report_bundle；未进入guard/数据核验，无输出。

根因：复制既有方案时未先核正确import，py_compile只验证语法。

处置：保留失败源码SHA与actual1 metadata，新v40_1使用已存在tools.export_parallel_posttrain_progress.verify_source_pins，重新真实执行全部绑定。

验证：v40_1 exec7951 actual0，当前471 core/source/两stage/log/native9、原RL own pins、旧数据identity均通过；新component输出SHA可核，不称通用schema3重跑或正式release。

复用规则：小工具也先核模块真实路径；编译不等于import/真实producer合同通过，失败helper另attempt保留。


P088参数审计后续：独立profile两次因LANGUAGE_CODES AST猜测错误失败，且先读CSV后验代码结构。root实际确认MappingProxyType后，v3真实code-only预检→synthetic3→唯一额外CSV流实际通过，4501/32070参数兼容；累计CSV22,208,976B。中文response_language约束实际0，不能由code map缺zh推导已发生中文失败。size-only sentinel从规范source pins投影中分开，原回执不改写；runtime/模型资格仍OPEN。


## P095 原样测试源码快照因行尾空格被staged审计拦截

现象：publisher-v6完整391 child0，staged audit actual1定位multi_if_test_profile.py:30 trailing whitespace，尚未commit/push。

根因：原始已测helper源码有行尾空格；按字节复制到Git索引也继承该格式，触发正常diff --check。

处置：保留原私有已测源码与SHA不变，发布侧改为明确标记的lossless JSON source_utf8，编码还原字节与原SHA实际验证；移除仅本批新增的旧索引项，不放宽审计。新v7独立重新完整391/审计/正常push。

验证：lossless还原字节与原7fd8a70e...e69fa51精确相同；v7发布尚待实际终态。原v6失败及staged证据保留。

复用规则：源码取证字节与版本库格式要求分别建模；编码转换须显式声明、可还原并双绑payload/stored SHA，不能静默格式化已测源或放宽staged门禁。


### P018半日跟进 2026-12-09T12:46:12.833018+00:00

半日独立解读（2026-12-09T12:46:12.833018+00:00）：同c5bc attempt/sourceAF54，运行控制通过，质量继续ATTENTION。192520steps/807487406080labels（83.568821%），4K decay；native192500/cursor197120000/phase2 anneal。770份结构与完整控制回执、19254实际LR标量、六计数/164Adam/8rank RNG/source/cursor通过；不是新全浮点扫描。固定九域宏CE188k→190k→192k=2.214941025→2.212990522→2.210346937，对188k-0.207414%。对188k回退域%={"code": 0.08264169689453649, "multilingual": 0.15073445007074415, "web": 0.26399727852948196}，其余6域端点降低。对190k宏CE-0.119458%，不得混用参照。exp宏CE=9.118879523只是域PPL几何均值，非corpus PPL。64samples/domain仍无逐文档CI/新公开最终能力，P019 OPEN。P018根因UNKNOWN_OPEN，不能归因噪声/LR/anneal或声称因果修复。既有实际phase census只覆盖180k–188k，真实stable→anneal边界182691；本次不重扫/外推188k–192k实际域消费。train loss2.10143/grad0.2233/TPS48450每卡/MFU46.72%/CUDA峰67.46GiB；八卡100%、60–74C、ECC0，历史failcnt4/NVML额外3700MiB未增。90%duty预测总30.177326天、剩余6.079096天、ETA2026-12-15T14:39:40.683488+00:00，含尚未执行16K/64K，不保证验收完成。SFT真实TT方法体CPU补测另发现全局0targets仍改参/LR推进的边界，当前adapter已加每update正target守卫：真实方法canary-v6及新完整479/7 actual0，原失败不改PASS。CPU方法体使用手工属性/DDP no_sync＋显式SUM，不覆盖生产构造/FSDP2/NCCL/GPU。PT冻结执行源/数据/租约/环境未改；GPU后训练仍等待完整PT/context/capability/resource交接。下一完整PT/GPU复核2026-12-10T00:46:12.619001+00:00，此前不重新轮询；机器证据SHA 3ac41d34ba817c1e65523f9d2804d8f0f675fdb81998e3e61931ea497b682b79。

P095后续：v7实际391/staged audit/正常push与remote核验均0，c15766a；原已测source未改，发布lossless表示可还原。


## P096 实际TT方法体允许全空监督批次改变参数和学习率计数

现象：两rank真实SFT/TT CPU方法体反例：global denominator[0,0]、无异常、参数改变、scheduler0→1。规范packer阻止全padding更新，但runtime未独立防御。

根因：TT只用全局target数作loss分母；ChunkedLoss/finite-gradient guard没有等价保证存在监督目标，零梯度仍可能进入AdamW和scheduler。

处置：只在SFT adapter增加每update重置的正整数全局target guard，在首个真正forward/backward前检查TT已reduce的count，每update一次scalar同步；不改PT/TT安装或review数据。

验证：实际canary-v6 child/outer0，两个rank全空在body前拒绝且参数/LR不变；正常分母6/6、preclip差2.98e-8/参数差7.45e-9、clip1/Adam step1。新full479/7、96.36s actual0；GPU构造/FSDP2/性能仍未验收。

复用规则：结构层禁止全空仍需运行时独立监督数守卫；finite梯度不等于有效训练step，失败时还需核参数/optimizer/LR计数。


## P097 canary辅助函数把调度器类当作模块访问

现象：v2实际child1，SFTLRSchedulersContainer没有SFTLRSchedulersContainer属性，真正train_step尚未调用。

根因：辅助参数lr_module实际传入class，却以module.Class方式访问。

处置：保留v2源码/log/exit；v3改用实际class.Config，后续DDP/空目标失败另外记录。

验证：该构造问题不再出现；最终v6实际方法体与当前full479通过，未把v2原失败改为PASS。

复用规则：检查辅助函数实际参数身份和真实constructor，不用语法编译替代实例化。


## P098 DDP同步模式不兼容chunked loss共享head的重入backward

现象：v3实际child1，core.lm_head.weight Expected to mark a variable ready only once；源于CPU DDP harness，不是已证明的生产FSDP故障。

根因：lm_head在DDP forward外由真实ChunkedLossWrapper多段使用，直接每micro backward的DDP ready hook不能按普通单图假设处理。

处置：改用既有CPU qualifier已采用的no_sync本地累计，真正TT clip前显式SUM再委托实际clip；真实loss/optimizer/step不仿写。单独标明manual collective，不假称FSDP。

验证：v6两个rank正常数值对serial通过、空目标由SFT guard早拒；真实FSDP2/NCCL/GPU仍独立gate。

复用规则：CPU替代分布式后端须声明改变的通信语义；tied参数/forward外head/reentrant loss与累积需要真实梯度对拍，不能只关报错。


## P099 过宽attempt替换将历史baseline v40误改为v50

现象：v5 wrapper在启动child前FileNotFoundError posttrain-cpu-tests-20261209-v50.json，未跑模型实验。

根因：全局替换20261209-v4为v5也命中了v40前缀。

处置：保留v5原source/marker；新v5_1精确修baseline path，后续wrapper按完整literal更新目录并校验baseline存在。

验证：v5_1实际启动并记录两rank全空更新反例；修复后v6及full479 actual0。v5无child不宣称一次模型测量。

复用规则：attempt身份使用结构化字段或完整literal替换，不能以短前缀替换控制路径；资格baseline/输出tag独立核验。


## P100 多轮评测的响应、评分和内存run身份绑定不完整

现象：候选审核发现评分未严格回绑定确切响应、生成与评分摘要混用，以及调用方可修改store binding后重封身份；均为候选接口边界，未发布能力分数。

根因：可重算哈希不能替代不可变拥有副本；响应、turn record与grader payload有不同的证明对象。

处置：分离generation record与score seal，评分绑定normalized response SHA；store与PreparedRun拥有canonical副本并递归冻结，验证manifest/roster/seed/endpoint。

验证：当前仓库源码03bf0417…a2e3，实际16/16合成控制exit0；旧7/11/12/14与本次重叠不相加。真实renderer/tokenizer/grader/模型与多进程故障资格仍OPEN。

复用规则：凡跨阶段交换结果，分别绑定输入、实际响应、执行者与评分身份；自洽重封不代表与原始run一致。



## P101 逐case全量验证manifest造成二次复杂度

现象：原generic run_case每次验证完整manifest；对4501个case重复时校验工作随总case数平方增长。

根因：把完整run的身份验证放入每条case路径，未区分一次初始化与局部输入检查。

处置：保留generic严格验证入口，增加一次拥有并冻结manifest/binding的PreparedRun，逐case检查局部shape/hash/seed；两入口记录和评分要求一致。

验证：当前源码合成profile：prepare0.262259s、实际4501局部检查总0.022007s；full-validation8次中位0.168700s，N倍759.32s仅外推。没有模型/真实数据/生成/评分/逐条文件写入。

复用规则：优化验证路径时必须保持身份和mutation拒绝语义；用完整规模metadata测量，区分实测与外推、元数据与模型吞吐。



## P102 SOCKS可选依赖缺失被误当成数据访问问题的风险

现象：HFHub metadata helper因httpx SOCKS路径缺socksio在发请求前ImportError；该失败不是401或403。另一个xLAM实际HEAD才返回403。

根因：代理配置触发未安装的可选客户端依赖，网络请求尚未发生。

处置：不改活跃环境，改用stdlib HTTPS；重定向到不同origin时移除Authorization，不记录token或签名URL。固定revision/LFS SHA后只下载一次目标资产。

验证：最终下载器5项离线fixtures与实际127761256B资产下载均exit0，源SHA与LFS相等。xLAM条件需用户本人处理，未伪称可访问。

复用规则：区分本地依赖异常、传输失败与HTTP授权拒绝；认证只给原origin，signed URL与凭据不进日志。



## P103 读取atime变化使整份stat相等判断误报

现象：64-byte prefix probe的whole-stat equality为false；源content相关身份字段均与下载记录一致。

根因：把读操作可能更新的atime与dev/inode/size/mtime/ctime等content身份字段混为一谈。

处置：保留原false，追加明确字段对账；完整后续结构流独立核源bytes/SHA和前后稳定stat，未为修解释额外重读payload。

验证：followup的dev/inode/size/mtime/ctime/mode/nlink匹配；完整127761256B结构流源SHA匹配，已知含prefix累计127761320B。

复用规则：明确定义输入身份字段并保存原判定；不要把读引起的atime改变宣称内容损坏，也不静默重写失败回执。



## P104 有限协议事件预留算错及通过后源码变化导致资格失效

现象：研究状态机v3实际15通过1失败，事件ticket重复预留；v3.1实际17通过后又改_emit顺序，旧PASS不再覆盖当时新源码。

根因：状态迁移与拒绝路径未统一核算有限事件预算；源码身份冻结不完整。

处置：将预留检查置于状态变化前，新增边界及拒绝前后状态相等控制；v3.2另冻结source/test/runner/plan。v3.1旧字节为事后反向重建且与原记录SHA匹配，明确不称预运行快照。

验证：最终19/19、actual exit0，128MiBAS/CPU60s；仅标准库串行内存模型，不是并发、持久化、GPU KV/权重回滚或async吞吐。

复用规则：拒绝路径也必须先预留全部有限资源；测试后改源码即失去原资格，保留真实失败与快照时间，不事后伪造。



## P105 ToolACE标准JSONDecoder接受重复键与非有限数

现象：适配器静态复核确认default JSONDecoder没有duplicate-key/nonfinite拒绝；这不证明冻结真实raw存在这些值。

根因：JSONDecoder默认覆盖重复键，并接受NaN/Infinity；浮点1e999还可能溢出为inf，parse_constant本身覆盖不全。

处置：真实新源profile使用严格钩子；ToolACE最小strict parser补丁在隔离目录准备，需独立fixture与另批实际原源兼容证明，不修改旧v2回执。

验证：APIGen完整结构扫描严格拒绝相关形态，6项offline fixtures已实际通过；ToolACE修复尚不能凭编译宣布PASS，原11300review继续隔离。

复用规则：资产完整性与行级review分层：重复键/非有限数须fail-fast，不能被ValueError适配兜底吞掉；常量与浮点溢出分别覆盖。



P105后续：当前strict parser及精确行SHA修复已纳入真实full484/14；完整11300源流通过严格解析与源SHA/stat核对。旧review身份与语义门禁另行处理。


## P106 JSON跨块压缩后行起点未同步导致来源哈希截短

现象：精确字节反例实际14通过1失败；旧生产解析器跨chunk后部分source row SHA不等于原始完整JSON对象字节SHA。真实源一次对拍量化565/11300条。

根因：fill压缩buffer并将pos归零，却保留旧start；解析值正确但buffer[start:end]已截掉行首。

处置：压缩后同步start=pos；保留旧生产49150源码和原失败，新16项候选控制再纳入主仓库，全套484/14通过；独立byte framer与旧/新解析器共用唯一37MB源流。

验证：11300行、新row SHA mismatch0、parsed canonical差异0，源bytes/SHA/stat通过。CLI child实际0；controller报告0且退出，工具outer字段未保留，不补造outer0。旧review及shadow ID待重建，未进入训练。

复用规则：解析内容正确不证明来源字节定位正确。对跨块/后续行/UTF8独立核exact bytes，来源身份改变时重建派生IDs及索引，不能重标旧产物。



## P107 辅助审计接口仅编译通过仍遗漏真实调用契约

现象：APIGen v3 fixtures因引用未导出strict hook实际8 errors；ToolACE审计publisher候选加载publish却调用未定义publish_partial_once（root静态拦截）；v43汇总helper把log_path猜为log实际KeyError。

根因：辅助脚本混用了模块导出、局部callable和不同controller字段schema；py_compile不解析这些运行时契约。

处置：fixture显式导入真实hooks；publisher使用实际加载callable并增加真实temp发布/失败partial/CLI fixture；汇总新v43_1按实际log_path消费，保留原失败源码和metadata。

验证：APIGen新6fixtures及唯一完整5000源流actual0；审计器11fixtures及37MB child0；v43_1来源绑定导出实际0。原8errors/汇总actual1保留，静态拦截不伪称一次raw失败。

复用规则：用最小真实IO与CLI反例验证辅助入口，再读大资产；启动/执行/终态回执各有schema，不凭名字猜字段。



## P108 上下文预算与传递链失败不能升级为样本语义审核

现象：四条指定样本首轮因pretty JSON预算超限未展示；次轮compact实际82840B且完整，但functions.exec中TextEncoder不存在，stdout未送到模型；没有store可恢复。另raw审计工具outer exit_code被wrapper丢弃。

根因：预算计算与实际输出序列化不同；V8 isolate被误当作有TextEncoder的环境；只转发stdout丢失独立退出码字段。

处置：预算改为与实际发出的同一UTF8字节、两项合成控制；保留两次无文本receipt和累计176328B定向读，均标UNREVIEWED，不用局部内容或源SHA推断语义；未保留outer字段明确unknown。

验证：第二轮worker输出完整计数与SHA通过但语义审阅0/4。总已知APIGen payload255698904B含原prefix；没有再次读取来掩盖传递失败。

复用规则：分别记录源读取、解析、完整传递、模型审阅和结论；每层成功不能代替下一层。使用工具实际支持的JS能力，独立保存exit_code，传递失败保留未知。



P107后续：xLAM首次offline fixture9PASS1ERROR，BytesIO没有fsync所需fileno，payload请求0；改真实临时fd后的10项通过。随后的唯一实际payload获取失败（来源文档13777B已核验），0Bpartial保留、observed_bytes未知；具体异常type被generic错误路径丢弃，未据此猜403/内存原因或宣布下载完成。见[实际失败回执](../../report/metrics/xlam_payload_acquisition_failure_20261209_v2.json)。

## 2026-12-09 原生 RL 与数据接线补充

P106 follow-up：ToolACE 新 11,300 行 review/index 已显式重建；565 个派生 ID 与来源 SHA 修正，其余投影差异 0。旧 combined DB 未改，review 不升级 release。

### P109 · HF child environment was missing the authorized token binding

A3 child with default HF_HOME received HTTP 401 although the authorized profile had a token; A4 explicitly bound HF_HOME and reached verified streaming/publication.

原因：The fresh child environment did not inherit the authorized HF_HOME binding. A2 did not preserve an exception type, so its cause remains unknown.

处理：Bind the authorized HF_HOME explicitly in the child, reject token environment overrides, and record only boolean token presence and non-secret environment identity.

实测范围：A3 实际 HTTP401；绑定 HF_HOME 后 A4 完整流校验但发布 ESTALE，失败保留。新 V3 离线恢复与独立 60,000 行 outer profile 均实际 outer/controller/child0，官方 SHA 一致。tools 全为 string；疑似 answers 仅键指纹推断；内层未解码、参数空统计不代表没有参数，整数 ID 也未参与字符串去重，语义及训练 release OPEN。

复用规则：A child process must receive the intended credential profile explicitly; never expose token contents in logs or repair by re-login.

证据：[v46 组件快照](../../report/metrics/posttrain_parallel_integration_20261209_v46.json)。状态：`AUTH_FAILURE_AND_PATH_CORRECTION; LATER_SOURCE_SHA_MATCH_REPORTED; SEMANTIC_REVIEW_OPEN`。

### P110 · ESTALE publication failure has unknown syscall and recovery cause

A4 returned errno 116/ESTALE during publish_payload with observed_bytes=null. Failure-time and later same-path/same-inode partial sizes differ: 93,323,264 versus 96,116,570 bytes.

原因：UNKNOWN. Existing publisher identity checks can themselves raise ESTALE; available receipt lacks a syscall/stage boundary sufficient to attribute cause.

处理：Preserve both failure-time and later observations. Do not add ESTALE to generic replace fallback or skip inode/size/time identity checks. Any recovery must verify a stable open file against the official size/SHA and publish to a new destination without rewriting old evidence.

实测范围：Separate candidate had 8 fault-injection fixtures and one 29-byte same-filesystem publication pass; these do not recover the 96MB asset or explain A4. Later V3 recovery verified a stable source and official SHA, but does not retroactively change A4. A later full xLAM profile reportedly matched the official source SHA, but that does not attribute the earlier ESTALE or explain the changed partial size. Its parse profile remains structurally incomplete: outer tool/answer values are strings, IDs are integers, and empty arguments remain pending a second decode. Actual V3 recovery and independent outer profile receipts are now published with explicit SHA locators. Neither establishes the cause of the earlier ESTALE. The candidate answers field label is an inference from its key fingerprint.

复用规则：Treat ESTALE as an observation, not a diagnosis. Keep source identity checks and preserve failed partials until an independently verified recovery is complete.

证据：[v46 组件快照](../../report/metrics/posttrain_parallel_integration_20261209_v46.json)。状态：`ACTUAL_A4_FAILURE_CAUSE_UNKNOWN; SEPARATE_RECOVERY_VERIFIED`。

### P111 · Python dotted import resolved a package attribute instead of the module

A real isolated worker failed before model construction when a dotted import bound package-exported fully_shard function rather than its same-name module. Static syntax/lint did not detect it.

原因：Python package attribute resolution made the imported name a function, so later module identity inspection failed. A separate Protocol import-origin defect was also caught in source review; it was not itself an actual model failure.

处理：Use importlib.import_module for module identity checks and assert the imported module __file__ matches its pinned source. Import Protocol from typing.

实测范围：The failed attempt is preserved; subsequent V4.3 CPU DDP runtime canary passed its scoped import/update checks. This is candidate harness/runtime evidence, not a production pretrain defect.

复用规则：Compilation and pyflakes do not establish import identity. Exercise exact import resolution in the runtime interpreter before constructing a model.

证据：[v46 组件快照](../../report/metrics/posttrain_parallel_integration_20261209_v46.json)。状态：`ACTUAL_CANDIDATE_IMPORT_FAILURE_PRESERVED; FOLLOWUP_CPU_SCOPE_PASS`。

### P112 · Launcher timeout cleanup left a synthetic child process alive

A cleanup harness let subprocess.TimeoutExpired escape its intended handler and exited while a synthetic child remained in its own session.

原因：The supervisor did not complete group/PID cleanup after launcher timeout. Launcher exit was treated as sufficient cleanup evidence.

处理：Catch and preserve the original timeout, inspect the owned process group even after launcher exit, and recover only using recorded PID/start ticks/group identity; never broad-kill unrelated processes.

实测范围：Corrected synthetic cleanup fixture passed. This was a harness child, not a training worker or model failure.

复用规则：A closed launcher is not proof that all rank descendants exited. Record and verify every owned child and process group before marking a run terminal.

证据：[v46 组件快照](../../report/metrics/posttrain_parallel_integration_20261209_v46.json)。状态：`SYNTHETIC_SUPERVISOR_FAILURE_THEN_FIXTURE_PASS; NO_MODEL_FAILURE`。

### P113 · TorchTitan optimizer state snapshot materializes virtual Adam state

GuardedOptimizers/OptimizersContainer.state_dict calls init_optim_state and can materialize inner Adam state with a zero-learning-rate virtual step; its counter is not reset. Container state is FQN-flat, not ordinary optimizer param_groups.

原因：The wrapper state_dict is not a passive snapshot: initialization has optimizer side effects, and its serialization format differs from raw torch optimizer state.

处理：Before the first real update, compare pure inner optimizer state_dict snapshots. Treat container snapshots as potentially mutating; validate FQN state format and track Adam step against scheduler epoch.

实测范围：V4.3 CPU DDP fence baseline and after-state both showed Adam step 1 and scheduler epoch 0 with unchanged state. V5.2 clock controls passed virtual step, NaN, fractional/missing state, and positive-update alignment cases. CPU scope only.

复用规则：Do not infer “no optimizer update” from a nonempty optimizer state or take a supposedly pure snapshot through a wrapper that initializes optimizer state.

证据：[v46 组件快照](../../report/metrics/posttrain_parallel_integration_20261209_v46.json)。状态：`ACTUAL_CPU_WRAPPER_SIDE_EFFECT_AND_CLOCK_CONTROLS; GPU/FSDP_SCOPE_OPEN`。

### P114 · Rank-local action totals cannot be durably stored as same-name DCP scalars

Two ranks had unequal valid action counts (14 and 4). Torch DCP default planning deduplicates same-name non-tensor write items, so a local Python scalar is not a reliable per-rank durable counter.

原因：The state representation asked DCP to persist rank-local values under the same key even though the default planner selects a single same-name scalar item.

处理：Persist a replicated global action-token count, incremented from the globally reduced update result; validate schema/source identity on load. Keep per-rank counts ephemeral metrics only.

实测范围：Joint V5 method-only CPU/Gloo canary observed [14,4], global total 18, and scalar-only DCP restored 18 on both ranks (3 files, 8,908 bytes). This does not qualify full model/optimizer DCP or TT CheckpointManager.

复用规则：For distributed resume, store replicated global counters or rank-specific keys; test unequal rank values through the real DCP planner.

证据：[v46 组件快照](../../report/metrics/posttrain_parallel_integration_20261209_v46.json)。状态：`ACTUAL_SCALAR_DCP_METHOD_PASS; FULL_CHECKPOINT_SCOPE_OPEN`。

### P115 · CPU adapter fixture lifetime caused an incomplete method canary attempt

V4 attempt V1 reached positive-update and scalar-DCP sections, then a global-zero case accidentally restored the production from_trainer factory and was rejected because its model part was DDP-wrapped.

原因：The harness adapter fixture was restored before all train_step cases completed. The production type gate correctly rejected an unsupported model-part type.

处理：Install and restore the CPU adapter factory around the entire fixture sequence using one outer try/finally. Keep the production binding and type checks intact.

实测范围：V4 V1 remains failed/incomplete. V4.1 and joint V5 passed method-only CPU DDP tests. These use actual train_step body with manually injected attributes and a CPU adapter fixture; they do not qualify Trainer construction, FSDP, or production from_trainer.

复用规则：When a fixture temporarily substitutes a factory, its lifetime must cover every path in the transaction and restore reliably even on failure. Do not relax production type gates to accommodate a harness mistake.

证据：[v46 组件快照](../../report/metrics/posttrain_parallel_integration_20261209_v46.json)。状态：`V4_FAILURE_PRESERVED; V4_1_AND_JOINT_V5_METHOD_SCOPE_PASS`。

### P116 · Malformed numerical fixtures failed before exercising model behavior

A NaN equality assertion used torch.equal (which returns false for NaN), and another malformed-state fixture inserted a string sentinel then treated it as numeric steps.

原因：Fixture construction and comparison semantics were incorrect; these findings arose before model execution and must not be counted as model failures.

处理：Use bitwise float snapshots or explicit equal-NaN comparison. Validate fixture schema/types before arithmetic; preserve malformed cases as separate controls.

实测范围：V5.2 CPU runtime clock controls passed NaN, fractional, missing-state, and valid-clock cases. No claim is made about a production model failure from the earlier fixture defects.

复用规则：Preflight test data and comparison semantics before launching a costly model process. A malformed fixture is a harness defect unless the production path actually receives it.

证据：[v46 组件快照](../../report/metrics/posttrain_parallel_integration_20261209_v46.json)。状态：`FIXTURE_DEFECTS_CAUGHT_PRE_MODEL; FOLLOWUP_CLOCK_CONTROLS_PASS`。

### P117 · Qualification caller used the wrong interpreter and omitted metadata state

V44 targeted pytest used an interpreter without pytest and exited “No module named pytest”. A separate __new__ metadata preflight omitted .baseline and failed before model execution.

原因：The caller selected the data interpreter instead of the qualified cpu-tests interpreter, and a manually constructed controller lacked a required field. These are executor/caller errors, not model failures.

处理：Pin and record the intended interpreter and pytest version. Build metadata preflight objects with every required field or use the exact controller factory; classify pre-model failures separately.

实测范围：V44 failures remain preserved: one pytest caller used an interpreter without pytest and a separate metadata caller omitted .baseline before model execution. The later V46.1 terminal current CPU qualification completed with outer=0, all 7 stages=0, 489 tests/14 subtests, 86.21 seconds, and 214 source pins. This establishes the current qualification result, not retroactive success of the V44 callers; retain the V44 evidence.

复用规则：Qualification evidence must bind the actual interpreter, caller inputs, and terminal process status. A test command that cannot import pytest did not run the test.

证据：[v46 组件快照](../../report/metrics/posttrain_parallel_integration_20261209_v46.json)。状态：`V44_CALLER_FAILURES_PRESERVED; V46_1_CURRENT_CPU_QUALIFICATION_TERMINAL_PASS`。

### P118 · Patch applicability did not guarantee exact qualified source bytes

A frozen patch passed git apply --check but carried an older native_distributed_update body without phase_hook_present. A post-apply seven-module SHA gate failed before tests/model execution.

原因：Patch text had drifted from the exact qualified candidate source; syntactic applicability checked context, not source equivalence.

处理：Generate the patch from the exact pinned candidate bytes, apply to a clean base, then compare every resulting module SHA against the manifest before any qualification. Preserve stale patch and failure evidence.

实测范围：The stale V44 candidate patch and its pre-test seven-module SHA-gate failure remain preserved. The later V46.1 fresh current qualification completed all 7 stages with exit 0, 489 tests/14 subtests, and 214 source pins, including the exact runtime core SHA below. This is fresh current-source evidence; it does not relabel the stale patch as qualified or imply GPU release.

复用规则：Patch apply success is not qualification. Compare post-apply source bytes to the exact candidate manifest before starting tests or workers.

证据：[v46 组件快照](../../report/metrics/posttrain_parallel_integration_20261209_v46.json)。状态：`STALE_V44_PATCH_FAILURE_PRESERVED; V46_1_EXACT_SOURCE_FRESH_7_STAGE_PASS; GPU_RELEASE_OPEN`。

### P119 · PGID-only supervision missed setsid descendants in resource and cleanup coverage

V45 PGID-only RSS sampling and cleanup could miss setsid descendants. A standalone V46.1 fixture later demonstrated discovery/cleanup across reparenting and setsid. V46.1 full qualification then completed with descendant-aware owned-tree sampling; 153 discrete samples were taken, not continuous or stable 100ms sampling.

原因：The ownership/telemetry model followed a process group rather than the full descendant tree with PID incarnation identity. A descendant that starts a new session can leave that tracking domain.

处理：Track owned descendants recursively with PID incarnation checks, aggregate RSS across the owned tree, and verify cleanup even after descendants call setsid. Retain the bounded setsid/reparent fixture and its two ResourceWarnings. State monitoring claims with their actual sample count and cadence; do not claim continuous sampling.

实测范围：The V46.1 full current qualification terminal PASS had outer=0, all 7 stages=0, 489 tests/14 subtests in 86.21 seconds, 214 source pins, and no owned descendants after completion. Full owned-tree sampled RSS peak was 3,260,829,696 bytes; PGID-only sampled peak was 1,695,834,112 bytes across 153 samples. Sampling was discrete, not continuous or stable 100ms. The standalone fixture independently passed one test (outer/harness 0), 12 samples, peak 63,807,488 bytes, no owned descendants; it covered setsid/reparent discovery, stale PID incarnation rejection, and TERM/KILL cleanup. Its two ResourceWarnings from unclosed fixture pipes remain visible; they are not evidence of a production FD leak. No OOM or memory-limit exceedance was reported. This qualifies the tested CPU supervisor/controller scope, not continuous-time RSS guarantees.

复用规则：A process group is not a complete ownership tree. Track descendants by PID incarnation, exercise setsid/reparent behavior, and report actual sampling cadence/count. A successful discrete-sample run does not establish continuous-time peak RSS.

证据：[v46 组件快照](../../report/metrics/posttrain_parallel_integration_20261209_v46.json)。状态：`V46_1_FULL_CURRENT_CPU_QUALIFICATION_PASS; 153_DISCRETE_TREE_SAMPLES; NO_OOM_EVIDENCE; GPU_AND_CONTINUOUS_RSS_SCOPE_OPEN`。

P117 发布调用补充：首轮预检误用旧 source_pins 字段访问新 SFT receipt，实际 KeyError/outer1，尚未 stage/commit/push。按真实 postintegration_source_pins 和 full-suite SHA 修正新 attempt，原失败保留。

### P120 · One-pass source read exceeded the authorized diagnostic budget with incomplete outer status

An extra manual sha256sum command read 96,116,570 bytes from the xLAM source asset while preparing a bounded review. The addendum records the exact byte count and digest, but the outer command exit and process exit were not captured.

原因：The shell command included the large source path in a manual hash operation outside the authorized bounded read plan. The initiating command/outer status is UNKNOWN; do not infer a qualification PASS from the digest.

处理：Record the extra 96,116,570-byte source read in the byte ledger, preserve UNKNOWN outer/child exit fields, and do not repeat the read or attempt a compensating reread. Require explicit byte-budgeted source access for future review.

实测范围：The preserved addendum reports source_file_bytes_read_for_sha256=96,116,570 and a digest matching the expected official SHA. Start time and actual outer/child exit codes are UNKNOWN. No follow-up reread or cache operation is claimed.

复用规则：A matching digest is content evidence only; it does not establish authorization, process success, bounded execution, or qualification. Never repair an over-budget read by rereading.

证据：[posttrain_parallel_integration_20261209_v47.json](../../report/metrics/posttrain_parallel_integration_20261209_v47.json)、[POSTTRAIN_PREPARATION_STATUS_20261209_v47.md](../../report/POSTTRAIN_PREPARATION_STATUS_20261209_v47.md)、[xlam_unintended_read_20261209_v47.json](../../report/metrics/xlam_unintended_read_20261209_v47.json)。状态：`EXTRA_READ_RECORDED; OUTER_AND_CHILD_EXIT_UNKNOWN; NOT_A_QUALIFICATION`。

### P121 · A same-size six-byte content change was invisible to the recorded stat identity

A bounded synthetic diagnostic changed bytes from "before" to "change" while device, inode, size, mtime, ctime, mode, and link count remained identical.

原因：The tested stat-only comparison did not detect this intentional same-size rewrite. The mechanism behind unchanged observed stat fields, and any connection to the historical A4 discrepancy, remain UNKNOWN.

处理：Use the hash of bytes retained from the stable open file descriptor for content identity, with path/fd identity checks around use. Keep both historical A4 stat observations and UNKNOWN cause; do not attribute this diagnostic to a filesystem cache or retroactively rewrite A4.

实测范围：The synthetic diagnostic completed with outer/controller/child exit 0. Before bytes were 6265666f7265 ("before") and after bytes 6368616e6765 ("change"); all listed stat fields were equal. This establishes a visibility boundary for the diagnostic only, not the cause of the historical A4 discrepancy.

复用规则：Stat identity is useful for detecting many replacements but is not a content hash and cannot prove unchanged bytes after a same-size write. Report content evidence and stat evidence separately.

证据：[posttrain_parallel_integration_20261209_v47.json](../../report/metrics/posttrain_parallel_integration_20261209_v47.json)、[POSTTRAIN_PREPARATION_STATUS_20261209_v47.md](../../report/POSTTRAIN_PREPARATION_STATUS_20261209_v47.md)、[sft_release_stat_diagnostic_20261209_v47.json](../../report/metrics/sft_release_stat_diagnostic_20261209_v47.json)。状态：`SIX_BYTE_SYNTHETIC_DIAGNOSTIC_PASS; HISTORICAL_A4_CAUSE_UNKNOWN`。

### P122 · SFT gate progressed from fixture corrections to CPU loader and targeted v5 checks

The SFT v2 pure gate ran 14 fixtures: 12 passed and 2 failed because a regex expected the wrong frozen input identity/name and a same-size mutation fixture incorrectly expected stat metadata alone to detect a byte change. Later SFT v4 had two distinct successful attempts: 18 standard-library fixtures and 4 CPU packer/production-mode PackedSFTDataLoader tests on synthetic data/evidence. SFT v5 then passed its 5 targeted packer/loader tests.

原因：The earlier failures were incorrect fixture assumptions about builder identity and stat-only content detection. Later successful checks exercise narrow code paths and do not establish a full data release or full-suite integration.

处理：Preserve the v2 12/14 failure record. Report SFT v4 18-standard-library and 4-loader results as separate attempts, each with outer=0. Record SFT v5 as 5 targeted PASS with its 96 stable source pins and sampled tree RSS, then qualify the exact main-source integration in a new full-suite run.

实测范围：Observed v2: 12/14 passed in 0.047 s with child exit 1; reasons are recorded in the working notes. SFT v4 registry attempt: 18 stdlib tests passed with outer/controller/child 0. Separate v4 CPU packer/production-mode PackedSFTDataLoader attempt: 4 passed in 2.24 s with outer/controller/child 0, synthetic data/evidence only. SFT v5 targeted run: 5 passed in 2.46 s, 96 source pins unchanged, 33 discrete owned-tree RSS samples peaking at 605,429,760 bytes, no descendants; this is not a main/fullsuite run. Fresh V47 main-source full suite then passed 512 tests/14 subtests in 83.84 s, actual outer/controller/child 0, 252 code-and-evidence pins stable, 190 samples with owned-descendant RSS 3,258,503,168 B, no descendants. The native SFT/RL reports were collected from this same run, not additional experiments.

复用规则：Do not combine separate attempts into one run. A synthetic CPU loader fixture does not equal a source dataset scan; a targeted PASS does not qualify the full suite or main integration.

证据：[posttrain_parallel_integration_20261209_v47.json](../../report/metrics/posttrain_parallel_integration_20261209_v47.json)、[POSTTRAIN_PREPARATION_STATUS_20261209_v47.md](../../report/POSTTRAIN_PREPARATION_STATUS_20261209_v47.md)、[sft_release_v2_fixture_failure_20261209_v47.json](../../report/metrics/sft_release_v2_fixture_failure_20261209_v47.json)、[sft_release_v5_target_20261209_v47.json](../../report/metrics/sft_release_v5_target_20261209_v47.json)、[sft_release_execution_20261209_v47.json](../../report/metrics/sft_release_execution_20261209_v47.json)。状态：`V2_FIXTURE_FAILURES_PRESERVED; V4_STDLIB_AND_LOADER_SEPARATE; V5_TARGETED_5_PASS; V47_MAIN_512_14_PASS; REAL_DATA_RELEASE_OPEN`。

### P123 · A sampler candidate changed after it had been described as frozen and the earlier bytes were not locally preserved

The sampler path first reported SHA 7e44b3dc… and was later edited to SHA ff2502dd… after the earlier revision had been called frozen. Neither sampler revision was executed.

原因：The working candidate directory was edited in place instead of making the follow-up change in a new versioned directory. The agent did not hold a separate byte copy of the first revision; availability elsewhere is explicitly UNKNOWN.

处理：Preserve the revision addendum and content-addressed copies for the later reviewed artifacts. Keep the earlier SHA as historical metadata only; do not reconstruct or claim recovery of its bytes unless a verified CAS object is located. Use a new directory for every post-freeze change.

实测范围：The addendum records both SHAs, states that the first revision was not separately copied by the agent, and marks elsewhere availability UNKNOWN. It records pytest/unittest, compile/import, model, and GPU as not run/accessed. The later reviewed artifact bundle has a separate CAS receipt; this does not establish recovery of the earlier 7e44 bytes. A later v3 attempt actually invoked 15 model-backed fixture tests, but all errored while constructing ModelConfig(vocab_size=32); no model construction or forward occurred. This is a configuration-stage test failure, not evidence of model numerical failure.

复用规则：A path is not an immutable source identity. Freeze by content hash and retain bytes before announcing a revision frozen; subsequent edits require a new attempt identity and source manifest.

证据：[posttrain_parallel_integration_20261209_v47.json](../../report/metrics/posttrain_parallel_integration_20261209_v47.json)、[POSTTRAIN_PREPARATION_STATUS_20261209_v47.md](../../report/POSTTRAIN_PREPARATION_STATUS_20261209_v47.md)、[reviewed_small_artifacts_a6_20261209_v47.json](../../report/metrics/reviewed_small_artifacts_a6_20261209_v47.json)、[rl_tensor_sampler_v3_failure_20261209_v47.json](../../report/metrics/rl_tensor_sampler_v3_failure_20261209_v47.json)。状态：`V2_REVISIONS_NOT_RUN; ORIGINAL_7E44_BYTES_UNAVAILABLE_TO_AGENT_ELSEWHERE_UNKNOWN; V3_15_TESTS_ATTEMPTED_BUT_ERRORED_BEFORE_MODEL; PRODUCTION_DCP_ONLINE_BRIDGE_OPEN`。

### P124 · Two-head recovery and RPO invariants were narrowed with pure state-machine fixtures

Static review found risks in incarnation ABA reuse, checkpoint-ID reuse, incomplete update-chain continuity checks, snapshot cursor binding, and the difference between checkpoint interval K and actual rollback distance.

原因：The initial protocol drafts did not fully bind durable and online heads to monotonic epochs, immutable snapshot cursor/payload lineage, and a bounded pending-save policy. A save interval alone does not bound recovery-point loss while uploads remain pending.

处理：Keep the revised two-head protocol candidate and its v4 in-memory checks as design evidence only. Production must bind monotonic generation/incarnation and checkpoint identity to real DCP paths, enforce a pre-optimizer online-minus-complete-durable distance gate/backpressure, and prove recovery against the actual journal and checkpoint manager before claiming durability.

实测范围：The v4 bounded worker ran 20 standard-library fixtures in 0.033 s with outer/controller/child exit 0, two RSS samples, stable pins, and no descendants. It is an in-memory state-machine test only; it did not execute an actual journal, DCP save/restore, worker expiry, or model update.

复用规则：K is a save cadence, not an RPO guarantee. State an RPO only when pending uploads are bounded by a hard update gate or an equivalent tested schedule. Pure FSM fixtures do not establish SQL journal, DCP, worker lease, physical rollback, or GPU correctness.

证据：[posttrain_parallel_integration_20261209_v47.json](../../report/metrics/posttrain_parallel_integration_20261209_v47.json)、[POSTTRAIN_PREPARATION_STATUS_20261209_v47.md](../../report/POSTTRAIN_PREPARATION_STATUS_20261209_v47.md)、[rl_two_head_protocol_v4_20261209_v47.json](../../report/metrics/rl_two_head_protocol_v4_20261209_v47.json)。状态：`V4_PURE_IN_MEMORY_20_FIXTURES_PASS; SQL_DCP_WORKER_AND_GPU_INTEGRATION_OPEN`。

### P125 · Nested tool-call JSON follows a flat parameter map and integrity failures must not be quarantined as row defects

A typed review adapter encountered nested JSON strings inside outer records. The documented tool schema uses a flat parameters map; argument names such as type, properties, format, or output are not by themselves JSON Schema control fields. Duplicate-key or non-finite JSON integrity failures must propagate outside row-local quarantine.

原因：The adapter boundary needed to distinguish source-described flat call arguments from JSON Schema interpretation and to separate asset-integrity errors from row-local defects.

处理：Keep the adapter in review-only scope, preserve source parameter maps, and keep AssetIntegrityError independent of RowReviewError. Do not infer missing defaults/types, connect the candidate to a renderer, execute calls, or treat synthetic tests as an asset census.

实测范围：The bounded fixture worker ran 10 tests in 0.001 s with outer/controller/child exit 0 and no descendants. The README identifies review-only scope and states there is no renderer or call execution. The evidence supports parser/error-boundary behavior only.

复用规则：Parse according to the pinned source contract, not key-name heuristics. Integrity violations are fail-fast and must not be swallowed by a handler intended for row-local errors. Synthetic fixtures do not establish source-wide quality, execution correctness, or training permission.

证据：[posttrain_parallel_integration_20261209_v47.json](../../report/metrics/posttrain_parallel_integration_20261209_v47.json)、[POSTTRAIN_PREPARATION_STATUS_20261209_v47.md](../../report/POSTTRAIN_PREPARATION_STATUS_20261209_v47.md)、[xlam_completion_adapter_fixtures_20261209_v47.json](../../report/metrics/xlam_completion_adapter_fixtures_20261209_v47.json)。状态：`10_SYNTHETIC_FIXTURES_PASS; REVIEW_ADAPTER_ONLY; NO_SOURCE_ASSET_SCAN_OR_EXECUTION`。

### P126 · SFT v4 staging was transiently edited and restored from content-addressed receipt bytes

A v5 resource-cleanup draft was briefly written into the frozen SFT v4 staging path. Nine files were then restored from SHA-named CAS objects; their hashes match receipt a5, while all nine mtime and ctime values differ from the original recorded values.

原因：A draft was written into a source path after it had been frozen, instead of being kept in an independent versioned path. Restoration recovered exact content hashes but could not restore prior filesystem timestamps.

处理：Keep the original v4 execution receipt and the separate revision addendum. Treat v4 bytes as content-restored by hashes, not as never-modified identities; use the immutable a5 objects/worktree for follow-up and avoid relying on old timestamps.

实测范围：The revision addendum records nine files restored byte-for-byte against CAS receipt a5 and lists the changed mtime/ctime values. It explicitly does not revise the prior v4 execution receipt or claim the staging directory was never edited.

复用规则：CAS content recovery can re-establish byte identity but does not restore filesystem history. Record both content hash and filesystem identity/timestamps; never rewrite the old execution receipt.

证据：[posttrain_parallel_integration_20261209_v47.json](../../report/metrics/posttrain_parallel_integration_20261209_v47.json)、[POSTTRAIN_PREPARATION_STATUS_20261209_v47.md](../../report/POSTTRAIN_PREPARATION_STATUS_20261209_v47.md)、[reviewed_small_artifacts_a5_20261209_v47.json](../../report/metrics/reviewed_small_artifacts_a5_20261209_v47.json)、[reviewed_small_artifacts_a7_20261209_v47.json](../../report/metrics/reviewed_small_artifacts_a7_20261209_v47.json)。状态：`NINE_FILES_CONTENT_HASH_RESTORED_FROM_CAS; MTIME_CTIME_CHANGED; ORIGINAL_EXECUTION_RECEIPT_PRESERVED`。

### P127 · Sampler v3 tiny fixture configuration prevented all model-backed tests from reaching the model

The v3 sampler fixture attempt ended outer/controller/child exit 1 with 15 errors and 0 passes. Every error occurred during ModelConfig(vocab_size=32) construction because the real ModelConfig requires vocabulary size divisible by 64.

原因：The tiny test configuration used vocab_size=32, which violates the repository ModelConfig contract. The failure was in fixture setup, before YuFormerModel construction or forward execution.

处理：Preserve the failed v3 receipt and log. In an independent v4 candidate use a valid vocab_size=64 and statically verify all other ModelConfig constraints before any future model fixture. Do not describe this as a model numerical failure or overwrite the v3 attempt.

实测范围：Actual v3 receipt reports outer/controller/child=1, 15 errors, stable source pins and no descendants. The log shows all errors at the vocabulary multiple-of-64 check before YuFormerModel construction; no forward ran. The independent v4 candidate corrected vocab_size to 64 and then passed 16 tiny CPU fixtures (outer/controller/child 0); this resolves only the fixture configuration failure, not production sampler integration.

复用规则：For model-backed fixtures, validate the actual production ModelConfig contract before constructing a model. A failed constructor fixture is not a model-forward or numerical result; keep attempt stage and error location explicit.

证据：[posttrain_parallel_integration_20261209_v47.json](../../report/metrics/posttrain_parallel_integration_20261209_v47.json)、[POSTTRAIN_PREPARATION_STATUS_20261209_v47.md](../../report/POSTTRAIN_PREPARATION_STATUS_20261209_v47.md)、[rl_tensor_sampler_v3_failure_20261209_v47.json](../../report/metrics/rl_tensor_sampler_v3_failure_20261209_v47.json)、[rl_tensor_sampler_v4_20261209_v47.json](../../report/metrics/rl_tensor_sampler_v4_20261209_v47.json)。状态：`V3_FIXTURE_CONFIGURATION_FAILURE_PRESERVED; V4_CORRECTED_CONFIG_16_PASS; NO_GPU_OR_PRODUCTION_INTEGRATION`。

### P128 · Sampler v4 tiny CPU model/cache fixtures passed after correcting the vocabulary geometry

The corrected v4 tiny CPU sampler fixture completed 16 tests with outer/controller/child exit 0, stable 16 source pins, 26 discrete RSS samples, and no descendants.

原因：The v3 setup failure was corrected by using vocab_size=64, matching the actual ModelConfig multiple-of-64 contract. The previous failure was not a model numerical error.

处理：Retain the v4 receipt as narrow tiny CPU sampler evidence. Keep the nominal KV estimator explicitly separate from a memory peak bound, and require separate qualification for real weight hashing/shard install, journal-backed task claim and expiry, online service integration, DCP/restart, and GPU execution.

实测范围：Command `/opt/yuformer-cpu-tests/bin/python -m unittest -v /opt/yuformer-build/native_tensor_sampler_candidate_v4/test_tensor_cached_sampler.py`; 16 passed in 0.580 s. Outer/controller/child 0; 16 source pins stable; 26 discrete tree RSS samples, peak 601,964,544 bytes; no descendants, timeout, or limit exceedance. Fifteen fixtures exercise tiny model/cache/parity and one adds nominal KV chunk-boundary arithmetic. No GPU, full-size weight hash, sharded install, journal task claim/expiry, duplicate-claim handling, zero-group filtering, DCP, online service, or throughput was tested.

复用规则：A tiny real-model CPU parity test can validate local sampler/cache contract behavior, but does not establish GPU throughput, full-size install/ACK, durable task semantics, online service behavior, or capability gain.

证据：[posttrain_parallel_integration_20261209_v47.json](../../report/metrics/posttrain_parallel_integration_20261209_v47.json)、[POSTTRAIN_PREPARATION_STATUS_20261209_v47.md](../../report/POSTTRAIN_PREPARATION_STATUS_20261209_v47.md)、[rl_tensor_sampler_v4_20261209_v47.json](../../report/metrics/rl_tensor_sampler_v4_20261209_v47.json)。状态：`TINY_CPU_MODEL_CACHE_16_PASS; GPU_REAL_WEIGHT_INSTALL_JOURNAL_AND_SERVICE_OPEN`。

### P129 · Census limits, derived timestamps and fixture caps disagreed with the execution contract

V5 stopped before child creation on a 16-versus-17 GiB raw floor. V6 stopped before child creation because a hand-entered ctime difference was wrong by 1,000 ns. V7 then ran 14 synthetic tests: 11 passed, one failed and two errored because three direct fixture calls inherited production output caps and were rejected by the synthetic 1 MiB limit.

原因：Plan literals, derived quantities and fixture call defaults were not checked together against the actual execution signatures. These failures occurred in qualification plumbing, not in a real dataset conversion.

处理：Preserve each attempt and actual outer=1. Keep the 17/32 GiB floors, derive ctime differences from the retained values, and pass explicit small output caps to synthetic calls. V8 independently passed 14 tests and metadata-only preflight with no pinned-source reads.

实测范围：V5/V6 actual outer/controller 1, child not created; V7 outer/controller/child 1 and stable pins/no descendants. V8 outer/controller/child 0, 14 tests in 0.032 s and separate metadata-only preflight; no full source read in those fixture/preflight modes.

复用规则：Generate derived metadata rather than hand-copy it. Before expensive access, validate the complete plan/worker/controller/fixture contract; do not weaken production limits to accommodate an incorrect fixture.

证据：[posttrain_parallel_integration_20261209_v47.json](../../report/metrics/posttrain_parallel_integration_20261209_v47.json)、[POSTTRAIN_PREPARATION_STATUS_20261209_v47.md](../../report/POSTTRAIN_PREPARATION_STATUS_20261209_v47.md)、[xlam_census_v5_preflight_failure_20261209_v47.json](../../report/metrics/xlam_census_v5_preflight_failure_20261209_v47.json)、[xlam_census_v6_preflight_failure_20261209_v47.json](../../report/metrics/xlam_census_v6_preflight_failure_20261209_v47.json)、[xlam_census_v7_fixture_failure_20261209_v47.json](../../report/metrics/xlam_census_v7_fixture_failure_20261209_v47.json)。状态：`V5_V6_METADATA_FAILURES_AND_V7_11_OF_14_PRESERVED; V8_14_SYNTHETIC_AND_METADATA_PASS; DATA_QUALITY_OPEN`。

### P130 · A real worker refused execution because its controller omitted the required plan attestation

After V8 synthetic and metadata checks passed, the authorized real-mode child exited 1 with E_CONTROLLER_ATTESTATION_REQUIRED. The controller minimal environment omitted XLAM_CENSUS_CONTROLLER_PLAN_SHA256, which worker.main requires before entering run_census.

原因：Fixtures checked metadata/parser logic but did not cover the actual controller-to-worker execute environment contract.

处理：Preserve the V8 real failure and its conservative payload_read_started=UNKNOWN field. Add matching/missing attestation checks on the actual execute entry and controller environment builder in an independent version, then issue a new bounded ticket only after fresh fixtures pass.

实测范围：Actual outer/controller/child exit 1, pinned sources stable, no descendants. Worker log is exactly E_CONTROLLER_ATTESTATION_REQUIRED. Static control flow raises before run_census; the original controller UNKNOWN read-state is retained without rewriting it. Independent V9 fixtures had 16/17 pass: the matching-attestation test used an incomplete fake plan/publisher and never reached its mocked source boundary. V10 fixed the fixture using a complete bounded plan and an explicit publisher stub, then passed 17 tests in 0.031 s, separate metadata preflight, and the actual 60,000-row review conversion in 14.876106 s with outer/controller/child 0 and no descendants. This does not change V8 UNKNOWN accounting.

复用规则：A parser fixture and metadata preflight do not qualify the real execution entry. Test the exact command/environment contract and preserve conservative source-access accounting on failed real children.

证据：[posttrain_parallel_integration_20261209_v47.json](../../report/metrics/posttrain_parallel_integration_20261209_v47.json)、[POSTTRAIN_PREPARATION_STATUS_20261209_v47.md](../../report/POSTTRAIN_PREPARATION_STATUS_20261209_v47.md)、[xlam_census_v8_real_failure_20261209_v47.json](../../report/metrics/xlam_census_v8_real_failure_20261209_v47.json)、[xlam_census_v9_fixture_failure_20261209_v47.json](../../report/metrics/xlam_census_v9_fixture_failure_20261209_v47.json)、[xlam_census_v10_fixtures_20261209_v47.json](../../report/metrics/xlam_census_v10_fixtures_20261209_v47.json)、[xlam_census_v10_execution_20261209_v47.json](../../report/metrics/xlam_census_v10_execution_20261209_v47.json)。状态：`V8_REAL_ENTRY_FAILURE_AND_V9_16_OF_17_FIXTURE_FAILURE_PRESERVED; V10_17_FIXTURES_AND_60000_REVIEW_CONVERSION_PASS; QUALITY_RELEASE_OPEN`。

### P131 · Candidate directory copying carried older execution tickets into a new version

Root exclusive creation of a V10 execution ticket failed with FileExistsError. The pre-existing ticket and authorized plan were byte-identical copies of V8 artifacts, including the V8 ticket ID and base paths.

原因：Preparing new candidate directories copied a working directory containing execution attempts and authorization files rather than an explicit source/plan allowlist. A new pathname did not grant a new execution authorization.

处理：Preserve the copied older bytes and caller failure; issue a separate uniquely named V10 ticket bound to the exact V10 plan, fixture, metadata and source identity. Future candidate creation copies only declared source files and prepared plans.

实测范围：The root caller actual outer exit was 1 before any source worker start. Copied file SHA values were 39ee…8420 and 869c…ea03, retaining V8 identifiers. The separate V10 ticket 82a1…7c00 and plan 3352…265e were exclusively created and used for the later successful review conversion.

复用规则：Separate code versions, execution attempts and authorizations. Never copy or infer execution permission from an older working directory; require a new exact identity-bound ticket and exclusive-create receipt.

证据：[posttrain_parallel_integration_20261209_v47.json](../../report/metrics/posttrain_parallel_integration_20261209_v47.json)、[POSTTRAIN_PREPARATION_STATUS_20261209_v47.md](../../report/POSTTRAIN_PREPARATION_STATUS_20261209_v47.md)、[xlam_census_v8_real_failure_20261209_v47.json](../../report/metrics/xlam_census_v8_real_failure_20261209_v47.json)、[xlam_census_v9_fixture_failure_20261209_v47.json](../../report/metrics/xlam_census_v9_fixture_failure_20261209_v47.json)、[xlam_census_v10_fixtures_20261209_v47.json](../../report/metrics/xlam_census_v10_fixtures_20261209_v47.json)、[xlam_census_v10_execution_20261209_v47.json](../../report/metrics/xlam_census_v10_execution_20261209_v47.json)、[xlam_copied_authorization_addendum_20261209_v47.json](../../report/metrics/xlam_copied_authorization_addendum_20261209_v47.json)、[xlam_census_v10_ticket_20261209_v47.json](../../report/metrics/xlam_census_v10_ticket_20261209_v47.json)、[xlam_census_v10_execution_20261209_v47.json](../../report/metrics/xlam_census_v10_execution_20261209_v47.json)。状态：`OLD_V8_COPIED_BYTES_PRESERVED_NOT_V10_AUTHORIZATION; UNIQUE_V10_TICKET_ISSUED_AND_EXECUTED`。

### P132 · Publication child could not raise an inherited address-space hard limit

Root publication attempt exited 1 with SubprocessError before executing the protected391 checker. Parent AS hard limit was 128 MiB; child preexec attempted to set 1 GiB.

原因：The child inherits the parent hard limit. The launcher attempted to raise that limit in preexec instead of assigning a consistent report/publication budget before fork. The exact inner exception/errno was not captured by subprocess.

处理：Preserve the failed publication and untouched original source snapshot. Use a new controller attempt with both parent/child AS at 1 GiB and an aggregate parent+descendant sampled RSS cap of 1 GiB; repeat fresh protected391 and staged audit before normal push.

实测范围：Actual tool outer exit 1, Popen returned no child object, protected391 stage child returncode null, no remaining owned descendants. No checker receipt, staging, commit or push was reached.

复用规则：Plan parent/child resource limits together: preexec can lower an inherited hard limit but cannot rely on raising it. Launcher failures before exec do not count as executed checks.

证据：[publisher correction](../../report/metrics/posttrain_publication_plan_20261209_v47_attempt2.json)。状态：`ACTUAL_V47_PUBLICATION_PREEXEC_FAILURE_PRESERVED; ATTEMPT2_PREPARED_NOT_YET_RUN`。

### P133 · TorchTitan virgin Adam materialization advances a real step

Initial state_dict materializes Adam by setting zero gradients and zero LR then executing a real optimizer step: Adam step1/scheduler0.

原因：Pinned upstream implementation uses a real update to initialize lazily allocated state; strict clock refusal is correct.

处理：RL-only container creates virgin zero moments/step0 directly, rejects foreign/partial/invalid clock state, and preserves recipe/groups.

实测范围：36 targeted CPU controls, then 53 LR joint controls and current Main542/14 include real TT optimizer/CheckpointManager/single-process DCP method fixtures and exact next update; no production Trainer constructor/FSDP/GPU.

复用规则：Audit checkpoint creation before first training step as carefully as positive-step resume; do not disable clock checks to accept materialization side effects.

证据：[V49 当前报告](../../report/POSTTRAIN_PREPARATION_STATUS_20261209_v49.md)、[组件回执](../../report/metrics/posttrain_parallel_integration_20261209_v49.json)。

### P134 · Finite negative restored LR reverses a known positive-gradient update

Actual old-source scalar CPU probe restored LR -0.05 at epoch0, passed clock validation and moved weight1 to1.0504999160766602 with gradient+1.

原因：The old gate compared Adam/scheduler counters and finite values but did not bind optimizer group LR to the actual schedule. Scheduler state loading does not install LR into optimizer groups.

处理：Reject invalid LR scalars, recompute expected LR from the bound pure LambdaLR at its restored/current epoch, check base/initial/group values at save/load/factory/update; poison trainer on failed restore.

实测范围：Actual reproduction exec61638 outer/controller/child0 proves the vulnerability, not a release PASS. Target53 and fresh Main542/14 then passed on fixed source.

复用规则：Checkpoint counters alone do not define the update state. Validate actual optimizer hyperparameters against an independently computed recipe.

证据：[V49 当前报告](../../report/POSTTRAIN_PREPARATION_STATUS_20261209_v49.md)、[组件回执](../../report/metrics/posttrain_parallel_integration_20261209_v49.json)。

### P135 · Converting Tensor base LR before multiplication rejects valid float32 schedule

Static review of LR V2 found float32 Tensor .1 times nonbinary warmup factor differs from float64-first arithmetic by around 1e-9, larger than strict comparison tolerance.

原因：Converting base_lr to Python float before lr_lambda multiplication changes the scheduler arithmetic, despite both formulas looking equivalent.

处理：V3 multiplies original Tensor/base value first, then validates/converts; new linear-warmup and cosine resume cases compare next parameters and Adam state.

实测范围：V2 was not run. Final V3 production plus V4 fixture-only message correction passed53 targeted and542/14 full.

复用规则：Preserve dtype and operation order when reproducing scheduler/reference formulas; choose tolerance from actual arithmetic rather than a float64 rewrite.

证据：[V49 当前报告](../../report/POSTTRAIN_PREPARATION_STATUS_20261209_v49.md)、[组件回执](../../report/metrics/posttrain_parallel_integration_20261209_v49.json)。

### P136 · Worker protocol and stale fixture messages diverged across journal revisions

Drafts missed a required reward contract field, left now_ns callers after private-clock migration, or expected an old conflict/terminal error message.

原因：Source and negative tests were not advanced as one contract; draft overlay __init__ is a test stub, not a production replacement.

处理：Bind reward/sampler/head/incarnation ACK; remove caller clock injection; retain assertions that original result/READY payload is unchanged and failed restore is poisoned; keep real package init.

实测范围：7PASS/1FAIL Adam target,27PASS/1FAIL journal target,52PASS/1FAIL LR target retained; fixture deltas corrected wording without weakening state assertions, then36/53 joint PASS and542 full.

复用规则：Version interfaces and negative fixture expectations together; preserve the state invariant independently of diagnostic wording.

证据：[V49 当前报告](../../report/POSTTRAIN_PREPARATION_STATUS_20261209_v49.md)、[组件回执](../../report/metrics/posttrain_parallel_integration_20261209_v49.json)。

### P137 · Classification projection and final index identity exceeded draft assumptions

Static V1 classifier minimum projected output exceeded32MiB; V2 measured SQLite identity before publication could bind a different inode/ctime.

原因：Budget was chosen without deriving row count times projection size; publication may replace/copy inode.

处理：V2 unified64MiB caps; V3 hashes/stats final published index path, uses ExitStack for failure cleanup.

实测范围：V1/V2 not run; V3 actual12synthetic fixtures passed, then real publication failed separately.

复用规则：Derive output caps from schema and population, and bind the identity of the artifact consumers actually open.

证据：[V49 当前报告](../../report/POSTTRAIN_PREPARATION_STATUS_20261209_v49.md)、[组件回执](../../report/metrics/posttrain_parallel_integration_20261209_v49.json)。

### P138 · Classification publication OSError lost precise cause and left partial artifacts

Real V3 classifier outer/controller/child1 emitted only E_UNEXPECTED_OSERROR. Metadata shows37MB final classification and9.88MB partial SQLite, no index/receipt final.

原因：Specific errno and cause UNKNOWN; no evidence authorizes calling it ESTALE, OOM or successful publication.

处理：Preserve failure/read_started UNKNOWN; prepare a separate local-only new-index recovery with safe phase/errno/count capsule and bounded37MB classification read. Existing index lacks two per-row counts, so bind only stored fields/codes plus aggregate counts; never call it full projection equality.

实测范围：Real failure receipt retained with stable pins/no descendants/no OOM or timeout flag; recovery remains prepared, not executed. No second145MB normalized or96MB original-source scan.

复用规则：Capture non-content diagnostics before cleanup. Recover useful partial work with a fresh identity-bound budget and state exactly which fields remain unbound.

证据：[V49 当前报告](../../report/POSTTRAIN_PREPARATION_STATUS_20261209_v49.md)、[组件回执](../../report/metrics/posttrain_parallel_integration_20261209_v49.json)。

### P139 · Manifest changed after LR candidate freeze announcement

LR V3 manifest SHA changed from announced ed26bc... to42f077... after freeze while patch/production files remained stable.

原因：Candidate directory was still being edited after the freeze boundary. Original manifest bytes are not established retained.

处理：CAS-pin current exact bytes; retain old SHA as a historical identity without recreating old bytes; no measured PASS relied on the missing version.

实测范围：Current V3 manifest and source CAS a28 preserved; exact final Main delta checked and newly tested.

复用规则：Freeze means write-once content. All edits require a new version/manifest and must not retroactively mutate evidence.

证据：[V49 当前报告](../../report/POSTTRAIN_PREPARATION_STATUS_20261209_v49.md)、[组件回执](../../report/metrics/posttrain_parallel_integration_20261209_v49.json)。

### P140 · Root CPU harness preparation confused Python import path and overlay stub

One journal run failed collection because minimal environment lacked PYTHONPATH; worktree preparation initially treated overlay __init__.py stub as a production target.

原因：Harness assumptions were not explicit in minimal child environment/source derivation.

处理：Explicitly pin PYTHONPATH and real package init; derive production patch only from declared target modules; preserve failed attempts and actual outer results.

实测范围：Journal collection error0tests/child2 retained; revised current-source model tests/full suite passed. Last LR apply outer result lost at compaction remains UNKNOWN, independently verified exact four hashes before fresh Main542/14.

复用规则：Keep runtime paths and allowed production diffs explicit; process creation or syntax success is not an executed functional check.

证据：[V49 当前报告](../../report/POSTTRAIN_PREPARATION_STATUS_20261209_v49.md)、[组件回执](../../report/metrics/posttrain_parallel_integration_20261209_v49.json)。

### P141 · Prepared recovery fixture/schema keys disagreed before execution

Static recovery V1 used mismatched classifier-plan and projection keys; receipt hardcoded60000 for a tiny2-row fixture.

原因：Recovery reused names from different artifact versions rather than deriving the exact original producer schema and actual validated population.

处理：Retain V1 CAS a29 without executing it; prepare new V2 with exact producer field names, dynamic validated row count and explicit full_projection_equal false.

实测范围：Static source review only; no recovery fixture or payload read yet.

复用规则：Recovery tools need the same end-to-end tiny fixture and source-schema binding as normal producers, before authorizing any real asset IO.

证据：[V49 当前报告](../../report/POSTTRAIN_PREPARATION_STATUS_20261209_v49.md)、[组件回执](../../report/metrics/posttrain_parallel_integration_20261209_v49.json)。

P132 后续：V47 attempt2实际outer/controller0，fresh391/staged audit/normal commit/push/remote核验通过，远端58faa09ecba03ef2cea239880d991b5a8788970a；原失败与准备时点状态不回写。


### P142 · SFT空Adam状态的零LR物化仍推进step

现象：SFT仍继承PT Guarded optimizer；state_dict后Adam step1/scheduler0，参数未动。

原因：上游lazy init通过真实optimizer.step创建状态。

处置：SFT独立clocked adapter直接构造step0与零矩，边界校验并保留PT源冻结。

实测范围：真实SFT probe实际复现，Main585/14包含初始与正步DCP方法恢复。

复用规则：状态快照可能有副作用，逐项比较Adam矩/step/LR，不只比较权重。

证据：[V50](../../report/POSTTRAIN_PREPARATION_STATUS_20261210_v50.md)、[组件](../../report/metrics/posttrain_parallel_integration_20261210_v50.json)。


### P143 · 合法clock与LR不能阻止NaN矩污染

现象：真实CPU恢复接受NaN exp_avg，下一次有限梯度把标量权重变NaN。

原因：旧守卫仅检查时钟与LR，未验证完整Adam payload。

处置：SFT/RL加载前校验全部矩有限、variance/max非负、step0零矩与参数归属。

实测范围：NaN反例outer0仅证明复现；新finite测试和fresh Main585/14通过。

复用规则：checkpoint必须验证实际optimizer payload；保存/加载边界完整检查，每update保留轻量检查。

证据：[V50](../../report/POSTTRAIN_PREPARATION_STATUS_20261210_v50.md)、[组件](../../report/metrics/posttrain_parallel_integration_20261210_v50.json)。


### P144 · 完整DCP拒绝不等于内存回滚

现象：恢复fixture要求损坏DCP拒绝后全部live矩不变，实际部分tensor已被改写。

原因：DCP在Stateful.load_state_dict前原位写入state_dict返回tensor别名。

处置：整体失败poison manager/Trainer，拒绝继续保存/恢复/更新；discard进程后从有效头恢复。

实测范围：组合a2的三个no-mutation断言失败保留；调整为fail-stop，direct optimizer输入拒绝仍检查无修改。

复用规则：明确恢复失败的进程生命周期，禁止承诺没有实现的整内存事务。

证据：[V50](../../report/POSTTRAIN_PREPARATION_STATUS_20261210_v50.md)、[组件](../../report/metrics/posttrain_parallel_integration_20261210_v50.json)。


### P145 · except Exception漏接CheckpointException

现象：缺少RNG条目的真实DCP恢复未进入预期poison路径。

原因：安装版本CheckpointException直接继承BaseException。

处置：对DCP核心异常执行poison/fence并重抛；KeyboardInterrupt/SystemExit直接交supervisor。

实测范围：组合a3 94pass/1fail→实际生产修复与a4/a5；同步单/双CPU rank通过，async仍OPEN。

复用规则：核对安装版本异常继承和真实故障，不凭常见Exception层次假设。

证据：[V50](../../report/POSTTRAIN_PREPARATION_STATUS_20261210_v50.md)、[组件](../../report/metrics/posttrain_parallel_integration_20261210_v50.json)。


### P146 · DCP专用defer破坏standalone LR公开语义

现象：首Main full583pass/2fail：scheduler.load后LR仍.999而期望.013781152949374527，另有旧方法fixture缺合法device/clock。

原因：为DCP key加载顺序无条件延迟scheduler写LR，影响公开API。

处置：defer限定manager._load作用域并finally清除；公开API恢复group LR，fixture补真实前置状态。

实测范围：target49pass→fresh Main585/14；旧失败保留，未放宽负LR或target guard。

复用规则：内部加载顺序修复须维持公开恢复契约，测试同时覆盖正常调用与DCP路径。

证据：[V50](../../report/POSTTRAIN_PREPARATION_STATUS_20261210_v50.md)、[组件](../../report/metrics/posttrain_parallel_integration_20261210_v50.json)。


### P147 · 零方差边界fixture误判float32实际分支

现象：3e38组合被假设std或advantage必Inf，实际分支不符；另有重复worker sync和cursorpending前提错误。

原因：测试按心算推断浮点归约并复用不合法协议前提。

处置：保留生产数值守卫，使用安装CPU实际归约与合法独立worker/窗口前态构造反例。

实测范围：zero V4 31pass/3fail→V5 33/1→V6 34/0，后Main585/14；GPU数值另验。

复用规则：负例先证实命中目标分支，fixture不能因无关字段或协议错误通过拒绝断言。

证据：[V50](../../report/POSTTRAIN_PREPARATION_STATUS_20261210_v50.md)、[组件](../../report/metrics/posttrain_parallel_integration_20261210_v50.json)。


### P148 · 恢复计划与SQL列提取未绑定实际schema

现象：恢复候选使用base plan SHA而producer记录授权执行plan；SQL列提取regex遗漏带数字标识符。

原因：混用准备与实际执行身份，parser假设标识符仅字母。

处置：按原producer与实际执行plan绑定，根V7修复SQL提取；tiny fixtures再授权仅新partial与37MB投影。

实测范围：实际8fixtures与恢复PASS，仅已有列绑定；逐行tool/callcount UNBOUND，full_projection_equal false。

复用规则：恢复不是重跑全源或补造缺字段；明确列级证明与原失败不可追认。

证据：[V50](../../report/POSTTRAIN_PREPARATION_STATUS_20261210_v50.md)、[组件](../../report/metrics/posttrain_parallel_integration_20261210_v50.json)。


### P149 · 源类型别名与同名工具歧义不能自动正规化

现象：18行审查27次类型判定UNKNOWN；两个target在同名不同定义工具中无法唯一解析。

原因：源注解str/int非旧profile的JSON类型词表，同名定义存在真实歧义。

处置：私有8详情独立别名诊断，冲突call不选定义，不填默认/推required/执行。

实测范围：11唯一call的15参数匹配；2冲突call不评分；2默认注解不匹配非工具错误/全池结论。

复用规则：结构、注解、语义、执行与训练release分别记录，局部样本不外推全池。

证据：[V50](../../report/POSTTRAIN_PREPARATION_STATUS_20261210_v50.md)、[组件](../../report/metrics/posttrain_parallel_integration_20261210_v50.json)。


### P150 · 测量状态与测试PASS不应使用统一假设

现象：证据组装首次误要求prefill receipt以PASS开头；首native outer结果在上下文切换后不可取回。

原因：性能实验状态是MEASURED，过程退出层与功能证据层不同。

处置：保留原组装失败；V2检查确切MEASURED和5case token/logit/logprob一致性；native独立a2重新取得outer0。

实测范围：组装初次exec49893 actual1保留，V2 actual0；native-a1 outerUNKNOWN不回写，a2 actual0。

复用规则：独立记录tool/controller/child/receipt及测量范围；缺证据不能根据内部成功补造外层结果。

证据：[V50](../../report/POSTTRAIN_PREPARATION_STATUS_20261210_v50.md)、[组件](../../report/metrics/posttrain_parallel_integration_20261210_v50.json)。


### 2026-12-10T00:46UTC — P018/P019半日跟进

2026-12-10T00:46:12.826540UTC半日复核：196520updates/824264622080labels85.3051356%，4Kdecay。786控制回执/19654LR与六计数/164Adam/8rank RNG/sourcepins通过，非全浮点新扫。192k/194k/196k宏CE2.210346937/2.210004330/2.202177286；web2.677999020/2.678431511/2.679200649，端点+0.0448704286%，其余8域端点改善。web仍ATTENTION，根因UNKNOWN，不归因噪声/配方或声称修复。exp宏CE9.044684944仅域PPL几何均值，P019逐文档CI/新公开最终能力OPEN。8GPU99–100%/ECC0，旧failcnt4/NVML extra3700MiB未增。该时点余5.522190天/总30.120444天/Dec15T13:17:46UTC含未执行长阶段、不保证。冻结运行输入和门禁，下一PT完整复核12:46:12.619001UTC。


### P151 · Async stage等待旁路导致rank更新分歧

现象：双CPU rank synthetic Future：rank0 CheckpointException/Adam0，rank1继续tiny Adam1；双方未terminal。

原因：TT optimizer前公共wait未经过原_save/_load保护；BaseException也绕过旧train_step Exception。

处置：所有rank核对状态、等待并共同拒绝；runtime保留BaseException并terminal；正常成功路径显式finalize。

实测范围：10组合及Main595/14通过；反例非实际CUDA/DCP staging事故。

复用规则：在真实参数更新边界协调异步失败，不把一个rank的局部异常当全局停止。

证据：[V51](../../report/POSTTRAIN_PREPARATION_STATUS_20261210_v51.md)、[失败谱系](../../report/metrics/async_k1_failure_lineage_20261210_v51.json)。


### P152 · 保存的scheduled状态与durable及硬件资格混淆

现象：独立pinned CPU尝试失败；原generic RuntimeError丢失底层原因。

原因：异步stage/upload不同；异常wrapper未保留cause，CPU无accelerator无法做非阻塞复制。

处置：SFT save/load保留from local_exception；pinned单独实测且保持失败，不skip或以普通ASYNC替代。

实测范围：a1根因UNKNOWN保留；新a2明确DefaultStager accelerator assertion。真实普通CPU ASYNC save/load/nextstep通过。

复用规则：保存完成须验证upload；保留每次错误的phase与异常链，后续诊断不追改旧UNKNOWN。

证据：[V51](../../report/POSTTRAIN_PREPARATION_STATUS_20261210_v51.md)、[失败谱系](../../report/metrics/async_k1_failure_lineage_20261210_v51.json)。


### P153 · 跨组件配置与fixture取错运行对象

现象：真实bridge读不存在self.config；fixture从recipe取live LR、用私有LR lambda、缺新intent hook或漏json import。

原因：把TT不同组件的配置持有方式与运行对象混同，fixture未满足已强化的合法前置条件。

处置：manager显式保存本类已验证字段；fixture用live optimizer groups、真实TT Config、完整intent协议，保持生产守卫。

实测范围：0/5→0/6→3/6→5/6失败保留；最后10组合/隔离与Main595通过。

复用规则：对接实际安装版本API，并以真实合法小组件构建fixture；不能靠放松守卫修测试。

证据：[V51](../../report/POSTTRAIN_PREPARATION_STATUS_20261210_v51.md)、[失败谱系](../../report/metrics/async_k1_failure_lineage_20261210_v51.json)。


### P154 · 初始checkpoint自引用及可变DCP key树

现象：baseline保存时最终manifest尚不存在；UNBOUND的None与正步嵌套dict会改变strict DCP目标布局。

原因：试图让被hash的状态含自身最终hash；把可变结构直接作为DCP树。

处置：固定浅层canonical JSON叶子；仅精确baseline0/无predecessor/已验证generation与marker允许空self-manifest。

实测范围：静态拦截原设计缺陷；最终真实CPU baseline restore/正步restore与0→2通过，未声称原缺陷实际重现。

复用规则：checkpoint schema必须同时满足保存与恢复，消除自引用并保持目标叶子稳定。

证据：[V51](../../report/POSTTRAIN_PREPARATION_STATUS_20261210_v51.md)、[失败谱系](../../report/metrics/async_k1_failure_lineage_20261210_v51.json)。


### P155 · 协调者锁与局部installer进入训练collective

现象：fresh bootstrap重复开coordinator flock；并发worker可先于DB创建；rank0本地DCP reader默认WORLD会与peer broadcast错配。

原因：未区分owner创建、worker打开、独立installer读取与训练进程组的参与者。

处置：复用已打开journal，owner-first成功广播后worker打开；tiny installer no_dist=True，生产分片服务另验。

实测范围：真实空目录、owner延迟/Event双CPU rank恢复与安装通过；非完整生产transport/拓扑资格。

复用规则：每个collective明确参与组与顺序，不能在单rank回调中隐式加入训练WORLD。

证据：[V51](../../report/POSTTRAIN_PREPARATION_STATUS_20261210_v51.md)、[失败谱系](../../report/metrics/async_k1_failure_lineage_20261210_v51.json)。


### P156 · 回滚少选权重列及恢复fence与历史状态混同

现象：实际before-marker恢复SELECT只取step却读actor_weight_sha，抛IndexError；旧fixture误要求bridge立即ACTIVE。

原因：SQL投影未覆盖恢复字段；已提交历史ACTIVE与当前worker安装RECOVERING被混同。

处置：显式选取step和actor_weight_sha；重装predecessor在新epoch ACK前保持fence，历史不回写。

实测范围：3/6中的真实SQL失败修复后恢复通过；marker拒绝fixture断言RECOVERING且ready拒绝、历史/pins保持。

复用规则：回滚恢复参数、计数和身份；已提交事实与当前admission许可是两种状态。

证据：[V51](../../report/POSTTRAIN_PREPARATION_STATUS_20261210_v51.md)、[失败谱系](../../report/metrics/async_k1_failure_lineage_20261210_v51.json)。


### P157 · marker残留临时文件与原字节pin未被保护

现象：link后unlink前中断可能把partial带入重算manifest；旧verify只比较解析JSON，未比journal中的marker bytes SHA。

原因：临时文件放在被hash目录内；语义相等替代了不可变字节身份。

处置：partial移到generation外并fsync目录；marker限长/canonical/精确journal bytepin，未提交marker另走核实commit。

实测范围：真实tiny DCP注入发布异常与等价JSON重写拒绝通过；不是断电或SIGKILL证明。

复用规则：定义完成marker的不可变字节和原子发布边界，外部残留不改变generation内容集合。

证据：[V51](../../report/POSTTRAIN_PREPARATION_STATUS_20261210_v51.md)、[失败谱系](../../report/metrics/async_k1_failure_lineage_20261210_v51.json)。


### P158 · 只查repo导致遗漏已有V5 scratch pack

现象：早期库存说没有exact V5 pack，后在scratch发现六个绑定同curation的自然候选。

原因：检索范围未覆盖既有scratch baseline，而candidate/release也需要分别盘点。

处置：按curation清单、六manifest及90输入/42非SQLite输出stat建立库存，正式release仍false。

实测范围：metadata/stat only；未读payload/旧DB，未新验binary SHA或签发36 gate evidence。

复用规则：先查完整资产位置与来源，再判断缺失；物理存在、身份匹配与训练放行分别记录。

证据：[V51](../../report/POSTTRAIN_PREPARATION_STATUS_20261210_v51.md)、[失败谱系](../../report/metrics/async_k1_failure_lineage_20261210_v51.json)。


### V51 — P105严格JSON与单行审查跟进

V51单行审查worker V1只用parse_constant拒NaN/Inf，静态发现1e309浮点溢出漏口；新V2加finite parse_float，实际9项synthetic fixtures通过。真实额外数据只一次3086B pread，optional后缀/default不是漏必填错误；语义覆盖仍review，无全池率/训练release。

### P159 · 完整未来更新配方未进入旧RL身份

现象：旧builder只绑定source/model/objective，未来LR及typed执行配置可漂移。

原因：字段未完整进入canonical payload。

处置：隔离候选绑定完整typed recipe；真实origin producer/launcher继续OPEN。

实测范围：V3直接18项和完整613/14通过；候选尚未合入。

复用规则：计算身份应覆盖未来更新行为，不能只校验当前LR。

证据：[V52](../../report/POSTTRAIN_DATA_IDENTITY_20261210_v52.md)。

### P160 · 按当前加载操作重算run origin

现象：weight-only初始运行切full-state恢复时身份变化。

原因：将当前load mode/path当成原始运行身份。

处置：稳定origin与操作字段分离，checkpoint保存origin digest。

实测范围：隔离directbuilder验证默认-1/full-state及路径迁移；无真实生产恢复声明。

复用规则：同一运行的原始身份跨恢复保持，weight-only新运行另建身份。

证据：[V52](../../report/POSTTRAIN_DATA_IDENTITY_20261210_v52.md)。

### P161 · 默认latest-step与相对checkpoint目录边界

现象：V2实测10pass4fail，合法load_step=-1被误拒。

原因：未按锁定TT默认语义校准，输出folder又按CWD推断。

处置：接受int -1及非负步；只接绝对规范folder并绑定loader root。

实测范围：V3直接18PASS；更正方法壳必需origin字段，完整613/14。

复用规则：先核实际依赖默认值、路径拼接和load precedence。

证据：[V52](../../report/POSTTRAIN_DATA_IDENTITY_20261210_v52.md)。

### P162 · 源循环误插roster进度变量

现象：源读取循环引用未定义artifact_ordinal/line_count。

原因：编辑时把roster埋点插到相似source循环。

处置：静态拦截，移到真实roster循环。

实测范围：真实扫描前修复；最终21合成及90源全量通过。

复用规则：对相似generator逐个核局部变量和实际执行分支。

证据：[V52](../../report/POSTTRAIN_DATA_IDENTITY_20261210_v52.md)。

### P163 · 旧诊断schema与交错generator误归因

现象：V4六fixture字段错误；V5 source SHA反例却显示PACK_ROSTER。

原因：fixture未跟真实字段更新；交错yield覆盖共享current状态。

处置：修exact progress_artifact/path；异常源恢复artifact/phase再传播。

实测范围：21项最终通过；旧21/6error与20/1fail独立保留。

复用规则：诊断必须绑定异常发生的consumer，保原链与errno。

证据：[V52](../../report/POSTTRAIN_DATA_IDENTITY_20261210_v52.md)。

### P164 · 流式角色门禁可被优化模式和路径边界破坏

现象：早期controller依赖assert且缺继承hard/resolve/walk完整检查。

原因：将安全边界交给可删除assert或采样后的输出检查。

处置：显式require、拒-O、不升hard、路径和聚合输出审计、worker硬预算。

实测范围：12合成边界通过；真实流式扫描采样81,014,784B，无子进程残留。

复用规则：准入、内存角色、写量硬预算和失败收尾分别定义。

证据：[V52](../../report/POSTTRAIN_DATA_IDENTITY_20261210_v52.md)。

### P165 · 误要求manifest提供可选roster path

现象：真实预签票exit1，六份已有manifest均不写path。

原因：与producer约定相比，controller/preparator过度要求字段。

处置：只允许省略时固定canonical basename，显式重定向仍拒。

实测范围：metadata-only拒绝后修复，0大payload误读；新预检与全扫描通过。

复用规则：按真实producer契约解释optional字段，并保持字节/位置绑定。

证据：[V52](../../report/POSTTRAIN_DATA_IDENTITY_20261210_v52.md)。

### P166 · CPU回归通过仍漏实际tokenizer与loader实现

现象：613/14隔离通过，静态发现实际目录侧文件和callback实现未完全绑定。

原因：只hash声明文件/部分selector，未追踪真实加载路径。

处置：并行补实际asset/template及所有loader selector/source绑定。

实测范围：当前仍OPEN；613/14不能冒充完整生产资格。

复用规则：从实际consumer反追身份闭包，测试通过后继续独立审查。

证据：[V52](../../report/POSTTRAIN_DATA_IDENTITY_20261210_v52.md)。


## P167 Reject invalid dispatch limits before training starts

现象：The V2 tiny canary supplied max_replacements_total=0 and DispatchLimits rejected fixture construction before any actor update.

原因：The test confused a zero per-window replacement allowance with a valid zero total capacity.

处理：Keep max_replacements_per_window=0 while choosing a valid positive total cap; retain the real constructor validation.

实测范围：The V2 attempt remains a failure; later V5 tiny qualification passed without weakening DispatchLimits.

复用规则：Fix a fixture to satisfy the production contract; do not relax the contract to make a test pass.

证据：[V53框架资格](../../report/POSTTRAIN_FRAMEWORK_QUALIFICATION_20261210_v53.md)。


## P168 Use the installer canonical digest for worker ACK checks

现象：The V3 baseline DCP load reached worker installation, then the independent tiny worker ACK refused the trained model digest before the first optimizer update.

原因：Fixture digest rows used local NUL-delimited metadata; the actual installer hashes canonical({name,dtype,shape}) bytes followed by tensor bytes.

处理：Reuse the production canonical metadata encoding in the tiny digest fixture.

实测范围：V5 uses that exact digest contract; V10 tiny passed baseline and per-update ACKs.

复用规则：Identity verification must share serialization, ordering, and payload coverage with the production verifier.

证据：[V53框架资格](../../report/POSTTRAIN_FRAMEWORK_QUALIFICATION_20261210_v53.md)。


## P169 Inspect the resolved loader callback contract

现象：The V3 post-update assertion expected loader.checkpoint_installer.worker_actor.

原因：Config.build resolves the configured module:attribute into a callable; the callable is stored on the loader, while the tiny worker model is owned by the fixture context.

处理：Pass the fixture-owned worker actor explicitly and compare its canonical digest with the trained actor after the production installer ACK.

实测范围：V5 contains the explicit actor parameter; V10 tiny passed the actual installer path.

复用规则：Assert the runtime object that the API actually constructs, not fields belonging to the factory source.

证据：[V53框架资格](../../report/POSTTRAIN_FRAMEWORK_QUALIFICATION_20261210_v53.md)。


## P170 Normalize equivalent typed optimizer configuration at the binding seam

现象：The V4 attempt rejected the live optimizer config after runtime binding with Trainer optimizer configuration changed after binding.

原因：Tuple-valued optimizer settings crossed a typed config canonicalization boundary inconsistently.

处理：Canonicalize semantically equivalent typed tuple values consistently and retain drift-negative tests.

实测范围：V10 recipe target passed 59 current-source CPU tests, including tuple betas normalization and drift controls.

复用规则：Repair typed serialization identity at the boundary; do not drop recipe fields or suppress live drift checks.

证据：[V53框架资格](../../report/POSTTRAIN_FRAMEWORK_QUALIFICATION_20261210_v53.md)。


## P171 Use a changing schedule to test restored next-update LR

现象：A constant learning rate cannot distinguish a correct scheduler restore from a wrong restored epoch.

原因：The earlier two-update comparison used min_lr_factor=1.0, making the schedule constant.

处理：Use the real pinned TorchTitan cosine schedule with min_lr_factor=0.1 and check actual group LR before and after each update, including the resumed step.

实测范围：V10 tiny passed exact model/optimizer/RNG/cursor continuation with the nonconstant LR assertions.

复用规则：A resume fixture must make the state under test observable; constant schedules mask epoch errors.

证据：[V53框架资格](../../report/POSTTRAIN_FRAMEWORK_QUALIFICATION_20261210_v53.md)。


## P172 State method-shell, synthetic-origin, and controlled recovery scope

现象：A tiny train-step/DCP success can be misread as full constructor, live rollout, trusted origin, production worker transport, or service-crash qualification.

原因：The method-shell uses object.__new__, fixed teacher-forced response IDs, synthetic rewards, and a fixture-generated run-origin identity; bridge recovery tests inject controlled local filesystem failures.

处理：Label exact exercised APIs and keep fixture RECOVERING/ACK branches distinct from production-origin, external-worker, process-kill, FSDP/NCCL, and GPU gates.

实测范围：V5 tiny actually runs RLActionTrainer.train_step and real synchronous DCP into an independent tiny worker model; V10 tiny passed continuous-vs-resumed updates. Separate bridge tests cover marker/ACK recovery windows.

复用规则：Do not transfer a fixture's authority, topology, or fault model to a production service claim.

证据：[V53框架资格](../../report/POSTTRAIN_FRAMEWORK_QUALIFICATION_20261210_v53.md)。


## P173 Close fixture-owned checkpoint and journal handles on failure

现象：The earlier tiny test finally block destroyed Gloo but did not close a live checkpoint manager or current/resume journal after an assertion or DCP failure.

原因：The fixture tracked process-group lifetime but not the manager and journal resources it had opened.

处理：Track each constructed manager/loader pair, attempt both manager and journal close on failure, preserve the primary exception with cleanup errors as notes, then destroy Gloo.

实测范围：The tracked cleanup is in V5; the V10 tiny worker completed with no remaining descendants.

复用规则：Failure cleanup must close owned I/O resources without masking the triggering assertion or runtime exception.

证据：[V53框架资格](../../report/POSTTRAIN_FRAMEWORK_QUALIFICATION_20261210_v53.md)。


## P174 启动随机HMAC误进入跨rank运行身份

现象：进程内随机seal若被序列化进DP元数据，相同配置在不同rank也会拒绝。

原因：启动漂移校验码与长期/跨rank语义身份混用。

处理：保留Trainer入口HMAC检查；canonical runtime snapshot仅排除根部瞬态seal，保留所有其他typed字段。

实测范围：独立进程不同seal的真实typed Config/Gloo一致通过；LR与selector不同仍拒绝。

复用规则：跨rank语义身份必须确定性；瞬态启动票据单独验证。

证据：[V53框架资格](../../report/POSTTRAIN_FRAMEWORK_QUALIFICATION_20261210_v53.md)。


## P175 真实ModelSpec回调突破普通JSON快照

现象：TorchTitan dataclass to_dict保留ModelSpec函数，旧JSON适配器不能序列化。

原因：假to_dict夹具掩盖真实typed配置中可调用对象。

处理：按有界typed dataclass遍历并绑定函数module/qualname和源码SHA。

实测范围：真实ModelSpec配置双rank Gloo与Main651/14通过；完整Trainer/GPU未覆盖。

复用规则：用真实框架配置测试接口；可调用实现也属于配方身份。

证据：[V53框架资格](../../report/POSTTRAIN_FRAMEWORK_QUALIFICATION_20261210_v53.md)。


## P176 无缓冲readline造成十亿级小read

现象：源审核仅约1.3MB/s，CPU满核，预计超过原票据超时。

原因：FileIO(buffering=0)逐字节实现readline。

处理：主动停止自有任务、保存partial失败证据；仅JSONL流包64KiB缓冲后新票重跑。

实测范围：17+11独立数据fixtures通过，真实1.608M/14.60GB在383.582s完成；未复用旧partial。

复用规则：对真实量级输入测底层read次数，不能仅用几行JSON夹具判断可扩展性。

证据：[V54](../../report/POSTTRAIN_SELECTED_SCOPE_AUDIT_20261210_v54.md)。


## P177 镜像夹具漏掉真实元数据契约

现象：preflight先因curation SHA字面误差，后因从错误层读取tokenizer身份拒绝。

原因：fixture模拟了不存在的顶层tokenizer字段，混淆pack行和record计数。

处理：从固定curation status取tokenizer，scope逐项对账，独立fixture覆盖真实schema。

实测范围：全部修复在payload前；11项执行器及84个asset stat preflight通过。

复用规则：小metadata预检先定位，不能为通过而放松身份比较。

证据：[V54](../../report/POSTTRAIN_SELECTED_SCOPE_AUDIT_20261210_v54.md)。


## P178 空机械review queue不能替代答案质量

现象：1.608M的结构与精确family未见信号，但98.44%标记NOT_LOCALLY_VERIFIED。

原因：机械合同、校验状态、teacher语义与使用权是不同证据。

处理：保持六gate OPEN，独立建设分层审核、来源卡和rights证据。

实测范围：本次未签发训练release，未把metadata状态称作准确率。

复用规则：明确统计的分母与证明对象，schema通过不等于高质量监督。

证据：[V54](../../report/POSTTRAIN_SELECTED_SCOPE_AUDIT_20261210_v54.md)。


## P179 工具与长序列语言覆盖不能从总量推断

现象：V5 typed tool calls为0，32K候选中文451/53865；额外工具池仍review。

原因：自然长度分桶与下载候选池并不等于正式训练混合。

处理：新增工具数据必须独立审查和准入；冻结短replay/领域/语言floor。

实测范围：未启动正式SFT，没有用自然尾部隐式选择课程配方。

复用规则：对实际被消费的sample与target tokens核对能力覆盖。

证据：[V54](../../report/POSTTRAIN_SELECTED_SCOPE_AUDIT_20261210_v54.md)。


## P180 旧pack manifest缺完整来源与用途绑定

现象：六scope source-asset/use绑定均0/6，尽管实际source/roster一致。

原因：旧候选writer没有新release gate所需的字段。

处理：先绑定真实资产/use集合并补最终数组核验，再生成派生manifest。

实测范围：训练loader仍拒绝缺证据候选；未修改旧manifest或静默赋予资格。

复用规则：数据来源身份、数组身份与release应分别有可核回执。

证据：[V54](../../report/POSTTRAIN_SELECTED_SCOPE_AUDIT_20261210_v54.md)。

## P177 / P180 后续核验（2026-12-10 V55/V56）

当前 Main 完整 680/21 与五项 CPU controls 已通过；稀疏零计数、旧 worker 联合测试与真实 aux metadata shape 已修。六 scope 全量数组机械审核通过，但来源/use、语义与六类 release 未放行。冻结候选的后续改动必须新建目录，不继承旧 SHA 测试。详见 [V55](../../report/POSTTRAIN_FRAMEWORK_QUALIFICATION_20261210_v55.md) 与 [V56](../../report/POSTTRAIN_PACK_ACCOUNTING_20261210_v56.md)。


## P181 JSONL误当JSON数组导致越界读取与海量stderr

现象：prepare-only子进程把jq .[0]用于三个JSONL，其中8k train frame314517524B；工具报告67320444B输出被省略。

根因：文件角色与格式混淆；直接CLI没有在open前执行明确读取范围、字节与输出上限。

处理：停止该读取路径，保留调用与未知字节事实；准备角色分离的有界JSON/JSONL reader，真实资产由root预算执行。

验证边界：报告无文件写入；确切读取/输出量未测。此前正式frame构建成功证据独立保留，不把误读当pilot或SHA验收。reader guard尚待独立资格。

复用规则：先stat并核对角色/cap再open；JSON对象与JSONL单行/流接口分开，禁止用输出token截断代替读取/输出字节预算。

证据：[V57](../../report/POSTTRAIN_DATA_EVIDENCE_20261210_v57.md)。


## P182 正常DCP暂时fence被采样服务误作终止异常

现象：真实spawned cached worker/GRPO方法壳在第二次optimizer更新后的DCP安装遇BrokenPipe。

根因：worker在正常durable-head写入/安装期间继续claim，journal严格拒绝后服务把临时admission fence当fatal退出。

处理：在隔离候选增加专用临时fence状态与继续处理安装Pipe的服务逻辑；ACTIVE身份损坏仍须terminal，不吞所有ValueError。

验证边界：C7实际14PASS/1FAIL，源码稳定无后代。第二次更新后安装未完成；修复尚待实测，未合入Main。

复用规则：训练与采样解耦必须区分正常可恢复背压、暂时fence与身份/数据错误；仅检查ACK结构不等于完整多步生命周期。

证据：[V57](../../report/POSTTRAIN_DATA_EVIDENCE_20261210_v57.md)。


## V58 后续：P181 / P182 / P183 / P184

P181原误读及未知字节事实保留；旧prepare agent因后续递归读取小metadata已park。新reader合成10项与真实tiny producer-selector联合2项通过，尚无真实pilot放行。P182正常DCP fence已在C12 tiny fresh CPU多步链路修复，Main完整700/21和独立controls通过；同次运行恢复和GPU仍待验。

P183：审核器的新测试曾导入旧worker，手写producer-shaped receipt又不符合真实证据合同；用相邻模块路径/SHA强绑定和真实producer联合fixture验证，旧失败保留，不降低validator。P184：initial/refill ordinal0复用了不可变任务ID、cursor和seed；fixture显式域分离后连续三次GRPO/DCP更新通过，journal拒绝重复ID规则保持。

详见[V58报告](../../report/POSTTRAIN_FRAMEWORK_QUALIFICATION_20261210_v58.md)及机器案例库。


## V59 / V60 后续核验

P181有界147条hash-only定位已通过，原始回答/mask与语义未读；P182补齐ACTIVE/pending恢复、原子claim和服务/preclaim一致性snapshot实测，Main704/21通过，GPU与高吞吐异步仍OPEN。P183保留fake合同漂移、递归包装、plan/返回字段和stat别名等联合测试经验，不把fixture失败误判成真实数据错误。

P185：原pilot仅E_INTERNAL、异常类型与bytes未知；独立合成证明Python行号set在128MiBAS下MemoryError，改有界bitmap后160万ordinal压力与实际147定位通过。流式扫描必须同时约束跨行状态，失败路径记录实际读量。见[V59](../../report/POSTTRAIN_PILOT_FRAME_AUDIT_20261210_v59.md)/[V60](../../report/POSTTRAIN_FRAMEWORK_QUALIFICATION_20261210_v60.md)。


## V61：真实mask、审核校准和共享目录恢复

19条实际源→pack匹配已通过；P186/P187覆盖执行器真实headroom/后代PID语义与main首条manifest初始化。P188保留初标和root异议，既记录内容缺陷，也记录审核误判及两次有界读取的原因。P189恢复了误写的README，训练代码/数据未触及。

详见[V61报告](../../report/POSTTRAIN_SELECTED_MASK_AND_SEMANTICS_20261210_v61.md)。完整错误状态与适用范围见机器案例库，不以最新成功覆盖旧失败。


## V62：严格工具JSON、诊断默认语义与真实模型规模

P190在Main709/21范围修复；P191在隔离85/14范围修复但未进入Main；P192仍是64MiB/CPU/DP1的静态规模阻塞，没有1.52B失败作业或GPU资格。详见[V62](../../report/POSTTRAIN_TOOL_JSON_CONTRACT_20261210_v62.md)。


## P193 裸模型哈希遗漏真实actor参数命名空间

**症状：** V5实际spawned baseline安装3项均被weight digest拒绝；方法fixture曾通过。

**根因/未知项：** 替换模型用裸key哈希，journal用真实RLTitanActor core.* key；fixture未覆盖producer namespace。

**处置：** 复用canonical-prefix tensor digest；重复ACK重hash当前字节，区分实际SHA与缓存字段；故障注入命中worker自身与actor DCP负载。

**验证与范围：** 真实tiny GRPO→DCP→child实际digest→ACK和损坏负载保旧head通过；旧2/3、8/2等失败保留。

**可复用规则：** 跨组件identity需用真实producer与consumer联合校验；改变副本或无关文件字节不是有效故障注入。

证据：[V63](../../report/POSTTRAIN_SHADOW_DCP_AND_REVIEW_BINDING_20261210_v63.md)。


## P194 LLM内容结论附错样本身份

**症状：** 10条私有二审中内容描述与文件投影错位，修复身份后仍有语义过度解读。

**根因/未知项：** 自由列表标签未强绑定filename/record/hash；身份对应与语义正确被混为一谈。

**处置：** 旧统计作废；新增纯内存身份和Unicode span合同，root另作私有机械核对并剔除不实counterexample。

**验证与范围：** 合成12项、私有10条机械绑定；没有据此修改原数据或签发语义truth。

**可复用规则：** 每个标注携带不可混淆的样本身份和源引文；引文存在也不能证明解释正确。

证据：[V63](../../report/POSTTRAIN_SHADOW_DCP_AND_REVIEW_BINDING_20261210_v63.md)。


## P195 遗漏legacy资产回执导致重复下载

**症状：** 同rev/SHA xLAM此前60000条review已存在，root又下载96,116,570B并probe1MiB。

**根因/未知项：** 仅检索顶层download lock，遗漏历史报告与attempt目录下的已核验资产。

**处置：** 停止重复全量转换；旧源stat匹配历史扫描后仅删除新副本，保留回执并建立known-asset索引。

**验证与范围：** 清理逻辑96,116,570B、清理payload读取0；旧源未重hash，新增独特数据0。

**可复用规则：** 下载前先对齐历史报告和资产catalog；未在单个lock出现不等于未下载。

证据：[V63](../../report/POSTTRAIN_SHADOW_DCP_AND_REVIEW_BINDING_20261210_v63.md)。


## P196 Pipe同步发送和半帧接收越过RPC超时

**症状：** send_bytes无发送deadline；poll后recv_bytes仍可因半帧等待，status迟到响应可污染后续RPC。

**根因/未知项：** 将poll可读误当完整消息；socket dup共享flags与cleanup失败、fixture READY顺序缺少合同。

**处置：** shadow双向精确有界帧+单调deadline；超时或坏帧关闭端点并terminal pool；恢复flags失败failclosed；测试startup与RPC分开。

**验证与范围：** 真实spawned发送背压、header/payload部分帧、status迟到、FD/flags/cleanup故障检查；当前Linux/Python范围。

**可复用规则：** 超时覆盖完整传输且失败连接不可重用；fixture就绪握手先于请求，不把进程启动混入RPC测量。

证据：[V63](../../report/POSTTRAIN_SHADOW_DCP_AND_REVIEW_BINDING_20261210_v63.md)。


## P197 worker保留工厂原模型与deepcopy形成额外驻留

**症状：** worker长寿命局部model与owned deepcopy同时存在，shadow替换时可能额外保留第三份模型。

**根因/未知项：** 只核算active/shadow对象状态，忽略服务栈帧对工厂模型的强引用。

**处置：** 短函数构造owned worker并释放工厂临时模型；READY从owned模型计算身份。

**验证与范围：** tiny原模型/参数weakref在服务边界前不可达；隔离及Main755/29通过，大模型RSS/HBM和启动峰值未测。

**可复用规则：** 资源核算要追踪引用所有者和生命周期；对象释放与allocator/RSS回收分别验证。

证据：[V64](../../report/POSTTRAIN_BOOTSTRAP_AND_ASSET_REUSE_20261210_v64.md)。


## 2026-12-11 00:46 半日跟进：P018 / P019

同c5bc/sourceAF54，204500步/857735168000labels（88.769083%），4K decay。818份原生控制回执/20452LR复核通过，非重复全浮点扫描；最近200k→202k→204k九域宏CE2.191683292→2.186519146→2.180730104，九域端点均降低，宏CE−0.499761%。这是固定heldout点估计进展，旧单域回升原因仍UNKNOWN，不称因果修复。exp宏CE约8.85只是域PPL几何均值，非corpus PPL；逐文档CI与新公开最终能力P019仍OPEN。train batch loss2.08425来自不同batch，不与上次单点直接推断退化。八卡99–100%/59–73C/ECC0，旧failcnt4未增；余4.409659天/总30.007855天/Dec15T10:35UTC预测含未执行长阶段，不保证。见[实际半日复核](../../report/PRETRAIN_HALF_DAY_REVIEW_20261211T0046.md)。


## 2026-12-11 12:46 半日跟进：P018 / P019

同c5bc/sourceAF54，208500步/874512384000labels，4K decay。834份原生控制回执/20854LR复核通过，非重复全浮点扫描；最近204k→206k→208k九域宏CE2.180730104→2.176278591→2.170858860，九域均降低，宏CE−0.452658%。固定heldout点估计，旧单域回升原因仍UNKNOWN；域PPL几何均值非corpus PPL。逐文档CI与最终能力P019仍OPEN。八卡98–100%/59–72C/ECC0，旧failcnt4未增；余3.851041天/总29.949381天/Dec15T09:11UTC预测含未执行长阶段，不保证。见[实际半日复核](../../report/PRETRAIN_HALF_DAY_REVIEW_20261211T1246.md)。


## 2026-12-12 00:46 UTC 半日跟进：P018 / P019

212520 updates、891.373486080B labels（92.2504%），4K decay；九域宏CE 2.162971735，九域较208000步均改善；train loss 2.0342、grad 0.1778，每卡 48519 tokens/s，八卡 98–100%、ECC0、无监督告警。850份原生控制回执、21254个实际LR标量复核通过，非新全张量finite扫描。预计包含尚未启动16K/64K余3.29天、总29.89天，预计2026-12-15T07:49:16.083696+00:00；预测非保证。固定heldout64样本/域点估计，无逐文档CI，最终下游能力待验。域PPL几何均值8.69694，非corpus PPL；历史单域回退原因仍UNKNOWN，旧failcnt4未增。[实际报告](../../report/PRETRAIN_HALF_DAY_REVIEW_20261212T0046.md)。


## 2026-12-12：审核工具与长阶段观察器边界

### P198 临时查看通道不完整及物理文件名误当逻辑身份

症状：NameError、stdin EOF、工具截断和磁盘/逻辑名不一致阻断候选审核；过宽的正确/错误标签被撤回。

根因/范围：多套临时查看流程和完整性假设；V3把物理basename与canonical filename强制相等，早期root失败触发点UNKNOWN。

处置：统一摘要固定的分片显示与外部digest重建；V4分离物理路径和逻辑字段；双向quote绑定，候选保持review。

验证：28/14/11隔离fixtures分别通过；实际三个候选完成显示/绑定，但语义真值和producer归因未放行。 状态：`FIXED_MECHANICAL_PIPELINE_NOT_QUALITY_RELEASE`。

复用规则：完整显示、身份绑定和语义正确性分开验收，source-fidelity应有输入/输出证据。

### P199 总wire上限晚于输出积累，资源拒绝迟到

症状：V1通过10个原fixtures，但独立审查发现输出可先积累超过8MiB再拒绝。

根因/范围：总wire预算只在循环结束计算；V2新增测试spy也误计了无packet_sha256的hash-body。

处置：V3逐包编码后、append前累计拒绝；spy仅计具有非零字符串packet_sha256的最终包。

验证：V2夹具静态问题未运行；V3fresh11fixtures通过，阈值跨第二包时停止序列化。 状态：`FIXED_11_SYNTHETIC_AND_ACTUAL_BOUNDED_VIEW`。

复用规则：资源预算应在分配/积累前约束；回归同时验证停止后不再继续生成。

### P200 durable发布后外围资源断言失败不能重写成整体成功

症状：controller0并发布2候选durable bundle，外围ru_maxrss断言失败，outer1。

根因/范围：未隔离阶段/进程树的最大RSS口径；旧峰值具体阶段UNKNOWN，无baseline不能认定为继承或误报。

处置：保留旧失败与bundle；新票据/新输出显式复核，使用已有owned进程树采样和原AS/内存门槛。

验证：新执行器14合成测试；实际2+1绑定outer/child均0，无子进程；采样RSS不是连续峰值。 状态：`FIXED_NEW_OWNED_QUALIFICATION_OLD_CAUSE_UNKNOWN`。

复用规则：发布状态、功能返回值和外围资格分别记录；可见输出后不要盲目重试或回写旧PASS。

### P201 4K半日观察器不能验收16K/64K

症状：旧reviewer固定4096状态、验证路径和4K顶层LR，阶段切换将要求人工分析。

根因/范围：该工具的设计范围仅4K；加载long状态不等于实际校验各阶段。

处置：冻结训练代码；准备阶段身份/receipt/LR观察器，保留操作检查与四组能力门禁分离。

验证：仅源码审查；尚无本轮16K/64K运行资格，不把4K PASS迁移。 状态：`OPEN_STAGE_AWARE_OBSERVER_REQUIRED`。

复用规则：观察器也有阶段与数据合同；拒绝旧证据比跨阶段继承PASS可靠。

### P202 source-only搜索意外纳入运行证据与广泛build路径

症状：rg误含data/health，860行输出截断；又广搜build Python，实际读取文件与字节UNKNOWN。

根因/范围：未把检索范围限制到显式源文件清单。

处置：立即停止任务，拒绝从污染上下文继续生成合同；不公开原始输出/lease；后续按已固定源清单读取。

验证：无新合同文件写入，无运行资格；早先冻结source review独立保留，不重复搜索取证。 状态：`CONTAINED_NO_RUNTIME_QUALIFICATION`。

复用规则：源代码、动态运行数据和私有样本检索必须有不同显式allowlist；未知I/O计数不能写0。

详细证据见[V65](../../report/POSTTRAIN_REVIEW_TOOLING_20261212_v65.md)。私有样本、标签、locators和控制密钥未发布。

### P203 源码摘要一致但清单大小和绝对路径过期

症状：13项源清单中一条bytes错误、三条旧绝对路径不存在，固定清单复制中止。

根因/范围：旧元数据未经实际路径和字节重新核验；源码内容SHA均未变化。

处置：按显式清单重建新manifest，路径改为真实repo位置，逐一核验13项实际SHA和bytes；保留旧失败。

验证：13项实际SHA均匹配旧声明；1大小修正、3路径重定位，不是训练源漂移。 状态：`FIXED_METADATA_REBASED_SOURCE_HASHES_UNCHANGED`。

复用规则：路径、字节数与内容摘要都要校验；修元数据不能被写成修复训练代码。

### P204 独立参考误用交错布局导致虚假RoPE大偏差

症状：V2 CPU探针实际观测Q/K误差约3.8–5.2，配对norm也偏离。

根因/范围：参考和norm都采用交错布局，生产实现为split-half；原自检镜像了同一错误。

处置：保留V2实际观测，V3改用Complex128乘法和零相位/quarter-turn独立锚点，重新受限执行。

验证：V3实际production CPU函数在4K/16K/64K有限、44维suffix不变，4参考不变量通过；数值阈值/GPU/能力未签发。 状态：`FIXED_REFERENCE_CPU_RECHECKED_NOT_GPU_ADMISSION`。

复用规则：参考不能只换写法；用物理或代数锚点独立验证布局和配对，异常先定位再改训练代码。

### P205 运维源码中的控制字面量进入内部工具输出

症状：root读取指定运维helper时，内部工具输出包含本地控制字面量。

根因/范围：只按源码路径白名单，未先考虑运维源码含运行控制信息。

处置：不复制该源码或输出到Git/CAS，不重复打印值；后续用值不外显的AST依赖筛选，不改变活跃lease。

验证：公开报告仅记录aggregate事件，无控制值；未作新的运行资格或控制操作。 状态：`CONTAINED_PRIVATE_TOOL_OUTPUT_NO_PUBLICATION`。

复用规则：source-only不等于无敏感信息；运维源码先提取允许结构，禁止全量显示或盲目归档。


## 2026-12-12 12:46 UTC 半日跟进：P018 / P019

216520 updates、908.150702080B labels（93.9867%），4K decay；九域宏CE 2.157429695，九域较212000步均改善；train loss 2.05058、grad 0.1743，每卡 48354 tokens/s，八卡 98–100%、ECC0、无监督告警。866份原生控制回执、21654个实际LR标量复核通过，非新全张量finite扫描。预计包含尚未启动16K/64K余2.74天、总29.84天，预计2026-12-15T06:31:06.940629+00:00；预测非保证。固定heldout64样本/域点估计，无逐文档CI，最终下游能力待验。域PPL几何均值8.64888，非corpus PPL；历史单域回退原因仍UNKNOWN，旧failcnt4未增。[实际报告](../../report/PRETRAIN_HALF_DAY_REVIEW_20261212T1246.md)。


## P206 单rank更新抛错而peer仍返回UPDATED

**症状：** 双Gloo实际反例中optimizer异常仅终止rank0，rank1返回UPDATED。

**根因：** 原生更新对optimizer/hooks/scheduler的局部同步异常缺少跨rank错误汇合。

**处置：** 四个阶段使用既有collective错误协议；任何rank失败后废弃整个Trainer并fresh restore，不原地继续。

**验证与范围：** 五种注入/十rank结果独立通过，并进入Main772完整CPU回归。局部参数可能已变；无回滚或NCCL/CUDA异步故障保证。

**复用规则：** 分布式成功必须共同确认；不能把局部异常当作整个step没有改变参数。


## P207 全padding rank的local max loss出现NaN

**症状：** 全局update有真实targets，但rank0 local target count为0时MAX输入NaN。

**根因：** 原生诊断按local valid token数归一化，0/0；全局CE和梯度目标本身正确。

**处置：** 独立SFT后端仅在local count为0时使用zero作为MAX中性值。

**验证与范围：** 实际双Gloo/DDP/CE/AdamW检查SUM/MAX有限、preclip梯度和更新后参数与串行参考一致；非完整Trainer/GPU/FSDP。

**复用规则：** global非零不推出每rank非零；逐rank零监督边界必须进入真实collective测试。


## P208 共享文件系统目录rename失败及ready检查顺序错误

**症状：** 源码准备A1遇EPERM；A2 fallback在ready生成前要求ready存在；两次均未发布可用后端。

**根因：** 本地目录原子rename假设不适用于共享FS；pre-ready与post-ready校验没有分清。

**处置：** 独占创建输出、校验复制、最后写ready；pre-ready校验显式不要求ready；已有目录拒绝覆盖。

**验证与范围：** 实际A3准备374源码成功；独立fallback/既有输出/额外源码/pyc/symlink控制及Main772通过；ready不构成训练release。

**复用规则：** 发布协议须适配真实FS语义，最后commit marker之前不能要求marker已经存在。


## P209 真实Trainer构造诊断受fixture与CUDA设备选择阻塞

**症状：** A1缺SFT import path、A2漏导入helper、A3缺LOCAL_RANK；修正后A4到达真实TT CUDA set_device并失败。

**根因：** 前几项属于诊断fixture/启动环境遗漏；CUDA构建选择cuda，隐藏设备并不会自动使Trainer变成CPU实现。

**处置：** 保留所有实际失败；只修fixture/import/单rank启动env，不修改活跃PT后端、全局设备函数或GPU可见性以伪造通过。

**验证与范围：** CPU Linear FSDP2 probe另有PASS；A4未构造模型、未到provider/update/DCP恢复。完整constructor/GPU canary保持OPEN。

**复用规则：** 方法壳、CPU FSDP小探针和完整Trainer是不同证据层，不能互借资格。


## P210 测试收集改变sys.path导致spawn子进程加载旧后端

**症状：** Main初次756/29、3失败：两个production fixture没有声明vendor首路径；一个Gloo child输出stock NaN而隔离测试已通过。

**根因：** 四份RL测试默认无条件将安装stock后端前插；父进程模块已缓存，spawn重新导入产生源码身份分叉。

**处置：** 默认根据实际import spec选后端；production fixture明确首路径；每个Gloo rank校验与父进程trainer路径/SHA一致。

**验证与范围：** 三项定向PASS；最终Main772/29PASS。未放宽source validator。早期无效diff/fixture失败保留，不归因为训练实现。

**复用规则：** 父进程import缓存不能证明spawn输入；组合测试须验证实际子进程来源而非只看PYTHONPATH。


## P211 配置声明vendor但启动器没有优先加载

**症状：** 配置source_roots含专用后端，launcher仍只前插四个adapter/env路径，可能导入stock后被strict校验拒绝。

**根因：** 运行身份声明与实际import路径设置脱节。

**处置：** parent/fresh worker都在导入前选取已展开配置首路径，缺失/无效路径提前拒绝，保留严格源码校验。

**验证与范围：** 四个fake-module实际subprocess preflight通过，再纳入Main772；假后端测试不等于真实GPU启动。

**复用规则：** 配置声明依赖必须直接决定导入，不能要求额外手工PYTHONPATH补救。


## P212 抽审工具的receipt形状及负控fixture先决条件遗漏

**症状：** V1静态将catalog identity arrays与stat dict混同，use枚举假设无来源保证；V2实际12项中receipt替换负控先被private output根校验挡住。

**根因：** 结构合同适配不完整；合成负控没有满足临时私有输出路径先决条件。

**处置：** V2分开receipt arrays/current stat，撤销无依据use枚举；root V3只修负控临时输出根mock，worker字节不变。

**验证与范围：** V3实际12项完整合成76行/预算/篡改/错位/发布失败PASS；实际76样本未读。失败partial目录保留0700隔离且无最终bundle，不计已审样本。

**复用规则：** 负控必须先满足无关先决条件，再证明命中目标门禁；内容审核与抽取机械正确性分开。


## P213 来源调研的配置歧义与split泄漏推断撤回

**症状：** 初稿将OpenR1 data路径当成configuration歧义，并将下载UltraChat test_sft视为可能训练泄漏。

**根因：** 没有先核对实际acquisition revision的官方YAML与最终治理/loader split路径。

**处置：** 以实际revision README确认OpenR1 default；确认UltraChat upstream test识别、holdout传播与final loader筛选，撤回初稿推断。

**验证与范围：** 来源卡V2保留原V1修正轨迹；仅官方metadata与源码链证据，无新全池数据重扫/quality/use放行。

**复用规则：** 下载清单不等于训练选中集；来源config和污染结论须沿实际版本与最终reader检查。


## P214 外层源码pin快照重复读取实际selector元数据

**症状：** 元数据seed worker按一次读取224315B成功，但外层runner将两份实际metadata列入source_pins，before/after快照各再读一次。

**根因：** 只计worker ledger，没有将runner源码快照中的实际asset metadata读取计入新256KiB总预算。

**处置：** 明确原总实际metadata读取672945B超过262144B；原私有seed/状态隔离，不继承预算PASS。修正为实际asset不列outer sourcepins，已pin worker内部SHA/FD单次读取，并在独立新票据重新准备。

**验证与范围：** 新票据实际worker读取224315B，外层0次actualasset hash，exit0/pins stable/nochildren；原违规不追溯授权。两次源payload、旧QA、索引、数组读取0。只是元数据准备，不是76条内容审核或正式release。

**复用规则：** 读取预算覆盖wrapper/preflight/postflight/worker全部层；sourcepins只能包含代码或显式计入预算的asset，不能隐含重复hash。


## P215 仓库审计全量捕获Git blob stdout导致128MiB下OOM

**症状：** 128MiB AS发布审计在subprocess.communicate的stdout join抛MemoryError，输出JSON为空；后续解析空输出亦失败，未作commit/push。

**根因：** 一次性请求并接收全部暂存Git对象，随后再次拼接，内存随仓库总量增长。

**处置：** 保留原失败；改为每次请求一个OID，严格验证header/body framing，以64KiB分块扫描、256B carry跨块匹配凭据模式，超20MiB仍拒绝，清理仅限自有git子进程；不提高内存限制。 隔离环境因缺少原Git信任配置而两次提前拒绝；经只读profile对照后使用仅列本工作区的临时GIT_CONFIG_GLOBAL，用户全局配置未改。

**验证与范围：** 独立10项标准库fakeIO测试通过，含虚拟超20MiB、跨块secret、截断/非法header与body、错误OID/type及非零returncode。候选largest测试的静态顺序断言在首次执行前修正。新增Main完整782项/32子检查通过、294repo pins稳定；实际3282个blob/59169230B在128MiB限制下通过，RSS最大43798528B；最终文本更新后再核最终tree。

**复用规则：** 流式处理不仅约束数据worker，也要约束subprocess stdout捕获；检查进程exit和非空有效回执后才解析结果。


## P216 交付SHA后同目录继续修改导致中间测试源码无法复原

**症状：** root按首次runner/test SHA实际执行13项合成测试，before/after pins稳定；交付agent随后将同目录改为另一版本，原runner/test精确字节未冻结。

**根因：** 草稿完成消息与最终freeze边界不清，root在最终交付停止前执行且未先保留不可变副本。

**处置：** 中间13结果仅保留原SHA/范围，不继承最终版本；逆向恢复只恢复README，runner/test明确UNKNOWN。最终源复制只读目录并CAS冻结，重新13项合成通过后才执行真实源抽取。

**验证与范围：** 最终runner SHA5f5881f46ef2cf4064c670d39f03ef5fe14c2f3ba0ac6c74dbc61afe775ccc2d，新13项PASS；真实76抽取仅使用此版本。没有使用中间runner读取真实数据，没有补造旧字节或资格。

**复用规则：** 先冻结精确字节，再交付并执行；发布SHA后任何编辑必须新目录。稳定hash证明一次运行输入一致，不自动保存历史字节。

P212补记：root签票时完整stat equality含atime，读文件本身更新atime后误拒绝。新目录改用dev/inode/size/mode/nlink/mtime/ctime；原失败只读95404B元数据，源payload0，后续单独新签票及抽取成功。

## P217 源码读取预算必须计入重复读取和先决 stat

**症状：** 旧16KiB许可对应23,151B源码；联合准备中累计逻辑读取259,294B超过原102,400B。后续另有fstat先于lstat的流程偏差。

**根因：** wc是否读取完整正文没有syscall证据；sed无提前退出及重复hash/import却未逐项计账。

**处置：** 原偏差保留；新任务前瞻签累计2MiB范围，root重新以先lstat、O_NOFOLLOW、稳定FD和明确次数处理。

**验证与范围：** 这些步骤没有读取实际训练payload/旧私有QA；wc读量记UNKNOWN 0..23151，不补造精确轨迹或追溯授权。

**复用规则：** 把视图、复制、hash、import所需读取分层记账；一次FD绑定不替代约定的先stat，最好使用统一有界reader。

## P218 逻辑JSON哈希不能替代实际带LF文件哈希

**症状：** renderer自测可过，联合extractor却因projection SHA不一致失败。

**根因：** 一侧对canonical object算SHA，另一侧对canonical JSON加LF后的文件算SHA。

**处置：** 明确object/file/packet/projection哈希域，先固定只读源码，再修复LF并重新联测。

**验证与范围：** baseline14项13OK1FAIL；修复14PASS，随后76实际包机械渲染完成，非语义release。

**复用规则：** 外部身份必须绑定准确序列化字节，不能依靠两端分别自洽的测试。

## P219 有引用和高置信度仍可能误判任务语义

**症状：** 首批12条初审和root仅7条标签一致；旧候选契约还接受消息变化后的旧哈希。

**根因：** 未分清fiction、示例编辑、固定域与未声明边界；最终答案与reasoning被合成单一标签，旧schema丢字段。

**处置：** 保留完整消息、五轴与task mode，引用中央复核，重算当前messages及外部包哈希，拒绝bool/int身份别名。

**验证与范围：** 实际14条暂记8C3I3U，非gold/总体错误率；新版结构14PASS；数据没有被自动删除或放行。

**复用规则：** quote PASS只证明字符串位置；先判任务与前提，不能以新增细节直接判幻觉，也不能用最终正确掩盖推理问题。

## P220 工具调用进入loss而补充函数定义留在metadata

**症状：** 真实adapter→默认packer合成反例缺函数定义；后续检出共享recipe字典、定义中的聊天token和falsey非列表调用。

**根因：** 仅messages被编码，supplemental schemas未注入；可变绑定被共享，metadata绕过聊天边界及类型检查。

**处置：** 默认packer和generation共用V4处理；system定义不计loss，canonical spec绑定、幂等与counts守卫、HTMLsafe转义、list/null检查及返回副本。

**验证与范围：** 独立19+1+最终3项；Main832/32通过。真实影响比例UNKNOWN，复杂schema待审，自然V5 typed pool0；未改PT环境/模板。

**复用规则：** 测试真实adapter到pack和生成共同路径；同时验证输入可见、loss mask、旧缓存身份、原记录不变与错误类型拒绝。

## P221 只测假Tensor不能证明实际RNG序列化可解析

**症状：** 初版真实tiny tensor在GLOBAL前拒绝；后续纯stdlib格式候选12项出现3个Torch正例错误。

**根因：** Tensor/Storage回调职责与NumPy BUILD未覆盖；通用64bit cap又拒绝legacy文件合法magic。

**处置：** 用独立本地合成writer格式，受限wrapper输出descriptor；仅首header精确magic例外，保留尺寸/分配前边界和128MiB限制。

**验证与范围：** 4格式正例、8原负例与3独立负例共15PASS，峰值21737472B；无真实RNG/checkpoint/GPU读取，非engine恢复资格。

**复用规则：** 依序区分source推断、已知格式正例、真实状态和恢复；不能把post-allocation检查称作分配防御或以放宽白名单换PASS。

## P224 隔离清单绑定在CLI丢失且新旧schema共享字段误判

**症状：** 源scope已声明隔离pins，漏传或改换CLI registry仍可产生candidate；新schema verifier又拒绝旧清单共享的source_output_sha256。

**根因：** 只验证局部helper，未完整传递源身份；新旧字段差集包含旧共享字段。

**处置：** scope/producer/materializer/packer/release绑定registry与四外部SHA；区分真正unbound与partial绑定，修复legacy共享字段集合，保持schema1。

**验证与范围：** 初29项2FAIL/1ERROR保留，修复33PASS、真实packer7、producer27、真实Tokenizer/CLI8；合入Main完整914/54。实际私有registry与数据release仍按独立回执。

**复用规则：** 先测完整消费路径及legacy正例，再测漏参、替换清单和重哈希roster；SHA的相同字符串类型不代表相同语义。

## P225 真实factory拒绝bare module依赖且资源交接有租约窗口

**症状：** 5项真实typed factory实验均在依赖解析前失败；初H0只在取得租约前检查handoff。

**根因：** 把module字符串传给module:attribute API；检查与持有资源之间缺少重验证。

**处置：** 改真实callable selectors，Main按项目位置派生根目录；持RunLease后完整重查identity/output/roster，覆盖dispatch和清理；测试恢复模块缓存。

**验证与范围：** 真实source/origin publisher/Config/seal5PASS含3sub，生命周期及真实临时RunLease14PASS；Main914/54。无实际GPU/fullconstructor/online吞吐资格。

**复用规则：** 用真实factory验证声明，不以mock dispatch证明构造可达；持有lease后重新核验会变化的完整状态。

## P226 stage摘要字段、raw与normalized字典键及FD生命周期不一致

**症状：** collector引用未赋值source_bytes和V3未输出字段；metadata builder首轮8PASS/4FAIL，raw authority错误查shards键。

**根因：** 跨层结构契约未逐字段对齐；目录FD创建后部分stat异常未纳入finally。

**处置：** 沿权威training selector和已验证identity绑定；修raw checkpoint.shards及normalized config/reference aliases；精确extent读取、有限identity float与exact整数分开；pre-read异常也关目录FD。

**验证与范围：** 独立collector19/6、修复builder12/3；可移植公开组合快照31/9通过。无实际PT/native/训练RNG读取，全tensor finite/engine/current attempt归属仍OPEN。

**复用规则：** 先证明真实合成正向CLI可达，再让每个负例触达目标边界；生成票据不等于授予执行权限。

P226 发布补验：stage collector尾部空格清理改变了确切字节，collector的旧V3硬pin导致30/31回归拒绝；同步SHA后新attempt31/9通过。源码格式变化同样必须传播依赖pin并重新验证，不能借旧PASS。

## P227：长阶段已运行，ETA顶层仍停留4K

16K1710步时旧ETA顶层仍取4K终点、旧loss和旧metric age；这可能制造停滞误报。Root按chain的seq_len选择当前stage，绑定run/attempt/config/identity，并用16K实际日志、验证、LR与native计数复核。新快照只给训练更新ETA，未独立预算的最终能力评测保留UNKNOWN；不改hot observer/114闭包。[实测与限制](../../report/PRETRAIN_HALF_DAY_REVIEW_20261213T0046.md)。完整finite/RNG engine/origin/capability仍OPEN。

## P228–P231：真实构造、producer产物、跨层预算与测试设备

P228已修复tiny loader/DCP manager构造接口，完整Main918/54；P229真实报告CLI helper8/2通过，但actual family/subset尚未就绪；P230 root外部绑定B+C+W预算链公开33/9，actual P201仍OPEN；P231真实train-loop的Gloo硬件适配已测2项，meta工厂守卫首轮失败保留，改为ATen分配前检查的新3项已通过。[详细发现、旧失败与实测边界](../../report/POSTTRAIN_FULL_LOOP_AND_DATA_EVIDENCE_20261213_v71.md)。


## P232 数值测试自身的next-token标签和loss接口不正确

**现象**：SFT草案比较同token目标；首轮真实执行1PASS/1FAIL，普通CE没有set_lm_head。

**根因**：把目标函数两条路径一致误当成next-token语义已成立，且混淆普通CE与实际chunkwrapper接口。

**修复**：执行前修正shift/跨段mask，改用正式ChunkedLossWrapper，加入allignore chunk、独立优势及非零参数梯度检查。

**验证与范围**：修复后独立2PASS，真实DCP交接3PASS，两文件纳入完整Main923/54；无实际1.52B/GPU或父权重。

**可复用规则**：先验证oracle目标语义与真实入口API，再对loss/gradient；两份相同错位不能证明正确。

见 [V72报告](../../report/POSTTRAIN_OBJECTIVE_AND_DATA_INTEGRITY_20261213_v72.md)。


## P233 完整父池的revision、branch和课程路径被草案错误假设

**现象**：草案仅准64hex revision和SFT路径；固定24小时测试票又违反1小时有效期，搬移相同record的课程路径未逐条核对。

**根因**：未完整对齐生产schema/全pool组成和实际file-cohort语义；控制器的source/metadata预算与worker文件extent也需分开。

**修复**：40–64hex、SFT/RL全pool、动态短ticket、完整canonical相等、逐record branch/stage/split/source路径绑定；32GiB内保留16MiB outer控制预算。

**验证与范围**：公开位置18项合成CLI/内存/预算/FD/改写/路径负例通过；实际29.21GB扫描尚未开始，独立512MiB执行器仍待资格。

**可复用规则**：从真实schema和producer产物推导checker；subset成员相同还须防止训练课程/split路径重标。

见 [V72报告](../../report/POSTTRAIN_OBJECTIVE_AND_DATA_INTEGRITY_20261213_v72.md)。


## P234 审核标签看似一致而原文引用、字段与索引约定不一致

**现象**：8条review的19处引用首轮3错，修订仍1错；reasoning/content字段混淆、语法或markup改写、自定义1-based与公开0-based occurrence混用风险。

**根因**：模型复述不能作为逐字quote；审核view与正式source-bound packet是不同契约，JS Number还会舍入纳秒stat。

**修复**：保留失败私有产物，root以原文短literal另出候选；Python任意精度整数比较stat；显式pointer/occurrence适配，分别记录semantic标签与source-authority状态。

**验证与范围**：独立adapter16项通过；实际19个VIEW_ONLY locator经root修复后通过，7/8预adjudication标签一致；非expert gold/总体质量/正式source绑定或release。

**可复用规则**：引用必须逐字段逐字定位；不要根据猜测改markup；hash匹配只能证明字节，不能授予来源权威或语义gold。

见 [V72报告](../../report/POSTTRAIN_OBJECTIVE_AND_DATA_INTEGRITY_20261213_v72.md)。

## P235 stdout 与提前退出可以伪造函数返回奖励

**现象**：旧函数grader允许自定义repr伪造；进一步实测打印YF_RETURN并提前exit仍得reward1，实际函数没有返回。

**根因**：候选stdout和exit0被当成可信完成证据；类型检查不能证明检查路径真正执行。

**处置**：移除不可信wrapper；literal调用在执行前GRADER_BLOCKED/None，合法gold也review，旧PASS不能进入candidate；保留数学/stdio。

**验证与范围**：旧实现攻击回归0PASS/1FAIL，reward1.0与预期None冲突；新专项150/6、Main968/54通过；可信函数判题器尚未实现。

**可复用规则**：错误答案0、可信完成、不可评分None须分开；不以打印、exitcode或同进程nonce证明函数返回。

见 [V73报告](../../report/POSTTRAIN_CONTEXT_AND_REWARD_GATES_20261213_v73.md)。

## P236 规范化丢掉非文本上下文且打包可绕过review

**现象**：旧adapter可丢image字段；仅metadata审核标志不一定阻断直接pack，缺工具定义仍可能被消费。

**根因**：字段规范化与审核/实际packer入口未共同闭合；部分决策覆盖上下文原因。

**处置**：保留context原因到adapter/quality/packer；重新校验完整SFT消息与工具定义、损坏审核状态；生成prefix保留。

**验证与范围**：旧链路两项已知合成负例复现；新实际adapter/packer和完整Main968/54通过，实际语料影响与重建仍待验。

**可复用规则**：测真实adapter到pack，不只测helper；丢失原字段必须从raw重建，不能靠旧canonical hash宣称重审。

见 [V73报告](../../report/POSTTRAIN_CONTEXT_AND_REWARD_GATES_20261213_v73.md)。

## P237 新配方没有贯穿scoped producer与CLI源码镜像

**现象**：完整回归16FAIL/958PASS，scoped producer仅接受v4，materializer测试镜像锁旧tool实现且缺新helper。

**根因**：只更新运行时helper，遗漏静态AST契约提取与实际CLI的显式源码依赖闭包。

**处置**：producer精确支持v5并分开spec/implementation SHA；补齐镜像依赖，保留旧v4、假hash、漏registry拒绝。

**验证与范围**：失败完整保留；修复后150/6专项含实际tokenizer/reader/materializer/packer，完整968/54通过。

**可复用规则**：变更recipe须逐个验证生产者与消费者；精确源码pin不能只改字符串跳过负例或自动继承旧缓存。

见 [V73报告](../../report/POSTTRAIN_CONTEXT_AND_REWARD_GATES_20261213_v73.md)。

## P238 外层源码pins没有完整随数据产物移交

**现象**：部分producer status、audit与pack未包含完整可消费的处理代码来源；reader主要验证数据hash/shape，旧文本可能满足结构检查。

**根因**：作业进程的源码绑定与可转交给后续消费者的产物来源证书不是同一层。

**处置**：保持正式数据门禁关闭；准备逐阶段完整implementation closure与消费者拒绝旧证书，并计划raw→global→curation→audit→pack重建。

**验证与范围**：仅公开源码审查，NOT_RUN；实际29GB内容读取0B，未给旧artifact补新pins，没有正式release。

**可复用规则**：源策略改变后，consumer必须核验完整keyset、current source和上游身份；禁止给旧PASS后补标签升级。

见 [V73报告](../../report/POSTTRAIN_CONTEXT_AND_REWARD_GATES_20261213_v73.md)。

## P239 只绑定本阶段无法在祖先实现变化后使下游产物失效

**现象**：本阶段源码与上游旧摘要一致时，祖先清洗策略已变仍可能消费旧产物；新增scoped候选还曾引用未定义ROOT（未部署Main）。

**根因**：直接父摘要不能替代当前祖先处理实现，独立audit还需绑定实际调用阶段和输入字节。

**处置**：八阶段绑定保守的29文件union，完整keyset和canonical refs，producer起止与consumer当前源码检查；audit绑定stage、candidate、roster、schema与tokenizer。

**验证与范围**：隔离完整984/56、combined38与portable28/5分别通过；真实数据尚未重建或release。

**可复用规则**：处理来源必须随产物传递；祖先实现变化后重建，不能为旧PASS补新标签。

见 [V74报告](../../report/POSTTRAIN_SOURCE_LINEAGE_20261213_v74.md)。

## P240 最短回答长度误删合法单数字数学标签

**现象**：真实tiny CLI链未生成selected_sft_train；最小长度2把答案2当空回答。

**根因**：把文本长度代理当作答案有效性，短目标审核与数学标签语义未分开。

**处置**：仅math任务的单ASCII数字且与上游答案精确相等时保留candidate；无标准答案或不一致review，真空文本drop，缺上下文仍review。

**验证与范围**：旧8方法为1通过、7失败（含子例共8失败事件）；修复后8专项、真实合成CLI全链与隔离完整984/56通过。

**可复用规则**：短答案不等于空答案；标签匹配是结构证据，不能取代问题或标准答案的语义审核。

见 [V74报告](../../report/POSTTRAIN_SOURCE_LINEAGE_20261213_v74.md)。

## P241 测试启动器缺main guard导致spawn子进程递归跑pytest

**现象**：完整尝试600秒超时；SFT分组490PASS/5FAIL，日志出现多个嵌套pytest汇总。

**根因**：root新增的qualification脚本在模块顶层启动pytest；multiprocessing spawn重新导入主模块触发递归。

**处置**：所有入口置于main guard；精确补齐公开tokenizer/lease依赖，保留生产来源门禁，修正合成fixtures。

**验证与范围**：真实双进程和audit专项6PASS；修复后隔离完整984/56；不是生产训练或算法发散证据。

**可复用规则**：测试驱动自身也要验证spawn；只取最外层终态和实际汇总，递归输出不能累计为覆盖率。

见 [V74报告](../../report/POSTTRAIN_SOURCE_LINEAGE_20261213_v74.md)。

## P242 执行票字段和日志溢出探测字节未对齐读取预算

**现象**：V1检查时间窗口读取不存在的issued_at_utc；log和synthetic增长probe可多消耗1字节却未计账。

**根因**：精确schema、优先级契约和reserve-before-read没有在控制器内共同闭合。

**处置**：对齐issued/expiry，保留更低优先级并校验nice>=15；明确预留并观测日志检测字节，文件增长改用FD/path状态围栏。

**验证与范围**：独立14项合成生命周期/边界检查通过；生产入口在读取plan/ticket前仍拒绝，硬隔离/真实输入锁和worker registry尚未资格。

**可复用规则**：拒绝结果不代表没有越界读取；每个检测字节也须先预留并记账，生命周期测试不能冒充生产硬隔离。

见 [V74报告](../../report/POSTTRAIN_SOURCE_LINEAGE_20261213_v74.md)。

## P243 重复扫描先读取后报预算不足且不同role可借用额度

**现象**：旧helper成功或hash失败后重试先执行第二次pread；空文件可重复扫描，observe可消耗另一role预留。

**根因**：扫描状态可复用且只检查全局预算，缺少单次尝试与逐role边界。

**处置**：首读前将扫描从READY标为IN_PROGRESS，成功或任何失败都终结该尝试；observe同时检查本role和全局额度，rewind不恢复扫描资格。

**验证与范围**：独立旧实现0PASS/4FAIL，新实现17PASS含重入负控；所有缓存建议为替换回调/合成异常，实际fadvise和真实输入读取均0。

**可复用规则**：预算必须在读取前成立；失败不回滚消耗，单次hash资格不代表多遍解析、锁authority或端到端缓存控制已成立。

见 [V74报告](../../report/POSTTRAIN_SOURCE_LINEAGE_20261213_v74.md)。

## P244 计划pins与运行时注入控制的计数口径混淆

**现象**：V73正文/机器字段把计划387称总pins；实际原始运行时前后映射390，schema标称沿用v72。

**根因**：报告从plan计数而没有区分runner加入的控制pins及版本标签。

**处置**：新V74明确393计划/396运行时/339公开源码；对照旧原始receipt说明387/390差别，保留旧冻结证据。

**验证与范围**：逐键读取V73和V74实际前后映射及plan核对；V73测试968/54、源码336未变，新Main984/56实际通过。

**可复用规则**：计划、实际运行时依赖和可公开源码分别统计；从实际终态生成当前报告并校验schema版本。

见 [V74报告](../../report/POSTTRAIN_SOURCE_LINEAGE_20261213_v74.md)。

## P245 隔离审计环境没有交互Git的信任配置

**现象**：发布audit在读取index前返回dubious ownership；隔离环境下GIT_CONFIG_COUNT与显式-c两次尝试仍拒绝。

**根因**：隔离runner省略交互HOME/配置，不能继承交互Git成功；当前Git在这些尝试中未接受相应信任来源。

**处置**：先做同等最小环境的只读Git元数据probe；指定仅含本仓库safe.directory的独立配置文件，以进程GIT_CONFIG_GLOBAL选择；审计源码不变，无用户全局配置或ownership改动。

**验证与范围**：前三次失败全部保留；同等环境probe成功，首次成功扫描3417文件、无failure；最终文档补记后需按新index再次审计。

**可复用规则**：外层shell命令成功不等于隔离worker可运行；先验证环境契约，并绑定最小仓库范围配置，不改写扫描器或忽略失败。

见 [V74报告](../../report/POSTTRAIN_SOURCE_LINEAGE_20261213_v74.md)。

## P246 零回执覆盖与文件身份/逻辑身份混淆

**现象**：16K半日快照脚本取不存在的completed_steps而取得零回执；后续回执检查将producer的identity文件SHA误当逻辑identitySHA，首份检查失败。

**根因**：没有要求非空且恰好三份回执；相似字段名称掩盖不同producer的身份口径，进程exit0只能证明脚本运行结束。

**处置**：root在完整检查声明前发现零覆盖；按冻结watcher源码核对file SHA与逻辑SHA契约，另发明确三份回执读取范围后复核配置/当前attempt/回执绑定。

**验证与范围**：原snapshot过程exit0但覆盖0不作完整PASS；回执A1失败保留；A2三份4736/4864/4992回执与当前file/logical身份分别匹配，宏CE独立复算一致。没有重读事件前缀、完整模型/Adam/RNG恢复或能力评测。

**可复用规则**：检查结果必须同时验证覆盖数量与非空集合；文件字节身份、逻辑运行身份、观察attempt身份分别命名和绑定，不从相似键名推断等价。

见 [半日报告](../../report/PRETRAIN_HALF_DAY_REVIEW_20261213T1246.md)。

## P247 固定路由builder与真实worker parser及角色数量不一致

**现象**：重复acquisition来源角色未拒绝；global merge builder附加真实worker没有的tokenizer参数。

**根因**：把角色转成set掩盖多重性，只检查builder字符串而未对照实际parser。

**处置**：要求精确两个acquisition成员、固定直接/scoped路由，移除merge未知flag并保留外部tokenizer依赖。

**验证与范围**：基线8方法7PASS/1failed method含2子例；独立parser2方法1PASS/1failed method含2子例；新CLI10PASS。未放行真实issuer/environment。

**可复用规则**：核对每条真实入口的参数合同和角色多重性，不能以配置解析成功替代CLI可执行性。

见 [V75报告](../../report/POSTTRAIN_OBJECTIVE_PARITY_AND_READINESS_20261213_v75.md)。

## P248 DCP控制项envelope与纯解析器迁移中的前置拒绝及类型错误

**现象**：raw RNG解析未先解Torch Bytes envelope；纯解析器夹具cap过大在读前拒绝，后又在metadata后tuple+list抛TypeError。

**根因**：手工夹具未匹配真实序列化层和当前8MiB合同；335项遍历没有真正穿过两次metadata后的控制分支。

**处置**：有界隔离解析Torch primitive ZIP和RNG内部格式，夹具cap与worker对齐；使用展开tuple组合roster并断言实际控制读数/337children/九类IPC。

**验证与范围**：最终组合stdlib22、CLI4分别PASS，含335控制项正例、坏RNG、错stage和大图framedcodec；全部合成，实际335/RNG引擎/fullAdam仍OPEN。

**可复用规则**：拒绝的exit码不能说明负例到达目标分支；同时验证分支阶段、读取量与子调用数量，格式观察与真实恢复分别验收。

见 [V75报告](../../report/POSTTRAIN_OBJECTIVE_PARITY_AND_READINESS_20261213_v75.md)。

## P249 惰性metadata对象语义与规模预算未覆盖真实线格式

**现象**：MetadataIndex哈希后可BUILD修改，StorageMeta的PosixPath未支持；单次实际1,559,755B metadata在旧对象图预算拒绝。

**根因**：手写夹具遗漏真实Torch writer类型；将分配节点、容器边、memo引用和遍历访问混为一个规模估计。

**处置**：冻结哈希键，保留有界惰性路径/planner/storage descriptor；分开固定计数上限并用835states/6000rows/6000chunks实际Torch类pickle压测。

**验证与范围**：旧哈希基线6PASS/1失败方法含3子例；最终stdlib22、真实tiny writer1及实际类线格式1分别PASS。保持AS128MiB/CPU3/raw8MiB/literal6MiB/depth64；实际读scope耗尽且无tensor/control读取，实际header重验仍OPEN。

**可复用规则**：先用真实writer及接近规模的合成线格式验证资源上限，固定OS限制；格式兼容不等于origin、完整张量finite或RNG引擎恢复。

见 [V75报告](../../report/POSTTRAIN_OBJECTIVE_PARITY_AND_READINESS_20261213_v75.md)。

## P250 生产器正例全部丢弃仍被测试判为通过

**现象**：旧source_prepare8项PASS，但正例revision=rev1无效，32/32样本被过滤，空产物仍满足测试。

**根因**：只断言进程/status成功，未要求有效revision、非空产物、candidate计数与assistant目标。

**处置**：修正不可变版本夹具，强制source/index/candidate/output均32、assistant targets非零，并实际使用正式公开tokenizer。

**验证与范围**：新9项PASS，tokenizers0.23.3/from_str调用实际公开YF64K；独立包内helpers46PASS，bridge10只限fakeauthority接线/真实FD清理，不代表实际语料质量。

**可复用规则**：正例必须证明目标数据真的进入输出和loss，而不只是程序完成；同时保留全部drop的负例与空输出语义。

见 [V75报告](../../report/POSTTRAIN_OBJECTIVE_PARITY_AND_READINESS_20261213_v75.md)。

## P251 rollout审计与float32训练目标的有效组判定相反

**现象**：奖励[0,1e-7]可训练却被审计拒绝；[1e10,1e10+1]在float32变常量仍被审计接纳；有限超大double在pvariance溢出。

**根因**：审计double population variance<=1e-12，训练float32 population std>1e-8，量纲/舍入/数值域不一致。

**处置**：复用现有classify_reward_group，训练epsilon不变；legacy variance只描述，numeric-invalid组不入方差统计；巨型JSON integer转换变结构化拒绝。补objectives间接依赖使数据闭包29→30。

**验证与范围**：独立基线1PASS/2FAIL/1ERROR；专项47PASS，真实Main完整1002PASS/56子测试，395计划/398运行时/341公开源码pins，无遗留子进程。旧数据身份失效须重建，不能重签旧PASS。

**可复用规则**：审计、动态采样和训练共享同一dtype/scale/epsilon合同；使用独立双精度与float32边界反例，并把新间接依赖纳入产物来源身份。

见 [V75报告](../../report/POSTTRAIN_OBJECTIVE_PARITY_AND_READINESS_20261213_v75.md)。

## P252 有限可选指标的均值在中间求和溢出

**现象**：有限KL/ratio为1e308时fmean中间求和抛OverflowError；divide-first候选还会将最小subnormal均值变零。

**根因**：单值finite不能保证中间sum有限；预先除法也不能保证小值精度。

**处置**：保持正常fmean，仅OverflowError时使用statistics.mean精确比值fallback；训练公式与epsilon不变。

**验证与范围**：独立基线5方法2PASS/3错误方法/5错误事件；修复9PASS/6子例，Main1026PASS/62子测试。

**可复用规则**：边界数值测试覆盖中间溢出、正负抵消和最小subnormal；报告计算稳定性与训练目标分别验收。

见 [V76报告](../../report/POSTTRAIN_NUMERIC_AND_ADMISSION_GATES_20261213_v76.md)。

## P253 容量声明缺失或非整数被默认值和比较运算掩盖

**现象**：max_seq_len缺失、bool、非正值与float可误接纳，部分对象触发TypeError。

**根因**：get默认0再比较没有验证被声明容量的存在性与精确类型。

**处置**：要求present、exact int/nonbool且正值，保留current capacity>=admitted capacity方向。

**验证与范围**：基线15方法3PASS/12FAIL：7错误放行、4TypeError、1Inf已拒但reason不精确；修复15PASS及Main1026/62。

**可复用规则**：声明先验证类型与范围再比较；正例要覆盖容量相等和允许扩容，拒绝更小当前容量。

见 [V76报告](../../report/POSTTRAIN_NUMERIC_AND_ADMISSION_GATES_20261213_v76.md)。

## P254 模拟回调掩盖真实接口差异及提前失败的撤销假阳性

**现象**：真实worker链4方法1PASS/1FAIL/2ERROR；三参数provider收到四参数advice而E_PARSE_ADVICE；attempt_root涵盖raw/receipt仍进入worker；名义撤销PASS尚未读raw。

**根因**：variadic模拟回调没有验证接口；CLI输入投影遗漏raw/receipt；只断言异常类别未证明目标分支。

**处置**：V4桥接适配三/四参数并检查fullticket attempt_root；修正fixture tokenizer_loader为str合同，撤销夹具扩大到>CHUNK_BYTES且绑定库常量。旧失败和假阳性保留。

**验证与范围**：真实worker独立4PASS：32非空监督候选、unrostered拒绝、overlap读前拒绝、部分raw读取撤销与FD清理。中间2PASS/2ERROR及3PASS/1FAIL均保留；实际issuer/environment/sealing与release仍OPEN。

**可复用规则**：集成测试用真实入口和精确callback签名；负例必须验证分支、读取进度与清理，提前错误不得当目标行为通过。

见 [V76报告](../../report/POSTTRAIN_NUMERIC_AND_ADMISSION_GATES_20261213_v76.md)。


## P255 持有式输入、真实producer与封存提案的边界

**现象**：独立sealer基线7PASS/5FAIL/1ERROR，实际生产封存仍未验。

**根因**：预算、身份和命名空间检查不完整；提案链与生产授权混淆。

**处置**：修复候选sealer19PASS；真实合成producer→sealer3PASS，32非空候选/targets与锁持有到fsync。

**验证与范围**：输出仍UNSEALED_PROPOSAL_NOT_PRODUCTION；issuer/environment/其他7adapter/真实release OPEN。

**可复用规则**：检查应先于打开读取；局部真实链路不能替代完整DAG与生产授权。

见 [V77报告](../../report/POSTTRAIN_CANCELLATION_AND_NODE_GATES_20261213_v77.md)。


## P256 TorchElastic新进程组与SFT父子进程节点准入

**现象**：NodeReservation基线7PASS/2FAIL；SFT基线7PASS/3FAIL。

**根因**：rank可能进入新session；只校验父进程或inode不能覆盖rank与同inode元数据变化。

**处置**：共用严格文件身份合同；父进程与worker构造前独立检查，preflight CUDA隐藏。

**验证与范围**：NodeReservation独立9PASS，SFT真实父子进程10PASS，模型/config/trainer仍fixture。

**可复用规则**：逐入口验证完整身份与rank关系；本地callback不是H0认证或NFS资格。

见 [V77报告](../../report/POSTTRAIN_CANCELLATION_AND_NODE_GATES_20261213_v77.md)。


## P257 采样终点取消和子模块训练态漂移

**现象**：原实现9PASS/5FAIL；末次采样取消和child/root模式变化可能漏检。

**根因**：检查发生在循环前而最终产物后无检查，且仅根module.training不足。

**处置**：最后multinomial之后和最终return前检查取消，构造/forward校验整个模块树eval。

**验证与范围**：独立14PASS含6新例/8旧控制；T=1/目标函数未改，非吞吐或能力证明。

**可复用规则**：终点和返回边界也需取消检查；模型状态合同覆盖全部子模块。

见 [V77报告](../../report/POSTTRAIN_CANCELLATION_AND_NODE_GATES_20261213_v77.md)。


## P258 重复cancel可使等待线程结算的协程提前退出

**现象**：基线1PASS/2FAIL；重复cancel后线程仍运行，caller已完成。

**根因**：首次取消后对to_thread task的无shield等待可被再次取消。

**处置**：私有executor future与重复shield等待；保留contextvars和线程异常优先级。

**验证与范围**：修复3PASS，事件驱动两/三次取消与真实schema2 worker/journal；另3项worker边界独立通过。

**可复用规则**：底层工作结算前不释放锁/租约；stop_event排空策略须独立裁定。

见 [V77报告](../../report/POSTTRAIN_CANCELLATION_AND_NODE_GATES_20261213_v77.md)。


## P259 RL共同节点准入与目录fstat失败FD泄漏

**现象**：候选源码loader的2项真实FD故障基线均失败。

**根因**：目录FD未在首次fstat之前登记，异常路径可能丢失清理所有权。

**处置**：先登记打开FD再检查；只执行核验过源码，绑定run_root，worker/factory与step前后fence。

**验证与范围**：独立17PASS含15共同准入/2真实FD回归；fakefactory不是完整TT/GPU；事后fence不能回滚更新。

**可复用规则**：先取得资源清理责任再执行可能失败的检查，源码身份覆盖pyc与preload。

见 [V77报告](../../report/POSTTRAIN_CANCELLATION_AND_NODE_GATES_20261213_v77.md)。


## P260 路径式adapter尚未具备持有式输入读取

**现象**：source_prepare之外仍7个adapter未完成；ZIP基线17方法1PASS/16ERROR，补参数后16PASS/1FAIL；SQLite依赖缺失。

**根因**：角色注册与路径校验不能证明实际解析仍使用同一锁定FD。

**处置**：ZIP补齐限额参数及完整descriptor probe读前预算，修正null扩展列JSON长度；非ZIP夹具补provider hash前置，增加4项真实held-FD边界回归。SQLite/其他adapter继续独立审阅，不提升Main闭包。

**验证与范围**：ZIP独立21PASS、AS/tree128MiB、源码稳定无遗留，未接入Main/DAG。Main30/独立shadow35；SQLite8草案依赖缺失及BF16诊断仍待验。

**可复用规则**：完整DAG必须按当前源码重建与验收；不能沿用旧结果身份或把草案记为通过。

见 [V77报告](../../report/POSTTRAIN_CANCELLATION_AND_NODE_GATES_20261213_v77.md)。


## P261 准备拒绝、旧夹具与源码输出截断不得混入产品缺陷

**现象**：Main A1 0测试/1ERROR；B2 448PASS/4FAIL；源输出截断和摘要/atime准备拒绝。

**根因**：fixture import/mocks未随接口更新；超长输出即使可解析也可能丢字节；读取改变atime。

**处置**：闭合单文件源码cache及SHA；修复路径/冻结对象mock/生命周期夹具，保留失败，当前Main完整A3+B3重跑。

**验证与范围**：当前1065/62通过，同一358公开源码map；独立run_plan4PASS非完整替代。

**可复用规则**：区分执行前拒绝与运行时缺陷，负例断言到达目标分支；不要追认旧预算。

见 [V77报告](../../report/POSTTRAIN_CANCELLATION_AND_NODE_GATES_20261213_v77.md)。
