#!/usr/bin/env python3
"""Export actual CPU preparation receipts without touching pretrain or GPUs."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from export_pretrain_report import posttrain_metric_links

ROOT=Path(__file__).resolve().parents[1]


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main(args):
    base=ROOT/'data/posttrain';acquisitions=[];sources=[];declared_assets=set();verified_assets=set()
    for name in ['preparation-20261204-v1','chinese-addon-20261204-v1','benchmark-references-20261204-v1',
        'code-reward-addon-20261204-v1','code-benchmark-addon-20261204-v1','taco-addon-20261204-v1','taco-benchmark-20261204-v1',
        'longwriter-addon-20261204-v1','infinity-authorized-addon-20261204-v1',
        'infinity-core-gen-addon-20261204-v1','benchmark-expanded-addon-20261204-v1',
        'science-reasoning-addon-20261205-v1','science-benchmark-references-20261205-v1']:
        p=base/name/'download_status.json'
        if not p.exists():continue
        state=json.loads(p.read_text());lock=json.loads((p.parent/'source_assets.lock.json').read_text())
        verified_bytes=0
        for asset in lock['assets']:
            identity=(asset['repo'],asset['revision'],asset['file']);declared_assets.add(identity)
            f=p.parent/'raw'/asset['source_id']/asset['revision']/asset['file']
            receipt=f.with_name(f.name+'.receipt.json')
            if receipt.is_file():
                proof=json.loads(receipt.read_text())
                if (proof['status']=='VERIFIED_DOWNLOAD' and f.is_file() and f.stat().st_size==asset['bytes']
                        and (not asset['sha256'] or proof['actual_sha256']==asset['sha256'])):
                    verified_bytes+=asset['bytes'];verified_assets.add(identity)
        acquisitions.append({'attempt':name,'status':state['status'],'completed':state['completed'],
            'total':state['total'],'declared_total_bytes':state['total_bytes'],'verified_bytes':verified_bytes,
            'errors':state.get('errors',[]),'lock_sha256':sha(p.parent/'source_assets.lock.json')})
    for directory in sorted((base/'prepared-20261204-v1').iterdir()):
        if directory.name=='openthoughts':continue  # aborted marker-boundary attempt
        p=directory/'preparation_status.json'
        if p.exists():
            s=json.loads(p.read_text());sources.append({'attempt':directory.name,'status':s['status'],
                'source_rows':s.get('counts',{}).get('source_rows',0),'counts':s.get('counts',{}),
                'outputs':s.get('outputs',{}),'status_sha256':sha(p)})
    p=base/'code-reward-prepared-20261204-v1/preparation_status.json'
    code=json.loads(p.read_text()) if p.exists() else None
    p=base/'global-20261204-v1/merge_status.json';global_state=json.loads(p.read_text()) if p.exists() else None
    def snapshot(relative):
        path=base/relative
        return json.loads(path.read_text()) if path.is_file() else None
    roster=snapshot('question-reservations-20261204-v2/reservation_status.json')
    pipeline=snapshot('cpu-pipeline-20261204-v2/pipeline_status.json') or snapshot('cpu-pipeline-20261204-v1/pipeline_status.json')
    taco=snapshot('taco-reward-prepared-20261204-v1/preparation_status.json')
    native=snapshot('qualifications/sft-native-distributed-cpu-20261207-v3.json') or snapshot('qualifications/sft-native-distributed-cpu-20261204-v2/qualification.json')
    online=snapshot('qualifications/async-native-grpo-cpu-20261204-v4.json')
    positive=snapshot('qualifications/online-grpo-positive-control-cpu-20261204-v4.json')
    durable=snapshot('qualifications/online-rl-durable-cpu-20261204-v2/qualification.json')
    native_actor=snapshot('qualifications/native-rl-actor-two-rank-20261207-v3.json') or snapshot('qualifications/native-rl-actor-two-rank-20261206-v2.json') or snapshot('qualifications/native-rl-actor-two-rank-20261205-v1.json')
    native_online=snapshot('qualifications/native-rl-online-20261206-v3.json') or snapshot('qualifications/native-rl-online-20261205-v2.json') or snapshot('qualifications/native-rl-online-20261205-v1.json')
    science_cross=snapshot('qualifications/science-cross-source-controls-20261205-v3.json')
    science_cross_prefix=snapshot('qualifications/science-cross-real-prefix-20261205-v2.json')
    science_cross_pipeline=snapshot('science-cross-review-pipeline-20261205-v2/controller_status.json')
    science_cross_failed=snapshot('science-cross-review-pipeline-20261205-v1/controller_status.json')
    science_cross_full=snapshot('science-cross-review-20261205-v2/review_status.json')
    packed=snapshot('qualifications/packed-full-accounting-20261204-v1.json')
    hf_access=snapshot('hf-account-access-20261204.json')
    infinity=snapshot('infinity-prepared-20261204-v1/preparation_status.json')
    variants={k:snapshot(p+'/preparation_status.json') for k,p in (
        ('7M_core','infinity-core-prepared-20261204-v1'),('Gen','infinity-gen-prepared-20261204-v1'))}
    metadata_inventory=snapshot('qualifications/infinity-core-gen-metadata-inventory-20261204-v1.json')
    additional_benchmarks=snapshot('additional-benchmark-audit-20261204-v1/audit_status.json')
    extension_pipeline=snapshot('extension-pipeline-20261204-v2/controller_status.json')
    expanded_global=snapshot('global-20261204-v2/merge_status.json')
    expanded_curated=snapshot('curated-20261204-v2/curation_status.json')
    expanded_audit=snapshot('curated-20261204-v2.contract-audit.json')
    cache_advice_v2=snapshot('qualifications/completed-posttrain-cache-advice-20261204-v2.json')
    lexical=snapshot('qualifications/lexical-near-retrieval-control-20261205-v3/qualification.json')
    auxiliary=snapshot('qualifications/posttrain-auxiliary-cpu-tests-20261206-v3.json')
    supervision=snapshot('qualifications/supervision-profile-cpu-20261205-v1.json')
    reward_variant_cpu=snapshot('qualifications/code-reward-variant-cpu-20261205-v4.json')
    reward_variant_impact=snapshot('qualifications/taco-duplicate-selected-impact-20261205-v2.json')
    reconciled_taco=snapshot('taco-reconciled-20261205-v4/preparation_status.json')
    reconciled_apps_mbpp=snapshot('code-reward-reconciled-20261205-v3/preparation_status.json')
    reward_family_index=snapshot('qualifications/reconciled-code-source-family-index-20261205-v1.json')
    repair_pipeline=snapshot('extension-pipeline-20261205-v3/controller_status.json')
    repaired_curated=snapshot('curated-20261205-v3/curation_status.json')
    repaired_audit=snapshot('curated-20261205-v3.contract-audit.json')
    repaired_resolution=snapshot('qualifications/repaired-v3-code-reward-resolution-20261205-v1.json')
    delivery=snapshot('qualifications/rl-durable-delivery-20261205-v2.json')
    full_supervision=snapshot('supervision-profile-20261205-v1/supervision_profile_status.json')
    full_near=snapshot('near-review-20261205-v1/near_review_status.json')
    component_controls=snapshot('qualifications/posttrain-component-controls-20261206-v2.json')
    components=snapshot('components-review-20261205-v1/component_review_status.json')
    online_stream=snapshot('qualifications/rl-durable-online-20261206-v4.json') or snapshot('qualifications/rl-durable-online-20261205-v3.json') or snapshot('qualifications/rl-durable-online-20261205-v2.json')
    stream_unit=snapshot('qualifications/rl-durable-online-unit-controls-20261206-v4.json') or snapshot('qualifications/rl-durable-online-unit-controls-20261205-v3.json') or snapshot('qualifications/rl-durable-online-unit-controls-20261205-v2.json')
    science=snapshot('science-reasoning-addon-20261205-v1/download_status.json')
    zero_infra=snapshot('qualifications/rl-durable-zero-infra-20261206-v4.json') or snapshot('qualifications/rl-durable-zero-infra-20261205-v3.json') or snapshot('qualifications/rl-durable-zero-infra-20261205-v2.json')
    group_prefill=snapshot('qualifications/group-prefill-reuse-benchmark-20261206-v2.json') or snapshot('qualifications/group-prefill-reuse-benchmark-20261205-v1.json')
    science_controls=snapshot('qualifications/science-adapter-controls-20261205-v4.json')
    science_prefix=snapshot('qualifications/science-real-prefix-controls-20261205-v3.json')
    science_prepared=snapshot('science-prepared-20261205-v3/preparation_status.json')
    science_failed=snapshot('science-prepared-20261205-v1/preparation_status.json')
    science_controller=snapshot('science-preparation-controller-20261205-v3.json')
    science_resume=snapshot('qualifications/science-resume-prefix-controller-20261205-v2.json')
    science_reader=snapshot('qualifications/science-fixed-reader-full-20261205-v1.json')
    science_access=snapshot('qualifications/science-benchmark-account-access-20261205-v2.json')
    science_catalog=snapshot('science-benchmark-catalog-20261205-v1/catalog_status.json')
    science_benchmark_pipeline=snapshot('science-benchmark-audit-pipeline-20261205-v2/controller_status.json')
    science_benchmark_failed=snapshot('science-benchmark-audit-pipeline-20261205-v1/controller_status.json')
    science_benchmark_curated=snapshot('science-benchmark-audit-curated-20261205-v1/audit_status.json')
    science_benchmark_source=snapshot('science-benchmark-audit-source-20261205-v2/audit_status.json')
    science_clone_advice=snapshot('qualifications/completed-science-clone-cache-advice-20261205-v12.json')
    all_reference_controls=snapshot('qualifications/all-reference-audit-controls-20261206-v5.json')
    all_reference_controller=snapshot('science-all-benchmarks-20261206-v3.controller.json')
    all_reference_full=snapshot('science-all-benchmarks-20261206-v3/all_reference_status.json')
    canonical_reference_controls=snapshot('qualifications/science-canonical-reference-controls-20261206-v1.json')
    canonical_reference_controller=snapshot('science-canonical-references-20261206-v1.controller.json')
    canonical_reference_full=snapshot('science-canonical-references-20261206-v1/reference_index_status.json')
    family_review_controls=snapshot('qualifications/posttrain-family-review-ledger-controls-20261206-v1.json')
    family_review_controller=snapshot('family-review-ledger-20261206-v1.controller.json')
    family_review_full=snapshot('family-review-ledger-20261206-v1/family_review_status.json')
    family_curation_controls=snapshot('qualifications/posttrain-family-curation-controls-20261206-v4.json')
    family_curation_real_prefix=snapshot('qualifications/real-family-curation-prefix-20261206-v1.json')
    family_curation_controller=snapshot('curated-20261206-v4.controller.json')
    family_curation_current=snapshot('curated-20261206-v4/curation_status.json')
    selected_family_controls=snapshot('qualifications/posttrain-selected-family-audit-controls-20261206-v4.json')
    selected_all15_controls=snapshot('qualifications/posttrain-curated-all15-wrapper-controls-20261206-v5.json')
    selected_stage_controls=snapshot('qualifications/posttrain-selected-audit-stage-controls-20261206-v4.json')
    selected_contract_family_lane=snapshot('v4-family-reaudit-20261206-v3/controller_status.json')
    failed_contract_family_lane=snapshot('v4-contract-family-audits-20261206-v2/controller_status.json')
    failed_family_actual=snapshot('curated-v4-family-audit-20261206-v1/family_audit_status.json')
    closed_sqlite_controls=snapshot('qualifications/closed-sqlite-input-controls-20261206-v1.json')
    actual_closed_code_inputs=snapshot('qualifications/actual-closed-code-inputs-20261206-v1.json')
    selected_all15_lane=snapshot('v4-all15-selected-audit-20261206-v2/controller_status.json')
    selected_fidelity_negative=snapshot('qualifications/selected-family-fidelity-negative-20261206-v1.json')
    selected_stopped_waiting_v1=snapshot('qualifications/stop-queued-selected-audits-for-fidelity-20261206-v1.json')
    selected_contract_actual=snapshot('curated-20261206-v4.contract-audit.json')
    selected_family_actual=snapshot('curated-v4-family-audit-20261206-v2/family_audit_status.json')
    selected_all15_actual=snapshot('curated-v4-all15-audit-20261206-v1/all_reference_selected_status.json')
    closed_published_science_advice=snapshot('qualifications/closed-published-science-cache-advice-20261206-v13.json')
    closed_v4_selection_advice=snapshot('qualifications/closed-v4-selection-cache-advice-20261206-v15.json')
    cache_helper_preflight_failure=snapshot('qualifications/cache-v14-preflight-keyerror-20261206-v1.json')
    review_stage_controls=snapshot('qualifications/posttrain-review-stage-controls-20261206-v2.json')
    new_near_component_lane=snapshot('v4-near-components-20261206-v2/controller_status.json')
    new_supervision_lane=snapshot('v4-supervision-accounting-20261206-v2/controller_status.json')
    new_near_actual=snapshot('v4-near-review-20261206-v2/near_review_status.json')
    new_components_actual=snapshot('v4-component-review-20261206-v2/component_review_status.json')
    new_supervision_actual=snapshot('v4-supervision-profile-20261206-v2/supervision_profile_status.json')
    v4_supervision_target_analysis=snapshot('qualifications/v4-supervision-target-analysis-20261206-v1.json')
    v4_new_near_actual=snapshot('v4-near-review-20261206-v2/near_review_status.json')
    v4_new_component_actual=snapshot('v4-component-review-20261206-v2/component_review_status.json')
    subset_controls=snapshot('qualifications/review-pruned-subset-controls-20261206-v1.json')
    zero_component_negative=snapshot('qualifications/component-zero-edge-negative-20261206-v2.json')
    v5_subset_pipeline=snapshot('v5-review-pruned-pipeline-20261206-v1/controller_status.json')
    v5_subset_actual=snapshot('curated-20261206-v5/refinement_status.json')
    v5_byte_audit=snapshot('v5-byte-subset-audit-20261206-v1/subset_audit_status.json')
    v5_contract_actual=snapshot('curated-20261206-v5.contract-audit.json')
    v5_profile_actual=snapshot('v5-supervision-profile-20261206-v1/supervision_profile_status.json')
    v5_graph_pipeline=snapshot('v5-near-component-recheck-20261206-v1/controller_status.json')
    v5_near_actual=snapshot('v5-near-review-20261206-v1/near_review_status.json')
    v5_components_actual=snapshot('v5-component-review-20261206-v1/component_review_status.json')
    v5_complete_candidate_checks=snapshot('qualifications/v5-complete-candidate-checks-20261206-v1.json')
    v5_target_analysis=snapshot('qualifications/v5-supervision-target-analysis-20261206-v1.json')
    encoding_baselines=snapshot('v5-full-reencoding-baselines-20261206-v1/controller_status.json')
    encoding_controls=snapshot('qualifications/encoding-baseline-supervisor-controls-20261206-v1.json')
    token_bound_controls=snapshot('qualifications/supervision-token-budget-controls-20261206-v1.json')
    token_supply_bounds=snapshot('qualifications/v5-joint-supervision-supply-bounds-20261206-v1.json')
    pack_origin_controls=snapshot('qualifications/candidate-pack-origin-controls-20261206-v2.json')
    pack_origin_lane=snapshot('v5-full-pack-origin-audits-20261206-v1/controller_status.json')
    closed_audit_index_advice=snapshot('qualifications/closed-audit-index-cache-advice-20261206-v16.json')
    pack_scope_negative=snapshot('qualifications/p059-historical-pack-scope-negative-20261206-v2.json')
    pack_negative_helper_failure=snapshot('qualifications/p059-negative-helper-glob-preflight-20261206-v1.json')
    report_syntax_failure=snapshot('qualifications/pack-origin-report-export-syntax-failure-20261206-v1.json')
    current_report_controls=snapshot('qualifications/sft-update-report-controls-20261207-v1.json') or snapshot('qualifications/pilot-report-controls-20261206-v3.json') or snapshot('qualifications/pilot-report-controls-20261206-v2.json') or snapshot('qualifications/all-six-and-rl-report-controls-20261206-v1.json')
    complete_encoding_pack=snapshot('qualifications/v5-complete-source-encoding-pack-audits-20261206-v1.json')
    verifier_failure_controls=snapshot('qualifications/verifier-failure-evidence-controls-20261206-v2.json')
    verifier_failure_negative=snapshot('qualifications/verifier-evidence-historical-negative-20261206-v1.json')
    result_contract_controls=snapshot('qualifications/cpu-result-contract-controls-20261206-v1.json')
    closure_collection_recovery=snapshot('qualifications/rl-current-closure-collection-recovery-20261206-v2.json')
    failed_closure_collector=snapshot('qualifications/rl-source-closure-requalification-20261206-v1/controller_status.json')
    closed_index_advice_v17=snapshot('qualifications/closed-audit-index-cache-advice-20261206-v17.json')
    record_index_controls=snapshot('qualifications/sft-encoding-index-controls-20261206-v1.json')
    pilot_selection_controls=snapshot('qualifications/pilot-record-selection-controls-20261206-v3.json')
    pilot_selection=snapshot('qualifications/v5-pilot-whole-record-selection-20261206-v1.json')
    pilot_packing_controls=snapshot('qualifications/pilot-record-packing-controls-20261206-v2.json')
    pilot_packing_first_failure=snapshot('qualifications/pilot-record-packing-controls-20261206-v1.json')
    pilot_pack_first_failure=snapshot('v5-pilot-record-packs-20261206-v1/controller_status.json')
    pilot_pack_lane=snapshot('v5-pilot-record-packs-recovery-20261206-v2/controller_status.json') or pilot_pack_first_failure
    failed_index_cache_advice=snapshot('qualifications/closed-failed-family-index-cache-advice-20261206-v18.json')
    cache_status_preflight_failure=snapshot('qualifications/cache-v18-preflight-status-assumption-failure-20261206-v1.json')
    invalid_report_count=snapshot('qualifications/pilot-report-controls-20261206-v1.json')
    pilot_memory_refusal=snapshot('qualifications/pilot-pack-import-memory-refusal-20261206-v1.json')
    consumed_registry_advice=snapshot('qualifications/consumed-record-registry-cache-advice-20261206-v19.json')
    registry_path_preflight_failure=snapshot('qualifications/cache-v19-preflight-path-type-failure-20261206-v1.json')
    complete_pilot_packs=snapshot('qualifications/v5-pilot-packs-complete-20261206-v1.json')
    sft_update_controls=snapshot('qualifications/sft-geometry-lr-controls-20261207-v2.json')
    sft_padding_negative=snapshot('qualifications/sft-padding-geometry-negative-20261207-v1.json')
    sft_stock_lr=snapshot('qualifications/sft-stock-lr-executed-endpoint-20261207-v1.json')
    sft_fixed_replay=snapshot('qualifications/sft-fixed-real-geometry-lr-replay-20261207-v1.json')
    current_rl_closure_after_sft=snapshot('qualifications/rl-current-closure-after-sft-geometry-lr-20261207-v3.json')
    pack_origin_results={}
    if pack_origin_lane:
        for stage,entry in pack_origin_lane.get('stages',{}).items():
            if entry['status']=='PASS_INDEPENDENT_FULL_PACK_SOURCE_AUDIT_NOT_RELEASE' and entry.get('returncode')==0:
                path=base/'v5-full-pack-origin-audits-20261206-v1'/(stage+'.audit.json')
                if sha(path)!=entry['artifact_sha256']:raise ValueError('completed pack-origin result changed')
                pack_origin_results[stage]=json.loads(path.read_text())
    curated=snapshot('curated-20261204-v1/curation_status.json')
    candidate_audit=snapshot('curated-20261204-v1.contract-audit.json')
    cache_advice=snapshot('cpu-pipeline-20261204-v2/completed_scratch_cache_advice.json')
    longwriter=snapshot('longwriter-prepared-20261204-v2/preparation_status.json') or snapshot('longwriter-prepared-20261204-v1/preparation_status.json')
    short_recovery=snapshot('short-prompt-review-recovery-20261204-v1/recovery_status.json')
    mixture={}
    if curated and curated['status']=='CURATED_CANDIDATE_POOL_NOT_TRAINING_RELEASE':
        for stage in ('8k','32k','all'):
            def selected(key):return key.startswith('sft/') and '/train/' in key and (stage=='all' or key.startswith('sft/'+stage+'/'))
            total=sum(v for k,v in curated['assistant_targets'].items() if selected(k))
            zh=sum(v for k,v in curated['assistant_targets'].items() if selected(k) and k.rsplit('/',1)[-1] in ('alpaca_zh','belle_zh'))
            mixture[stage]={'serialized_tokens':sum(v for k,v in curated['serialized_tokens'].items() if selected(k)),
                'assistant_targets':total,'two_main_chinese_source_targets':zh,'two_source_target_share':zh/total if total else None,
                'scope':'Source-based proxy, not exact Chinese token identification. Mixture not frozen for production.',
                'hypothetical_chinese_source_weights':{str(p):p*(total-zh)/((1-p)*zh) for p in (.05,.1)} if zh else {}}
    q=json.loads(args.cpu_qualification.read_text())
    if q['status']!='PASS_CPU_TESTS':raise ValueError('CPU test receipt not PASS')
    if any(sha(ROOT/path)!=digest for path,digest in q['source_pins'].items()):raise ValueError('CPU tests have stale source identity')
    for receipt in (lexical,auxiliary,supervision,reward_variant_cpu,component_controls,online_stream,zero_infra,stream_unit,group_prefill,encoding_controls,token_bound_controls,token_supply_bounds,pack_origin_controls,verifier_failure_controls,verifier_failure_negative,result_contract_controls,record_index_controls,pilot_selection_controls,pilot_packing_controls,current_report_controls):
        if receipt and any(sha(ROOT/path)!=digest for path,digest in receipt['source_pins'].items()):
            raise ValueError('auxiliary CPU evidence has stale source identity')
    for receipt in (sft_update_controls,sft_fixed_replay,native,native_actor):
        if receipt and 'source_pins' in receipt and any(sha(ROOT/path)!=digest for path,digest in receipt['source_pins'].items()):
            raise ValueError('current SFT/native CPU evidence has stale source identity')
    if current_rl_closure_after_sft:
        for entry in current_rl_closure_after_sft['proofs'].values():
            path=Path(entry['path']);receipt=json.loads(path.read_text())
            if sha(path)!=entry['sha256'] or receipt['status']!=entry['status'] or any(sha(ROOT/p)!=h for p,h in receipt['source_pins'].items()):
                raise ValueError('current RL source collection has stale or changed evidence')
    public={'sampled_at':datetime.now(timezone.utc).isoformat(),'acquisition':acquisitions,'source_workers':sources,
        'code_gold_calibration':code,'taco_gold_calibration':taco,'global_merge':global_state,
        'question_reservation':roster,'cpu_preparation_pipeline':pipeline,
        'curated_pool':curated,'candidate_contract_audit':candidate_audit,'token_mixture_audit':mixture,
        'completed_posttrain_scratch_cache_advice':cache_advice,
        'longwriter_source_preparation':longwriter,
        'short_prompt_review_recovery':short_recovery,
        'hf_account_access':hf_access,'infinity_source_preparation':infinity,
        'infinity_variant_preparation':variants,'infinity_variant_metadata_inventory':metadata_inventory,
        'additional_benchmark_audit':additional_benchmarks,'expanded_candidate_pipeline':extension_pipeline,
        'expanded_global_merge':expanded_global,'expanded_curated_pool':expanded_curated,
        'expanded_candidate_contract_audit':expanded_audit,
        'completed_posttrain_artifact_cache_advice':cache_advice_v2,
        'unique_upstream_asset_coverage':{'declared':len(declared_assets),'verified':len(declared_assets & verified_assets),
            'missing':len(declared_assets-verified_assets),'identity':'repo/revision/file; not unique rows or tokens'},
        'packed_full_accounting':packed,'online_rl_durable_cpu':durable,
        'auxiliary_cpu_tests':auxiliary,'lexical_near_retrieval_cpu':lexical,
        'supervision_profile_cpu_controls':supervision,
        'reward_variant_cpu_controls':reward_variant_cpu,
        'taco_reward_variant_selected_impact':({k:v for k,v in reward_variant_impact.items()
            if k not in ('conflict_groups','selected_records')} if reward_variant_impact else None),
        'reconciled_taco_source':reconciled_taco,
        'reconciled_apps_mbpp_source':reconciled_apps_mbpp,
        'reconciled_code_family_index':({k:v for k,v in reward_family_index.items() if k!='blocked_family_ids'} if reward_family_index else None),
        'reward_repair_candidate_pipeline':repair_pipeline,
        'reward_repaired_curated_pool':repaired_curated,'reward_repaired_candidate_audit':repaired_audit,
        'repaired_v3_reward_resolution':repaired_resolution,'rl_durable_delivery_cpu':delivery,
        'full_pool_supervision_profile':full_supervision,'full_pool_lexical_near_review':full_near,
        'component_review_cpu_controls':component_controls,'full_pool_component_review':components,
        'native_rl_actor_two_rank_cpu':native_actor,'native_rl_journaled_online_cpu':native_online,
        'science_cross_source_cpu_controls':science_cross,
        'science_cross_source_real_prefix':science_cross_prefix,
        'science_cross_source_review_pipeline':science_cross_pipeline,'science_cross_actual_full_review':science_cross_full,
        'journaled_online_multistep_cpu':online_stream,
        'journaled_online_zero_variance_and_infra_cpu':zero_infra,
        'journaled_online_unit_cpu':stream_unit,'experimental_group_prefill_reuse_cpu':group_prefill,
        'science_source_candidate_acquisition':science,
        'historical_science_adapter_controls_match_current_source':bool(science_controls and all(sha(ROOT/p)==h for p,h in science_controls['source_pins'].items())),
        'science_adapter_current_tests_in_main':47,
        'science_adapter_cpu_controls':science_controls,'science_real_prefix_controls':science_prefix,
        'science_source_preparation':science_prepared,'science_source_controller':science_controller,
        'science_source_failed_attempt_preserved':science_failed,'science_durable_prefix_recovery':science_resume,
        'science_fixed_full_reader_qualification':science_reader,'science_benchmark_existing_access':science_access,
        'science_cross_failed_controller_preserved':science_cross_failed,
        'science_benchmark_failed_controller_preserved':science_benchmark_failed,
        'science_benchmark_actual_curated_full_audit':science_benchmark_curated,
        'science_benchmark_actual_source_audit':science_benchmark_source,'completed_science_clone_cache_advice':science_clone_advice,
        'all_reference_science_cpu_controls':all_reference_controls,'all_reference_science_controller':all_reference_controller,
        'all_reference_science_complete_audit':all_reference_full,
        'canonical_raw_science_reference_cpu_controls':canonical_reference_controls,
        'canonical_raw_science_reference_controller':canonical_reference_controller,
        'canonical_raw_science_reference_index':canonical_reference_full,
        'family_review_ledger_cpu_controls':family_review_controls,
        'family_review_ledger_controller':family_review_controller,
        'family_review_ledger_complete':family_review_full,
        'family_policy_curation_cpu_controls':family_curation_controls,
        'family_policy_curation_real_prefix':family_curation_real_prefix,
        'family_policy_curation_controller':family_curation_controller,
        'family_policy_curation_actual_attempt':family_curation_current,
        'selected_family_audit_cpu_controls':selected_family_controls,'selected_all15_audit_cpu_controls':selected_all15_controls,
        'selected_audit_stage_cpu_controls':selected_stage_controls,
        'selected_contract_family_audit_lane':selected_contract_family_lane,'selected_all15_audit_lane':selected_all15_lane,
        'selected_contract_actual':selected_contract_actual,'selected_family_actual':selected_family_actual,
        'selected_all15_actual':selected_all15_actual,'closed_published_science_cache_advice':closed_published_science_advice,
        'selected_fidelity_counterexample':selected_fidelity_negative,'selected_old_waiting_audits_stopped_for_fix':selected_stopped_waiting_v1,
        'postaudit_review_stage_cpu_controls':review_stage_controls,
        'v4_near_component_lane':new_near_component_lane,'v4_supervision_lane':new_supervision_lane,
        'v4_near_actual':new_near_actual,'v4_component_actual':new_components_actual,'v4_supervision_actual':new_supervision_actual,
        'closed_v4_selection_cache_advice':closed_v4_selection_advice,'cache_helper_preflight_failure':cache_helper_preflight_failure,
        'p057_failed_family_lane':failed_contract_family_lane,'p057_failed_family_actual':failed_family_actual,
        'closed_sqlite_input_cpu_controls':closed_sqlite_controls,'actual_closed_code_inputs':actual_closed_code_inputs,
        'v4_pre_component_supervision_target_analysis':v4_supervision_target_analysis,
        'v4_new_near_actual':v4_new_near_actual,'v4_new_components_actual':v4_new_component_actual,
        'review_pruned_subset_cpu_controls':subset_controls,'zero_edge_component_negative':zero_component_negative,
        'v5_review_exclusion_pipeline':v5_subset_pipeline,'v5_refinement_actual':v5_subset_actual,'v5_byte_subset_audit':v5_byte_audit,
        'v5_fresh_contract_actual':v5_contract_actual,'v5_profile_actual':v5_profile_actual,
        'v5_graph_recheck_pipeline':v5_graph_pipeline,'v5_near_actual':v5_near_actual,'v5_components_actual':v5_components_actual,
        'v5_complete_candidate_checks':v5_complete_candidate_checks,'v5_supervision_target_analysis':v5_target_analysis,
        'v5_full_reencoding_natural_baselines':encoding_baselines,
        'v5_full_reencoding_supervisor_cpu_controls':encoding_controls,
        'v5_fractional_token_budget_cpu_controls':token_bound_controls,
        'v5_joint_fractional_token_supply_bounds':token_supply_bounds,
        'v5_pack_origin_cpu_controls':pack_origin_controls,'v5_pack_origin_audit_lane':pack_origin_lane,
        'v5_completed_full_pack_origin_results':pack_origin_results,
        'closed_completed_audit_index_cache_advice':closed_audit_index_advice,
        'p059_historical_pack_scope_counterexamples':pack_scope_negative,
        'p059_negative_helper_preflight_failure':pack_negative_helper_failure,
        'p060_report_export_syntax_failure':report_syntax_failure,
        'current_report_and_maintenance_controls':current_report_controls,
        'all_six_sft_encoding_and_original_pack_audits':complete_encoding_pack,
        'verifier_failure_evidence_controls':verifier_failure_controls,'verifier_evidence_historical_counterexamples':verifier_failure_negative,
        'explicit_cpu_result_contract_controls':result_contract_controls,'rl_closure_collection_recovery':closure_collection_recovery,
        'failed_rl_closure_collector_preserved':failed_closure_collector,'closed_index_cache_advice_v17':closed_index_advice_v17,
        'sft_encoding_record_index_cpu_controls':record_index_controls,
        'whole_record_pilot_selection_cpu_controls':pilot_selection_controls,'actual_whole_record_pilot_selections':pilot_selection,
        'whole_record_pilot_packing_cpu_controls':pilot_packing_controls,
        'p063_pilot_packing_first_failed_controls_preserved':pilot_packing_first_failure,
        'whole_record_pilot_pack_lane':pilot_pack_lane,
        'closed_failed_family_index_cache_advice':failed_index_cache_advice,
        'cache_v18_exact_status_preflight_failure':cache_status_preflight_failure,
        'p064_invalid_report_control_count_preserved':invalid_report_count,
        'p065_original_pack_queue_failure':pilot_pack_first_failure,'p065_parent_child_memory_refusal':pilot_memory_refusal,
        'consumed_record_registry_cache_advice':consumed_registry_advice,
        'cache_v19_path_type_preflight_failure':registry_path_preflight_failure,
        'all_experimental_pilot_packs_and_source_audits':complete_pilot_packs,
        'current_sft_update_geometry_lr_controls':sft_update_controls,
        'p066_historical_sft_padding_counterexample':sft_padding_negative,
        'p067_stock_lr_executed_endpoint_measurement':sft_stock_lr,
        'current_sft_real_candidate_geometry_lr_replay':sft_fixed_replay,
        'current_rl_closures_after_sft_only_update':current_rl_closure_after_sft,
        'science_benchmark_reference_catalog':science_catalog,'science_benchmark_audit_pipeline':science_benchmark_pipeline,
        'native_distributed_sft_cpu':native,'online_grpo_cpu':online,'online_positive_control_cpu':positive,
        'cpu_tests':{'passed':q['passed'],'duration_seconds':q['duration_seconds'],'qualification_sha256':sha(args.cpu_qualification),
            'command':q['command'],'warnings':q['warnings']},
        'production_sft_started':False,'production_rl_started':False,'final_data_release_issued':False,
        'remaining_gates':['new global candidate curation and independent all-reference audit including science source and all review overlays',
            'broader near-duplicate/semantic/content and component-split review beyond completed V3 declared canonical scans',
            'curated source/task/language/length mixture and offline packed release',
            'GPU packed Flex backward/eightGPU throughput/native resume',
            'long-duration online RPC and GPU/native distributed transport/load/recovery and capability evaluation',
            '32K SFT short-replay curriculum with frozen mixture and GPU qualification']}
    if not science_prepared or science_prepared['status']!='STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE':
        public['remaining_gates'].insert(0,'complete source recovery/reconciliation/schema/publication')
    if not science_cross_full or science_cross_full['status']!='SCIENCE_CROSS_SOURCE_REVIEW_COMPUTED_NOT_TRAINING_RELEASE':
        public['remaining_gates'].insert(0,'actual complete cross-source science reference/teacher review')
    if not science_benchmark_source or science_benchmark_source['status']!='SCIENCE_BENCHMARK_REVIEW_COMPUTED_NOT_TRAINING_RELEASE':
        public['remaining_gates'].insert(0,'actual complete GPQA/HLE audit of science outputs')
    if science_benchmark_source and science_benchmark_source.get('counts',{}).get('review_required',0):
        public['remaining_gates'].insert(0,'consume science benchmark review overlay, quarantine affected canonical families and independently re-audit new selected data')
    if not all_reference_full or all_reference_full['status']!='ALL_DECLARED_BENCHMARK_TEXT_REVIEW_COMPUTED_NOT_TRAINING_RELEASE':
        public['remaining_gates'].insert(0,'actual complete science-source review against all original13 plus GPQA/HLE references')
    if not family_review_full or family_review_full['status']!='COMPLETE_FAMILY_REVIEW_LEDGER_NOT_SELECTED_DATA_OR_TRAINING_RELEASE':
        public['remaining_gates'].insert(0,'complete family review ledger binding all15 overlaps, raw canonical reference conflicts and audited components')
    else:
        public['remaining_gates'].insert(0,'explicit new curation consumes complete family hold ledger; unflagged complement is not a release')
    if not (repaired_audit and repaired_audit['status']=='PASS_CANDIDATE_CONTRACT_AUDIT_NOT_TRAINING_RELEASE' and repaired_resolution and repaired_resolution['remaining_old_or_blocked_matches']==0):
        public['remaining_gates'].insert(0,'repaired V3 complete curation/independent contract audit and reward-conflict exclusion')
    if v5_complete_candidate_checks:
        public['remaining_gates']=[
            'whole-record target-token recipe and explicit 32K short-example replay; continuous supply bounds are not an executable recipe',
            'full final-tokenizer SFT reencoding of every split, independent packed binaries/IDs/targets/window audit and final data release',
            'content/scientific correctness and verifier quality review beyond the completed declared source/all15/lexical identity checks',
            'complete actual pretrain 4K WSD/16K/64K capability gates and GPU resource/base-checkpoint handoff',
            'GPU packed attention forward/backward, full-size BF16 eight-GPU throughput and native distributed SIGKILL resume',
            'RL GPU online transport/weight synchronization/rollout load/recovery, heldout capability and open P034 grader diagnosis']
    if complete_encoding_pack:
        public['remaining_gates'][1]='final whole-record recipe-specific repacking and independent IDs/target-window/short-replay audit; all natural-stage baseline encoding/origin audits are complete'
    if pilot_selection:
        public['remaining_gates'][0]='production mixture chosen by actual model capability pilot; three250M-target whole-record data variants are feasible but remain experimental'
    cpu_metric=args.cpu_qualification.stem.replace('posttrain-cpu-tests-','posttrain_cpu_qualification_',1).replace('-','_')
    for name, value in [(cpu_metric,q),('posttrain_v5_full_reencoding_baselines_20261206_v1',encoding_baselines),
                        ('posttrain_encoding_supervisor_cpu_20261206_v1',encoding_controls),
                        ('posttrain_token_supply_bounds_cpu_20261206_v1',token_bound_controls),
                        ('posttrain_v5_joint_token_supply_bounds_20261206_v1',token_supply_bounds),
                        ('posttrain_pack_origin_cpu_20261206_v2',pack_origin_controls),
                        ('posttrain_v5_pack_origin_lane_20261206_v1',pack_origin_lane),
                        ('posttrain_closed_audit_index_cache_advice_20261206_v16',closed_audit_index_advice),
                        ('posttrain_p059_historical_pack_scope_negative_20261206_v2',pack_scope_negative),
                        ('posttrain_p059_helper_alias_preflight_failure_20261206_v1',pack_negative_helper_failure),
                        ('posttrain_report_export_syntax_failure_20261206_v1',report_syntax_failure),
                        ('posttrain_report_generation_controls_20261207_v6',current_report_controls),
                        ('posttrain_v5_all_sft_encoding_origin_full_20261206_v1',complete_encoding_pack),
                        ('posttrain_record_encoding_index_cpu_20261206_v1',record_index_controls),
                        ('posttrain_pilot_selection_cpu_20261206_v3',pilot_selection_controls),
                        ('posttrain_v5_whole_record_pilot_selection_20261206_v1',pilot_selection),
                        ('posttrain_pilot_packing_cpu_20261206_v2',pilot_packing_controls),
                        ('posttrain_p063_packing_first_failed_controls_20261206_v1',pilot_packing_first_failure),
                        ('posttrain_v5_whole_record_pilot_pack_lane_20261206_v1',pilot_pack_lane),
                        ('posttrain_closed_failed_family_index_cache_advice_20261206_v18',failed_index_cache_advice),
                        ('posttrain_cache_v18_status_preflight_failure_20261206_v1',cache_status_preflight_failure),
                        ('posttrain_p064_invalid_report_control_count_20261206_v1',invalid_report_count),
                        ('posttrain_p065_original_pack_queue_failure_20261206_v1',pilot_pack_first_failure),
                        ('posttrain_p065_parent_child_memory_refusal_20261206_v1',pilot_memory_refusal),
                        ('posttrain_consumed_record_registry_cache_advice_20261206_v19',consumed_registry_advice),
                        ('posttrain_cache_v19_path_preflight_failure_20261206_v1',registry_path_preflight_failure),
                        ('posttrain_v5_whole_record_pilot_packs_full_20261206_v1',complete_pilot_packs),
                        ('posttrain_sft_geometry_lr_cpu_20261207_v2',sft_update_controls),
                        ('posttrain_sft_padding_geometry_negative_20261207_v1',sft_padding_negative),
                        ('posttrain_sft_stock_lr_endpoint_20261207_v1',sft_stock_lr),
                        ('posttrain_sft_fixed_geometry_lr_replay_20261207_v1',sft_fixed_replay),
                        ('sft_native_distributed_cpu_20261207_v3',native),
                        ('rl_current_closure_after_sft_update_20261207_v3',current_rl_closure_after_sft),
                        ('rl_verifier_failure_evidence_cpu_20261206_v2',verifier_failure_controls),
                        ('rl_verifier_evidence_historical_negative_20261206_v1',verifier_failure_negative),
                        ('posttrain_cpu_result_contract_controls_20261206_v1',result_contract_controls),
                        ('rl_current_closure_collection_recovery_20261206_v2',closure_collection_recovery),
                        ('rl_closure_collector_failure_20261206_v1',failed_closure_collector),
                        ('posttrain_closed_audit_index_cache_advice_20261206_v17',closed_index_advice_v17),
                        ('rl_native_actor_two_rank_cpu_20261207_v3',native_actor),
                        ('rl_native_journaled_online_cpu_20261206_v3',native_online),
                        ('rl_durable_online_cpu_20261206_v4',online_stream),
                        ('rl_durable_zero_infra_cpu_20261206_v4',zero_infra),
                        ('rl_durable_online_unit_cpu_20261206_v4',stream_unit),
                        ('group_prefill_reuse_benchmark_cpu_20261206_v2',group_prefill),
                        ('posttrain_v5_pack_origin_results_20261206_v1',{
                            'checked_at':datetime.now(timezone.utc).isoformat(),
                            'status':'ALL_SIX_ORIGIN_AUDITS_COMPLETE_NOT_RECIPE_OR_RELEASE' if len(pack_origin_results)==6 else 'PARTIAL_ORIGIN_AUDITS_NOT_COMPLETE_OR_RELEASE',
                            'completed_stages':len(pack_origin_results),'expected_stages':6,'results':pack_origin_results})]:
        if value:(ROOT/'report/metrics'/(name+'.json')).write_text(json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2)+'\n')
    target=ROOT/'report/metrics/posttrain_preparation_20261204.json';target.write_text(json.dumps(public,ensure_ascii=False,sort_keys=True,indent=2)+'\n')
    passed=sum(a['completed'] for a in acquisitions);total=sum(a['total'] for a in acquisitions)
    lines=['# 后训练并行准备进度（2026-12-04）','',f"采样时间：{public['sampled_at']}。正式pretrain继续运行；未启动正式SFT/RL，所有准备worker隐藏CUDA。",'',
        f"逐attempt已校验下载 **{passed}/{total}** 个资产，约 **{sum(a['verified_bytes'] for a in acquisitions)/1e9:.3f} GB**（含重复来源说明文件，不作为全局唯一语料量）。Infinity原attempt的7个401错误保留；新授权attempt已完成7分片+来源说明文件，不回写原INCOMPLETE。",'',
        f"按repo/revision/file去重的资产覆盖：{len(declared_assets & verified_assets)}/{len(declared_assets)}，尚未验证{len(declared_assets-verified_assets)}。这仅去掉重复文件清单，不代表内容/行级去重；历史失败分片由独立授权attempt补齐。",'',
        f"**{q['passed']}项CPU测试通过**（{q['duration_seconds']}秒）。真实tiny SFT20更新/精确恢复、tiny GRPO80更新的早期结果继续有效；新增全局切分/污染扫描、真实下载代码gold和三类负对照、二进制打包游标与TorchTitan SFT候选adapter对拍。",'',
        '## 数据处理快照','', '| 来源尝试 | 状态 | 实际源行数 |','|---|---|---:|']
    lines += [f"| {s['attempt']} | {s['status']} | {s['source_rows']} |" for s in sources]
    if code:lines += ['',f"代码奖励补充源实际处理{code['counts']['source_rows']}行，局部gold/负对照通过候选{code['counts'].get('decision_candidate',0)}条，其余review。这是代码执行校准，尚未完成全局污染与题族切分；不是模型代码能力成绩。"]
    if global_state:lines += ['',f"初始global-20261204-v1归并：{global_state['status']}；已输入{global_state.get('counts',{}).get('input_unique_records',0)}条源内唯一记录。",f"基准参考题数：{json.dumps(global_state.get('benchmark_counts',{}),sort_keys=True)}。参考数据从不进入训练集。"]
    if roster:lines += ['',f"RL题目保留索引已完成：{sum(roster['counts'].values())}条源记录、{roster['unique_canonical_tasks']}道canonical题、{roster['canonical_alias_count']}个别名；{sum(roster.get('unreservable_counts',{}).values())}条无法可靠保留的题显式review，禁止进入RL训练。基线全SFT池匹配和独立审计已完成；新增补充源仍需重新全局治理。"]
    if pipeline:lines += ['',f"CPU流水线：{pipeline['status']}。依赖按顺序为完整global池→curation→独立契约审计→8K train/validation/test打包；最多2个CPU worker。V2内存守卫同时要求raw≥16GiB、effective≥32GiB；仅信用clean inactive file的1/4、上限16GiB，不主动回收生产训练缓存。旧V1因raw-only守卫等待被停止，未启动子任务，源码/配置/失败证据已保留。该流水线不签发训练release。"]
    if cache_advice:lines += ['',f"已正常退出的curator临时SQLite（{cache_advice['file_bytes']:,}字节）单独fsync并发送POSIX_FADV_DONTNEED，文件保留、stat几何不变；cgroup usage观测{cache_advice['cgroup_usage_before']:,}→{cache_advice['cgroup_usage_after']:,}，包含并发影响，不将全部差额归因本次操作。未写系统drop_caches、未触及pretrain数据；原门槛下审计随后启动。"]
    if curated:lines += ['',f"初始curated-20261204-v1：{curated['status']}；计数{json.dumps(curated.get('counts',{}),ensure_ascii=False,sort_keys=True)}。P035扩展基准后不得继承为正式训练准入。"]
    if mixture:lines += ['',f"SFT训练候选共{mixture['all']['serialized_tokens']:,}个序列token、{mixture['all']['assistant_targets']:,}个assistant目标token；8K pack已全量重编码及独立二进制审计，32K尚未物化。两份主要中文来源仅占8K目标token的{mixture['8k']['two_source_target_share']:.2%}、全部候选的{mixture['all']['two_source_target_share']:.2%}；这不是精确中文token份额。中文token配比、32K短样本replay及实际质量消融未冻结，不能按99.5万条等同均衡混合。"]
    if packed:
        train=next(p for p in packed['packs'] if p['split']=='train')
        lines += ['',f"8K train/validation/test独立全量扫描：{packed['status']}。训练{train['num_packs']:,} packs、{train['counts']['records']:,}条记录、{train['counts']['assistant_targets']:,}个实际assistant目标；序列占用{train['serialized_token_occupancy']:.2%}、loss目标密度{train['assistant_loss_density']:.2%}。覆盖全文件SHA、标签/EOS/对话边界、全样本ID集合相等与944个目标token混合窗口；没有签发理想混合或语义质量PASS。"]
    if candidate_audit:lines += ['',f"独立候选契约审计：{candidate_audit['status']}。"]
    if longwriter:lines += ['',f"LongWriter独立源处理：{longwriter['status']}，已对账{longwriter.get('counts',{}).get('source_rows',0)}行；目的标签显式映射统一schema，超32K保留review且不截断，尚未全局治理/合入。"]
    if hf_access:lines += ['',f"HF官方隔离OAuth登录与固定revision文件访问：{hf_access['status']}。未导出任何凭据。"]
    if infinity:lines += ['',f"Infinity补充源：{infinity['status']}，已处理{infinity.get('counts',{}).get('source_rows',0):,}/{infinity.get('expected_parquet_rows',0):,}行。独立包装器复用现有adapter，sole-length drop保留review，终态前全量schema/输出计数复核；CC-BY-SA-4.0来源许可独立保留，尚未全局合入。"]
    if metadata_inventory:
        for name,profile in metadata_inventory['profiles'].items():
            zh=sum(v for k,v in profile['languages'].items() if k.startswith('zh'))
            lines += ['',f"新增{name}全量metadata：{profile['rows']:,}行，上游中文标签{zh:,}行（{zh/profile['rows']:.2%}）；不是独立语言验证或assistant token比例。"]
        lines += ['', '0625实际中文上游标签仅8077/659808（1.224%），不能把目录级中英标签当成中文补充已达标。7M_core原始子来源19个，保留逐记录来源元数据并待许可/质量复核；Gen原始source=Subjective。']
    for name,variant in variants.items():
        if variant:lines += ['',f"{name}结构处理：{variant['status']}，已处理{variant.get('counts',{}).get('source_rows',0):,}/{variant.get('expected_parquet_rows',0):,}行；独立source_id，不与0625混为一份来源配额。"]
    if additional_benchmarks:lines += ['',f"新增MMLU/MMLU-Pro全池扫描：{additional_benchmarks['status']}，当前计数{json.dumps(additional_benchmarks.get('counts',{}),sort_keys=True)}。已实证存在旧候选训练题与heldout完整正文重叠，旧候选被阻塞；新V3修复状态见后文，旧packing计数PASS不等于数据可训练。非终态计数只是已扫描前缀。"]
    if extension_pipeline:lines += ['',f"扩展候选流水线：{extension_pipeline['status']}；依次等待全部补充源→全局归并→加入TACO及13类基准的curation→独立契约审计。全部源码/config按SHA冻结、父进程start ticks核验、raw/effective内存准入守卫；不会自动pack或启动GPU/签发release。新增行数caps只是候选筛选上限，正式目标token配方仍未冻结。"]
    if expanded_global:lines += ['',f"当前global-20261204-v2：{expanded_global['status']}；当前输入{expanded_global.get('counts',{}).get('input_unique_records',0):,}条源内保留记录。14个源的已完成输出总数为5,767,685；扫描终态前不将前缀计数当成全局唯一或最终训练数量。"]
    if expanded_curated:lines += ['',f"当前curated-20261204-v2：{expanded_curated['status']}；当前计数{json.dumps(expanded_curated.get('counts',{}),sort_keys=True)}。"]
    if expanded_audit:lines += ['',f"扩展V2独立契约审计：{expanded_audit['status']}。该审计不代替语义质量、token配方与GPU门禁。"]
    if auxiliary:lines += ['',f"独立近重/候选DAG辅助工具{auxiliary['passed']}项CPU控制通过；按P058变化后的完整来源闭包重新资格，历史版本不重复累计。与{q['passed']}项SFT/RL检查分别统计，不从缺省subtotal字段推测子项数量。"]
    if supervision:lines += ['',f"监督权重盘点工具：{supervision['passed']}项CPU合成控制通过；源码SHA绑定回执，分别对账curation和独立契约审计。真实修复版全池结果见后文；它们与{q['passed']}项SFT/RL及22项既有辅助检查分别统计。"]
    if reward_variant_impact:lines += ['',f"**P038历史阻塞：** TACO raw25443→SQLite唯一24835，608条差额；440组有效测试不同、44组candidate/review判定不同。V2选中影响RL train {reward_variant_impact['counts']['selected_conflict_train']}条、validation {reward_variant_impact['counts']['selected_conflict_validation']}条，未正式训练。不同测试不等于已证实语义矛盾，仍需保留来源并先隔离；原V2契约审计不能代替此门禁。"]
    if reward_variant_cpu:lines += ['',f"奖励变体工具{reward_variant_cpu['passed']}项CPU控制通过；对应的14项SFT source/selected/cross-source反例已计入{q['passed']}，不能再加一次。同prompt的有效测试/判定/split不同则review，完整保留来源；stdio和MBPP assertions/setup分别定义有效契约，不拼接未校准tests或自动promote。最终准入须真实重建及新curation的完整终态证据。"]
    if reconciled_taco:lines += ['',f"TACO奖励变体重建：{reconciled_taco['status']}；计数{json.dumps(reconciled_taco.get('counts',{}),sort_keys=True)}。旧source及失败attempt保留。"]
    if reconciled_apps_mbpp:lines += ['',f"APPS/MBPP奖励源重建：{reconciled_apps_mbpp['status']}；计数{json.dumps(reconciled_apps_mbpp.get('counts',{}),sort_keys=True)}。原raw结构完成状态本身不能绕过新consumer的变体门禁。"]
    if reward_family_index:lines += ['',f"完整修复源canonical代码题族{reward_family_index['canonical_code_families']}个，{reward_family_index['blocked_reward_families']}个在源内或跨源契约规则下需隔离；不将不同tests都称为语义矛盾。curation和独立审计均使用冻结raw任务正文映射，避免starter code差异改变比较键。"]
    if repair_pipeline:lines += ['',f"修复版V3候选流水线：{repair_pipeline['status']}；全量新筛选→独立审计，绑定启动时163项CPU资格及两份重建源；该执行身份不回写为后续184项。不会自动pack或启动GPU。"]
    if repaired_curated:lines += ['',f"修复版curated-20261205-v3：{repaired_curated['status']}；当前计数{json.dumps(repaired_curated.get('counts',{}),sort_keys=True)}。"]
    if repaired_audit:lines += ['',f"修复版V3独立审计：{repaired_audit['status']}；仍需全池词面/语义/关系组件、监督配方及GPU门禁。"]
    if repaired_resolution:lines += ['',f"P035/P038具体修复复核：V3新筛选及独立13类声明基准契约审计已完成；全部{repaired_resolution['selected_rl_scanned']}条选中RL重读，原93条受影响ID及受阻代码族剩余命中{repaired_resolution['remaining_old_or_blocked_matches']}。只对新V3候选契约关闭这两个具体阻塞；旧V1/V2和旧pack始终未获准入，更广语义质量与最终release仍OPEN。"]
    if full_supervision:lines += ['',f"真实全池监督盘点：{full_supervision['status']}，已扫描{full_supervision['rows_scanned']:,}条并与完整curation/独立审计对账。8K训练1,490,432条、1,262,794,705个assistant目标；中文标签记录目标约6.82%，显式reasoning记录约34.01%。32K训练39,526条、487,412,175个目标；相应约0.97%/98.35%。只是记录条件的目标权重，非精确中文/thinking token；正式配方与短replay仍待冻结。"]
    if full_near:lines += ['',f"真实全V3池词面关系审查快照：{full_near['status']}；计数{json.dumps(full_near.get('counts',{}),sort_keys=True)}，时间{full_near.get('updated_at')}。非终态只报前缀，所有边和预算未覆盖成员均review，不自动删除/合并/签发训练release。"]
    if component_controls:lines += ['',f"新增词面组件审查工具：{component_controls['passed']}项CPU反例通过，与{q['passed']}主检查及近重/候选DAG辅助分别计数，原22组件项已包含在当前24中；覆盖传递组件、切分伪造、缺失ID/源变化和资源预算。不会按相似度自动删题或移动heldout。"]
    if components:lines += ['',f"真实全池关系组件：{components['status']}；当前计数{json.dumps(components.get('counts',{}),sort_keys=True)}。跨split/branch传递组件及检索未解决成员一并review；未标记补集也不是可训练release，仍需语义/内容/许可判断、新候选物化和独立审计。"]
    if science:lines += ['',f"科学推理补充候选OpenScienceReasoning-2：{science['status']}，已验证{science['completed']}/{science['total']}资产，revision174b02c9cdf231f220765b2a1d5ece4550921894、CC-BY-4.0。声明1600812行的三列input/output/expected_answer；完整字节已验证，整源处理/学科与reasoning正确性不等于通过，不自动合入V3。见[源审查](../sft/docs/SCIENCE_SOURCE_REVIEW_20261205.md)。"]
    if science_controls:lines += ['',f"科学源{science_controls['passed']}项适配/ledger/参考一致性反例在当前{q['passed']}主套件中重新通过，不再额外累加。旧专项/8行校准回执保留其原源码身份；读取修复后的当前资格见主套件与完整读取/持久前缀回执。所有raw参考在teacher格式/大小检查前记账；同prompt参考差异或exact-dialogue判定差异先review，完整variants和source failures分别对账。实际零记录Counter缺键失败保留后补明确零值，不改测试弱化断言。"]
    if science_prefix:lines += ['',f"真实已验证科学源前8行已完成正式tokenizer/shifted targets/schema及ledger校准，非全量质量证明。独立内容review ledger已绑定一个观察到teacher自述其它可能选项的记录，raw行SHA不符即拒绝，未判断科学选项真伪。"]
    if science_failed:lines += ['',f"原科学源v1失败证据：{science_failed['status']}，{science_failed.get('updated_at')}，{science_failed.get('error_type')}；观测{science_failed['counts']['source_rows']}行不是提交游标，旧attempt/SQLite/log均保留，下游旧控制器正确拒绝。"]
    if science_reader:lines += ['',f"修复读取器实际完整扫描{science_reader['rows']}行，逐条核验{science_reader['committed_prefix_rows_compared']}条已提交raw SHA，峰值RSS{science_reader['max_rss_bytes']} bytes；这不是完整编码/最终数据release。"]
    if science_resume:lines += ['',f"持久前缀资格：{science_resume['status']}，时间{science_resume.get('updated_at')}；durable={science_resume.get('durable_rows')}，须重放未提交行={science_resume.get('uncommitted_rows_to_replay')}。"]
    if science_controller:lines += ['',f"新科学源v3控制器：{science_controller['status']}，时间{science_controller.get('updated_at')}。"]
    if science_prepared:
        if science_prepared['status']=='STRUCTURAL_CANDIDATE_PREPARED_NOT_TRAINING_RELEASE':
            decisions={decision:sum(v['rows'] for k,v in science_prepared['outputs'].items() if k.endswith('.'+decision)) for decision in ('candidate','review')}
            lines += ['',f"整科学源实际完成：{science_prepared['updated_at']}，{science_prepared['counts']['source_rows']} raw行，{science_prepared['full_output_schema_audited_rows']}条保留输出全部schema核验；最终输出判定{json.dumps(decisions,sort_keys=True)}，raw decision计数在题族重整前，不能混作最终候选数。全部1600812参考/variants保留，92参考冲突族的185条原候选转review；从durable800000克隆并重放400尾行后完成。独立跨源/基准及全局混合/内容/组件/final pack门禁仍另行执行，不自动合入V3或发训练release。"]
        else:
            lines += ['',f"科学源当前：{science_prepared['status']}，{science_prepared.get('phase')}，{science_prepared.get('updated_at')}，计数{json.dumps(science_prepared.get('counts',{}),sort_keys=True)}。这些是处理前缀，未代替终态对账；原8GiB RSS与raw16/effective32GiB守卫、CPU/nice15/CUDA隐藏不变。"]
    if science_access:
        access_ok=all(x['existing_access_authorized'] for x in science_access['sources'])
        lines += ['', 'GPQA/HLE现有账号实际访问已获授权，两个固定revision一字节探测均206；用户本人完成访问条件，历史403回执保留。7/7资产已校验，只作隔离参考/评测，原始题目/答案/专家信息不入Git或训练。候选与科学输出的覆盖分别由下方实际终态证明。' if access_ok else 'GPQA/HLE部分访问仍受限；按实际账号探测保留阻塞，不代为接受条件或声称完整覆盖。']
    if science_catalog:
        lines += ['', f"新增参考目录：{science_catalog['status']}，{science_catalog['counts']['source_rows']}个试题文件原始行（GPQA子集重叠不当成独立问题）、{science_catalog['counts']['unique_references']}个题面/修订/canary文本引用、{science_catalog['counts']['reference_variants']}条文件/行/字段来源。GPQA546个upstream ID；HLE2500条中2158纯文本/342有图像，仅提供文本引用，不宣称完整多模态评测或像素去污染。独立25项catalog/17项audit/6项wrapper CPU控制与{q['passed']}主项、跨源25项和辅助27项分别统计。"]
    if science_benchmark_curated:lines += ['',f"V3新增GPQA/HLE实际全池文本审计：{science_benchmark_curated['status']}，{science_benchmark_curated['updated_at']}，计数{json.dumps(science_benchmark_curated['counts'],sort_keys=True)}。零命中限于冻结的文本策略，非语义/图像/pretrain无污染证明。旧整体控制器因科学源失败而拒绝第二阶段，第一阶段有效结果保留。"]
    if science_benchmark_pipeline:
        lines += ['', f"GPQA/HLE全池审查调度：{science_benchmark_pipeline['status']}，阶段{science_benchmark_pipeline['current_stage']}；新v2仅在科学源及跨来源review实际完成后扫描全部科学输出，复用已完成V3全池审计，不重复运行。只生成review overlay，不自动改数据/pack或发release。"]
    if lexical:lines += ['',f"文本近重复可控检索：{lexical['paired_neighbors_retrieved']}/{lexical['eligible_pairs']}组局部字符扰动检回各自原题（固定MMLU/MMLU-Pro各500），完整资格{lexical['total_qualification_seconds']:.3f}秒，其中索引/检索{lexical['elapsed_seconds']:.3f}秒；不代表语义/真实改写召回或百万级性能。全修复版池review图实际进度见上方快照；边、超预算及Unicode/数值歧义都保留review，人工/语义判断及split关系隔离另做。"]
    if short_recovery:lines += ['',f"旧源length-only drop重建：{short_recovery['status']}，计数{json.dumps(short_recovery.get('counts',{}),sort_keys=True)}；仅review，不自动进入训练。LongWriter新attempt已把6条有效短中文请求从drop保留为review，既有candidate输出SHA不变。V2 owner确认退出后共享quality已迁移sole-length→review，未知许可理由保留，其它无效文本/空回答等仍drop；完整CPU回归覆盖。"]
    if taco:lines += ['',f"TACO gold校准：{taco['status']}，已处理{taco['counts']['source_rows']}/25443行、{taco['counts'].get('decision_candidate',0)}条局部候选；全部测试与负对照校准完成后才能合入新的RL候选池。"]
    if native:lines += ['',f"真实2个CPU进程通过Gloo/DDP全局assistant-token目标对拍及原生同步DCP恢复。模型+AdamW+实际TorchTitan LR scheduler+游标+逐rank Torch/Python/NumPy RNG恢复后，下一次更新参数最大差异{max(r['native_resume_next_update_max_parameter_delta'] for r in native['ranks'])}；对独立串行目标差异{max(r['serial_objective_max_parameter_delta'] for r in native['ranks']):.3g}。这不覆盖FSDP/NCCL、GPU异步保存或SIGKILL。"]
    if online:lines += ['',f"在线GRPO实际CPU闭环：{online['optimizer_updates']}次AdamW更新、2个独立原生KV rollout worker、G8、每更新{online['groups_per_update']}组，策略版本{online['policy_version']}均获worker确认。版本预算+批事务将旧实现292组过期浪费降至{online['discarded_stale_groups']}组；用时{online['elapsed_seconds']:.3f}秒。合成16题训练任务准确率{online['initial_diagnostic']['training_task_mod4_class_accuracy']:.2%}→{online['final_diagnostic']['training_task_mod4_class_accuracy']:.2%}，接近随机，不能声称能力提升。"]
    if positive:lines += ['',f"独立可学习正对照：固定提示的奖励类别概率{positive['initial_reward_class_probability']:.6f}→{positive['final_reward_class_probability']:.6f}，{positive['optimizer_updates']}次更新、{positive['discarded_stale_groups']}过期组。只证明优化/同步机制可学习，不是数学、自然语言或held-out成绩。"]
    if durable:lines += ['',f"在线RL静止边界CPU恢复：{durable['status']}。actor/Adam/冻结reference/采样器与prompt游标/全部Torch-Python-NumPy RNG精确恢复；控制下一批及下一更新最大差异{durable['controlled_next_update_max_parameter_delta']}。两次真实自有CPU子进程SIGKILL验证：未发布完成marker的保存被拒绝，完整checkpoint恢复后实际继续至版本{durable['resumed_policy_version']}。仅固定LR/lag0/无在途队列的CPU协议资格，GPU/native分片与跨设备传输仍未测。"]
    if delivery:lines += ['',f"新增持久投递/actor事务CPU实测：{delivery['status']}，用时{delivery['elapsed_seconds']:.3f}秒，两种actor故障边界共6次真实自有子进程SIGKILL。checkpoint前故障先实际恢复再重放一次更新；完成marker后故障恢复新checkpoint并补记消费、不再step。两种恢复均参数最大差0、Adam状态精确相同。首次诊断脚本重复resume被框架拒绝，失败保留后修正调用并重测；其中18项journal与3项checkpoint新增已计入主套件；52项目标是历史主套件子集，不额外累加。长期online producer集成、GPU/native DCP/非零lag/断电尚未合格；详见[持久事务说明](../rl/docs/DURABLE_DELIVERY_20261205.md)。"]
    if online_stream:lines += ['',f"多轮journaled online runner：{online_stream['status']}，每种实际连续{online_stream['durable_optimizer_updates_per_case']}次持久更新，共{online_stream['actual_sigkills']}次自有CPU子进程SIGKILL；普通重启及各边界与不中断控制逐参数/Adam/采样计数对拍。本次prefill_compute_reuse={online_stream.get('prefill_compute_reuse',False)}；开关和policy源码纳入run/checkpoint，切换后恢复拒绝。独立task seed是实际采样RNG，原native worker Generator保持未使用状态。当前实测回执绑定当前源码，旧版本次数不重复累加；非GPU/长期负载/能力资格。"]
    if stream_unit:lines += ['',f"持续runner专项{stream_unit['passed']}项CPU检查通过（{stream_unit['pytest_seconds']}秒），包含可选prefill真实前向工作量、配置冻结、显式sampling_seed及切换后恢复拒绝；与{q['passed']}主检查、14项独立prefill policy控制分别统计。"]
    if online_stream and online_stream.get('fresh_run_container_independence_verified'):lines += ['',f"P042已修复：显式sampling_seed={online_stream['explicit_sampling_seed']}仅与逻辑任务上下文派生采样，task ID仍绑定run。真实两份无关Python/NumPy RNG不同的base容器，actor相同而run SHA不同，8更新后参数/Adam/采样计数仍精确一致；这不声称故意不同的全局RNG状态也相同。当前实测绑定版本替代历史证明，旧次数不累加。"]
    if group_prefill:
        cases=group_prefill['cases']
        prefill_ratios=[c['prefill_speed_ratio_baseline_over_reuse'] for c in cases]
        generation_ratios=[c['whole_generation_speed_ratio_baseline_over_reuse'] for c in cases]
        lines += ['',f"重复prompt prefill计算复用实测：{group_prefill['parameter_count']}参数FP32/单CPU线程，{len(cases)}组，prefill中位耗时比旧/复用约{min(prefill_ratios):.2f}–{max(prefill_ratios):.2f}，含32输出token生成约{min(generation_ratios):.2f}–{max(generation_ratios):.2f}。真实hook核对prompt前向token从G×S降为S，KV保持每回答私有；没有paged KV或跨请求缓存。实测CPU值不外推1.52B/H800，MEASURED不改为生产PASS。见[实验与接入边界](../rl/docs/GROUP_PREFILL_REUSE_20261205.md)。"]
    if zero_infra:lines += ['',f"定向零方差/verifier基础设施边界：{zero_infra['status']}，实际4次持久更新中补采样{zero_infra['actual_zero_variance_groups_after_bootstrap']}组零方差；另{zero_infra['actual_sigkills']}次自有CPU子进程强杀恢复后模型/Adam/采样计数与不中断控制精确相同。补采样预算1耗尽、verifier连续3次失败两个真实负对照均停止且不step，任务分别保留READY或FAILED，未将基础设施失败写reward=0。旧v1普通8更新轨迹零方差为0；当前普通轨迹实际触发{sum(r.get('zero_variance_groups',0) for r in (online_stream or {}).get('control_trace',[]))}组，定向控制另外覆盖密集补采样和预期失败边界。仍非GPU/RPC/长期负载或能力资格。"]
    lines += ['','## 已实现与实际边界','',
        '- SFT使用独立TorchTitan候选adapter，保持原生参数名/权重绑定，支持segment block-causal、位置重置、assistant token归一化、分块CE和有身份的pack游标。CPU前向/SDPA梯度/分块loss对拍通过；Flex CPU只测前向，GPU反向、编译和性能未测。',
        '- 原生KVcache、GRPO目标、严格版本队列及代码执行隔离已做CPU机制测试；完整GPU异步采样/权重传输/断点闭环尚未合格。旧verl/SGLang环境锁保持BLOCKED，未修改活跃环境。',
        '- 首个全局池仍是结构候选。包装剥离、保留问题全文核验与短中文基准匹配已在全量curation和独立契约审计执行；宽泛语义/改写近重与内容质量仍OPEN。低频64字符anchor仅加速检索，命中后仍核验完整题目，避免只凭boilerplate误杀。',
        '- V2 metadata保留逐源许可与转换记录，重新计算变更消息的token；source cap的选择哈希与最终全局shuffle哈希独立，K路归并避免按源拼接和早期配比偏移。整数final匹配/Python AST仅是局部检查，不证明推理正确或代码可执行。',
        '- [监督权重盘点工具](../sft/docs/SUPERVISION_PROFILE_20261205.md)按任务/语言标签/显式reasoning字段/回答基本汉字band汇总实际记录目标数。真实全池扫描已完成；记录标签与字符占比不能替代精确中文或thinking token份额。',
        '- Codeforces不完整official tests、只有样例的APPS题、未知许可、疑似污染与隐私信息均需review。Infinity已由用户官方网页授权并完成固定revision补充下载；新attempt独立保留原401历史。LongWriter已独立处理但尚未全局治理合入；LongAlign数据card许可不明，未从代码仓Apache推断数据可直接训练。',
        '- 全部GPU训练入口须等待4K WSD→16K→64K完整链路与能力门禁结束；短暂空闲不等于释放资源。','',
        '[完整机器快照](metrics/posttrain_preparation_20261204.json)、[SFT准备说明](../sft/docs/PREPARATION_20261204.md)、[工业RL方案](../rl/docs/INDUSTRIAL_PLAN_20261204.md)。原始数据、权重与重型运行证据留在外部data/posttrain，不入Git。']
    if native_actor:
        lines += ['', f"原生RL actor双CPU rank候选：{native_actor['status']}。全局动作token目标与串行最大参数差{max(r['serial_max_parameter_delta'] for r in native_actor['ranks']):.6g}，梯度累积划分差{max(r['accumulation_max_parameter_delta'] for r in native_actor['ranks']):.6g}；同步原生DCP恢复后下一步参数差{max(r['dcp_next_update_parameter_delta'] for r in native_actor['ranks'])}、Adam精确一致。22项专项已计入主套件；target别名、DDP mean/FSDP sum及全局零不step边界见[原生actor说明](../rl/docs/NATIVE_ACTOR_20261205.md)。GPU与长期RPC rollout资格仍未通过。"]
    if native_online:lines += ['',f"原生core.* actor已接入cached rollout及strict-lag0持久journal：{native_online['status']}，实际{native_online['durable_optimizer_updates_per_case']}次连续durable更新、{native_online['actual_sigkills']}次自有CPU子进程SIGKILL，{native_online['elapsed_seconds']:.3f}秒；正常/fresh-RNG/强杀场景参数差0、Adam和采样计数精确一致。CPU reference torch.save保存原生权重键，不是DCP/GPU/FSDP或长期RPC资格。见[原生在线接口](../rl/docs/NATIVE_ONLINE_20261205.md)。"]
    if science_cross:
        lines += ['', f"科学源跨来源review工具：{science_cross['passed']}项合成CPU控制（{science_cross['pytest_seconds']}秒）独立于{q['passed']}主项；真实已关闭8行prefix重新绑定raw/record SHA、题族及system变化匹配。只接受完整终态源DB，实际全池结果见下方；未完成的扫描不继承工具PASS，不自动合入curation/pack或发release。见[跨来源说明](../sft/docs/SCIENCE_CROSS_SOURCE_REVIEW_20261205.md)。"]
    if science_cross_full:lines += ['',f"真实跨来源全池审查：{science_cross_full['status']}，{science_cross_full['updated_at']}，计数{json.dumps(science_cross_full['counts'],sort_keys=True)}。覆盖原始1600812参考和13303待审teacher对，扫描冻结V3全1558716条，review overlay为0；仅声明完整prompt/参考族/exact teacher策略，不是改写/语义或科学真伪认证。"]
    if science_benchmark_source:lines += ['',f"科学源GPQA/HLE扫描当前状态：{science_benchmark_source['status']}，{science_benchmark_source.get('updated_at')}，计数{json.dumps(science_benchmark_source.get('counts',{}),sort_keys=True)}；完整终态仅证明此扫描范围，matched项仍需新curation隔离及独立重审，未发release。"]
    if science_clone_advice:lines += ['',f"新增基准worker曾被原内存守卫拒绝。已确认原source退出、local clone无fd/maps/sidecar且非保护inode，完整SHA匹配后仅对该本地副本发送缓存建议：{science_clone_advice['resident_bytes_before']}→{science_clone_advice['resident_bytes_after']}驻留bytes，所有文件/stat保留；published NFS为不同inode且是审查输入。原门槛重新准入后实际启动扫描，未改生产缓存或放宽守卫。"]
    if all_reference_controls:lines += ['',f"完整参考扩展工具当前{all_reference_controls['passed']}项/{all_reference_controls['pytest_seconds']}秒（独立{q['passed']}核心，含18 science审查/19组合元数据/26stream；旧17/37/38是历史或子集）。修复已命中后budget漏计，legacy reference-only枚举及大JSONL整行边界均保留失败。原raw16/effective32GiB与3GiB RSS不变，流式题干读取不保留巨大无关测试字段，见[全参考审查](../sft/docs/ALL_REFERENCE_REVIEW_20261206.md)。"]
    if all_reference_controller:lines += ['',f"实际全15类科学源审查：{all_reference_controller['status']}，{all_reference_controller.get('updated_at')}，计数{json.dumps(all_reference_controller.get('counts',{}),sort_keys=True)}。运行期计数仅前缀，须真正all_reference_status及父终态；startup receipt不是健康。与旧仅GPQA/HLE的12条终态结果分开，新curation仍须消费所有overlay并独立重审后才可准入。"]
    if canonical_reference_controls:lines += ['',f"全原始科学参考canonical索引：{canonical_reference_controls['passed']}项CPU控制/{canonical_reference_controls['pytest_seconds']}秒，独立核心及全参考审查控制。仅投影input/expected_answer，逐行对齐已关闭source_reference_contracts，覆盖丢弃/失败teacher；原严格题族与已有curation规范题族同时保留。不同参考/未解析参考产生review证据，普通坏teacher不连带隔离同题好回答，不证明科学真伪。见[原始参考题族索引](../sft/docs/SCIENCE_CANONICAL_REFERENCES_20261206.md)。"]
    if canonical_reference_controller:lines += ['',f"原始参考索引实际控制器：{canonical_reference_controller['status']}，{canonical_reference_controller.get('updated_at')}，计数{json.dumps(canonical_reference_controller.get('counts',{}),sort_keys=True)}。只有完整终态和闭合SQLite身份可供后续新curation消费，运行前缀及工具控制不代表全量完成或数据release。"]
    if family_review_controls:lines += ['',f"题族隔离ledger工具{family_review_controls['passed']}项/{family_review_controls['pytest_seconds']}秒独立CPU控制，覆盖父终态/source/SHA/全15类清单、未知/重复ID、组件全成员与实际cohort绑定、matched与budget重叠计数。普通teacher质量不作全族传播，未命中补集不自动release。"]
    if family_review_full:lines += ['',f"题族隔离ledger实际状态：{family_review_full['status']}，{family_review_full.get('updated_at')}，计数{json.dumps(family_review_full.get('counts',{}),sort_keys=True)}，原因对应题族数{json.dumps(family_review_full.get('hold_reason_families',{}),sort_keys=True)}。完整父输入/闭合SQLite绑定；它只是新curation的待审政策输入，仍须保留原完整pool的held-out/RL保留题约束，重新对实际选中集做all15/schema/near/目标token审计与pack，不能视为最终数据发布。见[题族隔离ledger](../sft/docs/FAMILY_REVIEW_LEDGER_20261206.md)。"]
    if family_curation_controls:lines += ['',f"新完整池selector当前{family_curation_controls['passed']}项/{family_curation_controls['pytest_seconds']}秒CPU控制，含18政策消费/原始split子集及3完整联合流程，不重复累加为core或独立18项。验证选样前消费ledger、RL保留题、被drop的teacher原始held-out别名、实际schema/重编码与配置变化失败终态。v1 importlib收集失败保留，v2/v3通过；新science100000行是筛选cap，不是目标token训练配方或release。见[新筛选闭包](../sft/docs/FAMILY_POLICY_CURATION_20261206.md)。"]
    if family_curation_real_prefix:lines += ['',f"真实新筛选接口canary：{family_curation_real_prefix['status']}，{family_curation_real_prefix.get('checked_at')}，{json.dumps(family_curation_real_prefix.get('counts',{}),sort_keys=True)}，完整重编码/schema/raw canonical身份对齐；仅8条接口，不继承为整池筛选或最终质量。"]
    if family_curation_controller:lines += ['',f"实际新V4全池筛选：{family_curation_controller['status']}，{family_curation_controller.get('updated_at')}，计数{json.dumps(family_curation_controller.get('counts',{}),sort_keys=True)}。运行前缀不代表终态，完成仍须独立实际选中all15/contract/near/目标token审计与pack，未开始GPU SFT/RL。"]
    if family_curation_current and family_curation_current['status']=='CURATED_CANDIDATE_POOL_NOT_TRAINING_RELEASE':lines += ['',f"V4已实际完整处理{family_curation_current['counts']['processed']}输入、输出{sum(v['rows'] for v in family_curation_current['outputs'].values())}条/{len(family_curation_current['outputs'])}分片；全raw参考split={json.dumps(family_curation_current['raw_science_split_fences'],sort_keys=True)}，政策消费={json.dumps(family_curation_current['family_policy_applied'],sort_keys=True)}。这是筛选终态，不继承为独立契约/来源消息/全15/near/配方/pack或GPU PASS。"]
    if selected_family_controls and selected_all15_controls and selected_stage_controls:lines += ['',f"新独立审计控制分别{selected_family_controls['passed']}项/{selected_family_controls['pytest_seconds']}秒（源哈希+规范消息/不可变归属、全输入split/族隔离）、{selected_all15_controls['passed']}项/{selected_all15_controls['pytest_seconds']}秒（全15入口及严格零review）、{selected_stage_controls['passed']}项/{selected_stage_controls['pytest_seconds']}秒（隔离调度/owner/源/零计数）。不累加为core能力，旧29/10项已包含在当前30/12项中；关闭SQLite reader22另计。P055原回答/许可漏检与P057实际空WAL误拒均保留。原契约和全15已实际结束，新family-only完整重审在独立新attempt运行；最多两项重CPU任务，CPU/nice15/CUDA隐藏及原内存门槛。见[独立审计链](../sft/docs/SELECTED_AUDIT_CHAIN_20261206.md)。"]
    if closed_sqlite_controls and actual_closed_code_inputs:lines += ['',f"P057：原family实际在5054602输入后拒绝有空WAL/SHM的代码源，两后续队列依赖失败退出；失败attempt保留。新reader{closed_sqlite_controls['passed']}项/{closed_sqlite_controls['pytest_seconds']}秒单独通过，实际两代码源总{actual_closed_code_inputs['total_code_source_records']}行只读count接口通过且原文件/stat保留。集成后family30含旧29与真实checkpointed空WAL输入路线，22未重复计入30。旧all15闭包实际exit0后才编辑，原完整契约/all15保留各自实际执行源码版本与SHA；P058共享模块仅review零计数变化、IO函数AST未变，不把历史整文件pin写成当前匹配，也未重跑已有全池；工具/接口PASS不代替下面的整池真实结果。"]
    if selected_family_actual:lines += ['',f"当前独立family实测：{selected_family_actual['status']}，{selected_family_actual.get('updated_at')}，{json.dumps(selected_family_actual.get('counts',{}),sort_keys=True)}；完整源payload/批准消息/不可变归属、原始split及held族逐选中核对，不调用selector.policy.apply。该范围不证明科学语义真伪或最终配方/pack/GPU。"]
    if new_supervision_actual:lines += ['',f"V4剪除前完整监督盘点：{new_supervision_actual['status']}，{new_supervision_actual.get('updated_at')}，扫描{new_supervision_actual.get('rows_scanned')}条；精确加总已审计token元数据并对账source/stage，不是再次全量分词。"]
    if v4_supervision_target_analysis:lines += ['',f"新near组件剪除前基线：SFT train{v4_supervision_target_analysis['sft_train_rows']}行/{v4_supervision_target_analysis['sft_train_assistant_targets']}assistant targets；按zh记录标签条件目标全池4.274799%、8K5.982116%、32K0.678118%，非精确中文token。science100k行占26.520582%目标，code任务7.286452%。自然两stage混合要达到假设长阶段5% zh标签目标需81.48348% short-target replay，10%不可达；不是已选训练配方。隔离近重后需重盘点，详见[目标权重与供给诊断](../sft/docs/SUPERVISION_TARGET_MIXTURE_20261206.md)。"]
    if v4_new_component_actual:lines += ['',f"V4新near完整组件实测：{v4_new_component_actual['status']}，{v4_new_component_actual.get('updated_at')}，{json.dumps(v4_new_component_actual.get('counts',{}),sort_keys=True)}。全部listed review成员进入独立候选剪除，不只剪跨split边，也不自动admit其补集。"]
    if subset_controls:lines += ['',f"严格字节不变候选剪除/独立exact-subset工具{ subset_controls['passed']}项/{subset_controls['pytest_seconds']}秒通过；全部review成员排除，不refill、不改消息/许可/split；绑定已通过父契约/family/all15及完整组件。独立审计重新读父池，验证新记录集合恰为parent-minus-review，文件SHA重新绑定也不能掩盖回答/归属/顺序/成员变化。"]
    if v5_subset_pipeline:lines += ['',f"V5候选物化→独立字节子集→新契约→新监督盘点：{v5_subset_pipeline['status']}，{v5_subset_pipeline.get('updated_at')}，当前{v5_subset_pipeline.get('current_stage')}。已完成阶段{json.dumps({k:v['status'] for k,v in v5_subset_pipeline.get('stages',{}).items()},sort_keys=True)}；非最终配方/pack或GPUrelease。"]
    if v5_byte_audit:lines += ['',f"V5独立字节子集实测：{v5_byte_audit['status']}，parent={v5_byte_audit.get('parent_rows')}，kept={v5_byte_audit.get('kept_rows')}，excluded={v5_byte_audit.get('excluded_rows')}；继承父证明只基于实际字节包含，不等于剩余记录语义全部合格。"]
    if zero_component_negative:lines += ['',"P058主动反例：真实near→component在零关系、零关系但含一个unresolved成员两场景均KeyError review_edges；Counter JSON不保存零键，旧消费者直接索引。原setup目录错误与2个真实失败均保留；修复后component24含旧22+两新整链路例，IO/hash/path/RSS函数AST未变，变化闭包逐项重验，无累加历史次数。"]
    if v5_graph_pipeline:lines += ['',f"V5剪除后的独立near/组件复扫：{v5_graph_pipeline['status']}，{v5_graph_pipeline.get('updated_at')}；最终要求零review关系及零unresolved成员，不满足保留新overlay并阻塞，不放松预算。仍非穷尽语义/改写召回或最终训练release。"]
    if v5_complete_candidate_checks:lines += ['',f"V5候选完整实测汇总：{v5_complete_candidate_checks['status']}，{v5_complete_candidate_checks.get('checked_at')}，{v5_complete_candidate_checks['rows']}条/完整剪除{v5_complete_candidate_checks['review_members_excluded']}review成员；独立字节子集、新鲜契约、重盘点、1626453条实际零关系/零未决图均完整结束，两外层进程exit0。配方、全量编码/pack和GPU仍未准入。"]
    if v5_target_analysis:
        language=next(g for g in v5_target_analysis['grouped_summaries']['metadata_language'] if g['value']=='zh')
        code=next(g for g in v5_target_analysis['grouped_summaries']['task'] if g['value']=='code')
        stages=v5_target_analysis['stage_conditioned_zh_tag_targets']
        lines += ['',f"V5当前SFT train{v5_target_analysis['sft_train_rows']}行/{v5_target_analysis['sft_train_assistant_targets']}assistant目标元数据；zh标签条件{language['assistant_target_share_percent']:.6f}%（8K{stages['8k']['zh_tag_conditioned_target_share_percent']:.6f}%/32K{stages['32k']['zh_tag_conditioned_target_share_percent']:.6f}%）、code标签{code['assistant_target_share_percent']:.6f}%。只是按整条记录标签条件加总，非精确中文/代码token；5%/10%情景不当冻结配方或质量收益。"]
    if encoding_baselines:lines += ['',f"V5全部SFT重新编码/自然stage基线：{encoding_baselines['status']}，观测{encoding_baselines.get('updated_at')}、当前{encoding_baselines.get('current_stage')}。一个CPU worker，nice15/CUDA隐藏/OMP1、原内存守卫及3GiB RSS上限；真实逐条校验token和assistant目标，六个stage/split顺序执行。已结束阶段{json.dumps({k:v['status'] for k,v in encoding_baselines.get('stages',{}).items()},sort_keys=True)}。8对齐仅为候选资产，不是正式训练batch配方；自然32K未混短回放。"]
    if token_supply_bounds:lines += ['',f"V5联合监督供给诊断：{json.dumps({r['name']:round(r['maximum_total_assistant_targets'],3) for r in token_supply_bounds['results']},sort_keys=True)}。使用实际train元数据分组、短样本跨两阶段共享不重复供给、每阶段语言/任务及source约束。连续LP可拆开一条对话，故只给数学上界，不证明完整记录可行、科学真伪、精确中文token或质量收益；80/20、25%及各下限均是假设情景，未冻结。见[编码与联合供给](../sft/docs/FULL_REENCODING_AND_SUPPLY_20261206.md)。"]
    if pack_origin_lane:lines += ['',f"V5原始对话→pack全span独立审计：{pack_origin_lane['status']}，{pack_origin_lane.get('updated_at')}、当前{pack_origin_lane.get('current_stage')}；实际完成{len(pack_origin_results)}/6。内部SHA/自有ID数据库一致之外，从原始完整对话重新编码，核对所有ID/顺序/token/labels/边界及每个source目标窗口。新增14项CPU控制2.68秒含两个自洽重绑反例，原13项不累加；读者自身只读mmap页表驻留释放，无全局文件缓存回收请求。见[来源审计](../sft/docs/PACK_ORIGIN_AUDIT_20261206.md)。"]
    if closed_audit_index_advice:lines += ['',f"v16闭合私有审计索引缓存维护：三个实际exit0的family/near producer、旧临时SQLite不在当前encoder/原始来源审计活跃及排队输入中，无FD/maps/sidecar/别名/391保护inode。完整维护SHA后逐文件fsync+DONTNEED，驻留{sum(t['resident_bytes_before'] for t in closed_audit_index_advice['targets'])}→{sum(t['resident_bytes_after'] for t in closed_audit_index_advice['targets'])}bytes，字节/stat保留；原raw16GiB/effective32GiB准入未变。维护前守卫计算admitted={closed_audit_index_advice['memory_before_hash']['admitted']}、raw/effective={closed_audit_index_advice['memory_before_hash']['raw_headroom_bytes']}/{closed_audit_index_advice['memory_before_hash']['effective_headroom_bytes']}bytes，under_oom={closed_audit_index_advice['memory_before_hash']['under_oom']}；未启动未准入新heavy child。维护后原准入恢复；维护稳定身份不等于私有DB内容语义资格，cgroup变化含并发。"]
    if pack_scope_negative:lines += ['',"P059历史源码实证：从Git a4e9374读取原内部pack审计精确SHA f735b00c615be2fb43c91f78b45efadcd3ad2ce7f1b03a0cdf1d7f97e7d75d11，实际执行两个自洽重绑小样本均通过，当前原始来源检查均拒绝；所有fixture字节核验未变。初次辅助helper把pytest numbered目录和current软链重复匹配，在任何fixture哈希/审计前预检失败；原helper/失败保留，v2显式拒绝软链且唯一匹配后成功。不冒称实际候选遭改写或额外单测数量。"]
    if selected_fidelity_negative:lines += ['',f"P055负对照：{selected_fidelity_negative['status']}，旧checker在两条合成反例中未拒绝被改写回答/许可（fresh旧schema/完整token契约仍PASS）；原source/code/log与旧队列配置保留。当前checker独立核对允许的SFT canonical messages或完全不变RL messages及source/revision/license/upstream/reward等归属，另查license cohort一致。不是实际数据已被篡改或新全池审计通过的证明。"]
    if review_stage_controls:lines += ['',f"后续只读诊断调度{review_stage_controls['passed']}项/{review_stage_controls['pytest_seconds']}秒通过；两路都等待契约→family及全15审计父实际完整PASS与同一选中集的独立结果，才启动新近重→组件和监督盘点。旧near/controller27、component22、profile21源码逐项仍匹配原资格，不重复宣称已重跑。近重保守review及按记录标签加总已审计assistant目标不产生语义真伪、精确中文token、混合配方或训练补集release。见[新选中集诊断](../sft/docs/V4_POSTAUDIT_REVIEWS_20261206.md)。"]
    if new_near_component_lane and new_supervision_lane:lines += ['',f"V4新诊断队列：near/component={new_near_component_lane['status']}（{new_near_component_lane.get('updated_at')}）；supervision={new_supervision_lane['status']}（{new_supervision_lane.get('updated_at')}）。两旧审计lane全部结束后，两新lane合计最多两个重CPU worker；等待不是实际数据扫描PASS。"]
    if selected_contract_family_lane:lines += ['',f"当前family-only完整重审控制器：{selected_contract_family_lane['status']}，{selected_contract_family_lane.get('updated_at')}，当前{selected_contract_family_lane.get('current_stage')}；真实阶段记录{json.dumps(selected_contract_family_lane.get('stages',{}),sort_keys=True)}。等待依赖不是实际审计完成，只有实际退出/结果与源码SHA绑定才可准入。"]
    if selected_all15_lane:lines += ['',f"选中集全15独立审计控制器：{selected_all15_lane['status']}，{selected_all15_lane.get('updated_at')}；入口和控制器双重要求review/matched/budget全0。计算完成但仍有review的overlay保留并阻塞，未发布数据或GPU。"]
    if closed_published_science_advice:lines += ['',f"一次新测试入口在原内存门槛前拒绝，未启动pytest。真实SQL canary退出后，科学源已发布DB不在活跃/排队SQL输入集、无FD/maps/sidecar/保护inode，完整SHA核验后只对该闭合文件fsync+DONTNEED：驻留{closed_published_science_advice['resident_bytes_before']}→{closed_published_science_advice['resident_bytes_after']} bytes，文件/stat保留。原准入恢复；此处不同于旧local clone操作，未触及正在读取的source JSONL或pretrain缓存，cgroup变化含并发影响。"]
    if closed_v4_selection_advice:lines += ['',f"V4筛选实际退出后，下一契约worker被原内存守卫暂缓；确认独立审计从完整源及选中JSONL重建、不读selector私有SQLite后，仅对该已闭合文件完整SHA及单文件缓存建议，驻留{closed_v4_selection_advice['resident_bytes_before']}→{closed_v4_selection_advice['resident_bytes_after']} bytes，stat与文件保留。其SHA是维护时稳定身份，原producer没有该私有scratch的manifest摘要；不称原数据语义/内容已独立合格。原门槛不变，不触及生产或活跃输入缓存。"]
    if cache_helper_preflight_failure:lines += ['',"P056：首次缓存维护helper假设终态controller含command，实际argv在独立launch receipt，KeyError在目标哈希/fsync/缓存建议前退出。保留失败helper与回执，新v15绑定launch PID/ticks、资格、launcher及终态result SHA后才使用路径。无训练/文件内容修改，不隐藏辅助脚本失败。"]
    if science_cross_pipeline:
        lines += ['', f"跨来源全池review控制器：{science_cross_pipeline['status']}，CPU/nice15/CUDA隐藏；仅当科学源及其控制器真实终态、资格和独立curation审计全部对齐且原内存门槛准入后启动。该阶段不合并新训练集、物化pack或发布GPU。"]
    if complete_encoding_pack:lines += ['',f"完整自然stage编码与原始来源审计：{complete_encoding_pack['sft_rows']} SFT records、全部split {complete_encoding_pack['all_split_assistant_targets']}目标、train {complete_encoding_pack['train_assistant_targets']}目标，六项producer及独立auditor真实exit0；共享冻结chat定义，所有原始ID/顺序/input/labels/边界/source窗口精确一致。P059完整实际验证通过，最终混合/短回放与GPU仍需单独准入。"]
    if verifier_failure_controls:lines += ['',f"P061异常证据传递：{verifier_failure_controls['passed']}项定向通过，新增11项已包含在当前{q['passed']}主套件内；stdio/callable失败保留有界退出码/耗时/stderr摘要和SHA，校准review保留实际负对照结果，分类/奖励/成功结果/预算不变。原Git三条合成故障旧丢失/新传递已复现，P034历史主机原因仍未知。见[诊断与复验](../rl/docs/VERIFIER_FAILURE_EVIDENCE_20261206.md)。"]
    if closure_collection_recovery:lines += ['',"P062恢复汇总：原生在线/持久在线/零方差与infra/专项unit都已实际PASS，prefill子进程exit0并生成--out目录下benchmark_status.json，其状态为MEASURED。原collector把目录当文件，实际IsADirectoryError且外层exit1保留；新15项显式文件/目录/终态/退出码/来源合同控制后只收集已完成原产物，不重复实验、不改写原失败，也不把MEASURED升级为生产PASS。"]
    if pilot_selection:
        lines += ['', '完整记录混合候选已实际选出：全部1597636条训练记录编码位置索引完成，15项索引控制及19项完整记录选择控制通过；三套候选均真实exit0。选择哈希和原训练shuffle独立，8K与32K阶段使用不同sample，无跨阶段重复；32K约25%监督目标来自原短桶。以下均按整条记录metadata加总目标，不是精确中文/代码token，也未衡量能力收益。', '',
                  '| 实验候选 | 总assistant目标 | 8K zh/code目标 | 32K zh/code目标 |', '|---|---:|---:|---:|']
        for name, entry in sorted(pilot_selection['variants'].items()):
            short,long=entry['summary']['8k'],entry['summary']['32k']
            lines += [f"| {name} | {entry['total_assistant_targets']} | {short['metadata_zh_target_fraction']:.4%}/{short['metadata_code_target_fraction']:.4%} | {long['metadata_zh_target_fraction']:.4%}/{long['metadata_code_target_fraction']:.4%} |"]
        lines += ['', '语言/任务/来源门槛是待比较的实验假设；不能据供给通过直接签正式配方。见[完整记录实验](../sft/docs/WHOLE_RECORD_PILOTS_20261206.md)。']
    if pilot_pack_lane:
        completed=sum(s.get('returncode')==0 and s.get('status')=='PASS_EXPERIMENTAL_PHASE_ACCOUNTING_AND_EVERY_SOURCE_REENCODING_NOT_RELEASE'
                      for v in pilot_pack_lane['variants'].values() for s in v['stages'].values())
        lines += ['', f"实验混合pack与独立来源审计：{pilot_pack_lane['status']}，观测{pilot_pack_lane['updated_at']}，实际已结束独立phase审计{completed}/6。冻结原tokenizer/packer重新编码、全局原shuffle归并、128-pack更新对齐与实际source/task/语言标签/短桶目标窗口；最多两个CPU worker，原内存准入不变，不占GPU。新增14项17.72秒控制通过；首次2失败/12通过及P063修复保留，不改写旧失败。完整实际完成只按各child退出及审计终态判断，当前snapshot不证明最终recipe、语义质量或GPU资格。"]
    if failed_index_cache_advice:
        lines += ['', f"v18缓存维护：仅对已退出且被新审计替代的旧失败private scratch索引核验完整维护SHA后逐文件fsync/DONTNEED，驻留{failed_index_cache_advice['resident_bytes_before']}→{failed_index_cache_advice['resident_bytes_after']}bytes，stat/原文件/失败状态保留；无FD/maps/sidecar/别名/391保护inode，当前及排队输入排除。旧child marker仍RUNNING且无structured returncode，outer error记录code1，不修写为PASS。原内存门槛不变，维护身份非语义资格，内存变化含并发；预检误用PASS前缀的失败也单独保留，修复为精确实际ACTUAL终态后才执行建议。"]
    if invalid_report_count:
        lines += ['', 'P064报告资格纠正：pilot-report-controls-v1直接运行一个缺少unittest.main的文件，实际只执行7项却硬填10项，该旧回执无效并保留。当前报告资格以显式unittest loader真实运行两模块并核验实际执行计数的新回执为准，不从进程exit0推断测试已发现或已通过；该错误未改变当时core319或pack14项的实际执行，当前源码资格另由最新主套件给出。']
    if pilot_memory_refusal:
        lines += ['', 'P065原队列外层exit1及两个32K审计main内存preflight exit1保留；两套8K审计和32K producer原实际PASS不重写。父检查通过不保证导入后的子检查通过，拒绝时无具体子headroom，不称OOM或唯一归因。新串行恢复仅复用hash/source匹配的实际结果，父准入增加1GiB导入余量，child原16/32GiB门槛不变；只有精确原preflight且尚无新输出才可新attempt等待重试，实际数据错误立即停止。']
    if consumed_registry_advice:
        lines += ['', f"v19最后SQL消费者完成后重新审定registry缓存资格：三个selector实际exit0，当前及排队pack仅读index_status身份、所选数据库和原V5 source，registry大DB不再打开。对这一个闭合本机文件完整核验producer SHA后fsync/DONTNEED，驻留{consumed_registry_advice['resident_bytes_before']}→{consumed_registry_advice['resident_bytes_after']}bytes，stat/文件保留；所选DB、source/pack/PT输入继续排除，无后置重hash。str传Path-only SHA函数的预检失败保留，未触及目标后才修复。"]
    if complete_pilot_packs:
        lines += ['', '三套实验候选的两个phase pack及全部六项独立原始来源审计已实际完成；原队列失败与恢复证据并列。完整记录与目标窗口可行性不等于模型收益、正式配方或GPU资格，正式release仍独立阻塞。']
    if sft_update_controls:
        lines += ['', f"当前SFT启动/实际LR修复：{sft_update_controls['passed']}项定向包含于完整{q['passed']}项，不额外相加。真实natural32K从128-pack对齐改global32时原builder虽可整除却产生最后2个全padding更新，实际native CPU loss NaN；新门禁按真实计数/类型、padding<globalbatch提前拒绝，不丢尾或跳步。optimizer数值也在参数更新前验证有限性。原三候选global128仍安全，冻结编码依赖未变。"]
        lines += ['', 'SFT现在显式选择sft-actual-update-warmup-cosine-v1：真实warmup末更新到peak、真实最后更新到min；checkpoint绑定策略/horizon/warmup/min与counter，恢复实际optimizer group LR。stock虚拟末步是上游有意语义，16更新/warmup1原末LR约2.19667e-6、下一未使用值才2e-6；新政策的16次原生标量AdamW示范更新首2e-5/末2e-6，未执行LLM训练。模板warmup20用于16updates仍拒绝，不替用户自动缩短；这不是已批准生产超参。见[SFT启动几何与LR](../sft/docs/UPDATE_GEOMETRY_AND_LR_20261207.md)。']
    if current_rl_closure_after_sft:
        lines += ['', f"当前native SFT和RL actor双CPU-rank恢复来自本次实际完整{q['passed']}套件，原生DCP下一更新delta0，非另外重复实验。其余五份native在线/持久化/zero-infra/unit/prefill实验依赖SHA未变，只重验后复用原测量与时间；新closure收集和旧P062恢复/失败并列，不把全树源码变更误当旧actor证明仍覆盖当前builder，也不把CPU机制升级成GPU/完整模型/能力PASS。"]
    lines[0]='# 后训练并行准备进度'
    if v5_complete_candidate_checks:
        current=['',f"当前候选为V5：{v5_complete_candidate_checks['rows']}条，完整原字节子集/契约/来源题族与15类参考、剪除后零词面关系检查已完成；最终配方、数据release及GPU SFT/RL尚未准入。"]
        if encoding_baselines:current += [f"全SFT编码：{encoding_baselines['status']}，当前{encoding_baselines.get('current_stage')}；独立原始来源pack审计已完成{len(pack_origin_results)}/6。下面旧attempt及历史控制保留原执行范围，不能覆盖本次实际进度。"]
        lines[3:3]=current+['']
    (ROOT/'report/POSTTRAIN_PREPARATION_STATUS_20261204.md').write_text('\n'.join(lines)+'\n')
    index=ROOT/'report/metrics/README.md'
    if index.exists():
        base_index=index.read_text().split('\n## 后训练数据与CPU资格',1)[0]
        index.write_text(base_index.rstrip()+'\n'+posttrain_metric_links(ROOT))
    print(json.dumps({'sampled_at':public['sampled_at'],'verified_files':passed,'total_files':total,'CPU_tests':q['passed']}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cpu-qualification',required=True,type=Path);main(p.parse_args())
