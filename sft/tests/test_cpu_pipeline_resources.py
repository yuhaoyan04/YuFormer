import importlib.util
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('cpu_pipeline',ROOT/'sft/scripts/orchestrate_posttrain_cpu_pipeline.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
G=1024**3
POLICY={'minimum_unreclaimed_headroom_bytes':16*G,'minimum_cgroup_headroom_bytes':32*G,
        'maximum_reclaim_credit_bytes':16*G,'inactive_file_credit_divisor':4}


def v1(root,*,raw,inactive,cache=800*G,dirty=0,under_oom=0):
    p=root/'memory';p.mkdir();(p/'memory.limit_in_bytes').write_text(str(1000*G))
    (p/'memory.usage_in_bytes').write_text(str(1000*G-raw))
    (p/'memory.stat').write_text(f'total_cache {cache}\ntotal_shmem 0\ntotal_inactive_file {inactive}\ntotal_dirty {dirty}\ntotal_writeback 0\n')
    (p/'memory.oom_control').write_text(f'under_oom {under_oom}\noom_kill 0\n')


def test_v1_large_clean_inactive_cache_can_admit_with_bounded_credit(tmp_path):
    v1(tmp_path,raw=20*G,inactive=240*G)
    r=module.headroom(POLICY,tmp_path)
    assert r['admitted'] and r['conservative_reclaim_credit_bytes']==16*G


def test_v1_raw_floor_remains_mandatory_even_with_huge_cache(tmp_path):
    v1(tmp_path,raw=8*G,inactive=600*G)
    assert not module.headroom(POLICY,tmp_path)['admitted']


def test_active_or_dirty_cache_cannot_disguise_pressure(tmp_path):
    v1(tmp_path,raw=20*G,inactive=40*G,dirty=40*G)
    r=module.headroom(POLICY,tmp_path)
    assert not r['admitted'] and r['conservative_reclaim_credit_bytes']==0


def test_under_oom_never_admits_new_workers(tmp_path):
    v1(tmp_path,raw=100*G,inactive=100*G,under_oom=1)
    assert not module.headroom(POLICY,tmp_path)['admitted']


def test_v2_shmem_is_not_reclaim_credit_and_unbounded_requires_budget(tmp_path):
    (tmp_path/'memory.max').write_text(str(1000*G));(tmp_path/'memory.current').write_text(str(980*G))
    (tmp_path/'memory.stat').write_text(f'file {100*G}\nshmem {100*G}\ninactive_file {80*G}\n')
    assert not module.headroom(POLICY,tmp_path)['admitted']
    (tmp_path/'memory.max').write_text('max')
    assert not module.headroom(POLICY,tmp_path)['admitted']
