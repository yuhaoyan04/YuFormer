"""Prepare a root-authorized, one-pass V5 identity ticket from bounded metadata only.

This program does not start the data worker and never opens source JSONL or pack
roster contents.  The eventual ticket authorizes identity hashing only; it is not
a training/data-quality release.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib.util
import json
import os
import re
import resource
import stat
import sys
from pathlib import Path

BUILD = Path('/opt/yuformer-build')
ROOT = Path('/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer')
CONTROLLER = BUILD / 'run_reviewed_v5_streaming_target_v4.py'
CONTROLLER_SHA256 = 'e1203f7c5d9484504bb5816c48b3a3295bbd0013a6681a76df161eb4af3f5c67'
GUARD = ROOT / 'sft/scripts/orchestrate_posttrain_cpu_pipeline.py'
GUARD_SHA256 = 'a6feed06cab90082ec58a357bc08f180b3849dd42d1f54f613ec5c2e9db8e499'
GUARD_CONFIG = ROOT / 'sft/configs/posttrain_cpu_pipeline_v2.json'
GUARD_CONFIG_SHA256 = '93953471db4d2959e03117a9c556ecccf2ade573d4254c827a8981c7c8f29232'
PUBLICATION_SHA256 = '78fd3417797078b17127b0164bf6f97ec601a2a989b12843831e76ee303c0052'
RELEASE_GATE_SHA256 = '4058f2c54eb6ec01d2053d9ba0444becde6974f013a925d0983120c271acb2f4'
SMALL_CAP = 1 << 20
SHA_RE = re.compile(r'^[0-9a-f]{64}$')


class GateError(RuntimeError):
    pass


def require(ok: bool, code: str) -> None:
    if not ok:
        raise GateError(code)


def _stat_tuple(s: os.stat_result) -> list[int]:
    return [s.st_dev, s.st_ino, s.st_size, s.st_mode, s.st_nlink, s.st_mtime_ns, s.st_ctime_ns]


def identity(path: Path) -> list[int]:
    st = path.lstat()
    require(stat.S_ISREG(st.st_mode) and st.st_nlink == 1, 'E_EXPECT_REGULAR_SINGLE_LINK')
    return _stat_tuple(st)


def bounded_read(path: Path, *, cap: int = SMALL_CAP, expected_sha256: str | None = None) -> tuple[bytes, str, list[int]]:
    path = Path(path)
    before = identity(path)
    require(before[2] <= cap, 'E_METADATA_CAP')
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        require(_stat_tuple(os.fstat(fd)) == before, 'E_METADATA_FD_IDENTITY')
        blocks: list[bytes] = []
        total = 0
        while total <= cap:
            block = os.read(fd, min(65536, cap + 1 - total))
            if not block:
                break
            blocks.append(block)
            total += len(block)
        after_fd = _stat_tuple(os.fstat(fd))
    finally:
        os.close(fd)
    require(total == before[2] and total <= cap and after_fd == before and identity(path) == before,
            'E_METADATA_CHANGED_OR_OVERSIZE')
    raw = b''.join(blocks)
    digest = hashlib.sha256(raw).hexdigest()
    require(expected_sha256 is None or digest == expected_sha256, 'E_METADATA_SHA256')
    return raw, digest, before


def strict_json(raw: bytes) -> object:
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise GateError('E_JSON_DUPLICATE_KEY')
            result[key] = value
        return result

    def bad_constant(_value):
        raise GateError('E_JSON_NONFINITE_CONSTANT')

    def finite_float(value):
        import math
        result = float(value)
        require(math.isfinite(result), 'E_JSON_NONFINITE_FLOAT')
        return result

    return json.loads(raw, object_pairs_hook=pairs, parse_constant=bad_constant, parse_float=finite_float)


def canonical_bytes(value: object) -> bytes:
    raw = (json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8')
    require(len(raw) <= SMALL_CAP, 'E_OUTPUT_METADATA_CAP')
    return raw


def file_sha(path: Path, expected: str | None = None, cap: int = SMALL_CAP) -> tuple[str, list[int]]:
    _raw, digest, st = bounded_read(path, cap=cap, expected_sha256=expected)
    return digest, st


def resolve_under(path: Path, root: Path, code: str) -> Path:
    path = Path(path)
    root = Path(root)
    require(path.is_absolute(), code)
    resolved_root = root.resolve(strict=True)
    resolved_path = path.resolve(strict=True)
    require(resolved_path.is_relative_to(resolved_root), code)
    return resolved_path


def ensure_no_symlink_ancestors(path: Path, stop: Path) -> None:
    current = Path(path)
    stop = Path(stop)
    require(current.is_absolute() and stop.is_absolute(), 'E_PATH_ABSOLUTE')
    require(current == stop or current.is_relative_to(stop), 'E_PATH_OUTSIDE_ROOT')
    require(current.resolve(strict=True).is_relative_to(stop.resolve(strict=True)) or current.resolve(strict=True) == stop.resolve(strict=True), 'E_PATH_RESOLVED_OUTSIDE_ROOT')
    while current != stop:
        require(not current.is_symlink(), 'E_SYMLINK_ANCESTOR')
        current = current.parent


def assert_hash(value: object, code: str) -> str:
    require(type(value) is str and SHA_RE.fullmatch(value) is not None, code)
    return value


def load_exact_json(path: Path, expected_sha: str | None = None, cap: int = SMALL_CAP):
    raw, digest, st = bounded_read(path, cap=cap, expected_sha256=expected_sha)
    value = strict_json(raw)
    require(type(value) is dict, 'E_JSON_OBJECT_REQUIRED')
    return value, digest, st


def assert_fixture_binding(fixture_plan_path: Path, fixture_plan_sha: str,
                           fixture_status_path: Path, fixture_status_sha: str,
                           candidate_plan: dict, root_minimum: int) -> tuple[dict, dict, dict[str, str]]:
    for meta_path in (fixture_plan_path, fixture_status_path):
        require(meta_path.suffix == '.json' and meta_path.is_absolute(), 'E_FIXTURE_METADATA_PATH')
        resolve_under(meta_path, BUILD, 'E_FIXTURE_METADATA_CONTAINMENT')
        require(not any(meta_path.resolve(strict=True).is_relative_to(BUILD / denied) for denied in ('github-auth-yuhaoyan04', 'huggingface-posttrain-auth')), 'E_CREDENTIAL_METADATA_DENIED')
    fixture_plan, actual_plan_sha, _ = load_exact_json(fixture_plan_path, fixture_plan_sha)
    require(fixture_plan.get('schema_version') == 1 and
            fixture_plan.get('status') == 'PREPARED_ROOT_AUTHORIZED_CPU_TARGET_NOT_RUN',
            'E_FIXTURE_PLAN_SCHEMA_STATUS')
    require(fixture_plan.get('corpus_reads_allowed') is False and fixture_plan.get('gpu_allowed') is False,
            'E_FIXTURE_PLAN_SCOPE')
    fixture_min = fixture_plan.get('minimum_passed')
    require(type(fixture_min) is int and fixture_min >= 12 and fixture_min == root_minimum,
            'E_FIXTURE_MINIMUM_MISMATCH')
    require(fixture_plan.get('cwd') == str(Path(candidate_plan['candidate_root'])) and
            fixture_plan.get('command') == ['/usr/bin/python3', '-m', 'unittest', '-v', 'test_v5_roster_binder'],
            'E_FIXTURE_COMMAND_OR_CWD')
    fixture_pins = fixture_plan.get('source_pins')
    require(type(fixture_pins) is dict and fixture_pins, 'E_FIXTURE_SOURCE_PINS')
    worker_path = str(Path(candidate_plan['worker_path']))
    test_path = str(Path(candidate_plan['fixture_path']))
    expected_fixture_pins = {
        worker_path: assert_hash(candidate_plan['worker_sha256'], 'E_CANDIDATE_WORKER_SHA'),
        test_path: assert_hash(candidate_plan['fixture_sha256'], 'E_CANDIDATE_TEST_SHA'),
    }
    helper_pins = {
        str(ROOT / 'sft/src/yuformer_sft/publication.py'): PUBLICATION_SHA256,
        str(ROOT / 'sft/src/yuformer_sft/release_gate.py'): RELEASE_GATE_SHA256,
    }
    require(set(fixture_pins) == set(expected_fixture_pins) | set(helper_pins), 'E_FIXTURE_PIN_ALLOWLIST')
    require(fixture_pins.get(worker_path) == expected_fixture_pins[worker_path] and
            fixture_pins.get(test_path) == expected_fixture_pins[test_path] and
            all(fixture_pins.get(path) == digest for path, digest in helper_pins.items()),
            'E_FIXTURE_BINDER_SOURCE_PINS')
    actual_pins: dict[str, str] = {}
    for pin_path, pin_sha in fixture_pins.items():
        require(type(pin_path) is str and Path(pin_path).is_absolute(), 'E_FIXTURE_PIN_PATH')
        expected = assert_hash(pin_sha, 'E_FIXTURE_PIN_SHA')
        if pin_path in expected_fixture_pins:
            resolve_under(Path(pin_path), Path(candidate_plan['candidate_root']), 'E_FIXTURE_CANDIDATE_CONTAINMENT')
        else:
            require(Path(pin_path) in {ROOT / 'sft/src/yuformer_sft/publication.py',
                                      ROOT / 'sft/src/yuformer_sft/release_gate.py'},
                    'E_FIXTURE_HELPER_CONTAINMENT')
        actual, _st = file_sha(Path(pin_path), expected)
        actual_pins[pin_path] = actual
    fixture_status, actual_status_sha, _ = load_exact_json(fixture_status_path, fixture_status_sha)
    require(fixture_status.get('schema_version') == 1 and fixture_status.get('status') == 'PASS_CURRENT_SOURCE_CPU_TARGET_NOT_PRODUCTION_RELEASE',
            'E_FIXTURE_STATUS_NOT_EXACT_PASS')
    require(fixture_status.get('plan_sha256') == actual_plan_sha, 'E_FIXTURE_STATUS_PLAN_SHA')
    require(fixture_status.get('controller_returncode') == 0 and fixture_status.get('child_returncode') == 0,
            'E_FIXTURE_PROCESS_STATUS')
    require(fixture_status.get('passed') == fixture_min == root_minimum, 'E_FIXTURE_ACTUAL_COUNT_MISMATCH')
    require(fixture_status.get('pins_stable') is True and fixture_status.get('no_descendants') is True,
            'E_FIXTURE_PIN_OR_DESCENDANT_STATUS')
    require(fixture_status.get('cleanup', {}).get('termination_complete') is True and
            fixture_status.get('child_nice', 0) >= 15 and
            not any(k in fixture_status for k in ('exception_type', 'log_error_type', 'postflight_error_type')),
            'E_FIXTURE_CLEANUP_OR_ERROR_STATUS')
    status_pins = fixture_status.get('source_pins_after')
    before_pins = fixture_status.get('source_pins_before')
    require(type(status_pins) is dict and type(before_pins) is dict and before_pins == status_pins,
            'E_FIXTURE_STATUS_PIN_MAP_OR_DRIFT')
    for pin_path, digest in fixture_pins.items():
        require(status_pins.get(pin_path, {}).get('sha256') == digest and actual_pins.get(pin_path) == digest,
                'E_FIXTURE_STATUS_SOURCE_PIN')
    return fixture_plan, fixture_status, actual_pins


def original_admission() -> dict:
    guard_sha, _ = file_sha(GUARD, GUARD_SHA256)
    config, config_sha, _ = load_exact_json(GUARD_CONFIG, GUARD_CONFIG_SHA256)
    require(guard_sha == GUARD_SHA256 and config_sha == GUARD_CONFIG_SHA256, 'E_ORIGINAL_GUARD_PINS')
    spec = importlib.util.spec_from_file_location('v5_ticket_original_guard', GUARD)
    require(spec is not None and spec.loader is not None, 'E_GUARD_IMPORT_SPEC')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    admission = module.headroom(config)
    require(admission.get('admitted') is True and
            admission.get('raw_headroom_bytes', 0) >= 17 << 30 and
            admission.get('effective_headroom_bytes', 0) >= 32 << 30,
            'E_ORIGINAL_MEMORY_FLOOR')
    return admission


def set_nonincreasing_as_limit(cap: int = 128 << 20) -> None:
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    require(hard == resource.RLIM_INFINITY or hard >= cap, 'E_INHERITED_AS_HARD_LIMIT_BELOW_128M')
    target_soft = cap if soft == resource.RLIM_INFINITY else min(soft, cap)
    resource.setrlimit(resource.RLIMIT_AS, (target_soft, hard))


def prepare(candidate: Path, fixture_plan_path: Path, fixture_plan_sha: str,
            fixture_status_path: Path, fixture_status_sha: str, minimum_passed: int,
            controller_sha: str, attempt_id: str) -> dict:
    require(SHA_RE.fullmatch(controller_sha) is not None and controller_sha == CONTROLLER_SHA256,
            'E_CONTROLLER_EXPECTED_SHA')
    require(re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]{0,47}', attempt_id) is not None, 'E_ATTEMPT_ID')
    require(candidate.is_absolute() and candidate.parent == BUILD and candidate.is_dir() and
            not candidate.is_symlink(), 'E_CANDIDATE_ROOT')
    candidate_resolved = candidate.resolve(strict=True)
    require(candidate_resolved == candidate, 'E_CANDIDATE_CANONICAL_PATH')
    ensure_no_symlink_ancestors(candidate, BUILD)
    candidate_plan_path = candidate / 'v5_binder_execution_plan_candidate.json'
    candidate_plan, candidate_plan_sha, _ = load_exact_json(candidate_plan_path)
    require(candidate_plan.get('schema_version') == 1 and candidate_plan.get('mode') == 'production',
            'E_CANDIDATE_PLAN_SCHEMA')
    require(candidate_plan.get('candidate_root') == str(candidate), 'E_CANDIDATE_PLAN_ROOT_BINDING')
    require(candidate_plan.get('execution_authorized') is False and
            candidate_plan.get('release_authorized') is False, 'E_CANDIDATE_ALREADY_AUTHORIZED')
    require(candidate_plan.get('repo_root') == str(ROOT), 'E_CANDIDATE_REPO_ROOT')
    source_root = Path(candidate_plan['source_root'])
    pack_root = Path(candidate_plan['pack_root'])
    require(source_root == ROOT / 'data/posttrain/curated-20261206-v5' and
            pack_root == Path('/opt/yuformer-posttrain-scratch/v5-full-reencoding-baselines-20261206-v1'),
            'E_CANDIDATE_DATA_ROOTS')
    require(candidate_plan.get('limits', {}).get('raw_headroom_min_bytes') == 17 << 30 and
            candidate_plan['limits'].get('effective_headroom_min_bytes') == 32 << 30 and
            candidate_plan['limits'].get('address_space_bytes') == 512 << 20 and
            candidate_plan['limits'].get('tree_rss_bytes') == 512 << 20 and
            candidate_plan['limits'].get('nice') == 15 and
            candidate_plan['limits'].get('cuda_hidden') is True and
            candidate_plan['limits'].get('omp_threads') == 1, 'E_CANDIDATE_RESOURCE_CONTRACT')
    require(candidate_plan['limits'].get('max_source_bytes') == 15_000_000_000 and
            candidate_plan['limits'].get('max_pack_roster_bytes') == 128 << 20 and
            candidate_plan['limits'].get('max_output_bytes') == 2 << 30, 'E_CANDIDATE_IO_BUDGET')
    entries = candidate_plan.get('source_entries')
    packs = candidate_plan.get('candidate_packs')
    require(type(entries) is list and len(entries) == 90 and type(packs) is list and len(packs) == 6,
            'E_CANDIDATE_ASSET_COUNTS')
    require(sum(row.get('bytes', -1) for row in entries) == 14_540_436_463 and
            sum(row.get('pack_records_bytes', -1) for row in packs) == 125_107_652 and
            sum(row.get('bytes', -1) for row in entries) + sum(row.get('pack_records_bytes', -1) for row in packs)
            == 14_665_544_115, 'E_CANDIDATE_LOGICAL_READ_BUDGET')
    require({(x.get('stage'), x.get('split')) for x in packs} ==
            {(s, p) for s in ('8k', '32k') for p in ('train', 'validation', 'test')},
            'E_CANDIDATE_PACK_SCOPE')
    require(candidate_plan.get('identity_contract', {}).get('scope_status') ==
            'candidate identity only; release fields/gates not set' and
            all(value == 'NOT_EVALUATED' for value in candidate_plan.get('gates', {}).values()),
            'E_CANDIDATE_RELEASE_SCOPE')

    fixture_plan, fixture_status, fixture_pins = assert_fixture_binding(
        fixture_plan_path, fixture_plan_sha, fixture_status_path, fixture_status_sha,
        candidate_plan, minimum_passed)

    # Bind current small metadata and all 96 input identities before any authorization file is written.
    curation_path = Path(candidate_plan['curation_status_path'])
    inventory_path = Path(candidate_plan['inventory_path'])
    require(inventory_path == BUILD / 'v5_release_readiness_20261210/v5_exact_candidate_inventory_20261210.json', 'E_INVENTORY_PATH')
    resolve_under(inventory_path, BUILD / 'v5_release_readiness_20261210', 'E_INVENTORY_CONTAINMENT')
    require(curation_path == source_root / 'curation_status.json', 'E_CURATION_PATH')
    curation, curation_sha, curation_stat = load_exact_json(
        curation_path, assert_hash(candidate_plan['expected_curation_status_sha256'], 'E_CURATION_SHA'))
    require(curation_sha == candidate_plan['expected_curation_status_sha256'], 'E_CURATION_SHA_BINDING')
    inventory, inventory_sha, inventory_stat = load_exact_json(
        inventory_path, assert_hash(candidate_plan['inventory_sha256'], 'E_INVENTORY_SHA'))
    require(inventory_sha == candidate_plan['inventory_sha256'], 'E_INVENTORY_SHA_BINDING')
    require(type(curation) is dict and type(inventory) is dict, 'E_CURATED_METADATA_SHAPE')

    assets: list[dict] = []
    for row in entries:
        rel = Path(row['relative_path'])
        require(not rel.is_absolute() and '..' not in rel.parts and rel.suffix == '.jsonl', 'E_SOURCE_RELATIVE_PATH')
        require(type(row.get('bytes')) is int and row['bytes'] > 0, 'E_SOURCE_BYTE_TYPE')
        path = source_root / rel
        resolved = resolve_under(path, source_root, 'E_SOURCE_CONTAINMENT')
        st = identity(resolved)
        require(st[2] == row['bytes'] and type(row['bytes']) is int and st[4] == 1,
                'E_SOURCE_STAT_BYTES')
        digest = assert_hash(row['expected_sha256'], 'E_SOURCE_EXPECTED_SHA')
        assets.append({'path': str(resolved), 'bytes': row['bytes'], 'sha256': digest, 'stat': st, 'kind': 'source'})

    manifest_pins: dict[str, str] = {}
    manifest_stats: dict[str, list[int]] = {}
    for row in packs:
        require(type(row.get('pack_records_bytes')) is int and row['pack_records_bytes'] > 0,
                'E_ROSTER_BYTE_TYPE')
        mp = Path(row['manifest_path'])
        require(mp.parent.parent == pack_root and mp.parent.name == row['stage'] + '_' + row['split'] and
                mp.name == 'manifest.json', 'E_MANIFEST_LOCATION')
        resolved_manifest = resolve_under(mp, pack_root, 'E_MANIFEST_CONTAINMENT')
        raw, digest, st = bounded_read(resolved_manifest, expected_sha256=assert_hash(row['manifest_sha256'], 'E_MANIFEST_SHA'))
        manifest = strict_json(raw)
        require(type(manifest) is dict, 'E_MANIFEST_SHAPE')
        entry = manifest.get('audit_files', {}).get('pack_records.jsonl')
        require(type(entry) is dict and entry.get('path', 'pack_records.jsonl') == 'pack_records.jsonl' and
                entry.get('bytes') == row['pack_records_bytes'] and
                entry.get('sha256') == row['pack_records_sha256'], 'E_MANIFEST_ROSTER_BINDING')
        roster = resolve_under(resolved_manifest.parent / 'pack_records.jsonl', pack_root, 'E_ROSTER_CONTAINMENT')
        roster_stat = identity(roster)
        require(roster_stat[2] == row['pack_records_bytes'] and roster_stat[4] == 1,
                'E_ROSTER_STAT_BYTES')
        manifest_pins[str(resolved_manifest)] = digest
        manifest_stats[str(resolved_manifest)] = st
        assets.append({'path': str(roster), 'bytes': row['pack_records_bytes'],
                       'sha256': assert_hash(row['pack_records_sha256'], 'E_ROSTER_SHA'),
                       'stat': roster_stat, 'kind': 'pack_roster'})
    require(len(assets) == 96 and len({x['path'] for x in assets}) == 96, 'E_ASSET_SET')

    admission = original_admission()
    controller_sha_actual, controller_stat = file_sha(CONTROLLER, CONTROLLER_SHA256)
    require(controller_sha_actual == controller_sha, 'E_CONTROLLER_PIN')
    publication = ROOT / 'sft/src/yuformer_sft/publication.py'
    release_gate = ROOT / 'sft/src/yuformer_sft/release_gate.py'
    require(file_sha(publication, PUBLICATION_SHA256)[0] == PUBLICATION_SHA256 and
            file_sha(release_gate, RELEASE_GATE_SHA256)[0] == RELEASE_GATE_SHA256,
            'E_REPOSITORY_HELPER_PINS')

    out = candidate / f'actual-{attempt_id}'
    require(not out.exists() and not out.is_symlink(), 'E_ATTEMPT_EXISTS')
    ensure_no_symlink_ancestors(candidate, BUILD)
    worker = dict(candidate_plan)
    worker['execution_authorized'] = True
    worker['release_authorized'] = False
    worker['output_dir'] = str(out / 'worker-output')
    worker.setdefault('notes', []).append(
        'Root authorizes exactly one candidate source/roster identity pass. No semantic, use-rights, quality, or training release; no SQLite or array bytes; no automatic retry.')
    worker_plan_path = candidate / f'v5_binder_execution_plan_root_authorized_{attempt_id}.json'
    ticket_path = candidate / f'root_one_pass_read_ticket_{attempt_id}.json'
    supervisor_path = BUILD / f'v5-streaming-actual-{attempt_id}-plan.json'
    for output_path in (worker_plan_path, ticket_path, supervisor_path):
        require(not output_path.exists() and not output_path.is_symlink(), 'E_AUTHORIZATION_OUTPUT_EXISTS')
    require(supervisor_path.parent.resolve(strict=True) == BUILD.resolve(strict=True), 'E_SUPERVISOR_PARENT')

    # Compute all interdependent output bytes and hashes before the first write.
    worker_raw = canonical_bytes(worker)
    worker_sha = hashlib.sha256(worker_raw).hexdigest()
    ticket = {
        'schema_version': 1,
        'authorization_status': 'ROOT_AUTHORIZED_V5_CANDIDATE_IDENTITY_ONE_PASS',
        'authorized_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'worker_plan_sha256': worker_sha,
        'gpu_allowed': False,
        'training_release': False,
        'sqlite_reads': 0,
        'array_content_reads': 0,
        'automatic_resume': False,
        'logical_read_bytes_maximum': 14_665_544_115,
        'one_file_output_cap_bytes': 8 << 20,
        'wall_timeout_seconds': 7200,
        'assets': assets,
        'source_passes_maximum': 1,
        'pack_roster_passes_maximum': 1,
        'fixture_plan_sha256': fixture_plan_sha,
        'fixture_status_sha256': fixture_status_sha,
        'scope': 'Exact candidate source and flattened-roster identity only; no arrays, semantic or use-rights release',
    }
    ticket_raw = canonical_bytes(ticket)
    ticket_sha = hashlib.sha256(ticket_raw).hexdigest()
    self_sha, _self_stat = file_sha(Path(__file__).resolve())
    input_pins = {
        str(CONTROLLER): controller_sha_actual,
        str(GUARD): GUARD_SHA256,
        str(GUARD_CONFIG): GUARD_CONFIG_SHA256,
        str(Path(__file__).resolve()): self_sha,
        str(candidate_plan_path): candidate_plan_sha,
        str(worker_plan_path): worker_sha,
        str(ticket_path): ticket_sha,
        str(fixture_plan_path): fixture_plan_sha,
        str(fixture_status_path): fixture_status_sha,
        str(Path(candidate_plan['worker_path'])): candidate_plan['worker_sha256'],
        str(Path(candidate_plan['fixture_path'])): candidate_plan['fixture_sha256'],
        str(curation_path): curation_sha,
        str(inventory_path): inventory_sha,
        str(publication): PUBLICATION_SHA256,
        str(release_gate): RELEASE_GATE_SHA256,
    }
    input_pins.update(manifest_pins)
    input_pins.update(fixture_pins)
    supervisor = {
        'schema_version': 1,
        'status': 'PREPARED_ROOT_AUTHORIZED_CPU_TARGET_NOT_RUN',
        'scope': 'Root-authorized exact V5 candidate source/roster one-pass identity binding. Not training release or quality approval.',
        'attempt_directory': str(out),
        'command': ['/usr/bin/python3', candidate_plan['worker_path'], '--plan', str(worker_plan_path), '--execute'],
        'cwd': str(candidate),
        'gpu_allowed': False,
        'corpus_reads_allowed': True,
        'minimum_passed': 0,
        'pythonpath': [str(candidate)],
        'source_pins': input_pins,
        'tree_rss_cap_bytes': 512 << 20,
        'wall_timeout_seconds': 7200,
        'asset_read_authorization': {
            'ticket_path': str(ticket_path), 'ticket_sha256': ticket_sha,
            'worker_plan_path': str(worker_plan_path), 'worker_plan_sha256': worker_sha,
        },
    }
    supervisor_raw = canonical_bytes(supervisor)

    # Invoke the frozen V3 contract validator in memory before writing authorization artifacts.
    controller_raw, _controller_digest, _controller_stat = bounded_read(CONTROLLER, expected_sha256=CONTROLLER_SHA256)
    controller_ns = {'__file__': str(CONTROLLER), '__name__': 'v5_streaming_controller_v3_binding'}
    exec(compile(controller_raw, str(CONTROLLER), 'exec'), controller_ns)
    controller_ns['validate_binding'](supervisor, ticket, worker, supervisor['asset_read_authorization'])

    # Recheck every metadata identity used above immediately before one-time writes.
    for path, expected in ((candidate_plan_path, candidate_plan_sha), (fixture_plan_path, fixture_plan_sha),
                           (fixture_status_path, fixture_status_sha), (curation_path, curation_sha),
                           (inventory_path, inventory_sha), (CONTROLLER, CONTROLLER_SHA256),
                           (publication, PUBLICATION_SHA256), (release_gate, RELEASE_GATE_SHA256)):
        require(file_sha(path, expected)[0] == expected, 'E_PREWRITE_PIN_CHANGED')
    for path, expected in fixture_pins.items():
        require(file_sha(Path(path), expected)[0] == expected, 'E_FIXTURE_PIN_CHANGED')
    for asset in assets:
        require(identity(Path(asset['path'])) == asset['stat'], 'E_ASSET_STAT_CHANGED_PREWRITE')
    for path, expected in manifest_pins.items():
        require(file_sha(Path(path), expected)[0] == expected, 'E_MANIFEST_CHANGED_PREWRITE')
    require(not out.exists() and not out.is_symlink(), 'E_ATTEMPT_CREATED_DURING_PREFLIGHT')

    # All gates passed. Write worker plan, ticket, then supervisor as the final authorization record.
    write_once(worker_plan_path, worker_raw)
    write_once(ticket_path, ticket_raw)
    write_once(supervisor_path, supervisor_raw)
    return {
        'status': 'PREPARED_METADATA_ONLY_NO_WORKER_STARTED',
        'supervisor_plan': str(supervisor_path),
        'supervisor_sha256': hashlib.sha256(supervisor_raw).hexdigest(),
        'ticket_sha256': ticket_sha,
        'worker_plan_sha256': worker_sha,
        'fixture_plan_sha256': fixture_plan_sha,
        'fixture_status_sha256': fixture_status_sha,
        'source_count': 90,
        'roster_count': 6,
        'logical_bytes_maximum': 14_665_544_115,
        'large_payload_reads': 0,
        'memory_admission': admission,
    }


def write_once(path: Path, raw: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    try:
        view = memoryview(raw)
        offset = 0
        while offset < len(view):
            offset += os.write(fd, view[offset:])
        os.fsync(fd)
    finally:
        os.close(fd)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--fixture-plan', type=Path, required=True)
    parser.add_argument('--fixture-plan-sha256', required=True)
    parser.add_argument('--fixture-status', type=Path, required=True)
    parser.add_argument('--fixture-status-sha256', required=True)
    parser.add_argument('--minimum-passed', type=int, required=True)
    parser.add_argument('--controller-sha256', required=True)
    parser.add_argument('--attempt-id', required=True)
    args = parser.parse_args()
    try:
        set_nonincreasing_as_limit()
        os.setpriority(os.PRIO_PROCESS, 0, max(15, os.getpriority(os.PRIO_PROCESS, 0)))
        result = prepare(args.candidate, args.fixture_plan, args.fixture_plan_sha256,
                         args.fixture_status, args.fixture_status_sha256, args.minimum_passed,
                         args.controller_sha256, args.attempt_id)
    except BaseException as exc:
        # This helper never starts a child. Preserve the original exception and make that scope explicit.
        print(json.dumps({
            'status': 'FAIL_NO_WORKER_STARTED',
            'exception_type': type(exc).__name__,
            'gate_code': str(exc)[:240] if isinstance(exc, GateError) else None,
            'error': f'{type(exc).__name__}: {str(exc)[:240]}',
            'authorization_files_may_be_partial': True,
            'recovery': 'Do not consume any partial authorization artifact; inspect the preserved failure and use a fresh attempt id.',
        }, sort_keys=True), file=sys.stderr)
        raise
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
