"""Test-only builders for truthful synthetic lineage fixtures; never for production receipts."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import stat

MAX_FIXTURE_SOURCE_BYTES = 32 << 20
MAX_FIXTURE_FILE_BYTES = 2 << 20


def sha(raw: bytes) -> str:
    if type(raw) is not bytes:
        raise TypeError('fixture digests require exact bytes')
    return hashlib.sha256(raw).hexdigest()


def canonical(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False).encode('utf-8')


def load_lineage_api(repo_root: Path):
    """Load the selected repository's real stdlib lineage implementation."""
    source = Path(repo_root) / 'sft/src/yuformer_sft/source_lineage.py'
    info = source.lstat()
    if not stat.S_ISREG(info.st_mode) or source.is_symlink() or info.st_size > MAX_FIXTURE_FILE_BYTES:
        raise ValueError('lineage source is not a bounded regular file')
    spec = importlib.util.spec_from_file_location('synthetic_lineage_api', source)
    if spec is None or spec.loader is None:
        raise ValueError('cannot load exact lineage source')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def copy_full_materialize_closure(source_root: Path, isolated_root: Path):
    """Copy the exact fixed materialize closure plus SELF_PATH, no hand-picked subset."""
    source_root = Path(source_root).resolve()
    isolated_root = Path(isolated_root)
    isolated_root.mkdir(parents=True, exist_ok=True)
    isolated_root = isolated_root.resolve()
    api = load_lineage_api(source_root)
    relative_paths = tuple(sorted(set(api.STAGE_FILES['materialize']) | {api.SELF_PATH}))
    total = 0
    for relative in relative_paths:
        source = source_root / relative
        info = source.lstat()
        if not stat.S_ISREG(info.st_mode) or source.is_symlink():
            raise ValueError('closure input must be a nonsymlink regular file: ' + relative)
        if info.st_size > MAX_FIXTURE_FILE_BYTES or total + info.st_size > MAX_FIXTURE_SOURCE_BYTES:
            raise ValueError('fixed source closure exceeds fixture source budget')
        raw = source.read_bytes()
        if len(raw) != info.st_size:
            raise ValueError('closure source changed while copied: ' + relative)
        destination = isolated_root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(raw)
        if destination.read_bytes() != raw:
            raise ValueError('closure copy mismatch: ' + relative)
        total += len(raw)
    copied_api = load_lineage_api(isolated_root)
    expected = api.implementation_closure(source_root, 'materialize')
    observed = copied_api.implementation_closure(isolated_root, 'materialize')
    if expected != observed:
        raise ValueError('isolated materialize closure is incomplete or differs')
    return {'paths': relative_paths, 'bytes': total, 'closure': observed}


def _parent_ref(api, repo_root, parent):
    if set(parent) != {'stage', 'artifact_id', 'path', 'raw', 'status'}:
        raise ValueError('parent fixture needs exact stage/artifact/path/raw/status fields')
    if type(parent['raw']) is not bytes or json.loads(parent['raw']) != parent['status']:
        raise ValueError('parent raw bytes do not encode the supplied status object')
    api.validate_embedded(Path(repo_root), parent['status'], expected_stage=parent['stage'])
    return api.status_upstream_digest(parent['stage'], parent['artifact_id'], parent['path'],
                                      sha(parent['raw']), parent['status'])


def bind_status(repo_root: Path, status: dict, stage: str, *, inputs: dict[str, bytes],
                parents=()) -> dict:
    """Bind fixture status to current full closure and exact supplied input bytes."""
    api = load_lineage_api(repo_root)
    input_rows = []
    for name, raw in inputs.items():
        if type(name) is not str or not name or type(raw) is not bytes:
            raise ValueError('fixture inputs require named exact byte strings')
        input_rows.append({'name': name, 'sha256': sha(raw)})
    parent_rows = []
    for parent in parents:
        parent_rows.append(_parent_ref(api, repo_root, dict(parent)))
    status['lineage'] = api.make_binding(Path(repo_root), stage,
                                         input_bindings=input_rows,
                                         upstream_statuses=parent_rows)
    return status


def write_bound_status(path: Path, repo_root: Path, status: dict, stage: str, *,
                       inputs: dict[str, bytes], parents=()):
    """Bind and atomically-identity serialize a synthetic fixture status."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    bind_status(repo_root, status, stage, inputs=inputs, parents=parents)
    raw = canonical(status) + b'\n'
    path.write_bytes(raw)
    if path.read_bytes() != raw:
        raise ValueError('synthetic status write mismatch')
    return status, raw, sha(raw)


def make_materialized_input_identity(repo_root: Path, *, candidate_status,
                                     candidate_raw: bytes, candidate_path: str,
                                     audit_status, audit_raw: bytes, audit_path: str,
                                     reservation_status, reservation_raw: bytes,
                                     tokenizer_raw: bytes, recipe_binding: dict,
                                     base_identity: dict):
    """Create a release-gate test identity from exact synthetic upstream bytes."""
    api = load_lineage_api(repo_root)
    if json.loads(candidate_raw) != candidate_status or json.loads(audit_raw) != audit_status:
        raise ValueError('synthetic parent bytes/status mismatch')
    api.validate_embedded(repo_root, candidate_status,
                          expected_stage=candidate_status['lineage']['stage'])
    api.validate_embedded(repo_root, audit_status, expected_stage='candidate_audit')
    api.validate_embedded(repo_root, reservation_status, expected_stage='question_reservation')
    api.validate_candidate_audit(
        Path(repo_root), audit_status, candidate=candidate_status,
        candidate_status_sha256=sha(candidate_raw),
        candidate_stage=candidate_status['lineage']['stage'],
        tokenizer_sha256=sha(tokenizer_raw), reservation=reservation_status,
        reservation_status_sha256=sha(reservation_raw))
    closure = api.implementation_closure(repo_root, 'materialize')
    tool_path = api.TOOL_CONTEXT_PATH
    identity = dict(base_identity)
    identity['candidate_lineage_stage'] = candidate_status['lineage']['stage']
    identity['curation_status_sha256'] = sha(candidate_raw)
    identity['candidate_audit_status_sha256'] = sha(audit_raw)
    identity['tokenizer_sha256'] = sha(tokenizer_raw)
    identity['record_to_messages_recipe'] = recipe_binding
    identity['record_to_messages_recipe_implementation_sha256'] = closure['implementation_files'][tool_path]
    identity['posttrain_lineage'] = api.make_binding(
        Path(repo_root), 'materialize',
        input_bindings=[
            {'name': 'curation_status', 'sha256': sha(candidate_raw)},
            {'name': 'candidate_audit_status', 'sha256': sha(audit_raw)},
            {'name': 'tokenizer', 'sha256': sha(tokenizer_raw)},
        ],
        upstream_statuses=[
            api.status_upstream_digest(candidate_status['lineage']['stage'], 'curation',
                                       candidate_path, sha(candidate_raw), candidate_status),
            api.status_upstream_digest('candidate_audit', 'audit', audit_path,
                                       sha(audit_raw), audit_status),
        ])
    api.validate_materialized_recipe(identity, identity['posttrain_lineage'], recipe_binding)
    return identity



def make_release_parent_bundle(repo_root: Path, artifacts_dir: Path, tokenizer_raw: bytes):
    """Create synthetic curation/audit/reservation statuses for release-gate tests."""
    artifacts_dir = Path(artifacts_dir)
    candidate_input = b'synthetic candidate rows for release schema test\n'
    roster_raw = b'{"sample_id":"synthetic-release-row"}\n'
    (artifacts_dir / 'synthetic-roster.jsonl').write_bytes(roster_raw)
    candidate_path = artifacts_dir / 'curation_status.json'
    candidate, candidate_raw, _ = write_bound_status(
        candidate_path, repo_root,
        {'status': 'CURATED_CANDIDATE_POOL_NOT_TRAINING_RELEASE',
         'tokenizer_sha256': sha(tokenizer_raw), 'outputs': {}},
        'curation', inputs={'synthetic_candidate_rows': candidate_input,
                            'tokenizer': tokenizer_raw})
    reservation_path = artifacts_dir / 'reservation_status.json'
    reservation, reservation_raw, _ = write_bound_status(
        reservation_path, repo_root,
        {'status': 'PASS_SELECTED_RL_TASK_RESERVATION_ROSTER_NOT_TRAINING_RELEASE',
         'output': {'sha256': sha(roster_raw), 'file': 'synthetic-roster.jsonl'}},
        'question_reservation', inputs={'synthetic_roster': roster_raw})
    audit, audit_raw, _ = make_audit_status(
        repo_root, tokenizer_raw=tokenizer_raw,
        candidate_status=candidate, candidate_raw=candidate_raw,
        candidate_path='synthetic/curation_status.json',
        reservation_status=reservation, reservation_raw=reservation_raw,
        reservation_path='synthetic/reservation_status.json',
        audit_path=artifacts_dir / 'candidate_audit.json',
        fixture_payload=candidate_input)
    return {
        'candidate_status': candidate, 'candidate_raw': candidate_raw,
        'candidate_path': 'synthetic/curation_status.json',
        'audit_status': audit, 'audit_raw': audit_raw,
        'audit_path': 'synthetic/candidate_audit.json',
        'reservation_status': reservation, 'reservation_raw': reservation_raw,
    }

def make_audit_status(repo_root: Path, *, tokenizer_raw: bytes,
                      candidate_status, candidate_raw: bytes, candidate_path: str,
                      reservation_status, reservation_raw: bytes, reservation_path: str,
                      audit_path: Path, fixture_payload: bytes = b'synthetic audit inputs\n'):
    """Build a PASS-shaped synthetic audit with real stage and parent bindings.

    PASS here only means that the test input exercises the consumer's schema;
    it makes no content-quality or production audit claim.
    """
    status = {
        'status': 'PASS_CANDIDATE_CONTRACT_AUDIT_NOT_TRAINING_RELEASE',
        'candidate_lineage_stage': candidate_status['lineage']['stage'],
        'curation_status_sha256': sha(candidate_raw),
        'tokenizer_sha256': sha(tokenizer_raw),
        'scope': 'synthetic schema fixture only',
    }
    parents = [
        {'stage': candidate_status['lineage']['stage'], 'artifact_id': 'candidate',
         'path': candidate_path, 'raw': candidate_raw, 'status': candidate_status},
        {'stage': 'question_reservation', 'artifact_id': 'reservation',
         'path': reservation_path, 'raw': reservation_raw, 'status': reservation_status},
    ]
    status['reservation_roster_status_sha256'] = sha(reservation_raw)
    result = write_bound_status(audit_path, repo_root, status, 'candidate_audit',
                                inputs={'tokenizer': tokenizer_raw,
                                        'synthetic_audit_fixture': fixture_payload},
                                parents=parents)
    api = load_lineage_api(repo_root)
    api.validate_candidate_audit(
        Path(repo_root), result[0], candidate=candidate_status,
        candidate_status_sha256=sha(candidate_raw),
        candidate_stage=candidate_status['lineage']['stage'],
        tokenizer_sha256=sha(tokenizer_raw), reservation=reservation_status,
        reservation_status_sha256=sha(reservation_raw))
    return result
