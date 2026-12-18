"""Bounded validator and hold-pair importer for externally pinned decisions.

This module does not issue controller receipts, certify source quality, or
release data. Expected populations and evidence identities come from the
Root-controlled profile passed by the caller.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import stat

PROFILE_SCHEMA = 'yuformer-manual-family-profile-v2'
PROFILE_STATUS = 'ROOT_PINNED_MANUAL_FAMILY_PROFILE_NOT_RELEASE'
PROFILE_CONTROLLER = 'PASS_ROOT_MANUAL_FAMILY_PROFILE_NOT_RELEASE'
OVERLAY_SCHEMA = 'yuformer-manual-family-overlay-v2'
OVERLAY_STATUS = 'ROOT_MANUAL_FAMILY_MAP_COMPLETE_NOT_RELEASE'
OVERLAY_CONTROLLER = 'PASS_ROOT_MANUAL_FAMILY_MAP_NOT_RELEASE'
PREVIOUS_STATUS = 'COMPLETE_FAMILY_REVIEW_LEDGER_NOT_SELECTED_DATA_OR_TRAINING_RELEASE'
PREVIOUS_CONTROLLER = 'PASS_COMPLETE_FAMILY_REVIEW_LEDGER_NOT_TRAINING_RELEASE'
MAX_CONTROL_BYTES = 1 << 20
MAX_OVERLAY_BYTES = 1 << 20
MAX_LINE_BYTES = 65536
_HASH = re.compile(r'^[0-9a-f]{64}$')
ROW_FIELDS = frozenset({
    'finding_key_sha256', 'origin', 'decision', 'canonical_question_sha256',
    'source_evidence_sha256', 'source_evidence_kind',
    'mapping_receipt_sha256', 'reason_code',
})


class FamilyOverlayError(ValueError):
    pass


def _hex(value):
    return isinstance(value, str) and _HASH.fullmatch(value) is not None


def _identity(s):
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def _regular_nonsymlink(path: Path, cap: int):
    path = Path(path).absolute()
    if any(part.is_symlink() for part in (path, *path.parents)):
        raise FamilyOverlayError('path contains symlink')
    before = path.lstat()
    if not stat.S_ISREG(before.st_mode) or before.st_size > cap:
        raise FamilyOverlayError('expected bounded regular file')
    return before


def _read_json(path: Path, cap: int):
    path = Path(path).absolute()
    before = _regular_nonsymlink(path, cap)
    fd = os.open(path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) |
                 getattr(os, 'O_CLOEXEC', 0))
    try:
        opened = os.fstat(fd)
        if not stat.S_ISREG(opened.st_mode) or _identity(opened) != _identity(before):
            raise FamilyOverlayError('control changed before read')
        chunks, total = [], 0
        while True:
            block = os.read(fd, min(65536, cap + 1 - total))
            if not block:
                break
            chunks.append(block); total += len(block)
            if total > cap:
                raise FamilyOverlayError('control exceeds cap')
        after = os.fstat(fd)
        if _identity(after) != _identity(opened) or _identity(path.lstat()) != _identity(opened):
            raise FamilyOverlayError('control changed during read')
    finally:
        os.close(fd)
    raw = b''.join(chunks)
    if len(raw) != before.st_size:
        raise FamilyOverlayError('short control read')
    try:
        value = json.loads(raw, object_pairs_hook=_unique_pairs)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise FamilyOverlayError('invalid JSON control') from exc
    if not isinstance(value, dict):
        raise FamilyOverlayError('control must be an object')
    return value, raw, before


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise FamilyOverlayError('duplicate JSON key')
        result[key] = value
    return result


def _read_jsonl_once(path: Path, *, expected_bytes: int, expected_sha256: str):
    before_path = _regular_nonsymlink(path, MAX_OVERLAY_BYTES)
    if before_path.st_size != expected_bytes or not _hex(expected_sha256):
        raise FamilyOverlayError('overlay byte count/hash declaration invalid')
    fd = os.open(path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) |
                 getattr(os, 'O_CLOEXEC', 0))
    rows, pending, digest, total = [], bytearray(), hashlib.sha256(), 0
    try:
        opened = os.fstat(fd)
        if not stat.S_ISREG(opened.st_mode) or _identity(opened) != _identity(before_path):
            raise FamilyOverlayError('overlay changed before read')
        while True:
            block = os.read(fd, 65536)
            if not block:
                break
            total += len(block)
            if total > MAX_OVERLAY_BYTES:
                raise FamilyOverlayError('overlay exceeds cap')
            digest.update(block); pending.extend(block)
            while True:
                end = pending.find(b'\n')
                if end < 0:
                    break
                line = bytes(pending[:end]); del pending[:end + 1]
                if len(line) > MAX_LINE_BYTES:
                    raise FamilyOverlayError('overlay row exceeds cap')
                rows.append(json.loads(line, object_pairs_hook=_unique_pairs))
            if len(pending) > MAX_LINE_BYTES:
                raise FamilyOverlayError('overlay trailing row exceeds cap')
        if pending:
            rows.append(json.loads(pending, object_pairs_hook=_unique_pairs))
        if _identity(os.fstat(fd)) != _identity(opened) or _identity(path.lstat()) != _identity(opened):
            raise FamilyOverlayError('overlay changed during read')
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise FamilyOverlayError('invalid overlay JSONL') from exc
    finally:
        os.close(fd)
    if total != expected_bytes or digest.hexdigest() != expected_sha256:
        raise FamilyOverlayError('overlay content does not match its declaration')
    return rows


def _validate_profile(profile, profile_sha256, *, global_sha256,
                      canonical_sha256, previous_status_sha256):
    if (not _hex(profile_sha256) or profile.get('schema') != PROFILE_SCHEMA
            or profile.get('status') != PROFILE_STATUS
            or profile.get('final_data_release_issued') is not False):
        raise FamilyOverlayError('Root-pinned non-release profile required')
    parent = profile.get('parent_status_pins')
    expected_parent = {'global': global_sha256, 'canonical': canonical_sha256,
                       'previous_ledger': previous_status_sha256}
    if parent != expected_parent or any(not _hex(x) for x in expected_parent.values()):
        raise FamilyOverlayError('profile parent identities differ')
    origins = profile.get('origins')
    expected = profile.get('expected_counts')
    if not isinstance(origins, dict) or not origins or not isinstance(expected, dict):
        raise FamilyOverlayError('profile lacks typed origins/counts')
    rows, decisions = 0, {}
    for origin, spec in origins.items():
        if not isinstance(origin, str) or not origin or not isinstance(spec, dict):
            raise FamilyOverlayError('invalid origin profile')
        if type(spec.get('expected_rows')) is not int or spec['expected_rows'] < 0:
            raise FamilyOverlayError('origin row count invalid')
        allowed = spec.get('reason_codes')
        per_decision = spec.get('decisions')
        if (not isinstance(allowed, list) or not allowed
                or any(not isinstance(r, str) or not r for r in allowed)
                or len(set(allowed)) != len(allowed)
                or not isinstance(per_decision, dict)
                or any(not isinstance(d, str) or not d or type(n) is not int or n < 0
                       for d, n in per_decision.items())
                or sum(per_decision.values()) != spec['expected_rows']):
            raise FamilyOverlayError('origin decisions/reasons inconsistent')
        rows += spec['expected_rows']
        for decision, number in per_decision.items():
            decisions[decision] = decisions.get(decision, 0) + number
    bindings = profile.get('evidence_bindings')
    if not isinstance(bindings, list) or not bindings:
        raise FamilyOverlayError('profile lacks exact evidence bindings')
    binding_counts, seen_bindings = {}, set()
    bound_origin_counts = {origin: 0 for origin in origins}
    for binding in bindings:
        required = {'origin', 'source_evidence_kind', 'source_evidence_sha256',
                    'mapping_receipt_sha256', 'expected_rows'}
        if (not isinstance(binding, dict) or set(binding) != required
                or binding.get('origin') not in origins
                or not isinstance(binding.get('source_evidence_kind'), str)
                or not binding['source_evidence_kind']
                or not _hex(binding.get('source_evidence_sha256'))
                or not _hex(binding.get('mapping_receipt_sha256'))
                or type(binding.get('expected_rows')) is not int or binding['expected_rows'] < 0):
            raise FamilyOverlayError('invalid exact evidence binding')
        key = (binding['origin'], binding['source_evidence_kind'],
               binding['source_evidence_sha256'], binding['mapping_receipt_sha256'])
        if key in seen_bindings:
            raise FamilyOverlayError('duplicate exact evidence binding')
        seen_bindings.add(key); binding_counts[key] = binding['expected_rows']
        bound_origin_counts[binding['origin']] += binding['expected_rows']
    if bound_origin_counts != {k: v['expected_rows'] for k, v in origins.items()}:
        raise FamilyOverlayError('evidence bindings do not cover each origin population')
    expected_origin_counts, expected_decisions = expected.get('origins'), expected.get('decisions')
    if (not isinstance(expected_origin_counts, dict)
            or set(expected_origin_counts) != set(origins)
            or any(type(n) is not int or n < 0 for n in expected_origin_counts.values())
            or not isinstance(expected_decisions, dict)
            or any(type(n) is not int or n < 0 for n in expected_decisions.values())
            or type(expected.get('rows')) is not int or expected['rows'] != rows
            or type(expected.get('unique_canonical_families')) is not int
            or expected['unique_canonical_families'] != rows
            or expected_origin_counts != {k: v['expected_rows'] for k, v in origins.items()}
            or expected_decisions != decisions):
        raise FamilyOverlayError('profile count summary is inconsistent')
    return origins, expected, binding_counts


def load_manual_profile(profile_path: Path, *, expected_profile_sha256: str,
                        expected_global_sha256: str, expected_canonical_sha256: str,
                        expected_previous_status_sha256: str):
    profile, profile_raw, _ = _read_json(profile_path, MAX_CONTROL_BYTES)
    profile_sha = hashlib.sha256(profile_raw).hexdigest()
    if profile_sha != expected_profile_sha256:
        raise FamilyOverlayError('external profile hash differs')
    controller, controller_raw, _ = _read_json(Path(profile_path).absolute().with_suffix('.controller.json'), MAX_CONTROL_BYTES)
    if controller.get('status') != PROFILE_CONTROLLER or controller.get('result_sha256') != profile_sha:
        raise FamilyOverlayError('profile controller does not bind exact profile')
    _validate_profile(profile, profile_sha, global_sha256=expected_global_sha256,
        canonical_sha256=expected_canonical_sha256,
        previous_status_sha256=expected_previous_status_sha256)
    return profile, {'profile_sha256': profile_sha,
                     'controller_sha256': hashlib.sha256(controller_raw).hexdigest()}


def load_manual_family_overlay(overlay_dir: Path, profile_path: Path, *,
                               expected_profile_sha256: str,
                               expected_global_sha256: str,
                               expected_canonical_sha256: str,
                               expected_previous_status_sha256: str,
                               profile: dict | None = None,
                               profile_proof: dict | None = None):
    """Read a profile and overlay once each; counts and evidence are profile-bound."""
    if profile is None:
        profile, profile_proof = load_manual_profile(profile_path,
            expected_profile_sha256=expected_profile_sha256,
            expected_global_sha256=expected_global_sha256,
            expected_canonical_sha256=expected_canonical_sha256,
            expected_previous_status_sha256=expected_previous_status_sha256)
    actual_profile_sha = expected_profile_sha256
    if (not isinstance(profile, dict) or not isinstance(profile_proof, dict)
            or profile_proof.get('profile_sha256') != actual_profile_sha):
        raise FamilyOverlayError('cached external profile proof differs')
    origins, expected, binding_counts = _validate_profile(profile, actual_profile_sha,
        global_sha256=expected_global_sha256,
        canonical_sha256=expected_canonical_sha256,
        previous_status_sha256=expected_previous_status_sha256)

    overlay_dir = Path(overlay_dir).absolute()
    if any(p.is_symlink() for p in (overlay_dir, *overlay_dir.parents)):
        raise FamilyOverlayError('overlay directory contains symlink')
    status_path = overlay_dir / 'manual_family_overlay_status.json'
    status, status_raw, _ = _read_json(status_path, MAX_CONTROL_BYTES)
    controller, controller_raw, _ = _read_json(overlay_dir.with_suffix('.controller.json'), MAX_CONTROL_BYTES)
    status_sha = hashlib.sha256(status_raw).hexdigest()
    if (status.get('schema') != OVERLAY_SCHEMA or status.get('status') != OVERLAY_STATUS
            or status.get('final_data_release_issued') is not False
            or status.get('profile_sha256') != actual_profile_sha
            or status.get('parent_status_pins') != profile['parent_status_pins']
            or controller.get('status') != OVERLAY_CONTROLLER
            or controller.get('result_sha256') != status_sha):
        raise FamilyOverlayError('overlay status/profile/controller binding differs')
    output = status.get('output')
    if (not isinstance(output, dict) or output.get('file') != 'manual_family_overlay.jsonl'
            or type(output.get('rows')) is not int or output['rows'] < 0
            or output['rows'] != expected['rows'] or type(output.get('bytes')) is not int
            or not 0 <= output['bytes'] <= MAX_OVERLAY_BYTES or not _hex(output.get('sha256'))):
        raise FamilyOverlayError('overlay output declaration invalid')
    rows = _read_jsonl_once(overlay_dir / output['file'], expected_bytes=output['bytes'],
                            expected_sha256=output['sha256'])
    origin_counts = {origin: 0 for origin in origins}
    decision_counts = {decision: 0 for decision in expected['decisions']}
    finding_keys, families = set(), set()
    for row in rows:
        if not isinstance(row, dict) or set(row) != ROW_FIELDS:
            raise FamilyOverlayError('overlay row schema differs')
        if any(not isinstance(row.get(key), str) or not row[key]
               for key in ('origin', 'decision', 'source_evidence_kind', 'reason_code')):
            raise FamilyOverlayError('overlay origin/decision/evidence/reason fields must be strings')
        for key in ('finding_key_sha256', 'canonical_question_sha256',
                    'source_evidence_sha256', 'mapping_receipt_sha256'):
            if not _hex(row.get(key)):
                raise FamilyOverlayError('invalid row digest: ' + key)
        spec = origins.get(row['origin'])
        if spec is None:
            raise FamilyOverlayError('unknown overlay origin')
        binding_key = (row['origin'], row['source_evidence_kind'],
                       row['source_evidence_sha256'], row['mapping_receipt_sha256'])
        if (binding_key not in binding_counts
                or row['decision'] not in spec['decisions']
                or row['reason_code'] not in spec['reason_codes']):
            raise FamilyOverlayError('row is not bound to profile evidence/decision')
        if row['finding_key_sha256'] in finding_keys or row['canonical_question_sha256'] in families:
            raise FamilyOverlayError('duplicate finding or canonical family')
        finding_keys.add(row['finding_key_sha256']); families.add(row['canonical_question_sha256'])
        origin_counts[row['origin']] += 1
        decision_counts[row['decision']] = decision_counts.get(row['decision'], 0) + 1
        binding_counts[binding_key] -= 1
    if (len(rows) != expected['rows'] or len(families) != expected['unique_canonical_families']
            or origin_counts != expected['origins'] or decision_counts != expected['decisions']
            or any(number != 0 for number in binding_counts.values())):
        raise FamilyOverlayError('actual overlay population differs from external profile')
    return rows, {'profile_sha256': actual_profile_sha, 'status_sha256': status_sha,
                  'controller_sha256': hashlib.sha256(controller_raw).hexdigest(),
                  'data_sha256': output['sha256'], 'data_bytes': output['bytes'],
                  'rows': len(rows), 'origin_counts': origin_counts,
                  'decision_counts': decision_counts}


def _pin_for_role(pins, relative):
    matches = [value for path, value in pins.items()
               if path == relative or path.endswith('/' + relative)]
    if len(matches) != 1 or not _hex(matches[0]):
        raise FamilyOverlayError('canonical semantic role is absent/ambiguous in prior source pins: ' + relative)
    return matches[0]


def open_previous_ledger(ledger_dir: Path, *, expected_status_sha256: str,
                         expected_controller_sha256: str, profile: dict,
                         current_semantic_pins: dict, source_root: Path):
    """Open a closed prior DB only after status/controller/database verification."""
    ledger_dir = Path(ledger_dir).absolute()
    if any(p.is_symlink() for p in (ledger_dir, *ledger_dir.parents)):
        raise FamilyOverlayError('previous ledger path contains symlink')
    status_path = ledger_dir / 'family_review_status.json'
    status, status_raw, _ = _read_json(status_path, MAX_CONTROL_BYTES)
    status_sha = hashlib.sha256(status_raw).hexdigest()
    controller_path = ledger_dir.with_suffix('.controller.json')
    controller, controller_raw, _ = _read_json(controller_path, MAX_CONTROL_BYTES)
    controller_sha = hashlib.sha256(controller_raw).hexdigest()
    if (status_sha != expected_status_sha256 or controller_sha != expected_controller_sha256
            or status.get('status') != PREVIOUS_STATUS
            or status.get('final_data_release_issued') is not False
            or controller.get('status') != PREVIOUS_CONTROLLER
            or controller.get('result_sha256') != status_sha):
        raise FamilyOverlayError('previous ledger status/controller proof differs')
    dbinfo = status.get('database')
    if (not isinstance(dbinfo, dict) or dbinfo.get('writer_closed') is not True
            or type(dbinfo.get('bytes')) is not int or not _hex(dbinfo.get('sha256'))):
        raise FamilyOverlayError('previous database is not declared closed and hashed')
    dbpath = Path(dbinfo.get('path', '')).absolute()
    before = _regular_nonsymlink(dbpath, 2 << 30)
    if (before.st_size != dbinfo['bytes'] or sha256_file(dbpath) != dbinfo['sha256']
            or any(Path(str(dbpath) + suffix).exists() for suffix in ('-wal', '-shm', '-journal'))):
        raise FamilyOverlayError('previous database identity/sidecar differs')
    # Compatibility is controlled by explicit semantic roles, not absent fields
    # invented on the legacy marker.
    roles = profile.get('canonical_semantics_sources')
    if not isinstance(roles, dict) or not roles:
        raise FamilyOverlayError('profile lacks canonical semantics compatibility roles')
    required_semantic_sources = {
        'sft/src/yuformer_sft/curation.py',
        'sft/src/yuformer_sft/decontamination.py',
    }
    if not required_semantic_sources.issubset({
            spec.get('path') for spec in roles.values() if isinstance(spec, dict)}):
        raise FamilyOverlayError('profile omits a required canonicalization semantic source')
    prior_pins = status.get('source_and_input_pins')
    if not isinstance(prior_pins, dict):
        raise FamilyOverlayError('previous ledger lacks source identity map')
    if not isinstance(current_semantic_pins, dict):
        raise FamilyOverlayError('current curation lineage lacks source identity map')
    actual_role_pins = {}
    for role, spec in roles.items():
        if not isinstance(role, str) or not isinstance(spec, dict):
            raise FamilyOverlayError('invalid canonical semantic role')
        rel, expected = spec.get('path'), spec.get('sha256')
        if (not isinstance(rel, str) or Path(rel).is_absolute() or '..' in Path(rel).parts
                or not _hex(expected)):
            raise FamilyOverlayError('invalid canonical semantic role path/hash')
        source_root = Path(source_root).absolute()
        local = source_root / rel
        local_stat = _regular_nonsymlink(local, 1 << 20)
        if local_stat.st_size <= 0 or sha256_file(local) != expected:
            raise FamilyOverlayError('current canonical semantic source differs from profile')
        prior = _pin_for_role(prior_pins, rel)
        current = _pin_for_role(current_semantic_pins, rel)
        if prior != expected or current != expected:
            raise FamilyOverlayError('prior/current canonical semantics differ: ' + role)
        actual_role_pins[rel] = expected
    semantic_sha = hashlib.sha256(json.dumps(actual_role_pins, sort_keys=True,
        separators=(',', ':')).encode()).hexdigest()
    uri = dbpath.resolve().as_uri() + '?mode=ro&immutable=1'
    db = sqlite3.connect(uri, uri=True)
    db.execute('PRAGMA query_only=ON')
    columns = {row[1] for row in db.execute('PRAGMA table_info(holds)')}
    if not {'family', 'reason'}.issubset(columns):
        db.close(); raise FamilyOverlayError('previous ledger hold schema differs')
    pair_count = db.execute('SELECT count(*) FROM holds').fetchone()[0]
    family_count = db.execute('SELECT count(DISTINCT family) FROM holds').fetchone()[0]
    counts = status.get('counts', {})
    if (not isinstance(counts, dict)
            or type(counts.get('hold_reason_rows')) is not int
            or counts['hold_reason_rows'] < 0
            or type(counts.get('held_families')) is not int
            or counts['held_families'] < 0
            or pair_count != counts['hold_reason_rows']
            or family_count != counts['held_families']
            or pair_count < 0 or family_count < 0):
        db.close(); raise FamilyOverlayError('previous ledger status counts do not match DB')
    last_pair = None
    scanned_pairs = 0
    for family, reason in db.execute('SELECT family,reason FROM holds ORDER BY family,reason'):
        pair = (family, reason)
        if (not _hex(family) or not isinstance(reason, str) or not reason
                or (last_pair is not None and pair <= last_pair)):
            db.close(); raise FamilyOverlayError('previous ledger holds are malformed or non-unique')
        last_pair = pair; scanned_pairs += 1
    if scanned_pairs != pair_count:
        db.close(); raise FamilyOverlayError('previous ledger pair scan count differs')
    after = dbpath.lstat()
    if _identity(after) != _identity(before) or sha256_file(dbpath) != dbinfo['sha256']:
        db.close(); raise FamilyOverlayError('previous ledger changed while opened')
    return db, {'status_sha256': status_sha, 'controller_sha256': controller_sha,
                'database_sha256': dbinfo['sha256'], 'database_bytes': dbinfo['bytes'],
                'database_path': str(dbpath),
                'pair_count': pair_count, 'family_count': family_count,
                'canonical_semantics_sha256': semantic_sha,
                'canonical_semantics_sources': actual_role_pins}


def inherit_hold_pairs(previous_db: sqlite3.Connection, new_db: sqlite3.Connection,
                       add_hold, *, provenance: dict):
    """Copy every old pair and retain a separate provenance row; no reclassification."""
    new_db.execute('''CREATE TABLE inherited_ledger(
        status_sha256 TEXT PRIMARY KEY, controller_sha256 TEXT NOT NULL,
        database_sha256 TEXT NOT NULL, canonical_semantics_sha256 TEXT NOT NULL,
        pair_count INTEGER NOT NULL, family_count INTEGER NOT NULL)''')
    pairs = families = 0
    for family, reason in previous_db.execute('SELECT family,reason FROM holds'):
        if not _hex(family) or not isinstance(reason, str) or not reason:
            raise FamilyOverlayError('malformed historical hold pair')
        add_hold(new_db, family, reason)
        pairs += 1
    families = new_db.execute('SELECT count(DISTINCT family) FROM holds').fetchone()[0]
    if pairs != provenance['pair_count']:
        raise FamilyOverlayError('prior hold count changed during inheritance')
    new_db.execute('INSERT INTO inherited_ledger VALUES(?,?,?,?,?,?)',
        (provenance['status_sha256'], provenance['controller_sha256'],
         provenance['database_sha256'], provenance['canonical_semantics_sha256'],
         pairs, provenance['family_count']))
    return {'inherited_hold_reason_pairs': pairs,
            'inherited_hold_families': provenance['family_count']}


def verify_previous_hold_pairs(previous_db: sqlite3.Connection,
                               new_db: sqlite3.Connection) -> int:
    for family, reason in previous_db.execute('SELECT family,reason FROM holds'):
        if new_db.execute('SELECT 1 FROM holds WHERE family=? AND reason=?',
                          (family, reason)).fetchone() is None:
            raise FamilyOverlayError('historical hold pair missing from rebuilt ledger')
    return previous_db.execute('SELECT count(*) FROM holds').fetchone()[0]


def add_manual_holds(db: sqlite3.Connection, rows: list[dict], add_hold, *, proof: dict):
    db.execute('''CREATE TABLE manual_evidence(
        finding_key_sha256 TEXT PRIMARY KEY, origin TEXT NOT NULL, decision TEXT NOT NULL,
        family_sha256 TEXT NOT NULL, source_evidence_sha256 TEXT NOT NULL,
        source_evidence_kind TEXT NOT NULL, mapping_receipt_sha256 TEXT NOT NULL,
        reason_code TEXT NOT NULL, profile_sha256 TEXT NOT NULL, status_sha256 TEXT NOT NULL)''')
    for row in rows:
        add_hold(db, row['canonical_question_sha256'], 'MANUAL_FAMILY_REVIEW:' + row['reason_code'])
        db.execute('INSERT INTO manual_evidence VALUES(?,?,?,?,?,?,?,?,?,?)',
            (row['finding_key_sha256'], row['origin'], row['decision'],
             row['canonical_question_sha256'], row['source_evidence_sha256'],
             row['source_evidence_kind'], row['mapping_receipt_sha256'],
             row['reason_code'], proof['profile_sha256'], proof['status_sha256']))
    return {'manual_rows': len(rows), 'manual_origin_counts': proof['origin_counts'],
            'manual_decision_counts': proof['decision_counts']}
