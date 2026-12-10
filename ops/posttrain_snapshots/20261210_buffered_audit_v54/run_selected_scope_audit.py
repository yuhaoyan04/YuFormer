"""Dedicated V5 selected-scope review audit controller: explicit large-IO ticket, 512MiB worker/tree, unchanged original admission. No release authorization."""
from __future__ import annotations
import argparse, hashlib, json, os, re, resource, shutil, subprocess, sys, time, types
from pathlib import Path
from datetime import datetime, timezone
if not __debug__:
    raise RuntimeError('E_OPTIMIZED_CONTROLLER_REFUSED')

ROOT = Path('/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer')
BUILD = Path('/opt/yuformer-build')
WORKER = BUILD / 'v5_selected_scope_audit_20261210_v3_buffered/v5_selected_scope_audit.py'
FIXTURES = BUILD / 'v5_selected_scope_audit_20261210_v3_buffered/test_v5_selected_scope_audit.py'
WORKER_SHA = 'd419d5cc3f3ae9ee59ed33aa59cfa1322c096172dd6a157658558a87632999b1'
FIXTURE_SHA = '79a554e548f2ecd2460d9f0ebbcee0b8a3400e3f540bf8688ab0f58556f27ecc'
TICKET_STATUS_PREPARED = 'PREPARED_NOT_AUTHORIZED'
TICKET_STATUS_AUTHORIZED = 'ROOT_AUTHORIZED_V5_SELECTED_SCOPE_AUDIT_ONE_PASS'
SMALL = 1 << 20
OBS = BUILD / 'qualify_postintegration_rl_cpu_20261209_v46_1.py'
OBS_SHA = '67b19c61f3b7d4e30b9610c0e2f3eebacaa31a2effee083c84cc9fe5dcb88fa4'
GUARD = ROOT / 'sft/scripts/orchestrate_posttrain_cpu_pipeline.py'
GUARD_SHA = 'a6feed06cab90082ec58a357bc08f180b3849dd42d1f54f613ec5c2e9db8e499'
CFG = ROOT / 'sft/configs/posttrain_cpu_pipeline_v2.json'
CFG_SHA = '93953471db4d2959e03117a9c556ecccf2ade573d4254c827a8981c7c8f29232'

def ident(p):
    import stat
    s = p.lstat()
    require(stat.S_ISREG(s.st_mode) and (not stat.S_ISLNK(s.st_mode)), 'E_GATE_LINE_12')
    return [s.st_dev, s.st_ino, s.st_size, s.st_mode, s.st_nlink, s.st_mtime_ns, s.st_ctime_ns]

def bounded(p, h=None, cap=SMALL):
    p = Path(p)
    before = ident(p)
    require(before[2] <= cap, 'E_GATE_LINE_15')
    fd = os.open(p, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        s = os.fstat(fd)
        require([s.st_dev, s.st_ino, s.st_size, s.st_mode, s.st_nlink, s.st_mtime_ns, s.st_ctime_ns] == before, 'E_GATE_LINE_17')
        parts = []
        n = 0
        while n <= cap:
            block = os.read(fd, min(65536, cap + 1 - n))
            if not block:
                break
            parts.append(block)
            n += len(block)
        s = os.fstat(fd)
        after = [s.st_dev, s.st_ino, s.st_size, s.st_mode, s.st_nlink, s.st_mtime_ns, s.st_ctime_ns]
    finally:
        os.close(fd)
    require(n == before[2] and n <= cap and (after == before == ident(p)), 'E_GATE_LINE_25')
    raw = b''.join(parts)
    actual = hashlib.sha256(raw).hexdigest()
    require(h is None or actual == h, 'E_GATE_LINE_26')
    return (raw, actual, before)

def module(p, h, name):
    (raw, _, _) = bounded(p, h)
    m = types.ModuleType(name)
    m.__file__ = str(p)
    exec(compile(raw, str(p), 'exec'), m.__dict__)
    return m

def snapshot(pins):
    return {p: {'sha256': bounded(Path(p), h)[1], 'stat': ident(Path(p))} for (p, h) in pins.items()}

def write(p, value):
    raw = (json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2) + '\n').encode()
    require(len(raw) < 2 << 20, 'E_GATE_LINE_34')
    with p.open('xb') as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    return hashlib.sha256(raw).hexdigest()

def validate_binding(plan, ticket, worker, auth, *, allow_prepared=False):
    status = ticket.get('authorization_status')
    allowed = {TICKET_STATUS_AUTHORIZED}
    if allow_prepared:
        allowed.add(TICKET_STATUS_PREPARED)
    require(ticket.get('schema_version') == 1 and status in allowed, 'E_AUDIT_TICKET_STATUS')
    require(ticket.get('worker_plan_sha256') == auth.get('worker_plan_sha256'), 'E_AUDIT_TICKET_PLAN_BINDING')
    require(ticket.get('gpu_allowed') is False and ticket.get('formal_training_release') is False, 'E_AUDIT_TICKET_SCOPE')
    require(ticket.get('old_sqlite_content_reads') == 0 and ticket.get('packed_array_content_reads') == 0, 'E_AUDIT_NO_OLD_PAYLOADS')
    require(worker.get('schema_version') == 1 and worker.get('plan_id') == 'v5-selected-scope-audit-20261210-v2', 'E_AUDIT_WORKER_PLAN')
    require(worker.get('release_authorized') is False, 'E_AUDIT_RELEASE_OPEN')
    require(worker.get('execution_authorized') is (not allow_prepared), 'E_AUDIT_WORKER_EXECUTION_FLAG')
    limits = worker.get('resource_limits', {})
    require(limits.get('address_space_bytes') == 512 << 20 and limits.get('tree_rss_bytes') == 512 << 20, 'E_AUDIT_MEMORY_LIMIT')
    require(limits.get('raw_headroom_min_bytes') == 17 << 30 and limits.get('effective_headroom_min_bytes') == 32 << 30, 'E_AUDIT_HEADROOM')
    require(limits.get('source_bytes_cap') == 15000000000 and limits.get('pack_roster_bytes_cap') == 128 << 20, 'E_AUDIT_INPUT_LIMIT')
    require(limits.get('line_bytes_cap') == 8 << 20 and limits.get('sqlite_file_cap_bytes') == 512 << 20, 'E_AUDIT_ROW_OR_INDEX_LIMIT')
    require(limits.get('output_total_cap_bytes') == 2 << 30, 'E_AUDIT_OUTPUT_LIMIT')
    scopes = worker.get('scopes')
    require(type(scopes) is list and len(scopes) == 6, 'E_AUDIT_SCOPES')
    expected_scope_keys = {(stage, split) for stage in ('8k', '32k') for split in ('train', 'validation', 'test')}
    require({(x.get('stage'), x.get('split')) for x in scopes} == expected_scope_keys, 'E_AUDIT_SCOPE_PARTITION')
    require(worker.get('expected_sft_source_files') == 78 and worker.get('expected_sft_source_bytes') == 14472409475 and worker.get('expected_sft_source_rows') == 1608542, 'E_AUDIT_SOURCE_TOTALS')
    assets = ticket.get('assets')
    require(type(assets) is list and len(assets) == 84, 'E_AUDIT_ASSET_COUNT')
    source_assets = [x for x in assets if x.get('kind') == 'source']
    roster_assets = [x for x in assets if x.get('kind') == 'pack_roster']
    require(len(source_assets) == 78 and len(roster_assets) == 6, 'E_AUDIT_ASSET_KINDS')
    require(sum(x.get('bytes', -1) for x in source_assets) == 14472409475 and sum(x.get('rows', -1) for x in source_assets) == 1608542 and sum(x.get('bytes', -1) for x in roster_assets) == 125107652, 'E_AUDIT_ASSET_BYTES')
    require(type(ticket.get('scopes')) is list and len(ticket['scopes']) == 6, 'E_AUDIT_TICKET_SCOPE_ROWS')
    require({(x.get('stage'),x.get('split')) for x in ticket['scopes']} == expected_scope_keys, 'E_AUDIT_TICKET_SCOPE_KEYS')
    require(sum(x.get('record_count',-1) for x in ticket['scopes']) == 1608542 and all(type(x.get('record_count')) is int and x['record_count'] >= 0 for x in ticket['scopes']), 'E_AUDIT_TICKET_SCOPE_ROW_TOTAL')
    scope_totals=ticket.get('scope_totals')
    require(type(scope_totals) is dict and set(scope_totals)=={f'{s}/{p}' for s,p in expected_scope_keys}, 'E_AUDIT_SCOPE_TOTALS_SHAPE')
    observed_source={key:{'files':0,'bytes':0,'rows':0} for key in scope_totals}
    for asset in source_assets:
        key=asset.get('scope')
        require(key in observed_source and type(asset.get('rows')) is int, 'E_AUDIT_SOURCE_SCOPE_TOTALS')
        row=observed_source[key]; row['files']+=1; row['bytes']+=asset['bytes']; row['rows']+=asset['rows']
    require(observed_source==scope_totals, 'E_AUDIT_SOURCE_SCOPE_TOTALS')
    ticket_scope_rows={f"{x['stage']}/{x['split']}":x['record_count'] for x in ticket['scopes']}
    require(ticket_scope_rows=={key:value['rows'] for key,value in scope_totals.items()}, 'E_AUDIT_SCOPE_ROW_BINDING')
    roster_by_scope={x['stage']+'/'+x['split']:{'bytes':0,'rows':0} for x in ticket['scopes']}
    for asset in roster_assets:
        key=asset.get('scope')
        require(key in roster_by_scope and type(asset.get('rows')) is int, 'E_AUDIT_ROSTER_SCOPE_TOTALS')
        roster_by_scope[key]['bytes']+=asset['bytes']; roster_by_scope[key]['rows']+=asset['rows']
    require(all(roster_by_scope[x['stage']+'/'+x['split']]['rows']==x['roster_rows'] for x in ticket['scopes']), 'E_AUDIT_ROSTER_SCOPE_TOTALS')
    require(sum(v['bytes'] for v in roster_by_scope.values())==125107652 and sum(v['rows'] for v in roster_by_scope.values())==283664, 'E_AUDIT_ROSTER_SCOPE_TOTALS')
    require(ticket.get('logical_payload_read_bytes_maximum') == 14597517127, 'E_AUDIT_LOGICAL_IO_BUDGET')
    require(ticket.get('source_passes_maximum') == 1 and ticket.get('pack_roster_passes_maximum') == 1, 'E_AUDIT_PASS_BUDGET')
    require(ticket.get('source_bytes_expected') == 14472409475 and ticket.get('source_rows_expected') == 1608542 and ticket.get('pack_roster_bytes_expected') == 125107652 and ticket.get('pack_roster_rows_expected') == 283664, 'E_AUDIT_EXPECTED_SCOPE_TOTALS')
    require(sum(x.get('roster_rows',-1) for x in ticket['scopes'])==ticket['pack_roster_rows_expected'], 'E_AUDIT_EXPECTED_ROSTER_LINES')
    new_db = ticket.get('new_sqlite', {})
    require(new_db.get('output_path') == str(Path(worker['output_dir']) / 'family_hash_index.sqlite'), 'E_AUDIT_NEW_DB_PATH')
    require(new_db.get('write_bytes_maximum') == 512 << 20 and new_db.get('quick_check_logical_read_maximum') == 512 << 20 and new_db.get('published_sha_read_maximum') == 512 << 20, 'E_AUDIT_NEW_DB_BUDGET')
    require(new_db.get('existing_db_reads') == 0 and new_db.get('packed_array_reads') == 0, 'E_AUDIT_NEW_DB_SCOPE')
    require(ticket.get('output_bytes_maximum') == 2 << 30 and ticket.get('minimum_disk_free_bytes') == 3 << 30, 'E_AUDIT_DISK_BUDGET')
    source_root = Path(worker['curation_status_path']).parent.resolve(strict=True)
    pack_root = Path(scopes[0]['manifest_path']).parent.parent.resolve(strict=True)
    seen_paths = set()
    prefixes = {f"sft/{s['stage']}/{s['split']}/" for s in scopes}
    for asset in assets:
        path = Path(asset.get('path', ''))
        require(path.is_absolute() and str(path) not in seen_paths, 'E_AUDIT_ASSET_PATH')
        seen_paths.add(str(path))
        require(type(asset.get('bytes')) is int and asset['bytes'] >= 0 and re.fullmatch('[0-9a-f]{64}', asset.get('sha256', '')) is not None, 'E_AUDIT_ASSET_IDENTITY')
        observed = ident(path)
        require(observed == asset.get('stat') and observed[2] == asset['bytes'] and observed[4] == 1, 'E_AUDIT_ASSET_STAT')
        if asset['kind'] == 'source':
            rel = asset.get('relative_path')
            require(type(rel) is str and not Path(rel).is_absolute() and '..' not in Path(rel).parts, 'E_AUDIT_SOURCE_RELATIVE')
            matches = [prefix for prefix in prefixes if rel.startswith(prefix)]
            require(len(matches) == 1 and (source_root / rel).resolve(strict=True) == path.resolve(strict=True), 'E_AUDIT_SOURCE_PARTITION')
        else:
            require(asset['kind'] == 'pack_roster' and path.resolve(strict=True).is_relative_to(pack_root), 'E_AUDIT_ROSTER_ROOT')
    require(len({x['path'] for x in assets}) == 84, 'E_AUDIT_ASSET_ALIAS')
    require(plan.get('command') == ['/usr/bin/python3', str(WORKER), '--plan', auth['worker_plan_path'], '--execute'], 'E_AUDIT_COMMAND')
    require(plan['source_pins'].get(str(WORKER)) == WORKER_SHA and plan['source_pins'].get(str(FIXTURES)) == FIXTURE_SHA, 'E_AUDIT_WORKER_PINS')
    require(worker.get('worker_path') == str(WORKER) and worker.get('worker_sha256') == WORKER_SHA, 'E_AUDIT_WORKER_IDENTITY')
    require(worker.get('fixture_path') == str(FIXTURES) and worker.get('fixture_sha256') == FIXTURE_SHA, 'E_AUDIT_FIXTURE_IDENTITY')
    require(Path(worker['candidate_root']) == Path(plan['cwd']) and Path(worker['output_dir']).resolve() == (Path(plan['attempt_directory']) / 'worker-output').resolve(), 'E_AUDIT_OUTPUT_BINDING')
    require(not Path(worker['output_dir']).exists() and Path(worker['output_dir']).parent == Path(plan['attempt_directory']), 'E_AUDIT_OUTPUT_FRESH')
    require(Path(auth['worker_plan_path']).parent == Path(plan['cwd']), 'E_AUDIT_PLAN_PATH')
    validate_output_paths(Path(plan['attempt_directory']), Path(plan['cwd']))


def asset_snapshot(ticket: dict) -> dict:
    result={}
    for asset in ticket.get('assets', []):
        p=Path(asset['path'])
        observed=ident(p)
        require(observed==asset.get('stat') and observed[2]==asset.get('bytes') and observed[4]==1, 'E_AUDIT_ASSET_STAT_DRIFT')
        result[asset['path']]={'stat':observed,'bytes':observed[2]}
    require(len(result)==84, 'E_AUDIT_ASSET_SNAPSHOT_COUNT')
    return result

def validate_worker_receipts(out: Path, worker: dict, ticket: dict) -> dict:
    aggregate_path = out / 'worker-output/audit_aggregate.json'
    receipt_path = out / 'worker-output/audit_receipt.json'
    receipt_raw, receipt_sha, _ = bounded(receipt_path, cap=16 << 20)
    receipt = json.loads(receipt_raw)
    aggregate_binding = receipt.get('aggregate', {})
    aggregate_raw, aggregate_sha, _ = bounded(Path(aggregate_binding.get('path', '')),
        aggregate_binding.get('sha256'), cap=16 << 20)
    aggregate = json.loads(aggregate_raw)
    require(str(Path(aggregate_binding.get('path', '')).resolve()) == str(aggregate_path.resolve()), 'E_AUDIT_AGGREGATE_PATH')
    require(receipt.get('status') == 'DRAFT_REVIEW_ONLY_NOT_RELEASE' and receipt.get('formal_training_release') is False and receipt.get('gates_issued') is False, 'E_AUDIT_RECEIPT_STATUS')
    require(receipt.get('worker_sha256') == worker.get('worker_sha256') and receipt.get('plan_id') == worker.get('plan_id'), 'E_AUDIT_RECEIPT_WORKER_BINDING')
    require(aggregate.get('status') == 'DRAFT_REVIEW_ONLY_NOT_RELEASE' and aggregate.get('release_authorized') is False and aggregate.get('execution_authorized') is True, 'E_AUDIT_AGGREGATE_STATUS')
    require(aggregate.get('source_bytes_read') == ticket.get('source_bytes_expected') and aggregate.get('source_rows_read') == ticket.get('source_rows_expected'), 'E_AUDIT_SOURCE_RECEIPT_TOTALS')
    require(aggregate.get('pack_roster_bytes_read') == ticket.get('pack_roster_bytes_expected'), 'E_AUDIT_ROSTER_RECEIPT_BYTES')
    expected_roster_rows = sum(x['roster_rows'] for x in ticket['scopes'])
    require(aggregate.get('pack_roster_lines_read') == expected_roster_rows, 'E_AUDIT_ROSTER_RECEIPT_ROWS')
    scopes = aggregate.get('scopes')
    require(type(scopes) is list and len(scopes) == 6 and sum(x.get('record_count', -1) for x in scopes) == ticket.get('source_rows_expected'), 'E_AUDIT_SCOPE_RECEIPTS')
    expected_counts={(x['stage'],x['split']):x['record_count'] for x in ticket['scopes']}
    observed_counts={}
    for row in scopes:
        scope=row.get('scope',{})
        key=(scope.get('stage'),scope.get('split'))
        require(key in expected_counts and key not in observed_counts, 'E_AUDIT_SCOPE_BINDING')
        observed_counts[key]=row.get('record_count')
    require(observed_counts==expected_counts, 'E_AUDIT_SCOPE_BINDING')
    gates=aggregate.get('gates', {})
    require(type(gates) is dict and set(gates.values()) == {'OPEN_NOT_ISSUED'} and len(gates) >= 4, 'E_AUDIT_GATE_STATE')
    index = aggregate.get('cross_split_index', {})
    require(index.get('new_local_hash_only_index') is True and type(index.get('bytes')) is int and 0 <= index['bytes'] <= 512 << 20 and re.fullmatch('[0-9a-f]{64}', index.get('sha256', '')) is not None, 'E_AUDIT_INDEX_RECEIPT')
    require(Path(index.get('path', '')).resolve() == (out / 'worker-output/family_hash_index.sqlite').resolve(), 'E_AUDIT_INDEX_PATH')
    require(type(receipt.get('output_bytes')) is int and 0 <= receipt['output_bytes'] <= 2 << 30, 'E_AUDIT_TOTAL_OUTPUT')
    require(aggregate.get('plan_sha256') == ticket.get('worker_plan_sha256'), 'E_AUDIT_AGGREGATE_PLAN_BINDING')
    return {'receipt_sha256': receipt_sha, 'aggregate_sha256': aggregate_sha,
            'source_bytes_read': aggregate['source_bytes_read'],
            'source_rows_read': aggregate['source_rows_read'],
            'pack_roster_bytes_read': aggregate['pack_roster_bytes_read'],
            'pack_roster_lines_read': aggregate['pack_roster_lines_read'],
            'new_index_bytes': index['bytes'], 'new_index_sha256': index['sha256'],
            'formal_training_release': False}

class GateError(RuntimeError):
    pass

def require(condition, code):
    if not condition:
        raise GateError(code)

def set_bounded_limit(kind, soft, hard):
    (old_soft, old_hard) = resource.getrlimit(kind)
    require(old_hard == resource.RLIM_INFINITY or old_hard >= hard, 'E_INHERITED_HARD_LIMIT_TOO_SMALL')
    resource.setrlimit(kind, (soft, hard))

def validate_output_paths(out, cwd):
    require(cwd.is_relative_to(BUILD) and cwd.resolve(strict=True).is_relative_to(BUILD.resolve(strict=True)), 'E_CWD_RESOLVED_CONTAINMENT')
    require(out.is_relative_to(cwd) and out.parent.is_dir(), 'E_ATTEMPT_PARENT')
    require(out.parent.resolve(strict=True).is_relative_to(cwd.resolve(strict=True)), 'E_OUTPUT_RESOLVED_CONTAINMENT')
    for target in (cwd, out.parent):
        current = target
        while current != BUILD:
            require(not current.is_symlink(), 'E_SYMLINK_OUTPUT_ANCESTOR')
            require(current.parent != current, 'E_OUTPUT_ROOT')
            current = current.parent

def raise_walk_error(exc):
    raise exc

def output_usage(out):
    import stat
    count = total = 0
    for (directory, dirs, files) in os.walk(out, followlinks=False, onerror=raise_walk_error):
        for name in dirs + files:
            path = Path(directory) / name
            try:
                st = path.lstat()
            except FileNotFoundError:
                continue
            require(not stat.S_ISLNK(st.st_mode), 'E_OUTPUT_SYMLINK')
            count += 1
            require(count <= 1024, 'E_OUTPUT_ENTRY_CAP')
            if stat.S_ISREG(st.st_mode):
                require(st.st_nlink == 1, 'E_OUTPUT_HARDLINK')
                total += st.st_size
                require(total <= 2 << 30, 'E_AGGREGATE_OUTPUT_CAP')
            else:
                require(stat.S_ISDIR(st.st_mode), 'E_OUTPUT_SPECIAL_FILE')
    return {'entries': count, 'regular_file_bytes': total, 'cap_bytes': 2 << 30, 'entry_cap': 1024, 'scope': 'lstat metadata only, no file content reads'}

def record_preflight_failure(exc):
    import errno, uuid
    try:
        directory = BUILD / 'v5-streaming-controller-preflight-failures'
        require(directory.parent.resolve(strict=True) == BUILD.resolve(strict=True), 'E_FAILURE_DIRECTORY')
        directory.mkdir(mode=448, exist_ok=True)
        require(not directory.is_symlink(), 'E_FAILURE_DIRECTORY_SYMLINK')
        chain = []
        seen = set()
        current = exc
        while current is not None and id(current) not in seen and (len(chain) < 8):
            seen.add(id(current))
            chain.append({'exception_type': type(current).__name__, 'errno': current.errno if isinstance(current, OSError) else None})
            current = current.__cause__ if current.__cause__ is not None else current.__context__
        payload = {'status': 'FAIL_CONTROLLER_NOT_COMPLETED', 'error_chain': chain, 'gate_code': str(exc) if isinstance(exc, GateError) else None, 'large_payload_reads_by_controller': 0, 'formal_training_release': False, 'time': datetime.now(timezone.utc).isoformat()}
        path = directory / (uuid.uuid4().hex + '.json')
        h = write(path, payload)
        print(json.dumps({'failure_receipt_path': str(path), 'sha256': h}), file=sys.stderr)
    except Exception as receipt_error:
        print(json.dumps({'failure_receipt_write_error_type': type(receipt_error).__name__, 'original_error_type': type(exc).__name__}), file=sys.stderr)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    set_bounded_limit(resource.RLIMIT_AS, 128 << 20, 512 << 20)
    os.setpriority(os.PRIO_PROCESS, 0, max(15, os.getpriority(os.PRIO_PROCESS, 0)))
    (plan_raw, plan_sha, plan_stat) = bounded(args.plan, args.plan_sha256)
    plan = json.loads(plan_raw)
    require(plan['schema_version'] == 1, 'E_GATE_LINE_146')
    require(plan['status'] in {'PREPARED_NOT_AUTHORIZED','ROOT_AUTHORIZED_CPU_TARGET_NOT_RUN'}, 'E_GATE_LINE_147')
    require(plan['gpu_allowed'] is False and type(plan['corpus_reads_allowed']) is bool, 'E_GATE_LINE_147')
    out = Path(plan['attempt_directory'])
    cwd = Path(plan['cwd'])
    command = plan['command']
    timeout = plan['wall_timeout_seconds']
    rss_cap = plan['tree_rss_cap_bytes']
    require(out.is_absolute() and out.is_relative_to(BUILD) and (not out.exists()) and (not out.is_symlink()), 'E_GATE_LINE_149')
    require(cwd.is_dir() and (cwd == ROOT or cwd.is_relative_to(BUILD)), 'E_GATE_LINE_149')
    is_test = command[:3] == ['/usr/bin/python3', '-m', 'unittest']
    is_script = command[0] == '/usr/bin/python3' and command[1].endswith('.py') and (str((cwd / command[1]).resolve()) in plan['source_pins'])
    require(is_test or is_script, 'E_GATE_LINE_152')
    require(is_script and ('--execute' in command), 'E_GATE_LINE_153')
    if args.preflight_only:
        require(plan['corpus_reads_allowed'] is False and plan['status']=='PREPARED_NOT_AUTHORIZED', 'E_PREFLIGHT_MUST_BE_READ_FREE')
    else:
        require(plan['corpus_reads_allowed'] is True and plan['status']=='ROOT_AUTHORIZED_CPU_TARGET_NOT_RUN', 'E_ROOT_AUTHORIZATION_REQUIRED')
    auth = plan['asset_read_authorization']
    require(set(auth) == {'ticket_path', 'ticket_sha256', 'worker_plan_path', 'worker_plan_sha256'}, 'E_GATE_LINE_154')
    for key in ('ticket', 'worker_plan'):
        require(plan['source_pins'][auth[key + '_path']] == auth[key + '_sha256'], 'E_GATE_LINE_155')
    ticket = json.loads(bounded(auth['ticket_path'], auth['ticket_sha256'])[0])
    worker = json.loads(bounded(auth['worker_plan_path'], auth['worker_plan_sha256'])[0])
    validate_binding(plan, ticket, worker, auth, allow_prepared=args.preflight_only)
    require(type(plan['minimum_passed']) is int and (is_test and plan['minimum_passed'] >= 1 or (is_script and plan['minimum_passed'] == 0)), 'E_GATE_LINE_159')
    pythonpath = plan.get('pythonpath', [])
    require(isinstance(pythonpath, list) and all((isinstance(x, str) and Path(x).is_absolute() and Path(x).is_dir() and (Path(x).is_relative_to(cwd) or Path(x) == Path('/opt/yuformer-posttrain-data-deps')) for x in pythonpath)), 'E_GATE_LINE_161')
    require(type(timeout) is int and 1 <= timeout <= 7200 and (rss_cap == 512 << 20), 'E_GATE_LINE_162')
    require(isinstance(plan['source_pins'], dict) and 1 <= len(plan['source_pins']) <= 512, 'E_GATE_LINE_163')
    pins = dict(plan['source_pins'])
    pins.update({str(OBS): OBS_SHA, str(GUARD): GUARD_SHA, str(CFG): CFG_SHA, str(args.plan): plan_sha, str(Path(__file__).resolve()): bounded(Path(__file__).resolve())[1]})
    for p in pins:
        path = Path(p)
        require(path.is_absolute() and path.suffix in {'.py', '.json', '.md', '.patch', '.yaml', '.toml'} and (not path.is_relative_to(ROOT / 'data/raw')) and (not path.is_relative_to(BUILD / 'github-auth-yuhaoyan04')) and (not path.is_relative_to(BUILD / 'huggingface-posttrain-auth')), 'E_GATE_LINE_166')
    observer = module(OBS, OBS_SHA, 'cpu_target_owned_tree_observer')
    guard = module(GUARD, GUARD_SHA, 'cpu_target_memory_guard')
    cfg = json.loads(bounded(CFG, CFG_SHA)[0])
    admission = guard.headroom(cfg)
    require(admission['admitted'] and admission['raw_headroom_bytes'] >= 17 << 30 and (admission['effective_headroom_bytes'] >= 32 << 30) and observer.phase_census_complete(), 'E_GATE_LINE_168')
    require(shutil.disk_usage('/').free >= 1 << 30 and shutil.disk_usage(out.parent).free >= 3 << 30, 'E_GATE_LINE_169')
    before = snapshot(pins)
    assets_before = asset_snapshot(ticket)
    require(ident(args.plan) == plan_stat, 'E_GATE_LINE_170')
    if args.preflight_only:
        print(json.dumps({'status': 'PASS_METADATA_ONLY_PREFLIGHT', 'source_pin_count': len(pins), 'model_or_test_started': False, 'corpus_reads': 0, 'payload_content_reads': 0, 'asset_stat_entries':len(assets_before)}))
        return 0
    out.mkdir(mode=448)
    (out / 'tmp').mkdir(mode=448)
    log = out / 'worker.log'
    child = None
    known = {}
    own = observer.proc_record(os.getpid())
    peak = samples = 0
    timed_out = over = False
    status = {'schema_version': 1, 'status': 'RUNNING', 'scope': plan['scope'], 'started_at': datetime.now(timezone.utc).isoformat(), 'plan_sha256': plan_sha, 'source_pins_before': before, 'memory_admission': admission, 'phase_census_ready': True, 'child_started': False, 'gpu_allowed': False, 'corpus_reads_allowed': plan['corpus_reads_allowed'], 'command': command, 'cwd': str(cwd), 'limits': {'parent_soft_AS_bytes': 128 << 20, 'parent_hard_AS_and_child_AS_bytes': 512 << 20, 'aggregate_parent_descendant_sampled_RSS_bytes': rss_cap, 'wall_seconds': timeout, 'raw_headroom_bytes': 17 << 30, 'effective_headroom_bytes': 32 << 30, 'log_bytes': 2 << 20, 'each_child_output_file_bytes': 2 << 30}}
    env = {'PATH': '/usr/bin:/bin', 'LANG': 'C.UTF-8', 'LC_ALL': 'C.UTF-8', 'TZ': 'UTC', 'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1', 'VECLIB_MAXIMUM_THREADS': '1', 'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONNOUSERSITE': '1', 'PYTHONUNBUFFERED': '1', 'TMPDIR': str(out / 'tmp')}
    if pythonpath:
        env['PYTHONPATH'] = os.pathsep.join(pythonpath)
    env.update(TOKENIZERS_PARALLELISM='false', HF_HOME='/opt/yuformer-build/huggingface-posttrain-auth')
    if plan['corpus_reads_allowed']:
        env['V5_BINDER_ROOT_TICKET_SHA256'] = plan['asset_read_authorization']['ticket_sha256']
    try:

        def limits():
            set_bounded_limit(resource.RLIMIT_AS, 512 << 20, 512 << 20)
            set_bounded_limit(resource.RLIMIT_CPU, 7200, 7200)
            set_bounded_limit(resource.RLIMIT_FSIZE, 2 << 30, 2 << 30)
        with log.open('xb') as f:
            child = subprocess.Popen(command, cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT, start_new_session=True, preexec_fn=limits)
            status['child_started'] = True
            record = observer.proc_record(child.pid)
            known[child.pid, record['process_start_ticks']] = record
            status['child_process'] = record
            status['child_nice'] = os.getpriority(os.PRIO_PROCESS, child.pid)
            start = time.monotonic()
            next_guard = start
            while child.poll() is None:
                tree = observer.descendant_tree_snapshot(own['pid'], own['process_start_ticks'], known)
                rss = observer.proc_record(own['pid'])['rss_bytes'] + sum((x['rss_bytes'] for x in tree))
                peak = max(peak, rss)
                samples += 1
                if time.monotonic() >= next_guard:
                    status['last_output_usage'] = output_usage(out)
                    current_admission = guard.headroom(cfg)
                    status['last_memory_admission'] = current_admission
                    next_guard = time.monotonic() + 10
                    if not current_admission['admitted'] or current_admission['raw_headroom_bytes'] < 17 << 30 or current_admission['effective_headroom_bytes'] < 32 << 30:
                        raise RuntimeError('E_ORIGINAL_MEMORY_FLOOR_DURING_STREAM')
                if rss > rss_cap:
                    over = True
                    raise RuntimeError('E_OWNED_TREE_RSS_CAP')
                if time.monotonic() - start > timeout:
                    timed_out = True
                    raise RuntimeError('E_WALL_TIMEOUT')
                if log.stat().st_size > 2 << 20:
                    raise RuntimeError('E_LOG_BYTE_CAP')
                try:
                    child.wait(timeout=0.1)
                except subprocess.TimeoutExpired:
                    pass
            f.flush()
            os.fsync(f.fileno())
            status['child_returncode'] = child.returncode
        require(child.returncode == 0, 'E_GATE_LINE_196')
    except BaseException as exc:
        status.update(exception_type=type(exc).__name__, failure_code=str(exc)[:200])
    finally:
        cleanup = observer.terminate_owned_descendants(own['pid'], own['process_start_ticks'], known, term_grace=1, kill_grace=2, poll_interval=0.05)
        status['cleanup'] = cleanup
        if child is not None:
            child.wait(timeout=5)
            status['child_returncode'] = child.returncode
        status['no_descendants'] = not observer.descendant_tree_snapshot(own['pid'], own['process_start_ticks'], known)
        try:
            status['assets_after'] = asset_snapshot(ticket)
            status['assets_stable'] = status['assets_after'] == assets_before
        except BaseException as exc:
            status.update(assets_stable=False, asset_postflight_error_type=type(exc).__name__)
        if child is not None and child.returncode == 0:
            try:
                status['worker_receipt_validation'] = validate_worker_receipts(out, worker, ticket)
                status['worker_receipts_valid'] = True
            except BaseException as exc:
                status.update(worker_receipts_valid=False, worker_receipt_error_type=type(exc).__name__)
        else:
            status['worker_receipts_valid'] = False
        try:
            status['final_output_usage'] = output_usage(out)
        except Exception as exc:
            status['output_audit_error_type'] = type(exc).__name__
        status.update(asset_read_authorization=auth, asset_scope='90 exact source files + 6 exact pack rosters once; packed arrays stat-only, no SQLite; process success requires separate content receipt review', sampled_parent_descendant_RSS_max_bytes=peak, rss_samples=samples, timed_out=timed_out, RSS_cap_exceeded=over)
        try:
            status['source_pins_after'] = snapshot(pins)
            status['pins_stable'] = status['source_pins_before'] == status['source_pins_after']
        except BaseException as exc:
            status.update(pins_stable=False, postflight_error_type=type(exc).__name__)
        try:
            (raw, log_sha, _) = bounded(log, cap=2 << 20)
            text = raw.decode('utf-8', errors='replace')
            status['log_sha256'] = log_sha
            status['log_bytes'] = len(raw)
            if is_test and command[2] == 'pytest':
                count = re.findall('(\\d+) passed', text)
                status['passed'] = int(count[-1]) if count else 0
                sub = re.findall('(\\d+) subtests passed', text)
                status['included_subtests'] = int(sub[-1]) if sub else 0
            elif is_test:
                count = re.findall('Ran (\\d+) tests? in ([0-9.]+)s', text)
                status['tests_run'] = int(count[-1][0]) if count else 0
                status['test_duration_seconds'] = float(count[-1][1]) if count else None
                status['passed'] = status['tests_run'] if re.search('^OK$', text, re.M) else 0
            else:
                status['passed'] = 0
                status['execution_kind'] = 'SCRIPT_PROCESS_ONLY_RECEIPT_VALIDATION_REQUIRED_BY_OUTER_CONTROLLER'
        except BaseException as exc:
            status.update(log_error_type=type(exc).__name__)
        passed = status.get('child_returncode') == 0 and status.get('passed', 0) >= plan['minimum_passed'] and status['pins_stable'] and status['no_descendants'] and status.get('assets_stable') is True and status.get('worker_receipts_valid') is True and (cleanup.get('termination_complete') is True) and (not cleanup.get('members_before')) and (not any((k in status for k in ['exception_type', 'log_error_type', 'postflight_error_type', 'output_audit_error_type', 'asset_postflight_error_type', 'worker_receipt_error_type']))) and (status.get('child_nice', 0) >= 15) and (not timed_out) and (not over)
        status.update(status='PASS_CURRENT_SOURCE_CPU_TARGET_NOT_PRODUCTION_RELEASE' if passed else 'FAIL_PRESERVE_CPU_TARGET_EVIDENCE', controller_returncode=0 if passed else 1, completed_at=datetime.now(timezone.utc).isoformat())
        h = write(out / 'status.json', status)
    print(json.dumps({k: status.get(k) for k in ['status', 'controller_returncode', 'child_returncode', 'passed', 'included_subtests', 'pins_stable', 'no_descendants', 'sampled_parent_descendant_RSS_max_bytes', 'rss_samples']} | {'status_path': str(out / 'status.json'), 'status_sha256': h}))
    return status['controller_returncode']
if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as exc:
        record_preflight_failure(exc)
        raise
