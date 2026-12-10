"""Dedicated V5 one-pass candidate identity worker: explicit large-IO ticket, 512MiB worker/tree, unchanged original admission. No release authorization."""
from __future__ import annotations
import argparse, hashlib, json, os, re, resource, shutil, subprocess, sys, time, types
from pathlib import Path
from datetime import datetime, timezone
if not __debug__:
    raise RuntimeError('E_OPTIMIZED_CONTROLLER_REFUSED')

ROOT = Path('/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer')
BUILD = Path('/opt/yuformer-build')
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

def validate_binding(plan, ticket, worker, auth):
    require(ticket['schema_version'] == 1 and ticket['authorization_status'] == 'ROOT_AUTHORIZED_V5_CANDIDATE_IDENTITY_ONE_PASS', 'E_GATE_LINE_41')
    require(ticket['worker_plan_sha256'] == auth['worker_plan_sha256'], 'E_GATE_LINE_42')
    require(ticket['gpu_allowed'] is False and ticket['training_release'] is False, 'E_GATE_LINE_43')
    require(ticket['sqlite_reads'] == 0 and ticket['array_content_reads'] == 0 and (ticket['automatic_resume'] is False), 'E_GATE_LINE_44')
    require(worker['mode'] == 'production' and worker['execution_authorized'] is True and (worker['release_authorized'] is False), 'E_GATE_LINE_45')
    require(worker['limits']['address_space_bytes'] == 512 << 20 and worker['limits']['tree_rss_bytes'] == 512 << 20, 'E_GATE_LINE_46')
    require(worker['limits']['raw_headroom_min_bytes'] == 17 << 30 and worker['limits']['effective_headroom_min_bytes'] == 32 << 30, 'E_GATE_LINE_47')
    require(worker['limits']['max_source_bytes'] == 15000000000 and worker['limits']['max_pack_roster_bytes'] == 128 << 20, 'E_GATE_LINE_48')
    require(worker['limits']['max_output_bytes'] == 2 << 30 and ticket['logical_read_bytes_maximum'] == 14665544115 and (ticket['one_file_output_cap_bytes'] == 8 << 20) and (ticket['wall_timeout_seconds'] == plan['wall_timeout_seconds']), 'E_GATE_LINE_49')
    source_root = Path(worker['source_root'])
    pack_root = Path(worker['pack_root'])
    require(source_root == ROOT / 'data/posttrain/curated-20261206-v5', 'E_GATE_LINE_51')
    require(pack_root == Path('/opt/yuformer-posttrain-scratch/v5-full-reencoding-baselines-20261206-v1'), 'E_GATE_LINE_52')
    entries = worker['source_entries']
    packs = worker['candidate_packs']
    require(len(entries) == 90 and len(packs) == 6, 'E_GATE_LINE_54')
    require(sum((x['bytes'] for x in entries)) == 14540436463 and sum((x['pack_records_bytes'] for x in packs)) == 125107652, 'E_GATE_LINE_55')
    require(sum((x['bytes'] for x in entries if x['branch'] == 'sft')) == 14472409475, 'E_GATE_LINE_56')
    require(sum((x['rows'] for x in entries if x['branch'] == 'sft')) == 1608542, 'E_GATE_LINE_57')
    require(sum((x['rows'] for x in entries if x['branch'] == 'rl')) == 17911, 'E_GATE_LINE_58')
    expected = []
    for row in entries:
        rel = Path(row['relative_path'])
        require(not rel.is_absolute() and '..' not in rel.parts and (rel.suffix == '.jsonl'), 'E_GATE_LINE_61')
        path = source_root / rel
        require(path.resolve(strict=True).is_relative_to(source_root.resolve(strict=True)), 'E_GATE_LINE_62')
        before = ident(path)
        require(before[2] == row['bytes'] and before[4] == 1, 'E_GATE_LINE_63')
        expected.append({'path': str(path), 'bytes': row['bytes'], 'sha256': row['expected_sha256'], 'stat': before, 'kind': 'source'})
    for row in packs:
        manifest_path = Path(row['manifest_path'])
        require(manifest_path.parent.parent == pack_root, 'E_GATE_LINE_66')
        require(manifest_path.parent.name == row['stage'] + '_' + row['split'], 'E_GATE_LINE_67')
        manifest = json.loads(bounded(manifest_path, row['manifest_sha256'])[0])
        entry = manifest['audit_files']['pack_records.jsonl']
        require(entry.get('path', 'pack_records.jsonl') == 'pack_records.jsonl' and entry['bytes'] == row['pack_records_bytes'] and (entry['sha256'] == row['pack_records_sha256']), 'E_GATE_LINE_69')
        path = manifest_path.parent / 'pack_records.jsonl'
        require(path.resolve(strict=True).is_relative_to(pack_root.resolve(strict=True)), 'E_GATE_LINE_70')
        before = ident(path)
        require(before[2] == row['pack_records_bytes'] and before[4] == 1, 'E_GATE_LINE_71')
        expected.append({'path': str(path), 'bytes': row['pack_records_bytes'], 'sha256': row['pack_records_sha256'], 'stat': before, 'kind': 'pack_roster'})
    require(ticket['assets'] == expected and len({r['path'] for r in expected}) == 96, 'E_GATE_LINE_73')
    require(ticket['source_passes_maximum'] == 1 and ticket['pack_roster_passes_maximum'] == 1, 'E_GATE_LINE_74')
    require(plan['command'] == ['/usr/bin/python3', worker['worker_path'], '--plan', auth['worker_plan_path'], '--execute'], 'E_GATE_LINE_75')
    require(plan['source_pins'][worker['worker_path']] == worker['worker_sha256'], 'E_GATE_LINE_76')
    require(plan['source_pins'][worker['fixture_path']] == worker['fixture_sha256'], 'E_GATE_LINE_77')
    require(str(Path(worker['output_dir']).resolve()) == str((Path(plan['attempt_directory']) / 'worker-output').resolve()), 'E_GATE_LINE_78')
    require(Path(worker['candidate_root']) == Path(plan['cwd']), 'E_GATE_LINE_79')
    require(not Path(worker['output_dir']).exists(), 'E_GATE_LINE_80')
    validate_output_paths(Path(plan['attempt_directory']), Path(plan['cwd']))
    require(Path(auth['worker_plan_path']).parent == Path(plan['cwd']), 'E_GATE_LINE_82')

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
    require(plan['status'] == 'PREPARED_ROOT_AUTHORIZED_CPU_TARGET_NOT_RUN', 'E_GATE_LINE_147')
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
    require(is_script and plan['corpus_reads_allowed'] is True and ('--execute' in command), 'E_GATE_LINE_153')
    auth = plan['asset_read_authorization']
    require(set(auth) == {'ticket_path', 'ticket_sha256', 'worker_plan_path', 'worker_plan_sha256'}, 'E_GATE_LINE_154')
    for key in ('ticket', 'worker_plan'):
        require(plan['source_pins'][auth[key + '_path']] == auth[key + '_sha256'], 'E_GATE_LINE_155')
    ticket = json.loads(bounded(auth['ticket_path'], auth['ticket_sha256'])[0])
    worker = json.loads(bounded(auth['worker_plan_path'], auth['worker_plan_sha256'])[0])
    validate_binding(plan, ticket, worker, auth)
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
    require(ident(args.plan) == plan_stat, 'E_GATE_LINE_170')
    if args.preflight_only:
        print(json.dumps({'status': 'PASS_METADATA_ONLY_PREFLIGHT', 'source_pin_count': len(pins), 'model_or_test_started': False, 'corpus_reads': 0}))
        return 0
    out.mkdir(mode=448)
    (out / 'tmp').mkdir(mode=448)
    log = out / 'worker.log'
    child = None
    known = {}
    own = observer.proc_record(os.getpid())
    peak = samples = 0
    timed_out = over = False
    status = {'schema_version': 1, 'status': 'RUNNING', 'scope': plan['scope'], 'started_at': datetime.now(timezone.utc).isoformat(), 'plan_sha256': plan_sha, 'source_pins_before': before, 'memory_admission': admission, 'phase_census_ready': True, 'child_started': False, 'gpu_allowed': False, 'corpus_reads_allowed': plan['corpus_reads_allowed'], 'command': command, 'cwd': str(cwd), 'limits': {'parent_soft_AS_bytes': 128 << 20, 'parent_hard_AS_and_child_AS_bytes': 512 << 20, 'aggregate_parent_descendant_sampled_RSS_bytes': rss_cap, 'wall_seconds': timeout, 'raw_headroom_bytes': 17 << 30, 'effective_headroom_bytes': 32 << 30, 'log_bytes': 2 << 20, 'each_child_output_file_bytes': 8 << 20}}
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
            set_bounded_limit(resource.RLIMIT_FSIZE, 8 << 20, 8 << 20)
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
        passed = status.get('child_returncode') == 0 and status.get('passed', 0) >= plan['minimum_passed'] and status['pins_stable'] and status['no_descendants'] and (cleanup.get('termination_complete') is True) and (not cleanup.get('members_before')) and (not any((k in status for k in ['exception_type', 'log_error_type', 'postflight_error_type', 'output_audit_error_type']))) and (status.get('child_nice', 0) >= 15) and (not timed_out) and (not over)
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
