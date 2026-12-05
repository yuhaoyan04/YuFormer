#!/usr/bin/env python3
"""Read-only, record-conditioned supervision accounting; never issues release."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import signal
import sys

ROOT = Path(__file__).resolve().parents[1]
MAX_LINE = 8 << 20
MAX_ROWS = 2000000
MAX_GROUPS = 20000
CJK = re.compile('[\u4e00-\u9fff]')
DIMENSIONS = ('branch', 'stage', 'split', 'source', 'task', 'metadata_language',
    'explicit_reasoning_field', 'assistant_cjk_character_band', 'license_cohort')


def sha(path):
    value = hashlib.sha256()
    with path.open('rb') as handle:
        while block := handle.read(1 << 20):
            value.update(block)
    return value.hexdigest()


def stamp(path):
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def atomic(path, value):
    temporary = path.with_suffix('.tmp')
    with temporary.open('x') as handle:
        handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2)+'\n')
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def nonnegative(value):
    if type(value) is not int or value < 0:
        raise ValueError('invalid integer token/count metadata')
    return value


def label(value):
    if not isinstance(value, str) or not value or len(value.encode()) > 256:
        raise ValueError('invalid or oversized cohort label')
    return value


def record_metrics(record, relative):
    parts = Path(relative).parts
    if len(parts) < 5:
        raise ValueError('invalid cohort path geometry')
    branch, stage, split, source = parts[:4]
    m = record['metadata']
    if (branch not in ('sft', 'rl') or split not in ('train', 'validation', 'test')
            or record['schema_version'] != 'yuformer-posttrain-v2'
            or record['split'] != split or m['selected_curriculum'] != stage
            or m['source_id'] != source or m['quality']['decision'] != 'candidate'
            or m.get('canonical_task_reference_only')
            or (m['use'].startswith('rl_')) != (branch == 'rl')):
        raise ValueError('selected record/cohort identity mismatch')
    tokens = nonnegative(m['token_count'])
    targets = nonnegative(m['assistant_target_tokens'])
    if tokens == 0 or (branch == 'rl' and targets != 0) or (branch == 'sft' and not 0 < targets < tokens):
        raise ValueError('invalid prompt/serialized/assistant target accounting')
    chars, cjk, reasoning_chars, explicit = 0, 0, 0, False
    for message in record['messages']:
        if message['role'] != 'assistant':
            continue
        for key in ('content', 'reasoning_content'):
            value = message.get(key) or ''
            if not isinstance(value, str):
                raise ValueError('assistant text must be a string')
            chars += len(value)
            cjk += len(CJK.findall(value))
            if key == 'reasoning_content' and value:
                explicit = True
                reasoning_chars += len(value)
    band = ('NO_ASSISTANT_TEXT' if not chars else
        'CJK_BASIC_GE_20_PERCENT' if 5*cjk >= chars else
        'CJK_BASIC_GE_2_LT_20_PERCENT' if 50*cjk >= chars else 'CJK_BASIC_LT_2_PERCENT')
    key = (branch, stage, split, source, label(m['task']), label(m['language']), explicit,
        band, label(m['curation']['license_cohort']))
    for value in (stage, source):
        label(value)
        if '/' in value:
            raise ValueError('unsafe source/stage identity')
    return key, Counter(rows=1, serialized_or_prompt_tokens=tokens, assistant_target_tokens=targets,
        assistant_text_characters=chars, assistant_basic_cjk_characters=cjk,
        explicit_reasoning_characters=reasoning_chars)


def profile(corpus, audit_path, out, extra_pins=None, admission=None):
    if out.exists():
        raise ValueError('immutable supervision profile attempt exists')
    parent_path = corpus/'curation_status.json'
    pins = {str(p.resolve()): sha(p) for p in [parent_path, audit_path, Path(__file__)]}
    pins.update(extra_pins or {})
    parent = json.loads(parent_path.read_text())
    audit = json.loads(audit_path.read_text())
    if (parent['status'] != 'CURATED_CANDIDATE_POOL_NOT_TRAINING_RELEASE'
            or audit['status'] != 'PASS_CANDIDATE_CONTRACT_AUDIT_NOT_TRAINING_RELEASE'
            or audit['curation_status_sha256'] != pins[str(parent_path.resolve())]
            or audit['tokenizer_sha256'] != parent['tokenizer_sha256']):
        raise ValueError('requires complete pool and identity-matching independent contract audit')
    expected = sum(nonnegative(v['rows']) for v in parent['outputs'].values())
    if not 0 < expected <= MAX_ROWS:
        raise ValueError('empty or over-budget selected corpus')
    out.mkdir(parents=True)
    state = {'status': 'PROFILING_RECORD_CONDITIONED_SUPERVISION_NOT_RELEASED',
        'started_at': datetime.now(timezone.utc).isoformat(), 'source_and_input_pins': pins,
        'tokenizer_sha256': parent['tokenizer_sha256'], 'memory_admission': admission,
        'python_version': sys.version, 'python_executable': sys.executable,
        'scope': 'Exact sums of audited record token metadata, conditioned on record labels. '
            'No new tokenization, reasoning correctness, precise Chinese-token or reasoning-token attribution, '
            'semantic release, frozen sampling recipe, or GPU qualification.',
        'character_scope': 'Unicode code points from assistant content and reasoning_content only. '
            'Basic CJK U+4E00..U+9FFF, including whitespace in denominator; excludes tool_calls JSON, '
            'chat delimiters and extensions. Character bands are not language identification or token shares.',
        'mode_scope': 'Any nonempty assistant reasoning_content marks the entire record. '
            'All its assistant targets, including final content and control tokens, enter that cohort. '
            'Absent explicit field does not establish a direct/nonreasoning answer.'}
    groups = defaultdict(Counter)
    counts, tokens, targets = Counter(), Counter(), Counter()
    audit_tokens, audit_targets = Counter(), Counter()
    shard_stamps = {}
    rows_total = 0

    def publish():
        state.update(updated_at=datetime.now(timezone.utc).isoformat(), rows_scanned=rows_total)
        atomic(out/'supervision_profile_status.json', state)

    def unchanged():
        if any(sha(Path(p)) != v for p, v in pins.items()):
            raise ValueError('supervision profile source/input identity changed')

    publish()
    try:
        for relative, entry in sorted(parent['outputs'].items()):
            relative_path = Path(relative)
            path = corpus/relative
            if (relative_path.is_absolute() or '..' in relative_path.parts
                    or not path.resolve().is_relative_to(corpus.resolve())
                    or any((corpus/Path(*relative_path.parts[:i])).is_symlink()
                        for i in range(1, len(relative_path.parts)+1))):
                raise ValueError('unsafe selected shard path')
            before, digest, rows, size = stamp(path), hashlib.sha256(), 0, 0
            if before[2] != nonnegative(entry['bytes']):
                raise ValueError('selected shard byte count changed')
            with path.open('rb') as handle:
                while raw := handle.readline(MAX_LINE+1):
                    if len(raw) > MAX_LINE:
                        raise ValueError('selected record exceeds8MiB line budget')
                    digest.update(raw)
                    size += len(raw)
                    record = json.loads(raw)
                    key, metrics = record_metrics(record, relative)
                    if key not in groups and len(groups) >= MAX_GROUPS:
                        raise MemoryError('supervision cohort budget exceeded')
                    groups[key].update(metrics)
                    branch, stage, split, source = key[:4]
                    cohort = f'{branch}/{stage}/{split}/{source}'
                    counts[f'{branch}.{split}'] += 1
                    tokens[cohort] += metrics['serialized_or_prompt_tokens']
                    targets[cohort] += metrics['assistant_target_tokens']
                    audit_cohort = f'{branch}/{source}/{split}'
                    audit_tokens[audit_cohort] += metrics['serialized_or_prompt_tokens']
                    audit_targets[audit_cohort] += metrics['assistant_target_tokens']
                    rows += 1
                    rows_total += 1
                    if rows_total > MAX_ROWS:
                        raise MemoryError('supervision row budget exceeded')
                    if rows_total % 10000 == 0:
                        unchanged()
                        for line in Path('/proc/self/status').read_text().splitlines():
                            if line.startswith('VmRSS:') and int(line.split()[1]) > 1024**2:
                                raise MemoryError('supervision worker exceeds1GiB RSS')
                        publish()
            if (rows != entry['rows'] or size != entry['bytes'] or digest.hexdigest() != entry['sha256']
                    or stamp(path) != before):
                raise ValueError('selected shard identity/row count changed')
            shard_stamps[path] = before
        unchanged()
        if any(stamp(path) != before for path, before in shard_stamps.items()):
            raise ValueError('previously scanned selected shard changed')
        if (rows_total != expected or tokens != Counter(parent['serialized_tokens'])
                or targets != Counter(parent['assistant_targets'])
                or audit_tokens != Counter(audit['serialized_tokens'])
                or audit_targets != Counter(audit['assistant_targets'])
                or rows_total != audit['counts']['rows']
                or any(counts[f'{b}.{s}'] != parent['counts'].get(f'selected_{b}_{s}', 0)
                    or counts[f'{b}.{s}'] != audit['counts'].get(f'{b}.{s}', 0)
                    for b in ('sft', 'rl') for s in ('train', 'validation', 'test'))):
            raise ValueError('parent/audit aggregate token or row accounting mismatch')
        state.update(status='PROFILED_RECORD_CONDITIONED_SUPERVISION_NOT_TRAINING_RELEASE',
            dimensions=list(DIMENSIONS), groups=[dict(zip(DIMENSIONS, k), **v) for k, v in sorted(groups.items())],
            counts=dict(counts), serialized_tokens=dict(tokens), assistant_targets=dict(targets),
            remaining_gates=['exact token-language/mode attribution where required',
                'semantic/content/component-split review', 'freeze curriculum and short replay',
                'final pack re-encoding and actual full-size GPU gates'])
        publish()
    except BaseException as exc:
        state.update(status='FAIL_SUPERVISION_PROFILE_NO_RELEASE', error_type=type(exc).__name__)
        publish()
        raise
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('corpus', 'audit', 'out', 'memory-config'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    current = os.getpriority(os.PRIO_PROCESS, 0)
    if current < 15:
        os.nice(15-current)
    policy_path = ROOT/'sft/scripts/orchestrate_posttrain_cpu_pipeline.py'
    spec = importlib.util.spec_from_file_location('supervision_memory_policy', policy_path)
    policy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(policy)
    pins = {str(p.resolve()): sha(p) for p in [policy_path, args.memory_config]}
    admission = policy.headroom(json.loads(args.memory_config.read_text()))
    if not admission['admitted']:
        raise RuntimeError('original CPU memory admission guard rejected supervision scan')
    def stop(signum, frame):
        raise KeyboardInterrupt('supervision profile stopped')
    signal.signal(signal.SIGTERM, stop)
    result = profile(args.corpus, args.audit, args.out, pins, admission)
    print(json.dumps({'status': result['status'], 'rows_scanned': result['rows_scanned']}), flush=True)


if __name__ == '__main__':
    main()
