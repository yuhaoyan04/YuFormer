#!/usr/bin/env python3
"""Propose conservative review fences over a frozen lexical graph, never release."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import signal

ROOT = Path(__file__).resolve().parents[1]
MAX_ROWS = 2000000
MAX_EDGES = 10000000
MAX_LINE = 8 << 20
REASONS = {'HOT_BUCKET_MEMBER_REVIEW', 'HOT_BUCKET_REVIEW',
    'CANDIDATE_BUDGET_REVIEW', 'BODY_BYTE_BUDGET_REVIEW', 'TOO_SHORT_FOR_SHINGLES_REVIEW'}
EDGE_DECISION = 'REVIEW_LEXICAL_SIMILARITY_NOT_SEMANTIC_EQUIVALENCE'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def identity(value):
    if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
        raise ValueError('invalid sample SHA256')
    return value


def stamp(path):
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def safe_file(base, relative):
    p = Path(relative)
    if (p.is_absolute() or '..' in p.parts or not p.parts
            or not (base/p).resolve().is_relative_to(base.resolve())
            or any((base/Path(*p.parts[:i])).is_symlink() for i in range(1, len(p.parts)+1))):
        raise ValueError('unsafe artifact path')
    return base/p


def integer(value):
    if type(value) is not int or value < 0:
        raise ValueError('invalid nonnegative count')
    return value


def rss_guard():
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith('VmRSS:') and int(line.split()[1]) > 3*1024**2:
            raise MemoryError('component reviewer exceeds3GiB RSS')


def records(path, expected, max_rows=MAX_ROWS):
    """Verify each consumed file after its final row before trusting outputs."""
    before, h, n, size = stamp(path), hashlib.sha256(), 0, 0
    if before[2] != integer(expected['bytes']):
        raise ValueError('artifact byte count changed')
    with path.open('rb') as f:
        while raw := f.readline(MAX_LINE+1):
            if len(raw) > MAX_LINE:
                raise ValueError('JSONL line exceeds8MiB')
            n += 1
            if n > max_rows:
                raise MemoryError('artifact row budget exceeded')
            h.update(raw)
            size += len(raw)
            yield json.loads(raw)
            if n % 10000 == 0:
                rss_guard()
    if (size != expected['bytes'] or h.hexdigest() != expected['sha256'] or stamp(path) != before
            or ('rows' in expected and n != integer(expected['rows']))):
        raise ValueError('artifact SHA/stat/row count changed')


class Components:
    def __init__(self, max_nodes=MAX_ROWS):
        self.parent, self.sizes, self.unresolved = {}, {}, defaultdict(set)
        self.max_nodes = max_nodes

    def add(self, value):
        identity(value)
        if value not in self.parent:
            if len(self.parent) >= self.max_nodes:
                raise MemoryError('component node budget exceeded')
            self.parent[value], self.sizes[value] = value, 1

    def find(self, value):
        p = self.parent
        while p[value] != value:
            p[value] = p[p[value]]
            value = p[value]
        return value

    def union(self, left, right):
        if left == right:
            raise ValueError('self edge is not a near relation')
        self.add(left)
        self.add(right)
        a, b = self.find(left), self.find(right)
        if a == b:
            return
        if self.sizes[a] < self.sizes[b]:
            a, b = b, a
        self.parent[b] = a
        self.sizes[a] += self.sizes.pop(b)

    def mark_unresolved(self, value, reason):
        if reason not in REASONS:
            raise ValueError('unknown unresolved reason')
        self.add(value)
        if reason in self.unresolved[value]:
            raise ValueError('duplicate unresolved member/reason')
        self.unresolved[value].add(reason)

    def summarize(self, catalog):
        if set(catalog) != set(self.parent):
            raise ValueError('graph references missing or duplicate selected IDs')
        groups = defaultdict(list)
        for value in sorted(self.parent):
            groups[self.find(value)].append(value)
        output = []
        for members in groups.values():
            splits = sorted({catalog[v]['split'] for v in members})
            branches = sorted({catalog[v]['branch'] for v in members})
            unresolved = sorted({r for v in members for r in self.unresolved.get(v, ())})
            reasons = (['LEXICAL_COMPONENT_REVIEW'] if len(members) > 1 else [])
            if len(splits) > 1:
                reasons.append('CROSS_SPLIT_FENCE_REVIEW')
            if len(branches) > 1:
                reasons.append('SFT_RL_FENCE_REVIEW')
            if unresolved:
                reasons.append('RETRIEVAL_UNRESOLVED_REVIEW')
            key = hashlib.sha256(('yuformer-near-component-v1\n'+'\n'.join(members)+'\n').encode()).hexdigest()
            output.append({'component_id': key, 'members': members, 'rows': len(members),
                'splits': splits, 'branches': branches, 'reasons': reasons,
                'unresolved_reasons': unresolved, 'decision': 'REVIEW_ONLY_NO_AUTOMATIC_DROP_OR_RELEASE'})
        return sorted(output, key=lambda x: x['component_id'])


def atomic(path, value):
    tmp = path.with_suffix('.tmp')
    with tmp.open('x') as f:
        f.write(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2)+'\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def review(corpus, audit_path, graph, out, extra_pins=None, admission=None):
    if out.exists():
        raise ValueError('immutable component review attempt exists')
    parent_path, graph_path = corpus/'curation_status.json', graph/'near_review_status.json'
    pins = {str(p.resolve()): sha(p) for p in (parent_path, audit_path, graph_path, Path(__file__))}
    pins.update(extra_pins or {})
    parent, audit, near = [json.loads(p.read_text()) for p in (parent_path, audit_path, graph_path)]
    if (parent['status'] != 'CURATED_CANDIDATE_POOL_NOT_TRAINING_RELEASE'
            or audit['status'] != 'PASS_CANDIDATE_CONTRACT_AUDIT_NOT_TRAINING_RELEASE'
            or near['status'] != 'LEXICAL_REVIEW_GRAPH_COMPUTED_NOT_TRAINING_RELEASE'
            or audit['curation_status_sha256'] != pins[str(parent_path.resolve())]
            or near['corpus_status_sha256'] != pins[str(parent_path.resolve())]
            or audit['tokenizer_sha256'] != parent['tokenizer_sha256']):
        raise ValueError('requires complete identity-matching corpus, audit and lexical graph')
    for path, value in near['source_pins'].items():
        if path in pins and pins[path] != value:
            raise ValueError('conflicting source/input pin')
        pins[path] = value
    expected = sum(integer(v['rows']) for v in parent['outputs'].values())
    if not 0 < expected <= MAX_ROWS or expected != near['counts']['records'] or expected != audit['counts']['rows']:
        raise ValueError('parent/audit/graph row count mismatch or budget exceeded')
    def unchanged():
        if any(sha(Path(p)) != value for p, value in pins.items()):
            raise ValueError('component reviewer source/input identity changed')
    unchanged()
    out.mkdir(parents=True)
    state = {'status': 'BUILDING_COMPONENT_REVIEW_NOT_RELEASED',
        'started_at': datetime.now(timezone.utc).isoformat(), 'source_and_input_pins': pins,
        'memory_admission': admission,
        'scope': 'Conservative connected-component review fences over retrieved lexical edges and unresolved members. '
            'All component members require review, including transitive train/heldout and SFT/RL links. '
            'No semantic equivalence, exhaustive recall, automatic removal, changed split, eligible training complement or release.'}
    counts = Counter(rows_scanned=0, review_edges=0, cross_split_edges=0,
                     cross_branch_edges=0, components=0, review_member_rows=0,
                     unresolved_reason_rows=0)
    cohort, quarantined = Counter(), Counter()
    def publish():
        state.update(updated_at=datetime.now(timezone.utc).isoformat(), counts=dict(counts))
        atomic(out/'component_review_status.json', state)
    publish()
    try:
        components, cross_flags = Components(), {}
        edge_path = safe_file(graph, 'near_edges.review-only.jsonl')
        edge_expected = {**near['outputs'][edge_path.name], 'rows': near['counts'].get('review_edges', 0)}
        for edge in records(edge_path, edge_expected, MAX_EDGES):
            score = edge['jaccard']
            if (edge['decision'] != EDGE_DECISION or type(score) not in (float, int)
                    or not math.isfinite(score) or not near['config']['threshold'] <= score <= 1
                    or type(edge['cross_split']) is not bool or type(edge['cross_branch']) is not bool):
                raise ValueError('invalid lexical review edge')
            components.union(edge['left'], edge['right'])
            cross_flags[tuple(sorted((edge['left'], edge['right'])))] = (edge['cross_split'], edge['cross_branch'])
            counts['review_edges'] += 1
        if len(cross_flags) != counts['review_edges']:
            raise ValueError('duplicate lexical edge')
        unresolved_path = safe_file(graph, 'unresolved.review-only.jsonl')
        unresolved_expected = {**near['outputs'][unresolved_path.name], 'rows': near['unresolved_reason_rows']}
        for row in records(unresolved_path, unresolved_expected, 5*MAX_ROWS):
            components.mark_unresolved(row['sample_id'], row['reason'])
            counts['unresolved_reason_rows'] += 1
        catalog, shard_stamps = {}, {}
        for relative, entry in sorted(parent['outputs'].items()):
            path = safe_file(corpus, relative)
            parts = Path(relative).parts
            if (len(parts) != 5 or parts[0] not in ('sft', 'rl')
                    or parts[2] not in ('train', 'validation', 'test')):
                raise ValueError('invalid selected cohort path')
            branch, stage, split, source = parts[:4]
            shard_stamps[path] = stamp(path)
            for row in records(path, entry):
                value = identity(row['sample_id'])
                m = row['metadata']
                if (row['schema_version'] != 'yuformer-posttrain-v2' or row['split'] != split
                        or m['source_id'] != source or m['selected_curriculum'] != stage
                        or m['quality']['decision'] != 'candidate'
                        or (m['use'].startswith('rl_')) != (branch == 'rl')):
                    raise ValueError('selected record/cohort identity mismatch')
                key = '/'.join(parts[:4])
                cohort[key] += 1
                counts['rows_scanned'] += 1
                if counts['rows_scanned'] > MAX_ROWS:
                    raise MemoryError('whole corpus row budget exceeded')
                if value in components.parent:
                    if value in catalog:
                        raise ValueError('duplicate selected graph member ID')
                    catalog[value] = dict(branch=branch, stage=stage, split=split, source=source, cohort=key)
                if counts['rows_scanned'] % 10000 == 0:
                    unchanged()
                    publish()
        split_counts = Counter()
        for key, n in cohort.items():
            branch, stage, split, source = key.split('/')
            split_counts[f'{branch}.{split}'] += n
        for branch in ('sft', 'rl'):
            for split in ('train', 'validation', 'test'):
                if (split_counts[f'{branch}.{split}'] != parent['counts'].get(f'selected_{branch}_{split}', 0)
                        or split_counts[f'{branch}.{split}'] != audit['counts'].get(f'{branch}.{split}', 0)):
                    raise ValueError('selected branch/split aggregate mismatch')
        if counts['rows_scanned'] != expected or set(catalog) != set(components.parent):
            raise ValueError('missing graph member or wrong whole corpus count')
        for (left, right), flags in cross_flags.items():
            actual = (catalog[left]['split'] != catalog[right]['split'], catalog[left]['branch'] != catalog[right]['branch'])
            if flags != actual:
                raise ValueError('lexical cross flags disagree with selected provenance')
            counts['cross_split_edges'] += int(actual[0])
            counts['cross_branch_edges'] += int(actual[1])
        if any(counts[key] != near['counts'].get(key, 0) for key in ('review_edges', 'cross_split_edges', 'cross_branch_edges')):
            raise ValueError('graph aggregate mismatch')
        groups = components.summarize(catalog)
        names = ('components.review-only.jsonl', 'component_members.review-only.jsonl')
        with (out/names[0]).open('x') as summaries, (out/names[1]).open('x') as members:
            for group in groups:
                summaries.write(json.dumps({k: v for k, v in group.items() if k != 'members'}, sort_keys=True)+'\n')
                counts['components'] += 1
                for reason in group['reasons']:
                    counts['components.'+reason] += 1
                for value in group['members']:
                    members.write(json.dumps({'sample_id': value, 'component_id': group['component_id'],
                        **catalog[value], 'reasons': group['reasons'],
                        'unresolved_reasons': sorted(components.unresolved.get(value, ())),
                        'decision': 'REVIEW_ONLY_NO_AUTOMATIC_DROP_OR_RELEASE'}, sort_keys=True)+'\n')
                    quarantined[catalog[value]['cohort']] += 1
                    counts['review_member_rows'] += 1
            for f in (summaries, members):
                f.flush()
                os.fsync(f.fileno())
        unchanged()
        if any(stamp(path) != before for path, before in shard_stamps.items()):
            raise ValueError('previously scanned corpus shard changed')
        state.update(status='COMPONENT_REVIEW_FENCES_COMPUTED_NOT_TRAINING_RELEASE',
            outputs={name: {'bytes': (out/name).stat().st_size, 'sha256': sha(out/name)} for name in names},
            selected_cohort_rows=dict(cohort), review_cohort_rows=dict(quarantined),
            unflagged_cohort_rows_not_training_release={key: n-quarantined[key] for key, n in cohort.items()},
            remaining_gates=['human/semantic/content review and budget-limited retrieval followup',
                'new candidate materialization, whole split/quality/mixture re-audit and final pack',
                'full pretrain chain completion and actual full-size GPU SFT/RL qualification'])
        publish()
    except BaseException as exc:
        state.update(status='FAIL_COMPONENT_REVIEW_NO_RELEASE', error_type=type(exc).__name__)
        publish()
        raise
    return state


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('corpus', 'audit', 'graph', 'out', 'memory-config'):
        p.add_argument('--'+name, required=True, type=Path)
    args = p.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    if os.getpriority(os.PRIO_PROCESS, 0) < 15:
        os.nice(15-os.getpriority(os.PRIO_PROCESS, 0))
    policy_path = ROOT/'sft/scripts/orchestrate_posttrain_cpu_pipeline.py'
    spec = importlib.util.spec_from_file_location('component_memory_policy', policy_path)
    policy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(policy)
    admission = policy.headroom(json.loads(args.memory_config.read_text()))
    if not admission['admitted']:
        raise RuntimeError('original CPU memory guard rejected component review')
    signal.signal(signal.SIGTERM, lambda signum, frame: (_ for _ in ()).throw(KeyboardInterrupt()))
    pins = {str(path.resolve()): sha(path) for path in (policy_path, args.memory_config)}
    result = review(args.corpus, args.audit, args.graph, args.out, pins, admission)
    print(json.dumps({'status': result['status'], 'counts': result['counts']}), flush=True)


if __name__ == '__main__':
    main()
