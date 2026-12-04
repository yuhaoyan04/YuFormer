#!/usr/bin/env python3
"""Bounded lexical candidate graph, not semantic dedup or training admission."""
import argparse
from collections import Counter, OrderedDict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import sys
import unicodedata

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'sft/src'))
from yuformer_sft.question_reservation import task_body

PRIME = 4294967291


@dataclass(frozen=True)
class Config:
    shingle_size: int = 5
    permutations: int = 32
    bands: int = 8
    threshold: float = .85
    seed: int = 20261204
    max_body_bytes: int = 65536
    max_bucket: int = 128
    max_candidates: int = 512
    max_records: int = 2000000
    cache_bytes: int = 64 << 20

    def __post_init__(self):
        integers = [self.shingle_size, self.permutations, self.bands, self.max_body_bytes,
            self.max_bucket, self.max_candidates, self.max_records, self.cache_bytes]
        if (any(type(v) is not int or v < 1 for v in integers) or type(self.seed) is not int or self.seed < 0
                or self.permutations % self.bands or type(self.threshold) not in (float, int)
                or not math.isfinite(self.threshold) or not 0 < self.threshold <= 1
                or self.permutations > 256 or self.max_body_bytes > 1 << 20 or self.max_records > 2000000
                or self.max_bucket > 4096 or self.max_candidates > 16384 or self.cache_bytes > 256 << 20):
            raise ValueError('invalid or unbounded near-review geometry')


def normalize(text):
    if not isinstance(text, str):
        raise ValueError('nontext task body')
    # Preserve case and all digits/operators: similarity must not rewrite math.
    return ''.join(unicodedata.normalize('NFKC', text).split())


def shingles(body, size):
    return {body[i:i+size] for i in range(len(body)-size+1)}


def jaccard(a, b):
    if not a or not b:
        raise ValueError('empty shingle sets are unresolved, not identical')
    overlap = len(a & b)
    return overlap/(len(a)+len(b)-overlap)


class NearIndex:
    def __init__(self, path, config):
        self.config = config
        if Path(path).exists():
            raise ValueError('immutable near-index attempt exists')
        self.db = sqlite3.connect(path)
        self.db.executescript('''PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL; PRAGMA cache_size=-65536;
            CREATE TABLE nodes(node INTEGER PRIMARY KEY,sample_id TEXT UNIQUE,body TEXT,split TEXT,branch TEXT);
            CREATE TABLE buckets(band INTEGER,signature BLOB,node INTEGER,PRIMARY KEY(band,signature,node)) WITHOUT ROWID;
            CREATE TABLE hot(band INTEGER,signature BLOB,PRIMARY KEY(band,signature)) WITHOUT ROWID;
            CREATE TABLE unresolved(node INTEGER PRIMARY KEY,reason TEXT);
        ''')
        rng = np.random.Generator(np.random.PCG64(config.seed))
        self.a = rng.integers(1, PRIME, size=config.permutations, dtype=np.uint64)
        self.b = rng.integers(0, PRIME, size=config.permutations, dtype=np.uint64)
        self.cache = OrderedDict()
        self.cache_bytes = 0
        self.counts = Counter()

    def signature(self, grams):
        if not grams:
            raise ValueError('empty task shingles')
        # Arithmetic stays below2**64, so multiplication is exact before mod p.
        # Pairwise affine permutations approximate minwise hashing; ideal-LSH
        # collision probabilities are not guarantees for this implementation.
        minimum = np.full(self.config.permutations, PRIME, dtype=np.uint64)
        values = []
        def consume():
            hashes = np.asarray(values, dtype=np.uint64)
            permuted = (self.a[:, None]*hashes[None, :]+self.b[:, None]) % PRIME
            np.minimum(minimum, permuted.min(axis=1), out=minimum)
        for gram in sorted(grams):
            values.append(int.from_bytes(hashlib.blake2b(gram.encode(), digest_size=8,
                person=b'yf-near-shingle').digest(), 'little') % PRIME)
            if len(values) == 4096:
                consume(); values.clear()
        if values:
            consume()
        return minimum.astype('<u4')

    def _cached(self, node, body=None):
        if node in self.cache:
            entry = self.cache.pop(node)
            self.cache[node] = entry
            return entry[0]
        if body is None:
            body = self.db.execute('SELECT body FROM nodes WHERE node=?', (node,)).fetchone()[0]
        grams = shingles(body, self.config.shingle_size)
        size = sys.getsizeof(grams)+sum(sys.getsizeof(v) for v in grams)
        if size <= self.config.cache_bytes:
            while self.cache and self.cache_bytes+size > self.config.cache_bytes:
                _, (_, previous) = self.cache.popitem(last=False)
                self.cache_bytes -= previous
            self.cache[node] = (grams, size)
            self.cache_bytes += size
        return grams

    def add(self, sample_id, body, split, branch):
        c = self.config
        if (not isinstance(sample_id, str) or len(sample_id) != 64
                or any(v not in '0123456789abcdef' for v in sample_id)
                or split not in ('train', 'validation', 'test') or branch not in ('sft', 'rl')):
            raise ValueError('invalid sample identity/split/branch')
        if self.counts['records'] >= c.max_records:
            raise MemoryError('near-review record budget exceeded')
        if not isinstance(body, str):
            raise ValueError('nontext task body')
        over_budget = len(body.encode()) > c.max_body_bytes
        normalized = normalize(body) if not over_budget else ''
        over_budget = over_budget or len(normalized.encode()) > c.max_body_bytes
        if over_budget:
            normalized = ''
        row = self.db.execute('INSERT INTO nodes(sample_id,body,split,branch) VALUES(?,?,?,?)',
            (sample_id, normalized, split, branch))
        node = row.lastrowid
        self.counts['records'] += 1
        if over_budget or len(normalized) < c.shingle_size:
            reason = 'BODY_BYTE_BUDGET_REVIEW' if over_budget else 'TOO_SHORT_FOR_SHINGLES_REVIEW'
            self.db.execute('INSERT INTO unresolved VALUES(?,?)', (node, reason))
            self.counts[reason] += 1
            return [], reason
        grams = self._cached(node, normalized)
        signature = self.signature(grams)
        width = c.permutations//c.bands
        bands = [signature[i*width:(i+1)*width].tobytes() for i in range(c.bands)]
        candidates, hot = set(), False
        for band, key in enumerate(bands):
            rows = self.db.execute('SELECT node FROM buckets WHERE band=? AND signature=? ORDER BY node LIMIT ?',
                (band, key, c.max_bucket+1)).fetchall()
            if len(rows) > c.max_bucket:
                hot = True
                self.db.execute('INSERT OR IGNORE INTO hot VALUES(?,?)', (band, key))
            else:
                candidates.update(v[0] for v in rows)
        reason = 'HOT_BUCKET_REVIEW' if hot else ('CANDIDATE_BUDGET_REVIEW' if len(candidates) > c.max_candidates else None)
        edges = []
        if reason:
            self.db.execute('INSERT INTO unresolved VALUES(?,?)', (node, reason))
            self.counts[reason] += 1
        else:
            for other in sorted(candidates):
                self.counts['candidate_pairs_checked'] += 1
                score = jaccard(grams, self._cached(other))
                if score < c.threshold:
                    continue
                identity, other_split, other_branch = self.db.execute(
                    'SELECT sample_id,split,branch FROM nodes WHERE node=?', (other,)).fetchone()
                edge = {'left': identity, 'right': sample_id, 'jaccard': score,
                    'cross_split': split != other_split, 'cross_branch': branch != other_branch,
                    'decision': 'REVIEW_LEXICAL_SIMILARITY_NOT_SEMANTIC_EQUIVALENCE'}
                self.counts['review_edges'] += 1
                self.counts['cross_split_edges'] += int(edge['cross_split'])
                self.counts['cross_branch_edges'] += int(edge['cross_branch'])
                edges.append(edge)
        self.db.executemany('INSERT INTO buckets VALUES(?,?,?)', [(i, key, node) for i, key in enumerate(bands)])
        return edges, reason

    def unresolved_members(self):
        # Include earlier members of a bucket that only became hot later.
        return self.db.execute('''SELECT DISTINCT n.sample_id,'HOT_BUCKET_MEMBER_REVIEW' FROM nodes n
            JOIN buckets b ON n.node=b.node JOIN hot h ON b.band=h.band AND b.signature=h.signature
            UNION SELECT n.sample_id,u.reason FROM nodes n JOIN unresolved u ON n.node=u.node
            ORDER BY 1,2''')

    def close(self):
        self.db.commit()
        self.db.execute('PRAGMA wal_checkpoint(TRUNCATE)')
        self.db.close()


def sha(path):
    value = hashlib.sha256()
    with path.open('rb') as handle:
        while piece := handle.read(1 << 20):
            value.update(piece)
    return value.hexdigest()


def atomic(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2)+'\n')
    os.replace(temporary, path)


def main(args):
    if args.out.exists() or args.scratch.exists():
        raise ValueError('immutable near-review output/scratch already exists')
    c = Config(**json.loads(args.config.read_text()))
    parent_path = args.corpus/'curation_status.json'
    parent = json.loads(parent_path.read_text())
    if parent['status'] != 'CURATED_CANDIDATE_POOL_NOT_TRAINING_RELEASE':
        raise ValueError('selected pool must be complete')
    expected_rows = sum(v['rows'] for v in parent['outputs'].values())
    if not 0 < expected_rows <= c.max_records:
        raise ValueError('selected pool empty or exceeds explicit record budget')
    args.out.mkdir(parents=True)
    args.scratch.mkdir(parents=True)
    index_path = args.scratch/'lexical_index.sqlite'
    index = NearIndex(index_path, c)
    dependencies = [Path(__file__), args.config, *sorted((ROOT/'sft/src').rglob('*.py'))]
    pins = {str(p.resolve()): sha(p) for p in dependencies}
    parent_sha = sha(parent_path)
    status = {'status': 'INDEXING_LEXICAL_NEAR_CANDIDATES_NOT_TRAINING_RELEASE',
        'started_at': datetime.now(timezone.utc).isoformat(), 'config': asdict(c), 'source_pins': pins,
        'corpus_status_sha256': parent_sha, 'normalization': 'NFKC/remove-whitespace/preserve-case-digits-operators',
        'input_order': 'sorted cohort file names and their frozen row order; retrieval budgets are order-dependent',
        'scope': 'First-task prompt char-shingle lexical retrieval and exact Jaccard verification only. No semantic equivalence, exhaustive recall, answer quality, cluster resolution, automatic removal or training admission.'}
    def progress():
        atomic(args.out/'near_review_status.json', {**status, 'updated_at': datetime.now(timezone.utc).isoformat(), 'counts': dict(index.counts)})
    progress()
    try:
        with (args.out/'near_edges.review-only.jsonl').open('x') as edges:
            for relative, entry in sorted(parent['outputs'].items()):
                path = args.corpus/relative
                if path.is_symlink() or not path.resolve().is_relative_to(args.corpus.resolve()):
                    raise ValueError('unsafe corpus artifact')
                before = path.stat()
                digest, rows = hashlib.sha256(), 0
                with path.open('rb') as handle:
                    for line in handle:
                        digest.update(line)
                        record = json.loads(line)
                        if (record['schema_version'] != 'yuformer-posttrain-v2'
                                or record['metadata']['quality']['decision'] != 'candidate'):
                            raise ValueError('only selected V2 candidates may enter this review graph')
                        rows += 1
                        branch = 'rl' if record['metadata']['use'].startswith('rl_') else 'sft'
                        found, _ = index.add(record['sample_id'], task_body(record), record['split'], branch)
                        for edge in found:
                            edges.write(json.dumps(edge, sort_keys=True)+'\n')
                        if index.counts['records'] % 1000 == 0:
                            index.db.commit(); edges.flush(); progress()
                            if any(sha(Path(p)) != v for p, v in pins.items()):
                                raise ValueError('near-review implementation/config changed')
                            for line_status in Path('/proc/self/status').read_text().splitlines():
                                if line_status.startswith('VmRSS:') and int(line_status.split()[1]) > 5*1024**2:
                                    raise MemoryError('near-review worker exceeds5GiB RSS')
                after = path.stat()
                if (rows != entry['rows'] or digest.hexdigest() != entry['sha256'] or after.st_size != entry['bytes']
                        or (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns)):
                    raise ValueError('selected corpus file changed')
            edges.flush(); os.fsync(edges.fileno())
        with (args.out/'unresolved.review-only.jsonl').open('x') as unresolved:
            n = 0
            for identity, reason in index.unresolved_members():
                unresolved.write(json.dumps({'sample_id': identity, 'reason': reason}, sort_keys=True)+'\n')
                n += 1
            unresolved.flush(); os.fsync(unresolved.fileno())
        if sha(parent_path) != parent_sha or any(sha(Path(p)) != v for p, v in pins.items()):
            raise ValueError('source/input identity changed before near-review completion')
        if index.counts['records'] != sum(v['rows'] for v in parent['outputs'].values()):
            raise ValueError('near-review total row count mismatch')
        index.close()
        status.update(status='LEXICAL_REVIEW_GRAPH_COMPUTED_NOT_TRAINING_RELEASE',
            unresolved_reason_rows=n, scratch_index_sha256=sha(index_path), numpy_version=np.__version__,
            sqlite_version=sqlite3.sqlite_version,
            outputs={name: {'bytes': (args.out/name).stat().st_size, 'sha256': sha(args.out/name)}
                for name in ['near_edges.review-only.jsonl', 'unresolved.review-only.jsonl']},
            remaining_gates=['semantic/context judgment and near-component split fencing',
                'budget-limited retrieval followup; no exhaustive or paraphrase recall certificate',
                'final mixture and actual GPU qualification'])
        progress()
    except BaseException as exc:
        status.update(status='FAIL_LEXICAL_NEAR_REVIEW_NO_RELEASE', error_type=type(exc).__name__)
        progress()
        try:
            index.db.close()
        except sqlite3.ProgrammingError:
            pass
        raise
    print(json.dumps({'status': status['status'], 'counts': dict(index.counts)}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--scratch', type=Path, required=True)
    main(parser.parse_args())
