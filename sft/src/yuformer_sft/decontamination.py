"""Conservative benchmark overlap quarantine, never a contamination certificate."""
from collections import Counter, defaultdict
import csv
import io
import json
from pathlib import PurePosixPath
import unicodedata
import zipfile


def normalize(text):
    return ''.join(unicodedata.normalize('NFKC', text).casefold().split())


def benchmark_rows(source, path):
    if source == 'cmmlu_eval':
        with zipfile.ZipFile(path) as archive:
            members = archive.infolist()
            if sum(x.file_size for x in members) > 256 << 20:
                raise ValueError('benchmark zip exceeds uncompressed budget')
            for member in members:
                name = PurePosixPath(member.filename)
                if name.is_absolute() or '..' in name.parts:
                    raise ValueError('unsafe benchmark member name')
                if not member.filename.startswith(('test/', 'dev/')) or not member.filename.endswith('.csv'):
                    continue
                if member.file_size > 16 << 20:
                    raise ValueError('benchmark zip member exceeds budget')
                with archive.open(member) as handle:
                    for i, row in enumerate(csv.DictReader(io.TextIOWrapper(handle, encoding='utf-8-sig'))):
                        yield f'{member.filename}:{i}', row
    elif path.suffix == '.parquet':
        import pyarrow.parquet as pq
        offset = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=32, use_threads=False):
            for row in batch.to_pylist():
                yield str(offset), row
                offset += 1
    elif path.suffix == '.jsonl':
        with path.open() as handle:
            for i, line in enumerate(handle):
                if line.strip():
                    yield str(i), json.loads(line)
    else:
        raise ValueError('unsupported benchmark asset')


def question(source, row):
    field = {'gsm8k_eval':'question', 'math500_eval':'problem', 'humaneval_eval':'prompt',
             'ifeval_eval':'prompt', 'ceval_eval':'question', 'cmmlu_eval':'Question',
             'hellaswag_eval':'ctx', 'arc_eval':'question', 'apps_eval':'question', 'mbpp_eval':'text',
             'mmlu_eval':'question', 'mmlu_pro_eval':'question'}[source]
    value = row[field]
    if not isinstance(value, str) or not value.strip():
        raise ValueError('empty/nontext benchmark question')
    return value


class BenchmarkIndex:
    """Full normalized questions plus three-of-four separated anchor detection.

    Four 32-character anchors are not fuzzy semantic matching. They catch some
    edited/reformatted copies; all matches are quarantined for review. Short
    questions (<32 characters) only match an entire message. Scans are bounded;
    excessive repetitive matches are themselves quarantined, never called clean.
    """
    def __init__(self, references):
        import ahocorasick
        self.automaton = ahocorasick.Automaton()
        self.short = defaultdict(list)
        self.references = {}
        patterns = defaultdict(list)
        self.counts = Counter()
        for identity, source, text in references:
            norm = normalize(text)
            if identity in self.references:
                raise ValueError('duplicate benchmark identity')
            self.references[identity] = source
            self.counts[source] += 1
            if len(norm) < 32:
                self.short[norm].append(identity)
                continue
            patterns[norm].append((identity, -1))
            if len(norm) >= 160:
                for anchor, start in enumerate((0, (len(norm)-32)//3, 2*(len(norm)-32)//3, len(norm)-32)):
                    patterns[norm[start:start+32]].append((identity, anchor))
        for key, values in patterns.items():
            self.automaton.add_word(key, tuple(values))
        if patterns:
            self.automaton.make_automaton()
        self.has_patterns = bool(patterns)

    def scan(self, messages):
        full, partial = set(), defaultdict(set)
        matches = 0
        for message in messages:
            # Do not create matches by joining the end of one message to another.
            for field in ('content', 'reasoning_content'):
                value = message.get(field, '')
                if not isinstance(value, str):
                    raise ValueError('nontext content in benchmark scan')
                norm = normalize(value)
                full.update(self.short.get(norm, ()))
                if not self.has_patterns:
                    continue
                for _, values in self.automaton.iter(norm):
                    for identity, anchor in values:
                        matches += 1
                        if matches > 10000:
                            return {'status':'REVIEW_MATCH_BUDGET_EXCEEDED', 'references':sorted(full)[:32]}
                        if anchor == -1:
                            full.add(identity)
                        else:
                            partial[identity].add(anchor)
        near = {key for key, anchors in partial.items() if len(anchors) >= 3} - full
        return {'status': 'REVIEW_EXACT_BENCHMARK_OVERLAP' if full else
                ('REVIEW_MULTI_ANCHOR_BENCHMARK_OVERLAP' if near else 'NO_MATCH_UNDER_DECLARED_POLICY'),
                'references': sorted(full | near)[:32]}
