"""Consume a complete family review ledger without promoting any source record."""
from collections import Counter, OrderedDict
import importlib.util
import json
from pathlib import Path
import sqlite3

ROOT = Path(__file__).resolve().parents[1]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec);spec.loader.exec_module(value)
    return value


io = module('family_policy_io', ROOT/'tools/review_posttrain_components.py')
LEDGER_STATUS = 'COMPLETE_FAMILY_REVIEW_LEDGER_NOT_SELECTED_DATA_OR_TRAINING_RELEASE'
CANONICAL_STATUS = 'CANONICAL_RAW_SCIENCE_REFERENCE_INDEX_COMPUTED_NOT_TRAINING_RELEASE'


def immutable_database(contract):
    path = Path(contract['path'])
    if (not contract['writer_closed'] or any(p.is_symlink() for p in (path, *path.parents))
            or path.stat().st_size != contract['bytes'] or io.sha(path) != contract['sha256']
            or any(Path(str(path)+suffix).exists() for suffix in ('-wal', '-shm', '-journal'))):
        raise ValueError('policy input database is not closed and byte-bound')
    db = sqlite3.connect(path.resolve().as_uri()+'?mode=ro&immutable=1', uri=True)
    db.execute('PRAGMA cache_size=-32768')
    return db, path


class FamilyPolicy:
    def __init__(self, ledger, canonical, global_marker):
        self.db = self.raw = None;self.cache = OrderedDict();self.applied = Counter()
        self.pins = {};self.stamps = {}
        try:
            ledger, canonical, global_marker = Path(ledger).absolute(), Path(canonical).absolute(), Path(global_marker).absolute()
            marker = ledger/'family_review_status.json';value = json.loads(marker.read_text())
            controller = ledger.with_suffix('.controller.json');owner = json.loads(controller.read_text())
            self.ledger_sha256 = io.sha(marker)
            if (value['status'] != LEDGER_STATUS or value['final_data_release_issued'] is not False
                    or owner['status'] != 'PASS_COMPLETE_FAMILY_REVIEW_LEDGER_NOT_TRAINING_RELEASE'
                    or owner['result_sha256'] != self.ledger_sha256):
                raise ValueError('complete actual family policy terminal proof required')
            self.pins = {**value['source_and_input_pins'], str(marker): self.ledger_sha256, str(controller): io.sha(controller)}
            # Re-curate the original COMPLETE global pool. A selected V3 subset
            # omits pre-selection heldout and RL/benchmark family evidence.
            previous = [(Path(p), digest) for p, digest in self.pins.items()
                if Path(p).name == 'curation_status.json' and digest == value['parent_status_pins']['curated']]
            if len(previous) != 1 or io.sha(previous[0][0]) != previous[0][1]:
                raise ValueError('original complete curation parent is not bound')
            old = json.loads(previous[0][0].read_text());global_value = json.loads(global_marker.read_text())
            if (global_value['status'] != 'GLOBAL_STRUCTURAL_POOL_PREPARED_NOT_TRAINING_RELEASE'
                    or io.sha(global_marker) != old['global_pool_status_sha256']):
                raise ValueError('new curation must consume the original complete global pool')
            canonical_marker = canonical/'reference_index_status.json';source = json.loads(canonical_marker.read_text())
            if (source['status'] != CANONICAL_STATUS
                    or io.sha(canonical_marker) != value['parent_status_pins']['canonical']):
                raise ValueError('complete canonical raw reference index identity differs')
            self.raw_rows = source['counts']['raw_rows']
            if type(self.raw_rows) is not int or not 0 < self.raw_rows <= 2000000:
                raise ValueError('raw canonical reference row budget invalid')
            self.pins[str(global_marker)] = io.sha(global_marker)
            self.pins[str(canonical_marker)] = io.sha(canonical_marker)
            self.pins[str(Path(__file__).resolve())] = io.sha(Path(__file__).resolve())
            self.pins[str(ROOT/'tools/review_posttrain_components.py')] = io.sha(ROOT/'tools/review_posttrain_components.py')
            if any(io.sha(Path(p)) != digest for p, digest in self.pins.items()):
                raise ValueError('family policy parent/source changed')
            self.db, ledger_db = immutable_database(value['database'])
            self.raw, raw_db = immutable_database(source['database'])
            self.pins[str(ledger_db)] = value['database']['sha256']
            self.pins[str(raw_db)] = source['database']['sha256']
            self.stamps = {p: io.stamp(Path(p)) for p in self.pins}
            plan = [r[-1] for r in self.db.execute('EXPLAIN QUERY PLAN SELECT reason FROM holds WHERE family=?', ('0'*64,))]
            if not any('SEARCH' in row for row in plan) or any('SCAN' in row for row in plan):
                raise ValueError('family policy lookup must use an index')
        except BaseException:
            self.close();raise

    def reasons(self, family):
        io.identity(family)
        if family not in self.cache:
            self.cache[family] = tuple(row[0] for row in self.db.execute('SELECT reason FROM holds WHERE family=? ORDER BY reason', (family,)))
            if len(self.cache) > 5000:self.cache.popitem(last=False)
        self.cache.move_to_end(family)
        return self.cache[family]

    def apply(self, record):
        meta = record['metadata'];quality = meta['quality'];curation = meta['curation']
        if quality['decision'] not in ('candidate', 'review', 'drop'):
            raise ValueError('unknown upstream source quality decision')
        family = curation['canonical_question_sha256']
        reasons = () if family == 'UNRESERVABLE' else self.reasons(family)
        if family == 'UNRESERVABLE' and quality['decision'] == 'candidate':
            raise ValueError('unreservable task cannot enter candidate selection')
        previous = quality['decision']
        if reasons:
            if quality['decision'] != 'drop':quality['decision'] = 'review'
            quality['reasons'] = sorted(set(quality['reasons']) | {'family_policy:'+reason for reason in reasons})
        curation['family_review_policy'] = {'ledger_status_sha256': self.ledger_sha256,
            'status': 'HELD_FAMILY_REVIEW' if reasons else 'NO_HOLD_UNDER_BOUND_POLICY_NOT_RELEASE',
            'reason_codes': list(reasons)}
        self.applied['rows'] += 1;self.applied['held_rows'] += int(bool(reasons))
        self.applied['candidate_to_review'] += int(previous == 'candidate' and quality['decision'] == 'review')
        return record

    def seed_raw_science_fences(self, selection):
        """All raw prompts reserve their original split, including dropped teachers."""
        counts = Counter(raw_reference_rows=0, unreservable_rows=0)
        for row, strict, family in self.raw.execute('SELECT source_row,strict_group,family FROM raw ORDER BY source_row'):
            if row != counts['raw_reference_rows']:raise ValueError('raw family fence rows are not contiguous')
            counts['raw_reference_rows'] += 1
            if family is None:
                counts['unreservable_rows'] += 1
            else:
                io.identity(strict);io.identity(family);bucket = int(strict[:12], 16) % 1000
                split = 1 if bucket < 5 else 2 if bucket < 10 else 0
                selection.execute('INSERT INTO families VALUES(?,?,0) ON CONFLICT(id) '
                    'DO UPDATE SET split=max(split,excluded.split)', (family, split))
            if counts['raw_reference_rows'] > self.raw_rows:raise ValueError('raw reference row budget exceeded')
            if counts['raw_reference_rows'] % 10000 == 0:selection.commit();io.rss_guard();self.verify(full=False)
        if counts['raw_reference_rows'] != self.raw_rows:raise ValueError('raw reference family fence is incomplete')
        selection.commit();self.verify(full=False)
        return dict(counts)

    def verify(self, *, full=True):
        if any(io.stamp(Path(p)) != stamp for p, stamp in self.stamps.items()):
            raise ValueError('family policy input/source changed while consuming')
        if full and any(io.sha(Path(p)) != digest for p, digest in self.pins.items()):
            raise ValueError('family policy byte identity changed while consuming')
        io.rss_guard()

    def close(self):
        for name in ('db', 'raw'):
            db = getattr(self, name, None)
            if db is not None:db.close();setattr(self, name, None)
