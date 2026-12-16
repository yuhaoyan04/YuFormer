import json
import sqlite3

import pytest

from test_family_ledger_inheritance_v2 import m, _manual_files, _prior_ledger, _write


def test_one_row_overlay_rejects_boolean_row_count_after_valid_controller_rebinding(tmp_path):
    profile, profile_sha, overlay = _manual_files(tmp_path, 'b' * 64, 'c' * 64, 'a' * 64)
    marker = overlay / 'manual_family_overlay_status.json'
    status = json.loads(marker.read_text())
    status['output']['rows'] = True
    status_sha = _write(marker, status)
    _write(overlay.with_suffix('.controller.json'),
        {'status': m.overlay.OVERLAY_CONTROLLER, 'result_sha256': status_sha})
    with pytest.raises(ValueError, match='output declaration'):
        m.overlay.load_manual_family_overlay(overlay, profile,
            expected_profile_sha256=profile_sha, expected_global_sha256='a' * 64,
            expected_canonical_sha256='b' * 64, expected_previous_status_sha256='c' * 64)


@pytest.mark.parametrize('field', ['held_families', 'hold_reason_rows'])
def test_previous_one_family_one_pair_rejects_boolean_count_with_other_pins_valid(tmp_path, field):
    pins = m.lineage.implementation_closure(m.ROOT, 'curation')['implementation_files']
    directory, _, _ = _prior_ledger(tmp_path, pins)
    marker = directory / 'family_review_status.json'
    status = json.loads(marker.read_text())
    database = directory / 'family_index.sqlite'
    conn = sqlite3.connect(database)
    conn.execute('DELETE FROM holds')
    conn.execute('INSERT INTO holds VALUES(?,?)', ('1' * 64, 'old-benchmark'))
    conn.commit()
    conn.close()
    status['database'].update(bytes=database.stat().st_size, sha256=m.io.sha(database))
    status['counts'] = {'held_families': 1, 'hold_reason_rows': 1}
    status['counts'][field] = True
    status_sha = _write(marker, status)
    controller_sha = _write(directory.with_suffix('.controller.json'),
        {'status': m.overlay.PREVIOUS_CONTROLLER, 'result_sha256': status_sha})
    roles = {role: {'path': rel, 'sha256': pins[rel]} for role, rel in [
        ('family', 'sft/src/yuformer_sft/curation.py'),
        ('benchmark', 'sft/src/yuformer_sft/decontamination.py')]}
    with pytest.raises(ValueError, match='counts do not match'):
        m.overlay.open_previous_ledger(directory, expected_status_sha256=status_sha,
            expected_controller_sha256=controller_sha,
            profile={'canonical_semantics_sources': roles},
            current_semantic_pins=pins, source_root=m.ROOT)
