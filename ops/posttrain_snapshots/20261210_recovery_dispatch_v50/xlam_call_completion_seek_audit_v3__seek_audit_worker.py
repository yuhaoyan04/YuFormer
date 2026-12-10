from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import math
import os
import re
import sqlite3
import stat
import sys
from pathlib import Path
from typing import Any, Callable, Iterable
from urllib.parse import quote


BASE = Path('/opt/yuformer-build/xlam_call_completion_seek_audit_v3')
DEFAULT_PLAN = BASE / 'seek-audit-plan.json'
AUTHORIZED_PLAN = BASE / 'root-seek-audit-authorized-plan.json'
AUTH_TICKET = BASE / 'root-seek-audit-ticket.json'
FIXTURE_STATUS = BASE / 'fixture_attempt_v3/status.json'
V7_BASE = Path('/opt/yuformer-build/xlam_call_completion_recovery_v7')
V7_PLAN = V7_BASE / 'recovery-plan.json'
V7_AUTHORIZED_PLAN = V7_BASE / 'root-recovery-v7-authorized-plan.json'
V7_TICKET = V7_BASE / 'root-recovery-v7-unique-ticket.json'
V7_STATUS = V7_BASE / 'controller_real_attempt_v7/status.json'
V7_RECEIPT = V7_BASE / 'attempt_recovered_v7/recovery-receipt.json'
V7_INDEX = V7_BASE / 'attempt_recovered_v7/identity-index.sqlite'
NORMALIZED_INPUT = Path('/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer/data/raw/posttrain_research_20261209/review/xlam_call_completion_review_v2/attempt-census-20261209-v10/review.jsonl')
CLASSIFICATION_OUTPUT = Path('/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer/data/raw/posttrain_research_20261209/review/xlam_call_completion_review_v2/attempt-duplicate-toolname-classification-v3/classification.jsonl')
CLASSIFIER_WORKER = Path('/opt/yuformer-build/xlam_call_completion_classification_v3/worker.py')
PUBLISHER = Path('/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer/sft/src/yuformer_sft/publication.py')

V7_PLAN_SHA256 = '73eaea2f45dc33f28c0b09527d91a1115711d18932ea96a0d2f5fa13aa3f2edd'
V7_AUTHORIZED_PLAN_SHA256 = '441c611580c9ad39c5c63c4c1c6dbdffcac1fe76968f6cd49b75d714dd47f0cf'
V7_TICKET_SHA256 = 'f958196cac650f28cd922ea984c2dcda23ebc58135bf5ac3360edb7285536d0c'
V7_STATUS_SHA256 = '528828ea03db8674257c03eaa4f4361aaf92c5efc83c3f8edadeac11092266d0'
V7_RECEIPT_SHA256 = 'a599c95c0f6149663a1216eaec423742a42df506d34d2992f95d36815eac7202'
V7_INDEX_SHA256 = '7e43534fcc023a3024ecb519b087653d48e1628cbad3baeb1a898243d706d925'
NORMALIZED_SHA256 = 'a9631cb1934ad820bf24ebc497a195b35b4af866933b3bd423d1a9e0ecd72c2d'
CLASSIFIER_WORKER_SHA256 = 'ef5cfae179b71e934e4b7a9961556502c42420d5935d73a938b10af16bbc0aa3'
V7_RECOVERY_WORKER_SHA256 = '789b4be5adff2fe096622ad854342d2a11f213be69850248e57f00d952fac494'
V7_RECOVERY_CONTROLLER_SHA256 = '2bc46d8f61deb5751f0b6ba91e4ec72916ad2e2266b5c86906357a261dcdc22b'
V7_RECOVERY_TESTS_SHA256 = 'cc137ee517aeab2e65160d737f8a8d0cc009d8eda226ebca02881bac683cca33'
PUBLISHER_SHA256 = '78fd3417797078b17127b0164bf6f97ec601a2a989b12843831e76ee303c0052'
SOURCE_BYTES = 144_862_986
SOURCE_ROWS = 60_000
INDEX_BYTES = 9_879_552
EXPECTED_INDEX_IDENTITY = {
    'device': 193, 'inode': 39520113, 'size_bytes': INDEX_BYTES, 'mode': 0o600, 'nlink': 1,
    'mtime_ns': 1796859608700244425, 'ctime_ns': 1796859610104213823, 'regular': True, 'symlink': False,
}
INDEX_CAP_BYTES = 64 << 20
INDEX_LOGICAL_CAP_BYTES = 64 << 20
SOURCE_ROW_CAP_BYTES = 1 << 20
MAX_SELECTED_ROWS = 24
MAX_DETAILED_ROWS = 8
MAX_SOURCE_READ_BYTES = 24 << 20
MAX_PRIVATE_ENVELOPE_BYTES = 8 << 20
MAX_PRIVATE_SUMMARY_BYTES = 1 << 20
MAX_OUTPUT_BYTES = 8 << 20
MAX_RECEIPT_BYTES = 1 << 20
SQLITE_CACHE_BYTES = 4 << 20
STRATA = ('referenced_conflicting', 'referenced_identical', 'unused_duplicate', 'no_duplicate')
DB_COLUMNS = [
    'source_ordinal', 'normalized_byte_offset', 'normalized_record_bytes', 'normalized_line_sha256', 'source_record_sha256',
    'duplicate_name_group_count', 'identical_definition_group_count', 'conflicting_definition_group_count',
    'referenced_duplicate_group_count', 'referenced_identical_group_count', 'referenced_conflicting_group_count',
    'unused_identical_group_count', 'unused_conflicting_group_count', 'ambiguous_call_entry_count',
    'adapter_compatible_ambiguous_call_entry_count', 'unclassified_tool_entry_count', 'unclassified_call_entry_count',
]
METRIC_KEYS = [
    'tool_entry_count', 'call_entry_count', 'duplicate_name_group_count', 'identical_complete_definition_group_count',
    'conflicting_complete_definition_group_count', 'referenced_duplicate_name_group_count',
    'referenced_identical_definition_group_count', 'referenced_conflicting_definition_group_count',
    'unused_identical_definition_group_count', 'unused_conflicting_definition_group_count',
    'ambiguous_call_entry_count', 'adapter_compatible_ambiguous_call_entry_count',
    'unclassified_tool_entry_count', 'unclassified_call_entry_count',
]
DB_TO_METRIC = {
    'duplicate_name_group_count': 'duplicate_name_group_count',
    'identical_definition_group_count': 'identical_complete_definition_group_count',
    'conflicting_definition_group_count': 'conflicting_complete_definition_group_count',
    'referenced_duplicate_group_count': 'referenced_duplicate_name_group_count',
    'referenced_identical_group_count': 'referenced_identical_definition_group_count',
    'referenced_conflicting_group_count': 'referenced_conflicting_definition_group_count',
    'unused_identical_group_count': 'unused_identical_definition_group_count',
    'unused_conflicting_group_count': 'unused_conflicting_definition_group_count',
    'ambiguous_call_entry_count': 'ambiguous_call_entry_count',
    'adapter_compatible_ambiguous_call_entry_count': 'adapter_compatible_ambiguous_call_entry_count',
    'unclassified_tool_entry_count': 'unclassified_tool_entry_count',
    'unclassified_call_entry_count': 'unclassified_call_entry_count',
}
DIAGNOSTIC_COUNTER_KEYS = (
    'calls_total', 'calls_with_object_arguments', 'calls_with_nonobject_arguments',
    'calls_with_unmatched_tool_name', 'calls_with_conflicting_duplicate_definition',
    'calls_with_identical_duplicate_definition', 'calls_with_unique_definition',
    'calls_parameters_not_mapping', 'argument_keys_present', 'argument_keys_missing',
    'argument_keys_extra', 'argument_value_type_match', 'argument_value_type_mismatch',
    'argument_value_type_unknown', 'required_semantics_unknown', 'default_semantics_unknown',
)
RECOGNIZED_JSON_TYPES = {'string', 'number', 'integer', 'boolean', 'object', 'array', 'null'}


class AuditFailure(RuntimeError):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


def _identity(st: os.stat_result) -> dict[str, Any]:
    return {
        'device': st.st_dev, 'inode': st.st_ino, 'size_bytes': st.st_size,
        'mode': stat.S_IMODE(st.st_mode), 'nlink': st.st_nlink,
        'mtime_ns': st.st_mtime_ns, 'ctime_ns': st.st_ctime_ns,
        'regular': stat.S_ISREG(st.st_mode), 'symlink': stat.S_ISLNK(st.st_mode),
    }


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise AuditFailure('E_JSON_DUPLICATE_KEY')
        result[key] = value
    return result


def _bad_constant(_value):
    raise AuditFailure('E_JSON_NONFINITE_CONSTANT')


def _finite_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise AuditFailure('E_JSON_NONFINITE_NUMBER')
    return value


def _strict_json(raw: bytes) -> Any:
    try:
        decoded = raw.decode('utf-8', 'strict')
    except UnicodeDecodeError:
        raise AuditFailure('E_JSON_UTF8') from None
    try:
        return json.loads(decoded, object_pairs_hook=_pairs, parse_constant=_bad_constant, parse_float=_finite_float)
    except json.JSONDecodeError:
        raise AuditFailure('E_JSON_SYNTAX') from None
    except ValueError:
        raise AuditFailure('E_JSON_VALUE') from None


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _valid_sha(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None


def _canonical(value: Any) -> str:
    try:
        return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError):
        raise AuditFailure('E_NONCANONICAL_JSON_VALUE') from None


def _runtime_kind(value: Any) -> str:
    if value is None:
        return 'null'
    if isinstance(value, bool):
        return 'boolean'
    if isinstance(value, int):
        return 'integer'
    if isinstance(value, float):
        return 'number'
    if isinstance(value, str):
        return 'string'
    if isinstance(value, list):
        return 'array'
    if isinstance(value, dict):
        return 'object'
    return 'unsupported'


def _matches_json_type(expected: str, value: Any) -> bool | None:
    if expected not in RECOGNIZED_JSON_TYPES:
        return None
    if expected == 'number':
        return type(value) in (int, float)
    if expected == 'integer':
        return type(value) is int
    return _runtime_kind(value) == expected


def _expected_parameter_type(definition: Any) -> str | None:
    # Treat each key in `parameters` as a flat argument name. Never infer that
    # top-level parameter keys such as "type", "properties", or "required"
    # make the mapping a JSON Schema root.
    if not isinstance(definition, dict):
        return None
    declared = definition.get('type')
    if isinstance(declared, str) and declared in RECOGNIZED_JSON_TYPES:
        return declared
    return None


def _record_metrics(record: dict[str, Any], ordinal: int) -> tuple[dict[str, Any], dict[str, Any]]:
    source = record.get('source')
    input_block = record.get('input')
    target = record.get('target')
    if record.get('candidate_kind') != 'tool_call_completion' or record.get('training_release') is not False:
        raise AuditFailure('E_ROW_REVIEW_ONLY_CONTRACT')
    if (not isinstance(record.get('adapter_version'), str) or not record['adapter_version'] or
        record.get('release_status') != 'REVIEW_ONLY_NOT_TRAINING_RELEASE' or
        record.get('observations_present') is not False or record.get('final_assistant_answer_present') is not False or
        record.get('tool_execution_performed') is not False):
        raise AuditFailure('E_ROW_TRAJECTORY_CONTRACT')
    if not isinstance(source, dict) or not isinstance(input_block, dict) or not isinstance(target, dict):
        raise AuditFailure('E_ROW_OUTER_SHAPE')
    if (source.get('repo') != 'Salesforce/xlam-function-calling-60k' or
        source.get('revision') != '26d14ebfe18b1f7b524bd39b404b50af5dc97866' or
        source.get('file') != 'xlam_function_calling_60k.json' or source.get('license') != 'CC-BY-4.0' or
        source.get('source_split') != 'not_declared_in_row'):
        raise AuditFailure('E_ROW_SOURCE_PROVENANCE')
    if type(source.get('source_ordinal')) is not int or source.get('source_ordinal') != ordinal:
        raise AuditFailure('E_ROW_ORDINAL')
    source_sha = source.get('source_record_sha256')
    if not _valid_sha(source_sha):
        raise AuditFailure('E_ROW_SOURCE_SHA')
    if not isinstance(input_block.get('query'), str):
        raise AuditFailure('E_ROW_QUERY_TYPE')
    tools = input_block.get('available_tools')
    calls = target.get('calls')
    if not isinstance(tools, list) or not isinstance(calls, list):
        raise AuditFailure('E_ROW_TOOLS_CALLS_ARRAYS')

    definitions: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    unclassified_tools = 0
    for tool in tools:
        if not isinstance(tool, dict) or not isinstance(tool.get('name'), str) or not tool.get('name'):
            unclassified_tools += 1
            continue
        name = tool['name']
        definitions.setdefault(name, []).append((_canonical(tool), tool))
    duplicate_groups = {name: entries for name, entries in definitions.items() if len(entries) > 1}
    identical = sum(1 for entries in duplicate_groups.values() if len({encoded for encoded, _ in entries}) == 1)
    conflicting = len(duplicate_groups) - identical
    referenced_names: set[str] = set()
    ambiguous_calls = 0
    compatible_ambiguous_calls = 0
    unclassified_calls = 0
    calls_by_name: list[tuple[dict[str, Any] | None, list[tuple[str, dict[str, Any]]]]] = []
    for call in calls:
        if not isinstance(call, dict) or not isinstance(call.get('name'), str) or not call.get('name'):
            unclassified_calls += 1
            calls_by_name.append((None, []))
            continue
        name = call['name']
        referenced_names.add(name)
        matches = definitions.get(name, [])
        if name in duplicate_groups:
            ambiguous_calls += 1
            if isinstance(call.get('arguments'), dict):
                compatible_ambiguous_calls += 1
        calls_by_name.append((call, matches))
    referenced_duplicates = {name: entries for name, entries in duplicate_groups.items() if name in referenced_names}
    referenced_identical = sum(1 for entries in referenced_duplicates.values() if len({encoded for encoded, _ in entries}) == 1)
    referenced_conflicting = len(referenced_duplicates) - referenced_identical
    unused_identical = identical - referenced_identical
    unused_conflicting = conflicting - referenced_conflicting
    codes = []
    if identical:
        codes.append('DUPLICATE_NAME_IDENTICAL_COMPLETE_DEFINITION')
    if conflicting:
        codes.append('DUPLICATE_NAME_CONFLICTING_COMPLETE_DEFINITION')
    if ambiguous_calls:
        codes.append('CALL_REFERENCES_DUPLICATE_NAME')
    if compatible_ambiguous_calls:
        codes.append('CALL_WITH_OBJECT_ARGUMENTS_REFERENCES_DUPLICATE_NAME')
    if duplicate_groups and not referenced_duplicates:
        codes.append('DUPLICATE_NAMES_ONLY_UNUSED_IN_ANSWERS')
    if unclassified_tools:
        codes.append('UNCLASSIFIABLE_TOOL_ENTRIES_PRESENT')
    if unclassified_calls:
        codes.append('UNCLASSIFIABLE_CALL_ENTRIES_PRESENT')
    metrics = {
        'source_ordinal': ordinal, 'source_record_sha256': source_sha,
        'tool_entry_count': len(tools), 'call_entry_count': len(calls),
        'duplicate_name_group_count': len(duplicate_groups),
        'identical_complete_definition_group_count': identical,
        'conflicting_complete_definition_group_count': conflicting,
        'referenced_duplicate_name_group_count': len(referenced_duplicates),
        'referenced_identical_definition_group_count': referenced_identical,
        'referenced_conflicting_definition_group_count': referenced_conflicting,
        'unused_identical_definition_group_count': unused_identical,
        'unused_conflicting_definition_group_count': unused_conflicting,
        'ambiguous_call_entry_count': ambiguous_calls,
        'adapter_compatible_ambiguous_call_entry_count': compatible_ambiguous_calls,
        'unclassified_tool_entry_count': unclassified_tools,
        'unclassified_call_entry_count': unclassified_calls,
        'classification_codes': codes,
    }
    diagnostic = {
        'calls_total': len(calls), 'calls_with_object_arguments': 0, 'calls_with_nonobject_arguments': 0,
        'calls_with_unmatched_tool_name': 0, 'calls_with_conflicting_duplicate_definition': 0,
        'calls_with_identical_duplicate_definition': 0, 'calls_with_unique_definition': 0,
        'calls_parameters_not_mapping': 0, 'argument_keys_present': 0, 'argument_keys_missing': 0,
        'argument_keys_extra': 0, 'argument_value_type_match': 0, 'argument_value_type_mismatch': 0,
        'argument_value_type_unknown': 0, 'required_semantics_unknown': 0, 'default_semantics_unknown': 0,
    }
    if set(diagnostic) != set(DIAGNOSTIC_COUNTER_KEYS):
        raise AuditFailure('E_DIAGNOSTIC_COUNTER_SCHEMA')
    for call, matches in calls_by_name:
        if call is None:
            continue
        diagnostic['required_semantics_unknown'] += 1
        diagnostic['default_semantics_unknown'] += 1
        arguments = call.get('arguments')
        if not isinstance(arguments, dict):
            diagnostic['calls_with_nonobject_arguments'] += 1
            continue
        diagnostic['calls_with_object_arguments'] += 1
        if not matches:
            diagnostic['calls_with_unmatched_tool_name'] += 1
            continue
        if len(matches) > 1:
            if len({encoded for encoded, _ in matches}) != 1:
                diagnostic['calls_with_conflicting_duplicate_definition'] += 1
                continue
            diagnostic['calls_with_identical_duplicate_definition'] += 1
        else:
            diagnostic['calls_with_unique_definition'] += 1
        tool = matches[0][1]
        parameters = tool.get('parameters')
        if not isinstance(parameters, dict):
            diagnostic['calls_parameters_not_mapping'] += 1
            continue
        parameter_names = set(parameters)
        argument_names = set(arguments)
        diagnostic['argument_keys_present'] += len(parameter_names & argument_names)
        diagnostic['argument_keys_missing'] += len(parameter_names - argument_names)
        diagnostic['argument_keys_extra'] += len(argument_names - parameter_names)
        for key in parameter_names & argument_names:
            expected = _expected_parameter_type(parameters[key])
            if expected is None:
                diagnostic['argument_value_type_unknown'] += 1
            else:
                match = _matches_json_type(expected, arguments[key])
                diagnostic['argument_value_type_match' if match else 'argument_value_type_mismatch'] += 1
    return metrics, diagnostic


def _row_strata(row: dict[str, Any]) -> tuple[str, ...]:
    if row['referenced_duplicate_group_count'] != row['referenced_identical_group_count'] + row['referenced_conflicting_group_count']:
        raise AuditFailure('E_INDEX_REFERENCED_GROUP_PARTITION')
    if row['referenced_duplicate_group_count'] > row['duplicate_name_group_count']:
        raise AuditFailure('E_INDEX_REFERENCED_GROUP_BOUND')
    selected = []
    if row['referenced_conflicting_group_count'] > 0:
        selected.append('referenced_conflicting')
    if row['referenced_identical_group_count'] > 0:
        selected.append('referenced_identical')
    if row['duplicate_name_group_count'] > 0 and row['referenced_duplicate_group_count'] == 0:
        selected.append('unused_duplicate')
    if row['duplicate_name_group_count'] == 0:
        selected.append('no_duplicate')
    return tuple(selected)


def _priority(stratum: str, row: dict[str, Any]) -> bytes:
    material = b'xlam-seek-audit-v1\0' + stratum.encode('ascii') + b'\0'
    material += row['source_ordinal'].to_bytes(8, 'big') + bytes.fromhex(row['normalized_line_sha256'])
    return hashlib.sha256(material).digest()


def select_sample(rows: Iterable[dict[str, Any]], *, per_stratum: int = 6,
    expected_rows: int = SOURCE_ROWS, expected_bytes: int = SOURCE_BYTES) -> tuple[dict[str, list[int]], list[dict[str, Any]], dict[str, int]]:
    if type(per_stratum) is not int or not 1 <= per_stratum <= 6:
        raise AuditFailure('E_SAMPLE_LIMIT')
    if type(expected_rows) is not int or not 0 <= expected_rows <= SOURCE_ROWS or type(expected_bytes) is not int or not 0 <= expected_bytes <= SOURCE_BYTES:
        raise AuditFailure('E_INDEX_EXPECTED_COVERAGE_LIMIT')
    heaps: dict[str, list[tuple[int, int, dict[str, Any]]]] = {name: [] for name in STRATA}
    populations = {name: 0 for name in STRATA}
    previous = 0
    covered_bytes = 0
    for row in rows:
        ordinal = row.get('source_ordinal')
        if type(ordinal) is not int or ordinal != previous + 1:
            raise AuditFailure('E_INDEX_ORDINAL_SEQUENCE')
        previous = ordinal
        line_sha = row.get('normalized_line_sha256')
        if not _valid_sha(line_sha):
            raise AuditFailure('E_INDEX_LINE_SHA')
        offset = row.get('normalized_byte_offset')
        record_bytes = row.get('normalized_record_bytes')
        if type(offset) is not int or offset != covered_bytes or type(record_bytes) is not int or not 1 <= record_bytes <= SOURCE_ROW_CAP_BYTES:
            raise AuditFailure('E_INDEX_SPAN_CONSERVATION')
        covered_bytes += record_bytes
        for column in DB_COLUMNS[5:]:
            if type(row.get(column)) is not int or row[column] < 0:
                raise AuditFailure('E_INDEX_COUNT_SHAPE')
        for stratum in _row_strata(row):
            populations[stratum] += 1
            score = int.from_bytes(_priority(stratum, row), 'big')
            heap = heaps[stratum]
            item = (-score, -ordinal, row)
            if len(heap) < per_stratum:
                heapq.heappush(heap, item)
            elif item > heap[0]:
                heapq.heapreplace(heap, item)
    if previous != expected_rows or covered_bytes != expected_bytes:
        raise AuditFailure('E_INDEX_COVERAGE')
    strata_ordinals: dict[str, list[int]] = {}
    chosen: dict[int, dict[str, Any]] = {}
    memberships: dict[int, set[str]] = {}
    for stratum, heap in heaps.items():
        selected = sorted((item[2] for item in heap), key=lambda row: (_priority(stratum, row), row['source_ordinal']))
        strata_ordinals[stratum] = [row['source_ordinal'] for row in selected]
        for row in selected:
            ordinal = row['source_ordinal']
            chosen[ordinal] = row
            memberships.setdefault(ordinal, set()).add(stratum)
    if len(chosen) > MAX_SELECTED_ROWS:
        raise AuditFailure('E_SELECTED_ROW_CAP')
    output = []
    for ordinal in sorted(chosen):
        row = dict(chosen[ordinal])
        row['_strata'] = sorted(memberships[ordinal])
        output.append(row)
    return strata_ordinals, output, populations


def select_detail_ordinals(sample_rows: list[dict[str, Any]], *, limit: int = MAX_DETAILED_ROWS,
    per_stratum: int = 2) -> list[int]:
    if type(limit) is not int or not 0 <= limit <= MAX_DETAILED_ROWS or type(per_stratum) is not int or not 0 <= per_stratum <= 2:
        raise AuditFailure('E_DETAIL_SELECTION_LIMIT')
    by_ordinal = {row['source_ordinal']: row for row in sample_rows}
    if len(by_ordinal) != len(sample_rows):
        raise AuditFailure('E_SELECTED_ORDINAL_DUPLICATE')
    selected: list[int] = []
    selected_set: set[int] = set()
    for stratum in STRATA:
        members = [row for row in sample_rows if stratum in row.get('_strata', [])]
        members.sort(key=lambda row: (_priority(stratum, row), row['source_ordinal']))
        added = 0
        for row in members:
            ordinal = row['source_ordinal']
            if ordinal in selected_set:
                continue
            selected.append(ordinal)
            selected_set.add(ordinal)
            added += 1
            if len(selected) >= limit or added >= per_stratum:
                break
        if len(selected) >= limit:
            return selected[:limit]
    remaining = [row for row in sample_rows if row['source_ordinal'] not in selected_set]
    remaining.sort(key=lambda row: (hashlib.sha256(b'xlam-seek-audit-v3-fill\0' + row['source_ordinal'].to_bytes(8, 'big') +
        bytes.fromhex(row['normalized_line_sha256'])).digest(), row['source_ordinal']))
    selected.extend(row['source_ordinal'] for row in remaining[:max(0, limit - len(selected))])
    return selected


def _compare_db_metrics(metrics: dict[str, Any], dbrow: dict[str, Any]) -> None:
    if metrics['source_ordinal'] != dbrow['source_ordinal']:
        raise AuditFailure('E_ROW_ORDINAL_MISMATCH')
    if metrics['source_record_sha256'] != dbrow['source_record_sha256']:
        raise AuditFailure('E_ROW_SOURCE_SHA_MISMATCH')
    for db_key, metric_key in DB_TO_METRIC.items():
        if metrics[metric_key] != dbrow[db_key]:
            raise AuditFailure('E_ROW_CLASSIFICATION_MISMATCH')
    expected_codes = []
    if metrics['identical_complete_definition_group_count']:
        expected_codes.append('DUPLICATE_NAME_IDENTICAL_COMPLETE_DEFINITION')
    if metrics['conflicting_complete_definition_group_count']:
        expected_codes.append('DUPLICATE_NAME_CONFLICTING_COMPLETE_DEFINITION')
    if metrics['ambiguous_call_entry_count']:
        expected_codes.append('CALL_REFERENCES_DUPLICATE_NAME')
    if metrics['adapter_compatible_ambiguous_call_entry_count']:
        expected_codes.append('CALL_WITH_OBJECT_ARGUMENTS_REFERENCES_DUPLICATE_NAME')
    if metrics['duplicate_name_group_count'] and not metrics['referenced_duplicate_name_group_count']:
        expected_codes.append('DUPLICATE_NAMES_ONLY_UNUSED_IN_ANSWERS')
    if metrics['unclassified_tool_entry_count']:
        expected_codes.append('UNCLASSIFIABLE_TOOL_ENTRIES_PRESENT')
    if metrics['unclassified_call_entry_count']:
        expected_codes.append('UNCLASSIFIABLE_CALL_ENTRIES_PRESENT')
    if metrics['classification_codes'] != expected_codes:
        raise AuditFailure('E_ROW_CLASSIFICATION_CODE_MISMATCH')


def audit_selected_rows(
    sample_rows: list[dict[str, Any]],
    pread_row: Callable[[int, int], bytes],
    *,
    input_bytes: int = SOURCE_BYTES,
    detail_cap: int = MAX_DETAILED_ROWS,
    envelope_cap: int = MAX_PRIVATE_ENVELOPE_BYTES,
) -> dict[str, Any]:
    if type(detail_cap) is not int or not 0 <= detail_cap <= MAX_DETAILED_ROWS:
        raise AuditFailure('E_DETAIL_ROW_CAP')
    if type(envelope_cap) is not int or not 1 <= envelope_cap <= MAX_PRIVATE_ENVELOPE_BYTES:
        raise AuditFailure('E_ENVELOPE_CAP')
    if len(sample_rows) > MAX_SELECTED_ROWS:
        raise AuditFailure('E_SELECTED_ROW_CAP')
    detail_order = select_detail_ordinals(sample_rows, limit=detail_cap)
    detail_ordinals = set(detail_order)
    total_read = 0
    seen_ordinals: set[int] = set()
    summaries = []
    details = []
    aggregate = {
        'selected_rows': 0, 'recomputed_rows_matching_index': 0,
        'recomputed_tool_entry_count_sum': 0, 'recomputed_call_entry_count_sum': 0,
        'rows_with_duplicate_name_groups': 0, 'rows_with_referenced_conflicting_groups': 0,
        'rows_with_referenced_identical_groups': 0, 'rows_with_unused_duplicate_groups': 0,
        'rows_with_no_duplicate_groups': 0, **{key: 0 for key in DIAGNOSTIC_COUNTER_KEYS},
        'detailed_private_rows': 0, 'private_details_omitted_for_cap': 0,
    }
    detail_records: dict[int, dict[str, Any]] = {}
    for row in sorted(sample_rows, key=lambda item: item['source_ordinal']):
        ordinal = row['source_ordinal']
        if type(ordinal) is not int or ordinal < 1 or ordinal > SOURCE_ROWS or ordinal in seen_ordinals:
            raise AuditFailure('E_SELECTED_ORDINAL_SHAPE')
        seen_ordinals.add(ordinal)
        offset = row.get('normalized_byte_offset')
        length = row.get('normalized_record_bytes')
        if type(offset) is not int or offset < 0 or type(length) is not int or not 1 <= length <= SOURCE_ROW_CAP_BYTES:
            raise AuditFailure('E_SELECTED_SPAN_SHAPE')
        if offset + length > input_bytes:
            raise AuditFailure('E_SELECTED_SPAN_OVERFLOW')
        total_read += length
        if total_read > MAX_SOURCE_READ_BYTES:
            raise AuditFailure('E_SOURCE_READ_BUDGET')
        raw = pread_row(offset, length)
        if not isinstance(raw, bytes) or len(raw) != length or not raw.endswith(b'\n'):
            raise AuditFailure('E_SEEK_READ_LENGTH_OR_TERMINATOR')
        if _sha256(raw) != row['normalized_line_sha256']:
            raise AuditFailure('E_SEEK_LINE_SHA')
        record = _strict_json(raw[:-1])
        if not isinstance(record, dict):
            raise AuditFailure('E_ROW_OUTER_NOT_OBJECT')
        metrics, diagnostic = _record_metrics(record, ordinal)
        if set(diagnostic) != set(DIAGNOSTIC_COUNTER_KEYS) or not set(diagnostic).issubset(aggregate):
            raise AuditFailure('E_DIAGNOSTIC_COUNTER_SCHEMA')
        _compare_db_metrics(metrics, row)
        aggregate['selected_rows'] += 1
        aggregate['recomputed_rows_matching_index'] += 1
        aggregate['recomputed_tool_entry_count_sum'] += metrics['tool_entry_count']
        aggregate['recomputed_call_entry_count_sum'] += metrics['call_entry_count']
        aggregate['rows_with_duplicate_name_groups'] += int(metrics['duplicate_name_group_count'] > 0)
        aggregate['rows_with_referenced_conflicting_groups'] += int(metrics['referenced_conflicting_definition_group_count'] > 0)
        aggregate['rows_with_referenced_identical_groups'] += int(metrics['referenced_identical_definition_group_count'] > 0)
        aggregate['rows_with_unused_duplicate_groups'] += int(
            metrics['duplicate_name_group_count'] > 0 and metrics['referenced_duplicate_name_group_count'] == 0)
        aggregate['rows_with_no_duplicate_groups'] += int(metrics['duplicate_name_group_count'] == 0)
        for key in diagnostic:
            aggregate[key] += diagnostic[key]
        summary = {
            'source_ordinal': ordinal, 'normalized_byte_offset': offset, 'normalized_record_bytes': length,
            'normalized_line_sha256': row['normalized_line_sha256'], 'source_record_sha256': metrics['source_record_sha256'],
            'strata': row.get('_strata', []), 'db_projection': {k: row[k] for k in DB_TO_METRIC},
            'recomputed_metrics': metrics, 'diagnostics': diagnostic, 'index_match': True,
        }
        summaries.append(summary)
        detail_fields = {'query': record['input']['query'], 'available_tools': record['input']['available_tools'],
            'calls': record['target']['calls']}
        detail = {'source_ordinal': ordinal, 'source_record_sha256': metrics['source_record_sha256'], **detail_fields}
        detail_encoded = _canonical(detail).encode('utf-8')
        if ordinal in detail_ordinals and len(detail_encoded) <= SOURCE_ROW_CAP_BYTES:
            detail_records[ordinal] = detail
    aggregate['source_bytes_read'] = total_read
    private_base = {'schema_version': 1, 'classification': 'PRIVATE_ROOT_REVIEW_ONLY', 'rows': summaries, 'details': [],
        'semantic_or_execution_verdict': 'NOT_ASSESSED', 'parameter_semantics': 'STRUCTURAL_ONLY; unsupported types and required/default semantics UNKNOWN',
        'training_release': False}
    if len(_canonical(private_base).encode('utf-8')) > MAX_PRIVATE_SUMMARY_BYTES:
        raise AuditFailure('E_PRIVATE_SUMMARY_CAP')
    details = []
    for ordinal in detail_order:
        detail = detail_records.get(ordinal)
        if detail is None:
            aggregate['private_details_omitted_for_cap'] += 1
            continue
        encoded_detail = _canonical(detail).encode('utf-8')
        if len(encoded_detail) > SOURCE_ROW_CAP_BYTES:
            aggregate['private_details_omitted_for_cap'] += 1
            continue
        candidate_details = details + [detail]
        candidate_private = {**private_base, 'details': candidate_details}
        if len(_canonical(candidate_private).encode('utf-8')) > envelope_cap:
            aggregate['private_details_omitted_for_cap'] += 1
            continue
        details.append(detail)
    aggregate['detailed_private_rows'] = len(details)
    private = {**private_base, 'details': details}
    return {'aggregate': aggregate, 'private': private, 'source_bytes_read': total_read}


def _strict_small(path: Path, expected_sha: str, cap: int = 1 << 20) -> bytes:
    before = path.lstat()
    if not stat.S_ISREG(before.st_mode) or stat.S_ISLNK(before.st_mode) or before.st_size > cap:
        raise AuditFailure('E_METADATA_IDENTITY_OR_CAP')
    fd = os.open(path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_CLOEXEC', 0))
    blocks = []
    digest = hashlib.sha256()
    count = 0
    try:
        if _identity(os.fstat(fd)) != _identity(before):
            raise AuditFailure('E_METADATA_FD_PATH')
        while count < before.st_size:
            chunk = os.read(fd, min(65536, before.st_size - count))
            if not chunk:
                break
            count += len(chunk)
            digest.update(chunk)
            blocks.append(chunk)
        after_fd = _identity(os.fstat(fd))
    finally:
        os.close(fd)
    if count != before.st_size or after_fd != _identity(before) or _identity(path.lstat()) != _identity(before):
        raise AuditFailure('E_METADATA_CHANGED')
    if digest.hexdigest() != expected_sha:
        raise AuditFailure('E_METADATA_SHA')
    return b''.join(blocks)


def validate_upstream_metadata(plan: dict[str, Any], *, v7_plan_raw: bytes, authorized_plan_raw: bytes,
    ticket_raw: bytes, status_raw: bytes, receipt_raw: bytes) -> dict[str, Any]:
    if _sha256(v7_plan_raw) != V7_PLAN_SHA256 or _sha256(authorized_plan_raw) != V7_AUTHORIZED_PLAN_SHA256:
        raise AuditFailure('E_V7_PLAN_PIN')
    if _sha256(ticket_raw) != V7_TICKET_SHA256 or _sha256(status_raw) != V7_STATUS_SHA256 or _sha256(receipt_raw) != V7_RECEIPT_SHA256:
        raise AuditFailure('E_V7_UPSTREAM_EVIDENCE_PIN')
    base = _strict_json(v7_plan_raw)
    executed = _strict_json(authorized_plan_raw)
    ticket = _strict_json(ticket_raw)
    status = _strict_json(status_raw)
    receipt = _strict_json(receipt_raw)
    if base.get('status') != 'PREPARED_NOT_RUN' or base.get('execution_authorized') is not False:
        raise AuditFailure('E_V7_BASE_PLAN_STATE')
    upstream_code_pins = {'recovery_worker_sha256': V7_RECOVERY_WORKER_SHA256,
        'recovery_controller_sha256': V7_RECOVERY_CONTROLLER_SHA256, 'tests_sha256': V7_RECOVERY_TESTS_SHA256}
    if any(base.get('source_pins', {}).get(key) != value or executed.get('source_pins', {}).get(key) != value
        for key, value in upstream_code_pins.items()):
        raise AuditFailure('E_V7_SOURCE_CODE_PINS')
    delta = executed.get('authorization_delta')
    if (executed.get('status') != 'AUTHORIZED_ONE_PASS_RECOVERY_NOT_RUN' or executed.get('execution_authorized') is not True or
        not isinstance(delta, dict) or delta.get('base_plan_path') != str(V7_PLAN) or delta.get('base_plan_sha256') != V7_PLAN_SHA256 or
        delta.get('ticket_id') != 'ROOT-XLAM-PARTIAL-RECOVERY-20261209-V7' or delta.get('ticket_sha256') != V7_TICKET_SHA256):
        raise AuditFailure('E_V7_AUTHORIZED_PLAN_BINDING')
    if {k: v for k, v in executed.items() if k not in {'authorization_delta', 'execution_authorized', 'status'}} != {
        k: v for k, v in base.items() if k not in {'authorization_delta', 'execution_authorized', 'status'}}:
        raise AuditFailure('E_V7_AUTHORIZATION_DRIFT')
    if ticket.get('ticket_id') != delta.get('ticket_id') or ticket.get('training_release') is not False:
        raise AuditFailure('E_V7_TICKET_BINDING')
    expected_command = ['/usr/bin/python', str(V7_BASE / 'recovery_worker.py'), '--execute', '--plan',
        str(V7_AUTHORIZED_PLAN), '--expected-plan-sha256', V7_AUTHORIZED_PLAN_SHA256]
    if (status.get('status') != 'PASS_RECOVERY_REVIEW_ONLY' or type(status.get('controller_returncode')) is not int or
        status.get('controller_returncode') != 0 or type(status.get('child_returncode')) is not int or status.get('child_returncode') != 0 or
        status.get('command') != expected_command or status.get('training_release') is not False or status.get('no_descendants') is not True):
        raise AuditFailure('E_V7_SUCCESS_STATUS_BINDING')
    if (receipt.get('status') != 'RECOVERY_VALIDATED_REVIEW_ONLY_NOT_TRAINING_RELEASE' or receipt.get('training_release') is not False or
        receipt.get('recovery_plan_sha256') != V7_AUTHORIZED_PLAN_SHA256 or receipt.get('recovery_kind') != 'partial_local_binding_recovery'):
        raise AuditFailure('E_V7_RECEIPT_BINDING')
    binding = receipt.get('binding', {})
    if (binding.get('rows') != SOURCE_ROWS or binding.get('normalized_input_bytes') != SOURCE_BYTES or
        binding.get('normalized_input_sha256') != NORMALIZED_SHA256 or binding.get('full_projection_equal') is not False or
        binding.get('unbound_per_row_fields') != ['tool_entry_count', 'call_entry_count']):
        raise AuditFailure('E_V7_RECEIPT_SCOPE')
    recovered = receipt.get('recovered_index', {})
    classification = receipt.get('classification_artifact', {})
    if (recovered.get('path') != str(V7_INDEX) or recovered.get('bytes') != INDEX_BYTES or recovered.get('sha256') != V7_INDEX_SHA256 or
        recovered.get('identity_phase') != 'published_final' or recovered.get('identity') != EXPECTED_INDEX_IDENTITY or
        classification.get('path') != str(CLASSIFICATION_OUTPUT) or
        classification.get('bytes') != 36_978_980 or classification.get('sha256') != '98bced611cb008152464dddf9be95d4a4a0add11f090da90a04803bf438221b3'):
        raise AuditFailure('E_V7_INDEX_BINDING')
    if (plan.get('normalized_input') != {'path': str(NORMALIZED_INPUT), 'bytes': SOURCE_BYTES, 'rows': SOURCE_ROWS, 'sha256': NORMALIZED_SHA256} or
        plan.get('index') != {'path': str(V7_INDEX), 'bytes': INDEX_BYTES, 'sha256': V7_INDEX_SHA256, 'identity': EXPECTED_INDEX_IDENTITY}):
        raise AuditFailure('E_AUDIT_INPUT_BINDING')
    if plan.get('training_release') is not False or plan.get('release_status') != 'REVIEW_ONLY_NOT_TRAINING_RELEASE':
        raise AuditFailure('E_AUDIT_RELEASE_STATUS')
    if plan.get('source') != {'repo': 'Salesforce/xlam-function-calling-60k',
        'revision': '26d14ebfe18b1f7b524bd39b404b50af5dc97866', 'file': 'xlam_function_calling_60k.json',
        'license': 'CC-BY-4.0', 'split': 'not_declared_in_row'}:
        raise AuditFailure('E_SOURCE_PROVENANCE_CONTRACT')
    expected_selector = {'version': 'stratified-hash-priority-v1', 'per_stratum_max': 6, 'max_unique_rows': MAX_SELECTED_ROWS,
        'strata': list(STRATA), 'overlap_policy': 'A row can be in multiple strata; reads are de-duplicated by ordinal and overlap is counted.'}
    if plan.get('selector') != expected_selector:
        raise AuditFailure('E_SELECTOR_CONTRACT')
    expected_detail_selection = {'version': 'round-robin-strata-hash-priority-v1',
        'per_stratum_max': 2, 'max_unique_rows': MAX_DETAILED_ROWS,
        'fill_policy': 'remaining_rows_sorted_by_v3_domain_hash',
        'summary_policy': 'always_preserve_binding_summaries; omit_raw_details_with_count_if_envelope_cap_requires'}
    if plan.get('private_detail_selection') != expected_detail_selection:
        raise AuditFailure('E_DETAIL_SELECTION_CONTRACT')
    expected_upstream = {'recovery_plan_path': str(V7_PLAN), 'recovery_plan_sha256': V7_PLAN_SHA256,
        'authorized_plan_path': str(V7_AUTHORIZED_PLAN), 'authorized_plan_sha256': V7_AUTHORIZED_PLAN_SHA256,
        'ticket_path': str(V7_TICKET), 'ticket_sha256': V7_TICKET_SHA256,
        'status_path': str(V7_STATUS), 'status_sha256': V7_STATUS_SHA256,
        'receipt_path': str(V7_RECEIPT), 'receipt_sha256': V7_RECEIPT_SHA256,
        'classification_path': str(CLASSIFICATION_OUTPUT), 'classification_bytes': 36_978_980,
        'classification_sha256': '98bced611cb008152464dddf9be95d4a4a0add11f090da90a04803bf438221b3'}
    if plan.get('upstream') != expected_upstream:
        raise AuditFailure('E_UPSTREAM_PATH_PIN_CONTRACT')
    expected_paths = {'worker': str(BASE / 'seek_audit_worker.py'), 'tests': str(BASE / 'test_seek_audit.py'),
        'output_directory': str(BASE / 'attempt_v3'), 'publisher': str(PUBLISHER), 'classifier_worker': str(CLASSIFIER_WORKER)}
    if plan.get('paths') != expected_paths:
        raise AuditFailure('E_PLAN_PATH_CONTRACT')
    expected_limits = {'index_hash_and_logical_cap_bytes': INDEX_CAP_BYTES,
        'index_logical_estimated_page_passes': 2,
        'index_logical_accounting_kind': 'index_hash_bytes_plus_quick_check_and_row_scan_page_estimates',
        'index_page_cache_bytes': SQLITE_CACHE_BYTES,
        'input_rows': SOURCE_ROWS, 'input_bytes': SOURCE_BYTES, 'max_sample_rows': MAX_SELECTED_ROWS,
        'max_sample_line_bytes': SOURCE_ROW_CAP_BYTES, 'max_source_read_bytes': MAX_SOURCE_READ_BYTES,
        'max_detail_rows': MAX_DETAILED_ROWS, 'private_envelope_bytes': MAX_PRIVATE_ENVELOPE_BYTES,
        'aggregate_output_bytes': MAX_OUTPUT_BYTES, 'raw_headroom_bytes_minimum': 17 << 30,
        'effective_headroom_bytes_minimum': 32 << 30, 'address_space_bytes': 128 << 20,
        'process_tree_rss_bytes': 128 << 20, 'nice': 15, 'cuda_visible_devices': '', 'thread_count': 1}
    if plan.get('limits') != expected_limits:
        raise AuditFailure('E_PLAN_LIMIT_CONTRACT')
    return {'base_plan': base, 'executed_plan': executed, 'ticket': ticket, 'status': status, 'receipt': receipt}


def validate_candidate_authorization(base_plan: dict[str, Any], executed_plan: dict[str, Any], *,
    base_sha256: str, ticket_raw: bytes, fixture_raw: bytes) -> None:
    delta = executed_plan.get('authorization_delta')
    fields = {'base_plan_path', 'base_plan_sha256', 'ticket_path', 'ticket_id', 'ticket_sha256', 'authorized_at',
        'fixture_sha256', 'fixture_receipt_path', 'fixture_receipt_sha256'}
    if (base_plan.get('status') != 'PREPARED_NOT_RUN' or base_plan.get('execution_authorized') is not False or
        base_plan.get('authorization_delta') is not None or executed_plan.get('status') != 'AUTHORIZED_ONE_PASS_NOT_RUN' or
        executed_plan.get('execution_authorized') is not True or not isinstance(delta, dict) or set(delta) != fields):
        raise AuditFailure('E_CANDIDATE_AUTHORIZATION_SCHEMA')
    if (delta.get('base_plan_path') != str(DEFAULT_PLAN) or delta.get('base_plan_sha256') != base_sha256 or
        delta.get('ticket_path') != str(AUTH_TICKET)):
        raise AuditFailure('E_CANDIDATE_AUTHORIZATION_BASE')
    if delta.get('fixture_sha256') != base_plan.get('source_pins', {}).get('tests_sha256'):
        raise AuditFailure('E_CANDIDATE_FIXTURE_SOURCE_BINDING')
    if {k: v for k, v in executed_plan.items() if k not in {'authorization_delta', 'execution_authorized', 'status'}} != {
        k: v for k, v in base_plan.items() if k not in {'authorization_delta', 'execution_authorized', 'status'}}:
        raise AuditFailure('E_CANDIDATE_AUTHORIZATION_DRIFT')
    if _sha256(ticket_raw) != delta.get('ticket_sha256') or _sha256(fixture_raw) != delta.get('fixture_receipt_sha256'):
        raise AuditFailure('E_CANDIDATE_AUTHORIZATION_PROOF_SHA')
    ticket = _strict_json(ticket_raw)
    fixture = _strict_json(fixture_raw)
    if (ticket.get('ticket_id') != delta.get('ticket_id') or ticket.get('authorized_at') != delta.get('authorized_at') or
        ticket.get('training_release') is not False or ticket.get('tool_execution') is not False or
        ticket.get('input_sha256') != NORMALIZED_SHA256 or ticket.get('index_sha256') != V7_INDEX_SHA256):
        raise AuditFailure('E_CANDIDATE_TICKET_BINDING')
    if (delta.get('fixture_receipt_path') != str(FIXTURE_STATUS) or fixture.get('status') != 'PASS_FIXTURES_ONLY' or
        type(fixture.get('controller_returncode')) is not int or fixture.get('controller_returncode') != 0 or
        type(fixture.get('child_returncode')) is not int or fixture.get('child_returncode') != 0 or
        fixture.get('no_descendants') is not True or fixture.get('pins_stable') is not True or
        fixture.get('pins_after', {}).get(str(BASE / 'test_seek_audit.py'), {}).get('sha256') != base_plan.get('source_pins', {}).get('tests_sha256')):
        raise AuditFailure('E_CANDIDATE_FIXTURE_BINDING')


def _audit_sqlite_and_seek(index_path: Path, input_path: Path, plan: dict[str, Any], receipt: dict[str, Any]) -> dict[str, Any]:
    index_expected = receipt['recovered_index']['identity']
    index_before = index_path.lstat()
    if _identity(index_before) != index_expected or index_before.st_size > INDEX_CAP_BYTES:
        raise AuditFailure('E_INDEX_IDENTITY_OR_CAP')
    index_sha, index_hash_bytes_read = _hash_index_once(index_path, index_expected)
    input_before = input_path.lstat()
    if (not stat.S_ISREG(input_before.st_mode) or stat.S_ISLNK(input_before.st_mode) or input_before.st_size != SOURCE_BYTES or
        input_before.st_nlink != 1):
        raise AuditFailure('E_INPUT_IDENTITY')
    input_fd = os.open(input_path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_CLOEXEC', 0))
    if _identity(os.fstat(input_fd)) != _identity(input_before):
        os.close(input_fd)
        raise AuditFailure('E_INPUT_FD_PATH')
    uri = f'file:{quote(str(index_path), safe="/")}?mode=ro'
    try:
        conn = sqlite3.connect(uri, uri=True)
    except BaseException:
        os.close(input_fd)
        raise
    try:
        conn.execute('PRAGMA query_only=ON')
        conn.execute(f'PRAGMA cache_size=-{SQLITE_CACHE_BYTES // 1024}')
        conn.execute('PRAGMA temp_store=FILE')
        if conn.execute('PRAGMA quick_check').fetchone() != ('ok',):
            raise AuditFailure('E_INDEX_QUICK_CHECK')
        page_count = conn.execute('PRAGMA page_count').fetchone()[0]
        page_size = conn.execute('PRAGMA page_size').fetchone()[0]
        accounting = _index_logical_accounting(index_hash_bytes_read, page_count, page_size)
        columns = [r[1] for r in conn.execute('PRAGMA table_info(classified_rows)')]
        if columns != DB_COLUMNS:
            raise AuditFailure('E_INDEX_SCHEMA')
        meta = dict(conn.execute('SELECT key,value FROM metadata'))
        required = {
            'schema_version': '1', 'classification_version': 'xlam-duplicate-toolname-classification-v3',
            'source_split': 'not_declared_in_row', 'input_path': str(plan['normalized_input']['path']),
            'input_sha256': NORMALIZED_SHA256,
            'conversion_receipt_sha256': '368453d15b6ca27ac673e9b9467bde95465de49b79a0d5e938406f5e328c046c',
            'plan_sha256': 'c4f9f9649eae6ac0a68ec7b56d6947681f2478b40bddb58de2b2ef48d3615703',
        }
        if set(meta) != set(required) or meta != required:
            raise AuditFailure('E_INDEX_METADATA')
        cursor = conn.execute('SELECT ' + ','.join(DB_COLUMNS) + ' FROM classified_rows ORDER BY source_ordinal')
        strata, selected, populations = select_sample(_row_dicts(cursor))
        if len(selected) > MAX_SELECTED_ROWS:
            raise AuditFailure('E_SELECTED_ROW_CAP')
        audited = audit_selected_rows(selected, lambda offset, length: os.pread(input_fd, length, offset), input_bytes=SOURCE_BYTES)
        input_after_fd = _identity(os.fstat(input_fd))
        input_after_path = _identity(input_path.lstat())
        index_after = _identity(index_path.lstat())
        if input_after_fd != _identity(input_before) or input_after_path != _identity(input_before):
            raise AuditFailure('E_INPUT_CHANGED_DURING_AUDIT')
        if index_after != index_expected:
            raise AuditFailure('E_INDEX_CHANGED_DURING_AUDIT')
        audited['aggregate']['strata_population_counts'] = populations
        audited['aggregate']['strata_sample_counts'] = {name: len(values) for name, values in strata.items()}
        audited['aggregate']['strata_overlap_deduplicated_rows'] = sum(len(v) for v in strata.values()) - len(selected)
        audited['aggregate']['prior_v7_unbound_count_rows_sampled'] = len(selected)
        audited['aggregate']['prior_v7_entry_counts_recomputed_for_sample'] = True
        return {
            **audited,
            'sampled_strata': strata,
            'index_identity_before': index_expected,
            'index_identity_after': index_after,
            'input_identity_before': _identity(input_before),
            'input_identity_after_fd': input_after_fd,
            'input_identity_after_path': input_after_path,
            **accounting, 'index_hash_bytes_read': index_hash_bytes_read,
            'index_sha256': index_sha,
        }
    finally:
        conn.close()
        os.close(input_fd)


def _row_dicts(cursor) -> Iterable[dict[str, Any]]:
    for values in cursor:
        if len(values) != len(DB_COLUMNS):
            raise AuditFailure('E_INDEX_ROW_ARITY')
        yield dict(zip(DB_COLUMNS, values))


def _index_logical_accounting(index_hash_bytes: int, page_count: int, page_size: int) -> dict[str, int]:
    if (type(index_hash_bytes) is not int or type(page_count) is not int or type(page_size) is not int or
        index_hash_bytes < 0 or page_count < 0 or page_size <= 0):
        raise AuditFailure('E_INDEX_LOGICAL_SHAPE')
    page_bytes = page_count * page_size
    estimated_total = index_hash_bytes + 2 * page_bytes
    if page_bytes > INDEX_LOGICAL_CAP_BYTES or estimated_total > INDEX_LOGICAL_CAP_BYTES:
        raise AuditFailure('E_INDEX_LOGICAL_CAP')
    return {'index_page_bytes_per_estimated_pass': page_bytes,
        'estimated_quick_check_page_bytes': page_bytes,
        'estimated_row_scan_page_bytes': page_bytes,
        'estimated_hash_plus_logical_page_bytes': estimated_total}


def _hash_index_once(path: Path, expected_identity: dict[str, Any]) -> tuple[str, int]:
    before = path.lstat()
    if _identity(before) != expected_identity or before.st_size > INDEX_CAP_BYTES:
        raise AuditFailure('E_INDEX_IDENTITY_OR_CAP')
    fd = os.open(path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_CLOEXEC', 0))
    digest = hashlib.sha256()
    count = 0
    try:
        if _identity(os.fstat(fd)) != expected_identity:
            raise AuditFailure('E_INDEX_FD_PATH')
        while count < before.st_size:
            block = os.read(fd, min(1 << 20, before.st_size - count))
            if not block:
                break
            count += len(block)
            digest.update(block)
        after_fd = _identity(os.fstat(fd))
    finally:
        os.close(fd)
    if count != before.st_size or after_fd != expected_identity or _identity(path.lstat()) != expected_identity:
        raise AuditFailure('E_INDEX_CHANGED_DURING_HASH')
    if digest.hexdigest() != V7_INDEX_SHA256:
        raise AuditFailure('E_INDEX_SHA')
    return digest.hexdigest(), count


def _validate_candidate_source_pins(plan: dict[str, Any], worker_raw: bytes, test_raw: bytes) -> None:
    pins = plan.get('source_pins')
    expected = {'worker_sha256': _sha256(worker_raw), 'tests_sha256': _sha256(test_raw),
        'v7_plan_sha256': V7_PLAN_SHA256, 'v7_authorized_plan_sha256': V7_AUTHORIZED_PLAN_SHA256,
        'v7_ticket_sha256': V7_TICKET_SHA256, 'v7_status_sha256': V7_STATUS_SHA256,
        'v7_receipt_sha256': V7_RECEIPT_SHA256, 'v7_index_sha256': V7_INDEX_SHA256,
        'v7_recovery_worker_sha256': V7_RECOVERY_WORKER_SHA256,
        'v7_recovery_controller_sha256': V7_RECOVERY_CONTROLLER_SHA256,
        'v7_recovery_tests_sha256': V7_RECOVERY_TESTS_SHA256,
        'normalized_input_sha256': NORMALIZED_SHA256, 'classifier_worker_sha256': CLASSIFIER_WORKER_SHA256,
        'publisher_sha256': PUBLISHER_SHA256}
    if pins != expected:
        raise AuditFailure('E_SOURCE_PIN_CONTRACT')


def _load_pinned_python(path: Path, expected_sha: str, name: str):
    raw = _strict_small(path, expected_sha)
    namespace = {'__file__': str(path), '__name__': name}
    exec(compile(raw, str(path), 'exec'), namespace)
    return namespace


def _write_once(path: Path, raw: bytes, publisher: Callable[[Path, Path], str], cap: int) -> dict[str, Any]:
    if len(raw) > cap:
        raise AuditFailure('E_OUTPUT_CAP')
    partial = path.with_name('.' + path.name + '.partial')
    fd = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_NOFOLLOW', 0), 0o600)
    try:
        view = memoryview(raw)
        while view:
            amount = os.write(fd, view)
            if amount <= 0:
                raise AuditFailure('E_OUTPUT_SHORT_WRITE')
            view = view[amount:]
        os.fsync(fd)
    finally:
        os.close(fd)
    method = publisher(partial, path)
    return {'path': str(path), 'bytes': len(raw), 'sha256': _sha256(raw), 'publication_method': method}


def run_once(plan: dict[str, Any], publisher: Callable[[Path, Path], str], upstream_receipt: dict[str, Any]) -> dict[str, Any]:
    if plan.get('execution_authorized') is not True or plan.get('status') != 'AUTHORIZED_ONE_PASS_NOT_RUN':
        raise AuditFailure('E_EXECUTION_NOT_AUTHORIZED')
    output = Path(plan['paths']['output_directory'])
    if output.exists() or output.is_symlink():
        raise AuditFailure('E_OUTPUT_EXISTS')
    index = Path(plan['index']['path'])
    source = Path(plan['normalized_input']['path'])
    index_stat = index.lstat()
    if _identity(index_stat) != plan['index']['identity']:
        raise AuditFailure('E_INDEX_IDENTITY')
    source_stat = source.lstat()
    if (not stat.S_ISREG(source_stat.st_mode) or stat.S_ISLNK(source_stat.st_mode) or
        source_stat.st_size != SOURCE_BYTES or source_stat.st_nlink != 1):
        raise AuditFailure('E_INPUT_IDENTITY')
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    result = _audit_sqlite_and_seek(index, source, plan, upstream_receipt)
    private_raw = (_canonical(result['private']) + '\n').encode('utf-8')
    aggregate = dict(result['aggregate'])
    aggregate.update({'schema_version': 1, 'status': 'STRATIFIED_SEEK_AUDIT_REVIEW_ONLY',
        'semantic_verdict': 'NOT_ASSESSED', 'training_release': False, 'tool_execution': False,
        'per_row_counts_bound_only_for_sample': True, 'prior_v7_unbound_fields': ['tool_entry_count', 'call_entry_count'],
        'parameter_name_policy': 'Treat mapping keys literally as flat argument names; do not infer a JSON Schema root.',
        'required_default_and_unsupported_type_semantics': 'UNKNOWN'})
    aggregate_raw = (_canonical(aggregate) + '\n').encode('utf-8')
    if len(private_raw) > MAX_PRIVATE_ENVELOPE_BYTES:
        raise AuditFailure('E_PRIVATE_ENVELOPE_CAP')
    if any(key in aggregate for key in ('source_ordinal', 'normalized_line_sha256', 'source_record_sha256', 'query', 'available_tools', 'calls')):
        raise AuditFailure('E_AGGREGATE_CONTENT_LEAK')
    private_file = _write_once(output / 'private-samples.json', private_raw, publisher, MAX_PRIVATE_ENVELOPE_BYTES)
    aggregate_file = _write_once(output / 'aggregate.json', aggregate_raw, publisher, MAX_OUTPUT_BYTES)
    receipt = {'schema_version': 1, 'status': 'STRATIFIED_SEEK_AUDIT_REVIEW_ONLY', 'training_release': False,
        'semantic_verdict': 'NOT_ASSESSED', 'tool_execution': False,
        'source': {'path': str(source), 'bytes': SOURCE_BYTES, 'sha256': NORMALIZED_SHA256,
            'rows': SOURCE_ROWS, 'bytes_read': result['source_bytes_read'],
            'identity_before': result['input_identity_before'], 'identity_after_fd': result['input_identity_after_fd'],
            'identity_after_path': result['input_identity_after_path']},
        'index': {'path': str(index), 'bytes': INDEX_BYTES, 'sha256': V7_INDEX_SHA256,
            'identity_before': result['index_identity_before'], 'identity_after': result['index_identity_after'],
            'hash_bytes_read': result['index_hash_bytes_read'],
            'estimated_quick_check_page_bytes': result['estimated_quick_check_page_bytes'],
            'estimated_row_scan_page_bytes': result['estimated_row_scan_page_bytes'],
            'estimated_hash_plus_logical_page_bytes': result['estimated_hash_plus_logical_page_bytes'],
            'io_accounting_kind': 'logical_page_estimate_not_continuous_physical_io_measurement'},
        'upstream_recovery_receipt_sha256': V7_RECEIPT_SHA256,
        'source_pins': plan['source_pins'], 'private_artifact': private_file, 'aggregate_artifact': aggregate_file,
        'release_status': 'NOT_ISSUED', 'not_established': ['tool execution', 'parameter semantics', 'required/default semantics',
            'tool correctness', 'answer correctness', 'contamination clearance', 'training release']}
    receipt_raw = (_canonical(receipt) + '\n').encode('utf-8')
    if len(receipt_raw) > MAX_RECEIPT_BYTES:
        raise AuditFailure('E_RECEIPT_CAP')
    receipt_file = _write_once(output / 'receipt.json', receipt_raw, publisher, MAX_RECEIPT_BYTES)
    return {'status': receipt['status'], 'aggregate': aggregate, 'receipt_artifact': receipt_file,
        'training_release': False, 'tool_execution': False}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Bounded xLAM stratified seek audit; review-only.')
    parser.add_argument('--plan', type=Path, default=DEFAULT_PLAN)
    parser.add_argument('--expected-plan-sha256', required=True)
    parser.add_argument('--metadata-only', action='store_true')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args(argv)
    try:
        raw = _strict_small(args.plan, args.expected_plan_sha256)
        plan = _strict_json(raw)
        if plan.get('schema_version') != 1:
            raise AuditFailure('E_PLAN_SCHEMA')
        if args.metadata_only and (args.plan != DEFAULT_PLAN or plan.get('status') != 'PREPARED_NOT_RUN' or plan.get('execution_authorized') is not False):
            raise AuditFailure('E_PLAN_STATE')
        if args.execute and args.plan != AUTHORIZED_PLAN:
            raise AuditFailure('E_AUTHORIZED_PLAN_PATH')
        v7_inputs = {
            'v7_plan_raw': _strict_small(V7_PLAN, V7_PLAN_SHA256),
            'authorized_plan_raw': _strict_small(V7_AUTHORIZED_PLAN, V7_AUTHORIZED_PLAN_SHA256),
            'ticket_raw': _strict_small(V7_TICKET, V7_TICKET_SHA256),
            'status_raw': _strict_small(V7_STATUS, V7_STATUS_SHA256),
            'receipt_raw': _strict_small(V7_RECEIPT, V7_RECEIPT_SHA256),
        }
        evidence = validate_upstream_metadata(plan, **v7_inputs)
        worker_raw = _strict_small(BASE / 'seek_audit_worker.py', plan.get('source_pins', {}).get('worker_sha256', ''))
        test_raw = _strict_small(BASE / 'test_seek_audit.py', plan.get('source_pins', {}).get('tests_sha256', ''))
        _validate_candidate_source_pins(plan, worker_raw, test_raw)
        if args.metadata_only:
            return 0
        if not args.execute or plan.get('execution_authorized') is not True or plan.get('status') != 'AUTHORIZED_ONE_PASS_NOT_RUN':
            raise AuditFailure('E_EXECUTION_NOT_AUTHORIZED')
        delta = plan.get('authorization_delta')
        if not isinstance(delta, dict):
            raise AuditFailure('E_CANDIDATE_AUTHORIZATION_SCHEMA')
        base_raw = _strict_small(DEFAULT_PLAN, delta.get('base_plan_sha256', ''))
        ticket_raw = _strict_small(AUTH_TICKET, delta.get('ticket_sha256', ''))
        fixture_raw = _strict_small(FIXTURE_STATUS, delta.get('fixture_receipt_sha256', ''))
        base_plan = _strict_json(base_raw)
        validate_candidate_authorization(base_plan, plan, base_sha256=_sha256(base_raw), ticket_raw=ticket_raw, fixture_raw=fixture_raw)
        if os.environ.get('XLAM_SEEK_AUDIT_PLAN_SHA256') != args.expected_plan_sha256:
            raise AuditFailure('E_CONTROLLER_ATTESTATION')
        publisher_module = _load_pinned_python(PUBLISHER, PUBLISHER_SHA256, 'seek_audit_publisher')
        return 0 if run_once(plan, publisher_module['publish_partial_once'], evidence['receipt'])['training_release'] is False else 2
    except AuditFailure as exc:
        sys.stderr.write(exc.code + '\n')
        return 2
    except OSError as exc:
        code = getattr(exc, 'errno', None)
        sys.stderr.write('E_OS_' + (str(code) if type(code) is int else 'UNKNOWN') + '\n')
        return 2
    except Exception as exc:
        sys.stderr.write('E_UNEXPECTED_' + type(exc).__name__ + '\n')
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
