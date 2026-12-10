from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
from typing import Any, Callable


BASE = '/opt/yuformer-build/xlam_missing_parameter_single_row_v2'
NORMALIZED_PATH = '/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer/data/raw/posttrain_research_20261209/review/xlam_call_completion_review_v2/attempt-census-20261209-v10/review.jsonl'
OUTPUT_DIRECTORY = BASE + '/attempt_v2'
TICKET_PATH = BASE + '/root-one-row-ticket.json'
NORMALIZED_BYTES = 144_862_986
NORMALIZED_SHA256 = 'a9631cb1934ad820bf24ebc497a195b35b4af866933b3bd423d1a9e0ecd72c2d'
NORMALIZED_IDENTITY = {
    'device': 186, 'inode': 2305843011110710963, 'size_bytes': NORMALIZED_BYTES,
    'mode': 0o600, 'nlink': 1, 'mtime_ns': 1796851536964076274,
    'ctime_ns': 1796851537072965041, 'regular': True, 'symlink': False,
}
TARGET_ROW = {
    'ordinal': 22180,
    'offset': 54_072_927,
    'length': 3_086,
    'line_sha256': '3ab3c0f6029a145f526c02d4d90ea25a58c127d03b05f6bd4c383aa7903b2745',
    'source_record_sha256': 'c57d511365c5f370f03475192fd502252c6a7fb2c22c5f883f26363789b650fa',
    'expected_missing_parameter_keys': 1,
}
READ_CAP_BYTES = 8 << 10
MAX_PRIVATE_DETAIL_BYTES = 32 << 10
MAX_PUBLIC_AGGREGATE_BYTES = 64 << 10

SOURCE_TYPE_ALIASES = {
    'int': 'integer', 'str': 'string', 'float': 'number', 'bool': 'boolean', 'list': 'array', 'dict': 'object',
}
OPTIONAL_TYPE_LABELS = {f'{alias},optional' for alias in SOURCE_TYPE_ALIASES} | {
    f'{alias}, optional' for alias in SOURCE_TYPE_ALIASES}


class RowAuditFailure(RuntimeError):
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
    output = {}
    for key, value in pairs:
        if key in output:
            raise RowAuditFailure('E_JSON_DUPLICATE_KEY')
        output[key] = value
    return output


def _reject_constant(_value: str):
    raise RowAuditFailure('E_JSON_NONFINITE')


def _finite_float(raw_value: str) -> float:
    """Reject valid JSON number tokens that overflow Python's binary float."""
    value = float(raw_value)
    if not math.isfinite(value):
        raise RowAuditFailure('E_JSON_NONFINITE_NUMBER')
    return value


def _strict_record(raw_line: bytes) -> dict[str, Any]:
    if not isinstance(raw_line, bytes) or len(raw_line) != TARGET_ROW['length'] or not raw_line.endswith(b'\n'):
        raise RowAuditFailure('E_ROW_LENGTH_OR_TERMINATOR')
    if hashlib.sha256(raw_line).hexdigest() != TARGET_ROW['line_sha256']:
        raise RowAuditFailure('E_ROW_LINE_SHA')
    try:
        text = raw_line[:-1].decode('utf-8', 'strict')
    except UnicodeDecodeError:
        raise RowAuditFailure('E_ROW_UTF8') from None
    try:
        record = json.loads(text, object_pairs_hook=_pairs,
            parse_constant=_reject_constant, parse_float=_finite_float)
    except RowAuditFailure:
        raise
    except json.JSONDecodeError:
        raise RowAuditFailure('E_ROW_JSON_SYNTAX') from None
    except ValueError:
        raise RowAuditFailure('E_ROW_JSON_VALUE') from None
    if not isinstance(record, dict):
        raise RowAuditFailure('E_ROW_OUTER_SHAPE')
    source = record.get('source')
    if not isinstance(source, dict):
        raise RowAuditFailure('E_ROW_SOURCE_SHAPE')
    if source.get('source_ordinal') != TARGET_ROW['ordinal'] or type(source.get('source_ordinal')) is not int:
        raise RowAuditFailure('E_ROW_ORDINAL')
    if source.get('source_record_sha256') != TARGET_ROW['source_record_sha256']:
        raise RowAuditFailure('E_ROW_SOURCE_SHA')
    if (source.get('repo') != 'Salesforce/xlam-function-calling-60k' or
        source.get('revision') != '26d14ebfe18b1f7b524bd39b404b50af5dc97866' or
        source.get('file') != 'xlam_function_calling_60k.json' or source.get('license') != 'CC-BY-4.0' or
        source.get('source_split') != 'not_declared_in_row'):
        raise RowAuditFailure('E_ROW_SOURCE_PROVENANCE')
    input_block = record.get('input')
    target = record.get('target')
    if not isinstance(input_block, dict) or not isinstance(input_block.get('query'), str):
        raise RowAuditFailure('E_ROW_INPUT_SHAPE')
    if not isinstance(input_block.get('available_tools'), list) or not isinstance(target, dict) or not isinstance(target.get('calls'), list):
        raise RowAuditFailure('E_ROW_TOOLS_CALLS_SHAPE')
    return record


def _canonical(value: Any) -> str:
    try:
        return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError):
        raise RowAuditFailure('E_TOOL_DEFINITION_NOT_JSON') from None


def _declared_type(definition: Any) -> tuple[str | None, bool, str]:
    if not isinstance(definition, dict):
        return None, False, 'definition_not_object'
    label = definition.get('type')
    if not isinstance(label, str):
        return None, False, 'type_label_absent_or_non_string'
    token = label.strip().lower()
    if token in SOURCE_TYPE_ALIASES:
        return SOURCE_TYPE_ALIASES[token], False, 'recognized_source_alias'
    if token in OPTIONAL_TYPE_LABELS:
        return SOURCE_TYPE_ALIASES[token.split(',', 1)[0].strip()], True, 'recognized_optional_alias'
    return None, False, 'unrecognized_type_label'


def _runtime_type(value: Any) -> str:
    if value is None:
        return 'null'
    if isinstance(value, bool):
        return 'boolean'
    if isinstance(value, int):
        return 'integer'
    if isinstance(value, float):
        if not math.isfinite(value):
            return 'unsupported'
        return 'number'
    if isinstance(value, str):
        return 'string'
    if isinstance(value, list):
        return 'array'
    if isinstance(value, dict):
        return 'object'
    return 'unsupported'


def _matches(expected: str, value: Any) -> bool:
    actual = _runtime_type(value)
    if expected == 'number':
        return actual in ('integer', 'number')
    return actual == expected


def _explicit_marker(value: Any) -> str:
    if value is True:
        return 'true'
    if value is False:
        return 'false'
    if value is None:
        return 'null'
    return 'non_boolean_present'


def _required_list_membership(tool: dict[str, Any], parameter: str) -> str:
    if 'required' not in tool:
        return 'field_absent'
    required = tool['required']
    if not isinstance(required, list):
        return 'field_present_wrong_shape'
    if any(not isinstance(item, str) for item in required):
        return 'field_present_malformed_member'
    return 'contains_name' if parameter in required else 'does_not_contain_name'


def audit_missing_parameter_row(record: dict[str, Any]) -> dict[str, Any]:
    # Caller may pass parsed synthetic records; enforce target identity again.
    source = record.get('source') if isinstance(record, dict) else None
    if not isinstance(source, dict) or source.get('source_ordinal') != TARGET_ROW['ordinal'] or type(source.get('source_ordinal')) is not int:
        raise RowAuditFailure('E_ROW_ORDINAL')
    if source.get('source_record_sha256') != TARGET_ROW['source_record_sha256']:
        raise RowAuditFailure('E_ROW_SOURCE_SHA')
    if (source.get('repo') != 'Salesforce/xlam-function-calling-60k' or
        source.get('revision') != '26d14ebfe18b1f7b524bd39b404b50af5dc97866' or
        source.get('file') != 'xlam_function_calling_60k.json' or source.get('license') != 'CC-BY-4.0' or
        source.get('source_split') != 'not_declared_in_row'):
        raise RowAuditFailure('E_ROW_SOURCE_PROVENANCE')
    input_block = record.get('input')
    target = record.get('target')
    if not isinstance(input_block, dict) or not isinstance(input_block.get('query'), str):
        raise RowAuditFailure('E_ROW_INPUT_SHAPE')
    tools = input_block.get('available_tools')
    calls = target.get('calls') if isinstance(target, dict) else None
    if not isinstance(tools, list) or not isinstance(calls, list):
        raise RowAuditFailure('E_ROW_TOOLS_CALLS_SHAPE')

    by_name: dict[str, list[dict[str, Any]]] = {}
    malformed_tool_count = 0
    for tool in tools:
        if not isinstance(tool, dict) or not isinstance(tool.get('name'), str) or not tool.get('name'):
            malformed_tool_count += 1
            continue
        by_name.setdefault(tool['name'], []).append(tool)

    missing_details = []
    unresolved_calls = 0
    unmatched_calls = 0
    nonmapping_arguments = 0
    valid_calls = 0
    for call_position, call in enumerate(calls):
        if not isinstance(call, dict) or not isinstance(call.get('name'), str) or not call.get('name'):
            unresolved_calls += 1
            continue
        args = call.get('arguments')
        if not isinstance(args, dict):
            nonmapping_arguments += 1
            continue
        matches = by_name.get(call['name'], [])
        if not matches:
            unmatched_calls += 1
            continue
        signatures = {_canonical(tool) for tool in matches}
        if len(matches) > 1 and len(signatures) > 1:
            unresolved_calls += 1
            continue
        tool = matches[0]
        parameters = tool.get('parameters')
        if not isinstance(parameters, dict):
            unresolved_calls += 1
            continue
        valid_calls += 1
        for parameter_name, definition in parameters.items():
            if not isinstance(parameter_name, str) or parameter_name in args:
                continue
            expected, optional_suffix, type_reason = _declared_type(definition)
            default_present = isinstance(definition, dict) and 'default' in definition
            default_value_kind = _runtime_type(definition['default']) if default_present else 'not_present'
            default_type_relation = 'not_present'
            if default_present:
                if expected is None:
                    default_type_relation = 'unknown'
                else:
                    default_type_relation = 'match' if _matches(expected, definition['default']) else 'mismatch'
            if isinstance(definition, dict) and 'required' in definition:
                parameter_required = _explicit_marker(definition['required'])
            else:
                parameter_required = 'field_absent'
            if isinstance(definition, dict) and 'optional' in definition:
                parameter_optional = _explicit_marker(definition['optional'])
            else:
                parameter_optional = 'field_absent'
            missing_details.append({
                'call_position_zero_based_private_only': call_position,
                'parameter_name': parameter_name,
                'definition_type_label': definition.get('type') if isinstance(definition, dict) else None,
                'mapped_type_for_diagnostic_only': expected,
                'type_label_recognition': type_reason,
                'optional_suffix_recognized': optional_suffix,
                'parameter_definition_required_field': parameter_required,
                'parameter_definition_optional_field': parameter_optional,
                'tool_level_required_list_membership': _required_list_membership(tool, parameter_name),
                'default_present': default_present,
                'default_runtime_type_only': default_value_kind,
                'default_vs_alias_type_diagnostic': default_type_relation,
                'requiredness_semantic_conclusion': 'UNKNOWN',
                'default_application': 'NOT_PERFORMED',
            })

    missing_count = len(missing_details)
    if missing_count != TARGET_ROW['expected_missing_parameter_keys']:
        raise RowAuditFailure('E_RECOMPUTED_MISSING_COUNT_MISMATCH')

    public_aggregate = {
        'status': 'ONE_ROW_MISSING_PARAMETER_REVIEW_ONLY',
        'rows_examined': 1,
        'missing_parameter_keys_recomputed': missing_count,
        'calls_in_row': len(calls),
        'calls_resolved_to_unique_or_identical_definition': valid_calls,
        'calls_unresolved_due_to_conflicting_duplicate_definition_or_shape': unresolved_calls,
        'calls_with_no_matching_tool_name': unmatched_calls,
        'calls_with_nonmapping_arguments': nonmapping_arguments,
        'malformed_tool_entries': malformed_tool_count,
        'missing_fields_with_explicit_parameter_required_true': sum(d['parameter_definition_required_field'] == 'true' for d in missing_details),
        'missing_fields_with_explicit_parameter_required_false': sum(d['parameter_definition_required_field'] == 'false' for d in missing_details),
        'missing_fields_with_absent_parameter_required_marker': sum(d['parameter_definition_required_field'] == 'field_absent' for d in missing_details),
        'missing_fields_with_explicit_parameter_optional_true': sum(d['parameter_definition_optional_field'] == 'true' for d in missing_details),
        'missing_fields_with_explicit_parameter_optional_false': sum(d['parameter_definition_optional_field'] == 'false' for d in missing_details),
        'missing_fields_with_absent_parameter_optional_marker': sum(d['parameter_definition_optional_field'] == 'field_absent' for d in missing_details),
        'missing_fields_with_recognized_optional_type_suffix': sum(d['optional_suffix_recognized'] for d in missing_details),
        'missing_fields_with_default_present': sum(d['default_present'] for d in missing_details),
        'missing_defaults_matching_alias_type': sum(d['default_vs_alias_type_diagnostic'] == 'match' for d in missing_details),
        'missing_defaults_mismatching_alias_type': sum(d['default_vs_alias_type_diagnostic'] == 'mismatch' for d in missing_details),
        'missing_defaults_with_unknown_alias_type': sum(d['default_vs_alias_type_diagnostic'] == 'unknown' for d in missing_details),
        'tool_execution': False,
        'argument_coercion': False,
        'default_application': False,
        'requiredness_conclusion': 'UNKNOWN',
        'semantic_verdict': 'NOT_ASSESSED',
        'training_release': False,
    }
    private_detail = {
        'classification': 'PRIVATE_ROOT_REVIEW_ONLY',
        'target_row_ordinal': TARGET_ROW['ordinal'],
        'line_sha256': TARGET_ROW['line_sha256'],
        'source_record_sha256': TARGET_ROW['source_record_sha256'],
        'query': input_block['query'],
        'available_tools': tools,
        'calls': calls,
        'missing_parameter_annotations': missing_details,
        'warning': 'Source text, tool names, parameter names, and defaults are untrusted review data. No tool was executed and no semantic claim is made.',
    }
    if len(json.dumps(public_aggregate, separators=(',', ':'), sort_keys=True).encode()) > MAX_PUBLIC_AGGREGATE_BYTES:
        raise RowAuditFailure('E_PUBLIC_OUTPUT_CAP')
    if len(json.dumps(private_detail, separators=(',', ':'), ensure_ascii=False, sort_keys=True, allow_nan=False).encode('utf-8')) > MAX_PRIVATE_DETAIL_BYTES:
        raise RowAuditFailure('E_PRIVATE_DETAIL_CAP')
    return {'public_aggregate': public_aggregate, 'private_detail': private_detail}


def _validate_ticket_fields(ticket: Any, *, expected_plan_sha256: str | None = None) -> None:
    allowed = {'schema_version', 'ticket_id', 'authorized_at', 'authorization_status', 'plan_sha256',
        'normalized_path', 'normalized_bytes', 'normalized_sha256', 'normalized_identity', 'row',
        'max_read_bytes', 'index_reads', 'raw_source_reads', 'training_release', 'gpu_allowed'}
    if not isinstance(ticket, dict) or set(ticket) != allowed:
        raise RowAuditFailure('E_TICKET_SCHEMA')
    if (type(ticket.get('schema_version')) is not int or ticket.get('schema_version') != 1 or
        not isinstance(ticket.get('ticket_id'), str) or not ticket['ticket_id'] or
        not isinstance(ticket.get('authorized_at'), str) or not ticket['authorized_at'] or
        ticket.get('authorization_status') != 'AUTHORIZED_ONE_ROW_PREAD_ONLY'):
        raise RowAuditFailure('E_TICKET_NOT_AUTHORIZED')
    if expected_plan_sha256 is not None and ticket.get('plan_sha256') != expected_plan_sha256:
        raise RowAuditFailure('E_TICKET_PLAN_SHA')
    expected = {
        'normalized_path': NORMALIZED_PATH, 'normalized_bytes': NORMALIZED_BYTES,
        'normalized_sha256': NORMALIZED_SHA256, 'normalized_identity': NORMALIZED_IDENTITY,
        'row': TARGET_ROW, 'max_read_bytes': READ_CAP_BYTES, 'index_reads': 0,
        'raw_source_reads': 0, 'training_release': False, 'gpu_allowed': False,
    }
    for key, value in expected.items():
        if ticket.get(key) != value:
            raise RowAuditFailure('E_TICKET_SCOPE_MISMATCH')
    if type(ticket.get('max_read_bytes')) is not int or ticket['max_read_bytes'] != READ_CAP_BYTES:
        raise RowAuditFailure('E_TICKET_READ_CAP')


def validate_ticket(ticket: Any, *, ticket_raw: bytes, expected_ticket_sha256: str, expected_plan_sha256: str) -> None:
    if not isinstance(ticket_raw, bytes) or len(ticket_raw) > 16 << 10:
        raise RowAuditFailure('E_TICKET_BYTES_CAP')
    if hashlib.sha256(ticket_raw).hexdigest() != expected_ticket_sha256:
        raise RowAuditFailure('E_TICKET_SHA')
    if not isinstance(expected_plan_sha256, str) or re.fullmatch(r'[0-9a-f]{64}', expected_plan_sha256) is None:
        raise RowAuditFailure('E_TICKET_PLAN_SHA')
    try:
        parsed_ticket = json.loads(ticket_raw.decode('utf-8', 'strict'), object_pairs_hook=_pairs, parse_constant=_reject_constant)
    except RowAuditFailure:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
        raise RowAuditFailure('E_TICKET_JSON') from None
    if parsed_ticket != ticket:
        raise RowAuditFailure('E_TICKET_OBJECT_MISMATCH')
    _validate_ticket_fields(ticket, expected_plan_sha256=expected_plan_sha256)


def pread_target_row(ticket: dict[str, Any], *, expected_plan_sha256: str,
    pread: Callable[[int, int, int], bytes] = os.pread,
    open_fn: Callable[..., int] = os.open, close_fn: Callable[[int], None] = os.close,
    lstat_fn: Callable[[str], os.stat_result] = os.lstat, fstat_fn: Callable[[int], os.stat_result] = os.fstat) -> bytes:
    _validate_ticket_fields(ticket, expected_plan_sha256=expected_plan_sha256)
    path_before = lstat_fn(NORMALIZED_PATH)
    if stat.S_ISLNK(path_before.st_mode) or not stat.S_ISREG(path_before.st_mode) or _identity(path_before) != NORMALIZED_IDENTITY:
        raise RowAuditFailure('E_SOURCE_IDENTITY')
    try:
        fd = open_fn(NORMALIZED_PATH, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_CLOEXEC', 0))
    except OSError:
        raise RowAuditFailure('E_SOURCE_OPEN') from None
    try:
        if _identity(fstat_fn(fd)) != NORMALIZED_IDENTITY:
            raise RowAuditFailure('E_SOURCE_FD_IDENTITY')
        line = pread(fd, TARGET_ROW['length'], TARGET_ROW['offset'])
        if not isinstance(line, bytes) or len(line) != TARGET_ROW['length']:
            raise RowAuditFailure('E_PREAD_LENGTH')
        if _identity(fstat_fn(fd)) != NORMALIZED_IDENTITY or _identity(lstat_fn(NORMALIZED_PATH)) != NORMALIZED_IDENTITY:
            raise RowAuditFailure('E_SOURCE_CHANGED_DURING_PREAD')
        return line
    except OSError:
        raise RowAuditFailure('E_PREAD_OSERROR') from None
    finally:
        close_fn(fd)


def make_result(raw_line: bytes) -> dict[str, Any]:
    record = _strict_record(raw_line)
    return audit_missing_parameter_row(record)


def execute_authorized_one_row(ticket: dict[str, Any], *, ticket_raw: bytes, ticket_sha256: str,
    plan_sha256: str, pread: Callable[[int, int, int], bytes] = os.pread,
    open_fn: Callable[..., int] = os.open, close_fn: Callable[[int], None] = os.close,
    lstat_fn: Callable[[str], os.stat_result] = os.lstat,
    fstat_fn: Callable[[int], os.stat_result] = os.fstat) -> dict[str, Any]:
    validate_ticket(ticket, ticket_raw=ticket_raw, expected_ticket_sha256=ticket_sha256,
        expected_plan_sha256=plan_sha256)
    line = pread_target_row(ticket, expected_plan_sha256=plan_sha256, pread=pread,
        open_fn=open_fn, close_fn=close_fn, lstat_fn=lstat_fn, fstat_fn=fstat_fn)
    result = make_result(line)
    return {
        'receipt': {
            'status': 'ONE_ROW_MISSING_PARAMETER_REVIEW_ONLY',
            'ticket_id': ticket['ticket_id'], 'plan_sha256': plan_sha256,
            'normalized_path': NORMALIZED_PATH, 'normalized_bytes': NORMALIZED_BYTES,
            'normalized_sha256': NORMALIZED_SHA256,
            'normalized_identity': NORMALIZED_IDENTITY,
            'read_bytes': len(line), 'reads': 1,
            'row_ordinal': TARGET_ROW['ordinal'], 'row_offset': TARGET_ROW['offset'],
            'row_length': TARGET_ROW['length'], 'line_sha256': TARGET_ROW['line_sha256'],
            'source_record_sha256': TARGET_ROW['source_record_sha256'],
            'index_reads': 0, 'raw_source_reads': 0,
            'tool_execution': False, 'training_release': False,
        },
        **result,
    }
