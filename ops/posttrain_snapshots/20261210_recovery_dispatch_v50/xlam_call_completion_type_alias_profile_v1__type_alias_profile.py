from __future__ import annotations

import json
import re
from typing import Any


BASE = '/opt/yuformer-build/xlam_call_completion_type_alias_profile_v1'
INPUT_ARTIFACT = '/opt/yuformer-build/xlam_call_completion_seek_audit_v3/attempt_v3/private-samples.json'
INPUT_SCOPE = 'the existing seek-audit V3 private eight-row envelope only; expected digest must be bound from its receipt before reading'
MAX_INPUT_BYTES = 8 << 20
MAX_DETAIL_ROWS = 8

ALIASES = {
    'int': 'integer',
    'str': 'string',
    'float': 'number',
    'bool': 'boolean',
    'list': 'array',
    'dict': 'object',
}
OPTIONAL_SUFFIXES = {f'{alias},optional' for alias in ALIASES} | {f'{alias}, optional' for alias in ALIASES}


class ProfileFailure(RuntimeError):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


def _json_type(value: Any) -> str:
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


def _matches(expected: str, actual: Any) -> bool:
    if expected == 'number':
        return type(actual) in (int, float)
    if expected == 'integer':
        return type(actual) is int
    return _json_type(actual) == expected


def classify_type_label(label: Any) -> tuple[str | None, bool, str]:
    """Return (canonical diagnostic type, optional marker, reason), without coercion."""
    if not isinstance(label, str):
        return None, False, 'non_string_type_label'
    token = label.strip().lower()
    if token in ALIASES:
        return ALIASES[token], False, 'recognized_alias'
    if token in OPTIONAL_SUFFIXES:
        alias = token.split(',', 1)[0].strip()
        return ALIASES[alias], True, 'recognized_alias_optional_suffix'
    return None, False, 'unknown_source_type_label'


def _definition_signature(tool: dict[str, Any]) -> str:
    try:
        return json.dumps(tool, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError):
        raise ProfileFailure('E_TOOL_DEFINITION_JSON') from None


def _aggregate_template() -> dict[str, Any]:
    return {
        'scope': 'PRIVATE_EIGHT_ROW_SAMPLE_ONLY', 'semantic_verdict': 'NOT_ASSESSED',
        'training_release': False, 'tool_execution': False, 'argument_coercion': False,
        'requiredness_inferred': False, 'defaults_applied': False,
        'detail_rows_seen': 0, 'calls_seen': 0, 'calls_with_unmatched_tool': 0,
        'calls_with_conflicting_duplicate_definition': 0,
        'calls_with_identical_duplicate_definitions': 0,
        'calls_with_nonobject_arguments': 0, 'argument_values_seen': 0,
        'argument_declared_type_match': 0, 'argument_declared_type_mismatch': 0,
        'argument_declared_type_unknown': 0, 'argument_optional_alias_seen': 0,
        'argument_alias_counts': {key: 0 for key in sorted(ALIASES.values())},
        'parameter_definitions_with_unknown_type_label': 0,
        'argument_unknown_type_label_count': 0,
        'default_values_seen': 0, 'default_declared_type_match': 0,
        'default_declared_type_mismatch': 0, 'default_declared_type_unknown': 0,
        'required_default_semantics': 'UNKNOWN',
        'parameter_names_are_literal_flat_keys': True,
    }


def analyze_private_envelope(envelope: Any, *, input_sha256: str) -> dict[str, Any]:
    """Summarize source-type diagnostics from a previously authorized private envelope."""
    if not isinstance(input_sha256, str) or re.fullmatch(r'[0-9a-f]{64}', input_sha256) is None:
        raise ProfileFailure('E_INPUT_SHA_BINDING')
    if not isinstance(envelope, dict) or envelope.get('classification') != 'PRIVATE_ROOT_REVIEW_ONLY':
        raise ProfileFailure('E_PRIVATE_ENVELOPE_SHAPE')
    if envelope.get('training_release') is not False or envelope.get('semantic_or_execution_verdict') != 'NOT_ASSESSED':
        raise ProfileFailure('E_PRIVATE_ENVELOPE_SCOPE')
    details = envelope.get('details')
    if not isinstance(details, list) or len(details) > MAX_DETAIL_ROWS:
        raise ProfileFailure('E_PRIVATE_DETAIL_CAP')
    output = _aggregate_template()
    output.update({
        'profile_version': 'xlam-source-type-alias-profile-v1',
        'input_artifact': {'path': INPUT_ARTIFACT, 'bytes': 52442, 'sha256': input_sha256,
            'upstream_receipt_sha256': '56d5607f419dc343d7d3d94a50bd1dde8b065a93087e2bab34ddf637f2f753e0'},
        'source_type_alias_map': dict(ALIASES),
        'recognized_optional_suffixes': sorted(OPTIONAL_SUFFIXES),
    })
    for detail in details:
        if not isinstance(detail, dict):
            raise ProfileFailure('E_DETAIL_SHAPE')
        query = detail.get('query')
        tools = detail.get('available_tools')
        calls = detail.get('calls')
        if not isinstance(query, str) or not isinstance(tools, list) or not isinstance(calls, list):
            raise ProfileFailure('E_DETAIL_FIELDS')
        output['detail_rows_seen'] += 1
        tools_by_name: dict[str, list[dict[str, Any]]] = {}
        for tool in tools:
            if not isinstance(tool, dict):
                continue
            name = tool.get('name')
            if isinstance(name, str) and name:
                tools_by_name.setdefault(name, []).append(tool)
        for call in calls:
            output['calls_seen'] += 1
            if not isinstance(call, dict) or not isinstance(call.get('name'), str) or not isinstance(call.get('arguments'), dict):
                output['calls_with_nonobject_arguments'] += 1
                continue
            matches = tools_by_name.get(call['name'], [])
            if not matches:
                output['calls_with_unmatched_tool'] += 1
                continue
            signatures = {_definition_signature(tool) for tool in matches}
            if len(matches) > 1 and len(signatures) > 1:
                output['calls_with_conflicting_duplicate_definition'] += 1
                continue
            if len(matches) > 1:
                output['calls_with_identical_duplicate_definitions'] += 1
            tool = matches[0]
            parameters = tool.get('parameters')
            if not isinstance(parameters, dict):
                continue
            arguments = call['arguments']
            for parameter_name, definition in parameters.items():
                if not isinstance(parameter_name, str):
                    continue
                if not isinstance(definition, dict):
                    output['parameter_definitions_with_unknown_type_label'] += 1
                    if parameter_name in arguments:
                        output['argument_values_seen'] += 1
                        output['argument_declared_type_unknown'] += 1
                        output['argument_unknown_type_label_count'] += 1
                    continue
                expected, optional, _reason = classify_type_label(definition.get('type'))
                if expected is None:
                    output['parameter_definitions_with_unknown_type_label'] += 1
                if parameter_name in arguments:
                    output['argument_values_seen'] += 1
                    if optional:
                        output['argument_optional_alias_seen'] += 1
                    if expected is None:
                        output['argument_declared_type_unknown'] += 1
                        output['argument_unknown_type_label_count'] += 1
                    else:
                        output['argument_alias_counts'][expected] += 1
                        if _matches(expected, arguments[parameter_name]):
                            output['argument_declared_type_match'] += 1
                        else:
                            output['argument_declared_type_mismatch'] += 1
                if 'default' in definition:
                    output['default_values_seen'] += 1
                    if expected is None:
                        output['default_declared_type_unknown'] += 1
                    elif _matches(expected, definition['default']):
                        output['default_declared_type_match'] += 1
                    else:
                        output['default_declared_type_mismatch'] += 1
    return output
