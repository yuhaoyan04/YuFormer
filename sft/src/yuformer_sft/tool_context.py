"""Versioned supplemental tool definitions shared by SFT packing and generation."""
from __future__ import annotations

import copy
import hashlib
import json
import math
from typing import Any

RECIPE = "yuformer-tool-context-record-to-messages-v5"
MARKER = "\n\n<ToolDefinitionsV4>\n"
END_MARKER = "\n</ToolDefinitionsV4>"


class UnsupportedToolSchema(ValueError):
    """The source schema is outside the deliberately supported subset."""


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _definition_context_json(value: Any) -> str:
    return (_canonical(value).replace("<", "\\u003c")
            .replace(">", "\\u003e").replace("&", "\\u0026")
            .replace("'", "\\u0027"))


RECIPE_SPEC = {
    "schema": "yuformer_tool_context_recipe_spec_v1",
    "name": RECIPE,
    "version": 5,
    "markers": {"start": MARKER, "end": END_MARKER},
    "definition_json": "canonical JSON with ensure_ascii=False then HTML-safe escapes for less-than,greater-than,ampersand,apostrophe; no frozen chat control tokens in definitions",
    "schema_subset": {
        "entry": "{type:function,function:{name,description?,parameters}}",
        "parameters": "object with properties, required?, additionalProperties:false-or-omitted",
        "properties": "primitive string,integer,number,boolean with optional text description",
        "unsupported": ["$ref", "union", "nested", "array", "null", "defaults", "coercion", "unknown-fields"],
    },
    "call_validation": "tool_calls-list-or-null; declared-name; strict-JSON-object; duplicate-key-reject; NaN-Infinity-overflow-reject; required-keys; no-extra-keys; primitive-types",
    "insertion": "append-once-to-leading-system-or-prepend-system; an existing block must be unique, exact, and final-suffix; marker literals inside serialized schema are rejected",
    "unchanged": "no supplemental definitions preserves messages only when no structured calls; schema-less structured calls reject; nonempty definitions always bind recipe",
    "identity": "sha256-of-canonical-RECIPE_SPEC; implementation-source-sha-is-separately-pinned-by-run",
}
RECIPE_SPEC_BYTES = _canonical(RECIPE_SPEC).encode("utf-8")
RECIPE_BINDING = {
    "name": RECIPE,
    "hash_kind": "canonical_recipe_spec_sha256",
    "sha256": hashlib.sha256(RECIPE_SPEC_BYTES).hexdigest(),
}


def _reject_constant(token: str):
    raise ValueError("non-finite JSON constant: " + token)


def _finite_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("non-finite JSON number")
    return value


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON object key")
        result[key] = value
    return result


def _strict_arguments(value: Any) -> dict[str, Any]:
    if isinstance(value, str):
        try:
            value = json.loads(value, object_pairs_hook=_unique_object,
                               parse_constant=_reject_constant, parse_float=_finite_float)
        except (json.JSONDecodeError, ValueError, RecursionError):
            raise UnsupportedToolSchema("tool arguments are not strict finite JSON") from None
    if not isinstance(value, dict):
        raise UnsupportedToolSchema("tool arguments must be a JSON object")
    for item in value.values():
        if isinstance(item, float) and not math.isfinite(item):
            raise UnsupportedToolSchema("tool argument contains a non-finite number")
    return value


def _validate_definitions(definitions: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(definitions, list):
        raise UnsupportedToolSchema("tool definitions must be a list")
    declared: dict[str, dict[str, Any]] = {}
    for entry in definitions:
        if not isinstance(entry, dict) or set(entry) - {"type", "function"} or entry.get("type") != "function":
            raise UnsupportedToolSchema("only typed function definitions are supported")
        function = entry.get("function")
        if not isinstance(function, dict) or set(function) - {"name", "description", "parameters"}:
            raise UnsupportedToolSchema("unsupported function definition fields")
        name, description, params = function.get("name"), function.get("description", ""), function.get("parameters")
        if not isinstance(name, str) or not name or name in declared or not isinstance(description, str):
            raise UnsupportedToolSchema("invalid or duplicate function name/description")
        if not isinstance(params, dict) or set(params) - {"type", "properties", "required", "additionalProperties"}:
            raise UnsupportedToolSchema("unsupported parameter schema fields")
        props, required = params.get("properties"), params.get("required", [])
        if params.get("type") != "object" or not isinstance(props, dict) or not isinstance(required, list):
            raise UnsupportedToolSchema("parameters must be a supported object schema")
        if params.get("additionalProperties", False) is not False:
            raise UnsupportedToolSchema("additionalProperties must be false or omitted")
        if (any(not isinstance(key, str) for key in props)
                or any(not isinstance(key, str) or key not in props for key in required)
                or len(set(required)) != len(required)):
            raise UnsupportedToolSchema("invalid property names or required list")
        for key, prop in props.items():
            if (not isinstance(prop, dict) or set(prop) - {"type", "description"}
                    or not isinstance(prop.get("type"), str)
                    or prop.get("type") not in {"string", "integer", "number", "boolean"}
                    or not isinstance(prop.get("description", ""), str)):
                raise UnsupportedToolSchema("property schema is outside the supported primitive subset")
        declared[name] = function
    return declared


def _validate_calls(messages: list[dict[str, Any]], declared: dict[str, dict[str, Any]]) -> None:
    for message in messages:
        if message.get("role") != "assistant":
            continue
        calls = message.get("tool_calls")
        if calls is None:
            continue
        if not isinstance(calls, list):
            raise UnsupportedToolSchema("assistant tool_calls must be a list")
        for call in calls:
            function = call.get("function") if isinstance(call, dict) else None
            name = function.get("name") if isinstance(function, dict) else None
            if not isinstance(name, str) or name not in declared:
                raise UnsupportedToolSchema("tool call names an undeclared function")
            args = _strict_arguments(function.get("arguments", {}))
            params = declared[name]["parameters"]
            props, required = params["properties"], params.get("required", [])
            if any(key not in props for key in args) or any(key not in args for key in required):
                raise UnsupportedToolSchema("arguments do not satisfy property/required subset")
            for key, value in args.items():
                kind = props[key]["type"]
                valid = ((kind == "string" and isinstance(value, str))
                         or (kind == "boolean" and isinstance(value, bool))
                         or (kind == "integer" and isinstance(value, int) and not isinstance(value, bool))
                         or (kind == "number" and isinstance(value, int) and not isinstance(value, bool))
                         or (kind == "number" and isinstance(value, float) and math.isfinite(value)))
                if not valid:
                    raise UnsupportedToolSchema("argument type does not match supported primitive type")


def _existing_context_is_exact(content: str, context: str) -> bool:
    marker_count = content.count(MARKER)
    end_count = content.count(END_MARKER)
    if marker_count == 0 and end_count == 0:
        return False
    if marker_count != 1 or end_count != 1 or not content.endswith(context):
        raise UnsupportedToolSchema("system tool-context marker is duplicate, conflicting, or not final")
    return True


def _has_reserved_marker(value: Any) -> bool:
    if isinstance(value, str):
        return MARKER in value or END_MARKER in value
    if isinstance(value, list):
        return any(_has_reserved_marker(item) for item in value)
    if isinstance(value, dict):
        return any(_has_reserved_marker(key) or _has_reserved_marker(item) for key, item in value.items())
    return False


def record_to_messages(record: dict[str, Any]) -> list[dict[str, Any]]:
    """Copy messages and append supplemental schemas as model-visible context."""
    messages = record.get("messages")
    if not isinstance(messages, list) or not all(isinstance(message, dict) for message in messages):
        raise ValueError("record messages must be a list of objects")
    result = copy.deepcopy(messages)
    metadata = record.get("metadata")
    definitions = metadata.get("source_tool_schemas") if isinstance(metadata, dict) else None
    for message in result:
        calls = message.get("tool_calls")
        if calls is not None and not isinstance(calls, list):
            raise UnsupportedToolSchema("tool_calls must be a list or null")
    if definitions is None or definitions == []:
        if any(message.get("tool_calls") for message in result):
            raise UnsupportedToolSchema("structured tool calls require bound source_tool_schemas")
        return result
    declared = _validate_definitions(definitions)
    _validate_calls(result, declared)
    definition_json = _definition_context_json(definitions)
    if _has_reserved_marker(definitions):
        raise UnsupportedToolSchema("definition text contains reserved context markers")
    context = MARKER + definition_json + END_MARKER
    if result and result[0].get("role") == "system":
        content = result[0].get("content", "")
        if not isinstance(content, str):
            raise ValueError("system content must be text")
        if _existing_context_is_exact(content, context):
            return result
        result[0]["content"] = content + context
    else:
        result.insert(0, {"role": "system", "content": context})
    return result


def _compatible_recipe(value: Any, where: str) -> bool:
    if value is None:
        return False
    if value != RECIPE_BINDING:
        raise ValueError(where + " binds an incompatible record-to-messages recipe")
    return True


def prepare_record(record: dict[str, Any], input_identity: Any) -> tuple[dict[str, Any], Any]:
    """Main build_packs hook with idempotent schema binding and count semantics."""
    if not isinstance(record, dict):
        raise ValueError("record must be an object")
    prepared = dict(record)
    if isinstance(record.get("metadata"), dict):
        prepared["metadata"] = dict(record["metadata"])
    metadata = prepared.get("metadata")
    metadata_recipe = metadata.get("record_to_messages_recipe") if isinstance(metadata, dict) else None
    identity_recipe = input_identity.get("record_to_messages_recipe") if isinstance(input_identity, dict) else None
    metadata_has_recipe = _compatible_recipe(metadata_recipe, "record metadata")
    identity_has_recipe = _compatible_recipe(identity_recipe, "pack input identity")
    definitions = metadata.get("source_tool_schemas") if isinstance(metadata, dict) else None
    has_supplemental_definitions = isinstance(definitions, list) and bool(definitions)
    before = record.get("messages")
    messages = record_to_messages(record)
    messages_changed = messages != before
    must_bind = has_supplemental_definitions or metadata_has_recipe or identity_has_recipe
    if messages_changed:
        if not isinstance(metadata, dict):
            raise ValueError("conditioned record requires metadata")
        prepared["messages"] = messages
        metadata.pop("token_count", None)
        metadata.pop("assistant_target_tokens", None)
    if not must_bind:
        return prepared, input_identity
    if not isinstance(metadata, dict) or not isinstance(input_identity, dict):
        raise ValueError("recipe-bound record and pack identity must be objects")
    identity = dict(input_identity)
    identity["record_to_messages_recipe"] = dict(RECIPE_BINDING)
    metadata["record_to_messages_recipe"] = dict(RECIPE_BINDING)
    return prepared, identity
