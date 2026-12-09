"""Static AST/source-argument profile for a pinned Multi-IF CSV reference."""
from __future__ import annotations

import ast
import collections
import csv
import hashlib
import io
import json
import os
from pathlib import Path
from typing import Any


ROOT = Path("/opt/huawei/explorer-env/dataset/yyh_arcagi/YUFormer/YuFormer")
CSV_PATH = ROOT / "data/raw/posttrain_eval_research_20261209/multi_if/dataset/0ab97ce0b45c7f57772e8ba2ac1616f4b00bd3aa/multiIF_20241018.csv"
CODE_PATH = ROOT / "data/raw/posttrain_eval_research_20261209/multi_if/code/1cdb53ed18499ad729e0766e5d3099dd5344406f/ifeval.py"
OUT_PATH = Path("/opt/yuformer-build/multi_if_grader_static_profile_v3/output/static_argument_profile.json")
PREFLIGHT_PATH = Path("/opt/yuformer-build/multi_if_grader_static_profile_v3/code_preflight.json")
CSV_BYTES = 7_402_992
CSV_SHA = "6c588af031fe67b17c535b9ba0ccc14a1b9d77b4faf88c294f83aaa5a3000018"
CODE_BYTES = 89_050
CODE_SHA = "61a56d4510a0b8cbacc511d50d4707d20ff72e521d02e29a2898dec69a5507b2"
MAX_CSV_FIELD_CHARS = 1 << 20
MAX_CSV_ROW_BYTES = 2 << 20
MAX_OUTPUT_BYTES = 1 << 20
EXPECTED_ROWS = 4_501
EXPECTED_LANGUAGES = {
    "Chinese": 454, "English": 909, "French": 548, "Hindi": 542,
    "Italian": 493, "Portuguese": 524, "Russian": 515, "Spanish": 516,
}


class ProfileIntegrityError(RuntimeError):
    pass


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        left = _name(node.value)
        return f"{left}.{node.attr}" if left else node.attr
    return None


def _assign_target_names(node: ast.AST) -> set[str]:
    if isinstance(node, ast.Name):
        return {node.id}
    if isinstance(node, ast.Attribute):
        return {node.attr}
    if isinstance(node, (ast.Tuple, ast.List)):
        out: set[str] = set()
        for item in node.elts:
            out.update(_assign_target_names(item))
        return out
    return set()


def _static_string(node: ast.AST, constants: dict[str, str]) -> str:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name) and node.id in constants:
        return constants[node.id]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _static_string(node.left, constants) + _static_string(node.right, constants)
    raise ProfileIntegrityError("E_DYNAMIC_REGISTRY_STRING")


def _static_value(node: ast.AST, constants: dict[str, str]) -> Any:
    if isinstance(node, ast.Constant) and isinstance(node.value, (str, int, float, bool, type(None))):
        return node.value
    if isinstance(node, ast.Name) and node.id in constants:
        return constants[node.id]
    if isinstance(node, (ast.Tuple, ast.List)):
        return [_static_value(value, constants) for value in node.elts]
    if isinstance(node, ast.Dict):
        result = {}
        for key, value in zip(node.keys, node.values):
            if key is None:
                raise ProfileIntegrityError("E_DYNAMIC_STATIC_DICT_KEY")
            result[_static_value(key, constants)] = _static_value(value, constants)
        return result
    raise ProfileIntegrityError("E_DYNAMIC_STATIC_VALUE")


def _node_name(node: ast.AST | None) -> str | None:
    if node is None:
        return None
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _node_name(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    return None


def _is_random_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    name = _node_name(node.func)
    return bool(name and (name == "random" or name.startswith("random.")))


def _signature(method: ast.FunctionDef | ast.AsyncFunctionDef) -> dict[str, Any]:
    args = method.args
    posonly = [arg.arg for arg in args.posonlyargs]
    positional = [arg.arg for arg in args.args]
    if positional and positional[0] in {"self", "cls"}:
        positional = positional[1:]
    posonly = [name for name in posonly if name not in {"self", "cls"}]
    positional = [name for name in positional if name not in {"self", "cls"}]
    kwonly = [arg.arg for arg in args.kwonlyargs]
    var_kw = args.kwarg.arg if args.kwarg else None
    defaults_by_name: dict[str, str] = {}
    positional_defaults = [None] * (len(args.args) - len(args.defaults)) + list(args.defaults)
    for arg, default in zip(args.args, positional_defaults):
        if default is not None:
            defaults_by_name[arg.arg] = "None" if isinstance(default, ast.Constant) and default.value is None else "OTHER"
    for arg, default in zip(args.kwonlyargs, args.kw_defaults):
        if default is not None:
            defaults_by_name[arg.arg] = "None" if isinstance(default, ast.Constant) and default.value is None else "OTHER"
    required = [name for name in positional + kwonly if name not in defaults_by_name]
    random_call = any(_is_random_call(node) for node in ast.walk(method))
    return {
        "accepted_keyword_names": sorted(set(positional + kwonly)),
        "positional_only_names": sorted(posonly),
        "required_keyword_names": sorted(name for name in required if name not in posonly),
        "none_default_names": sorted(name for name, value in defaults_by_name.items() if value == "None"),
        "has_var_keyword": bool(var_kw),
        "var_keyword_name": var_kw,
        "has_random_module_call": random_call,
    }


def _method_lookup(class_name: str, classes: dict[str, ast.ClassDef], seen: set[str] | None = None):
    seen = set() if seen is None else seen
    if class_name in seen or class_name not in classes:
        return None
    seen.add(class_name)
    cls = classes[class_name]
    for item in cls.body:
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == "build_description":
            return item
    for base in cls.bases:
        name = _node_name(base)
        if name:
            method = _method_lookup(name, classes, seen)
            if method is not None:
                return method
    return None


def static_code_profile(source: bytes, source_sha256: str | None = None) -> dict[str, Any]:
    try:
        text = source.decode("utf-8", errors="strict")
        tree = ast.parse(text, filename="ifeval.py", mode="exec")
    except (UnicodeError, SyntaxError):
        raise ProfileIntegrityError("E_GRADER_AST_PARSE") from None

    constants: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            value = node.value
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                for target in targets:
                    for name in _assign_target_names(target):
                        constants.setdefault(name, value.value)

    classes = {node.name: node for node in ast.walk(tree) if isinstance(node, ast.ClassDef)}
    registry_nodes = []
    language_nodes = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            names = set().union(*(_assign_target_names(target) for target in node.targets))
            if "INSTRUCTION_DICT" in names:
                registry_nodes.append(node.value)
            if "LANGUAGE_CODES" in names:
                language_nodes.append(node.value)
        elif isinstance(node, ast.AnnAssign):
            names = _assign_target_names(node.target)
            if "INSTRUCTION_DICT" in names:
                registry_nodes.append(node.value)
            if "LANGUAGE_CODES" in names:
                language_nodes.append(node.value)
    if len(registry_nodes) != 1 or not isinstance(registry_nodes[0], ast.Dict):
        raise ProfileIntegrityError("E_REGISTRY_AST_SHAPE")

    registry: dict[str, str] = {}
    for key_node, value_node in zip(registry_nodes[0].keys, registry_nodes[0].values):
        if key_node is None:
            raise ProfileIntegrityError("E_REGISTRY_DYNAMIC_KEY")
        key = _static_string(key_node, constants)
        if isinstance(value_node, ast.Name):
            cls_name = value_node.id
        elif isinstance(value_node, ast.Constant) and isinstance(value_node.value, str):
            cls_name = value_node.value
        else:
            raise ProfileIntegrityError("E_REGISTRY_DYNAMIC_VALUE")
        registry[key] = cls_name
    if not registry:
        raise ProfileIntegrityError("E_REGISTRY_EMPTY")

    language_assignments = []
    for statement in tree.body:
        if isinstance(statement, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "LANGUAGE_CODES"
                for target in statement.targets):
            language_assignments.append(statement)
    if len(language_assignments) != 1:
        raise ProfileIntegrityError("E_LANGUAGE_CODES_ASSIGNMENT_COUNT")
    language_value = language_assignments[0].value
    if (not isinstance(language_value, ast.Call)
            or not isinstance(language_value.func, ast.Name)
            or language_value.func.id != "MappingProxyType"
            or len(language_value.args) != 1
            or language_value.keywords
            or not isinstance(language_value.args[0], ast.Dict)):
        raise ProfileIntegrityError("E_LANGUAGE_CODES_MAPPING_PROXY_SHAPE")
    language_code_keys: set[str] = set()
    for key in language_value.args[0].keys:
        if key is None:
            raise ProfileIntegrityError("E_LANGUAGE_CODES_DYNAMIC_KEY")
        language_code_keys.add(_static_string(key, constants))

    checker_methods: dict[str, dict[str, Any] | None] = {}
    for checker in sorted(set(registry.values())):
        method = _method_lookup(checker, classes)
        checker_methods[checker] = _signature(method) if method is not None else None

    language_checker = registry.get("language:response_language")
    response_language_method = None
    if language_checker and language_checker in classes:
        method = _method_lookup(language_checker, classes)
        if method is not None:
            response_language_method = _signature(method)

    language_exception_returns_true = False
    language_exception_handlers = 0
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or node.name != "check_following":
            continue
        for part in ast.walk(node):
            if not isinstance(part, ast.ExceptHandler):
                continue
            if _node_name(part.type).split(".")[-1] != "LangDetectException" if part.type else True:
                continue
            language_exception_handlers += 1
            if any(isinstance(ret, ast.Return) and isinstance(ret.value, ast.Constant) and ret.value.value is True
                   for stmt in part.body for ret in ast.walk(stmt)):
                language_exception_returns_true = True

    return {
        "source_sha256": source_sha256 or _sha256(source),
        "source_bytes": len(source),
        "registry": registry,
        "language_code_keys": sorted(language_code_keys),
        "language_code_assignment_count": 1,
        "language_code_container": "MappingProxyType(single_positional_literal_dict_no_keywords)",
        "language_code_assignment_line": language_assignments[0].lineno,
        "checker_methods": checker_methods,
        "response_language_checker": language_checker,
        "response_language_build_description_signature": response_language_method,
        "langdetect_exception_handler_count": language_exception_handlers,
        "langdetect_exception_returns_true": language_exception_returns_true,
        "static_only": True,
        "upstream_code_executed": False,
    }


def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ProfileIntegrityError("E_DUPLICATE_JSON_KEY")
        result[key] = value
    return result


def _reject_constant(_value: str) -> None:
    raise ProfileIntegrityError("E_NONFINITE_JSON")


def strict_json(value: str) -> Any:
    try:
        return json.loads(value, object_pairs_hook=_unique_pairs, parse_constant=_reject_constant)
    except ProfileIntegrityError:
        raise
    except (json.JSONDecodeError, UnicodeError):
        raise ProfileIntegrityError("E_CSV_JSON") from None


def decode_kwarg_entries(value: str) -> list[dict[str, Any]]:
    outer = strict_json(value)
    if not isinstance(outer, list):
        raise ProfileIntegrityError("E_KWARGS_OUTER_SHAPE")
    result = []
    for item in outer:
        decoded = strict_json(item) if isinstance(item, str) else item
        if not isinstance(decoded, dict):
            raise ProfileIntegrityError("E_KWARGS_ENTRY_SHAPE")
        result.append(decoded)
    return result


def compatibility(method: dict[str, Any] | None, kwargs: dict[str, Any]) -> tuple[str, list[str], list[str]]:
    if method is None:
        return "unknown_method", sorted(kwargs), []
    accepted = set(method["accepted_keyword_names"])
    positional_only = set(method["positional_only_names"])
    required = set(method["required_keyword_names"])
    unknown = sorted(key for key in kwargs if key not in accepted and not method["has_var_keyword"])
    positional_only_passed = sorted(key for key in kwargs if key in positional_only)
    missing = sorted(required - set(kwargs))
    if unknown or positional_only_passed or missing:
        return "incompatible", sorted(set(unknown + positional_only_passed)), missing
    return ("syntactic_kwargs_accepted_with_varkw" if method["has_var_keyword"] else "compatible"), [], []


def analyze_rows(csv_bytes: bytes, code_profile: dict[str, Any], *,
                 expected_rows: int = EXPECTED_ROWS,
                 expected_languages: dict[str, int] = EXPECTED_LANGUAGES,
                 check_source_pin: bool = True,
                 source_sha256: str | None = None) -> dict[str, Any]:
    actual_csv_sha = source_sha256 or (_sha256(csv_bytes) if check_source_pin else None)
    if check_source_pin and (len(csv_bytes) != CSV_BYTES or actual_csv_sha != CSV_SHA):
        raise ProfileIntegrityError("E_REFERENCE_BYTES_OR_SHA")
    counters: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    by_language: dict[str, dict[str, Any]] = collections.defaultdict(lambda: {
        "rows": 0, "turns_present": collections.Counter(),
        "turns_missing": collections.Counter(), "constraints": collections.Counter(),
        "response_language_values": collections.Counter(),
        "response_language_code_membership": collections.Counter(),
    })
    checker_stats: dict[str, dict[str, Any]] = collections.defaultdict(lambda: {
        "occurrences": 0, "compatible": 0, "accepted_with_varkw": 0,
        "incompatible": 0, "unknown_method": 0, "unknown_kwarg_keys": collections.Counter(),
        "missing_required_keys": collections.Counter(),
    })
    random_fallback_stats: dict[str, dict[str, collections.Counter]] = collections.defaultdict(
        lambda: collections.defaultdict(collections.Counter))
    issue_cases: dict[str, list[str]] = collections.defaultdict(list)
    language_code_keys = set(code_profile["language_code_keys"])
    registry = code_profile["registry"]
    methods = code_profile["checker_methods"]
    rows = 0
    constraints_total = 0
    max_field_chars = 0
    reader = csv.DictReader(io.StringIO(csv_bytes.decode("utf-8", errors="strict"), newline=""))
    required_headers = {"key", "language", "turn_1_prompt", "turn_1_instruction_id_list", "turn_1_kwargs",
                        "turn_2_prompt", "turn_2_instruction_id_list", "turn_2_kwargs",
                        "turn_3_prompt", "turn_3_instruction_id_list", "turn_3_kwargs"}
    if reader.fieldnames is None or not required_headers.issubset(reader.fieldnames):
        raise ProfileIntegrityError("E_CSV_HEADER")
    for row in reader:
        rows += 1
        if None in row or set(row) != set(reader.fieldnames):
            raise ProfileIntegrityError("E_CSV_ROW_SHAPE")
        max_field_chars = max(max_field_chars, *(len(value) for value in row.values()))
        if max_field_chars > MAX_CSV_FIELD_CHARS or sum(len(v.encode("utf-8")) for v in row.values()) > MAX_CSV_ROW_BYTES:
            raise ProfileIntegrityError("E_CSV_ROW_LIMIT")
        language = row["language"]
        if language not in expected_languages or not row["key"]:
            raise ProfileIntegrityError("E_CSV_LANGUAGE_OR_KEY")
        by_language[language]["rows"] += 1
        for turn in (1, 2, 3):
            prefix = f"turn_{turn}_"
            present = row[prefix + "prompt"] not in {"", "None", "null"}
            if not present:
                by_language[language]["turns_missing"][str(turn)] += 1
                continue
            prompt = strict_json(row[prefix + "prompt"])
            if not isinstance(prompt, dict) or prompt.get("role") != "user" or not isinstance(prompt.get("content"), str):
                raise ProfileIntegrityError("E_PROMPT_SCHEMA")
            ids = strict_json(row[prefix + "instruction_id_list"])
            if not isinstance(ids, list) or any(not isinstance(item, str) for item in ids):
                raise ProfileIntegrityError("E_INSTRUCTION_IDS_SCHEMA")
            kwargs = decode_kwarg_entries(row[prefix + "kwargs"])
            if len(ids) != len(kwargs):
                raise ProfileIntegrityError("E_ID_KWARGS_LENGTH")
            by_language[language]["turns_present"][str(turn)] += 1
            by_language[language]["constraints"][str(turn)] += len(ids)
            for instruction_id, params in zip(ids, kwargs):
                constraints_total += 1
                counters["instruction_occurrences"][instruction_id] += 1
                checker = registry.get(instruction_id)
                if checker is None:
                    counters["registry_missing_instruction"][instruction_id] += 1
                    case_hash = _sha256((row["key"] + f"\0{turn}\0{instruction_id}\0registry_missing").encode())
                    if len(issue_cases["registry_missing"]) < 3:
                        issue_cases["registry_missing"].append(case_hash)
                    continue
                method = methods.get(checker)
                outcome, unexpected, missing = compatibility(method, params)
                stats = checker_stats[checker]
                stats["occurrences"] += 1
                if outcome == "compatible":
                    stats["compatible"] += 1
                elif outcome == "syntactic_kwargs_accepted_with_varkw":
                    stats["accepted_with_varkw"] += 1
                else:
                    stats[outcome] += 1
                for name in unexpected:
                    stats["unknown_kwarg_keys"][name] += 1
                for name in missing:
                    stats["missing_required_keys"][name] += 1
                if outcome in {"incompatible", "unknown_method"}:
                    issue = "signature_incompatible:" + checker
                    case_hash = _sha256((row["key"] + f"\0{turn}\0{instruction_id}\0{issue}").encode())
                    if len(issue_cases[issue]) < 3:
                        issue_cases[issue].append(case_hash)

                if checker == code_profile["response_language_checker"]:
                    if "language" not in params:
                        by_language[language]["response_language_code_membership"]["missing"] += 1
                        value_key = "<missing>"
                    elif params["language"] is None:
                        by_language[language]["response_language_code_membership"]["null"] += 1
                        value_key = "<null>"
                    elif isinstance(params["language"], str):
                        value_key = params["language"]
                        membership = "in_LANGUAGE_CODES" if value_key in language_code_keys else "not_in_LANGUAGE_CODES"
                        by_language[language]["response_language_code_membership"][membership] += 1
                    else:
                        value_key = "<non_string:" + type(params["language"]).__name__ + ">"
                        by_language[language]["response_language_code_membership"]["non_string"] += 1
                    by_language[language]["response_language_values"][value_key] += 1
                    if value_key not in language_code_keys:
                        case_hash = _sha256((row["key"] + f"\0{turn}\0{instruction_id}\0language_value").encode())
                        issue = "response_language_value_not_in_codes"
                        if len(issue_cases[issue]) < 3:
                            issue_cases[issue].append(case_hash)

                if method and method["has_random_module_call"]:
                    for parameter in method["none_default_names"]:
                        if parameter not in params:
                            random_fallback_stats[checker][parameter]["missing"] += 1
                        elif params[parameter] is None:
                            random_fallback_stats[checker][parameter]["explicit_null"] += 1
                        else:
                            random_fallback_stats[checker][parameter]["non_null"] += 1
    if rows != expected_rows:
        raise ProfileIntegrityError("E_REFERENCE_ROW_TOTAL")
    if {lang: int(item["rows"]) for lang, item in by_language.items()} != expected_languages:
        raise ProfileIntegrityError("E_LANGUAGE_ROW_TOTALS")

    normalized_langs = {}
    for language, item in by_language.items():
        normalized_langs[language] = {
            "rows": item["rows"],
            "turns_present": dict(item["turns_present"]),
            "turns_missing": dict(item["turns_missing"]),
            "constraints_by_turn": dict(item["constraints"]),
            "response_language_kwargs_value_counts": dict(sorted(item["response_language_values"].items())),
            "response_language_membership_counts": dict(item["response_language_code_membership"]),
        }
    normalized_checker = {}
    for checker, stats in checker_stats.items():
        normalized_checker[checker] = {
            "signature": methods.get(checker),
            "occurrences": stats["occurrences"], "compatible": stats["compatible"],
            "syntactic_kwargs_accepted_with_varkw": stats["accepted_with_varkw"],
            "incompatible": stats["incompatible"], "unknown_method": stats["unknown_method"],
            "unexpected_kwarg_key_counts": dict(sorted(stats["unknown_kwarg_keys"].items())),
            "missing_required_parameter_counts": dict(sorted(stats["missing_required_keys"].items())),
        }
    normalized_random = {}
    for checker, params in random_fallback_stats.items():
        normalized_random[checker] = {name: dict(counts) for name, counts in sorted(params.items())}
    normalized_instruction = dict(sorted(counters["instruction_occurrences"].items()))
    normalized_missing = dict(sorted(counters["registry_missing_instruction"].items()))
    return {
        "rows": rows,
        "constraints_total": constraints_total,
        "max_field_characters": max_field_chars,
        "language_cohorts": dict(sorted(normalized_langs.items())),
        "instruction_occurrences": normalized_instruction,
        "registry_missing_instruction_counts": normalized_missing,
        "checker_signature_compatibility": dict(sorted(normalized_checker.items())),
        "random_none_default_fallback_potential_counts": dict(sorted(normalized_random.items())),
        "case_hashes_max_3_per_issue": dict(sorted(issue_cases.items())),
    }


def build_result_from_preflight(csv_bytes: bytes, code_preflight: dict[str, Any], *,
                                csv_sha256: str) -> dict[str, Any]:
    actual_csv_sha = csv_sha256 or _sha256(csv_bytes)
    code_source = code_preflight.get("source")
    code_profile = code_preflight.get("static_profile")
    if (not isinstance(code_source, dict) or not isinstance(code_profile, dict)
            or code_source.get("bytes") != CODE_BYTES or code_source.get("sha256") != CODE_SHA
            or code_profile.get("source_sha256") != CODE_SHA):
        raise ProfileIntegrityError("E_GRADER_SOURCE_PIN")
    data_profile = analyze_rows(csv_bytes, code_profile, source_sha256=actual_csv_sha)
    return {
        "schema_version": 1,
        "status": "COMPLETE_STATIC_GRADER_ARGUMENT_PROFILE_NOT_RUNTIME_PARITY",
        "dataset": {"name": "facebook/Multi-IF", "revision": "0ab97ce0b45c7f57772e8ba2ac1616f4b00bd3aa",
                    "license": "CC-BY-NC-2.0", "use": "evaluation/reference only; not training",
                    "bytes": len(csv_bytes), "sha256": actual_csv_sha, "rows": data_profile["rows"]},
        "grader_source": {"revision": "1cdb53ed18499ad729e0766e5d3099dd5344406f",
                           **code_source, **code_profile,
                           "preflight_path": str(PREFLIGHT_PATH),
                           "preflight_status": code_preflight.get("status"),
                           "preflight_sha256": code_preflight.get("preflight_sha256")},
        "input_profile": data_profile,
        "upstream_code_imported_or_executed": False,
        "dependencies_installed": False,
        "model_scored": False,
        "training_allowed": False,
        "split_created": False,
        "v5_and_heldout_read": False,
        "cross_v5_contamination": "UNKNOWN_NOT_SCANNED",
        "heldout_contamination": "UNKNOWN_NOT_SCANNED",
        "interpretation_limits": [
            "AST signatures and source branches do not prove runtime parity or actual checker outcomes.",
            "A response-language code absent from LANGUAGE_CODES is a potential source-level incompatibility; actual Chinese examples are not automatically declared failed.",
            "LangDetectException returning true is a potential permissive exception path, not evidence that it occurred.",
            "Missing/None kwargs to a build_description with random.* calls are only potential nondeterminism inputs; no random call was made.",
        ],
    }


def publish_result(path: Path, result: dict[str, Any]) -> tuple[int, str]:
    payload = (json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    if len(payload) > MAX_OUTPUT_BYTES:
        raise ProfileIntegrityError("E_OUTPUT_BYTE_CAP")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    return len(payload), _sha256(payload)
