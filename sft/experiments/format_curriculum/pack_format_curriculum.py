#!/usr/bin/env python3
"""Verify and pack a Root-pinned procedural SFT diagnostic; never release data."""
import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import uuid
from collections import Counter
from pathlib import Path


PLAN_SCHEMA = "yuformer.sft-format-pack-plan.v1"
TRAIN_COUNT = 8192
VALIDATION_COUNT = 512
SEED = 20261215
SEQ_LEN = 512
ALIGNMENT_PACKS = 8
MAX_INPUT_BYTES = 32 << 20
MAX_ROW_BYTES = 4096
MAX_OUTPUT_READ_BYTES = 256 << 20
MAX_PACK_STEPS = 256
DIAGNOSTIC_POLICY = "512_RECORDS_DISJOINT_NO_64_EVAL_FAMILY"
STAGE_RECIPE = "single_final_exact_oracle_v1"
FORMAT_ORDER = ("integer", "result_line", "json", "tagged")
LANGUAGE_ORDER = ("en", "zh")


def _sha_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def _sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _stat_identity(st):
    return [st.st_dev, st.st_ino, st.st_size, st.st_mode, st.st_nlink,
            st.st_mtime_ns, st.st_ctime_ns]


def _identity_of_path(path):
    return _stat_identity(os.stat(path, follow_symlinks=False))


def _unique_pairs(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate JSON object key")
        obj[key] = value
    return obj


def _reject_constant(_value):
    raise ValueError("nonfinite JSON constant")


def _read_pinned_bytes(descriptor, *, cap):
    """Read one fixed regular input through one O_NOFOLLOW descriptor pass."""
    if not isinstance(descriptor, dict) or set(descriptor) != {"path", "size_bytes", "sha256", "identity"}:
        raise ValueError("input descriptor schema mismatch")
    path = Path(descriptor["path"])
    size = descriptor["size_bytes"]
    expected_identity = descriptor["identity"]
    expected_sha = descriptor["sha256"]
    if (not path.is_absolute() or type(size) is not int or size <= 0 or size > cap
            or type(expected_identity) is not list or len(expected_identity) != 7
            or any(type(x) is not int or x < 0 for x in expected_identity)
            or expected_identity[2] != size or expected_identity[4] != 1
            or not isinstance(expected_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_sha)):
        raise ValueError("input descriptor fields invalid")
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags)
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
            raise ValueError("input must be a single-link regular file")
        if _stat_identity(before) != expected_identity:
            raise ValueError("input FD identity differs from Root grant")
        chunks = []
        digest = hashlib.sha256()
        total = 0
        while total < size:
            block = os.read(fd, min(1 << 20, size - total))
            if not block:
                break
            total += len(block)
            if total > cap:
                raise ValueError("input byte cap exceeded")
            digest.update(block)
            chunks.append(block)
        after = os.fstat(fd)
        if total != size or _stat_identity(after) != expected_identity or digest.hexdigest() != expected_sha:
            raise ValueError("input size/hash/FD identity changed during one-pass read")
        try:
            path_after = os.stat(path, follow_symlinks=False)
        except OSError as exc:
            raise ValueError("input path changed after read") from exc
        if _stat_identity(path_after) != expected_identity:
            raise ValueError("input path no longer names the granted inode")
        return b"".join(chunks)
    finally:
        os.close(fd)


def _read_plan(plan_path, expected_sha):
    descriptor = Path(plan_path)
    if not descriptor.is_absolute() or descriptor.is_symlink():
        raise ValueError("plan path must be absolute and nonsymlink")
    before = descriptor.stat()
    if not stat.S_ISREG(before.st_mode) or before.st_size > 64 << 10:
        raise ValueError("plan must be a bounded regular file")
    raw = descriptor.read_bytes()
    if len(raw) != before.st_size or _sha_bytes(raw) != expected_sha:
        raise ValueError("plan bytes do not match its root-pinned hash")
    after = descriptor.stat()
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
            after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns):
        raise ValueError("plan changed during read")
    return json.loads(raw, object_pairs_hook=_unique_pairs, parse_constant=_reject_constant), raw


def _validate_plan(plan, worker_path):
    keys = {"schema", "worker_sha256", "inputs", "source_id", "source_revision",
            "license_id", "generator_sha256", "seed", "train_records",
            "validation_records", "languages", "seq_len", "alignment_packs",
            "global_packs_per_update", "input_identity", "output_dir"}
    if not isinstance(plan, dict) or set(plan) != keys or plan.get("schema") != PLAN_SCHEMA:
        raise ValueError("Root pack plan schema mismatch")
    if _sha_file(worker_path) != plan["worker_sha256"]:
        raise ValueError("worker source pin mismatch")
    if (type(plan["seed"]) is not int or plan["seed"] != SEED
            or type(plan["train_records"]) is not int or plan["train_records"] != TRAIN_COUNT
            or type(plan["validation_records"]) is not int or plan["validation_records"] != VALIDATION_COUNT
            or type(plan["seq_len"]) is not int or plan["seq_len"] != SEQ_LEN
            or type(plan["alignment_packs"]) is not int or plan["alignment_packs"] != ALIGNMENT_PACKS):
        raise ValueError("fixed curriculum geometry changed")
    batch = plan["global_packs_per_update"]
    if type(batch) is not int or batch < 1 or batch > 64:
        raise ValueError("explicit global packs/update must be a small positive integer")
    if plan["languages"] != list(LANGUAGE_ORDER):
        raise ValueError("this corpus identity requires balanced explicit en/zh metadata")
    for field in ("source_id", "license_id"):
        if not isinstance(plan[field], str) or not plan[field].strip():
            raise ValueError("source and license assertions must be supplied explicitly")
    for field in ("source_revision", "generator_sha256"):
        if not isinstance(plan[field], str) or not re.fullmatch(r"[0-9a-f]{64}", plan[field]):
            raise ValueError("generator/source identity must be lowercase SHA-256")
    if plan["source_revision"] != plan["generator_sha256"]:
        raise ValueError("procedural source revision must identify the exact generator")
    expected_identity = {
        "stage_recipe_id": STAGE_RECIPE,
        "heldout_policy": DIAGNOSTIC_POLICY,
        "posttrain_lineage_status": "UNBOUND_SYNTHETIC_CANDIDATE",
    }
    if not isinstance(plan["input_identity"], dict):
        raise ValueError("input identity must be an object")
    if any(plan["input_identity"].get(key) != value for key, value in expected_identity.items()):
        raise ValueError("input identity must preserve explicit unbound diagnostic status")
    if "posttrain_lineage" in plan["input_identity"]:
        raise ValueError("synthetic pack must not claim formal posttrain lineage")
    inputs = plan["inputs"]
    if not isinstance(inputs, dict) or set(inputs) != {"train_jsonl", "validation_jsonl", "tokenizer_json"}:
        raise ValueError("exactly three pinned input descriptors are required")
    descriptors = list(inputs.values())
    if sum(item.get("size_bytes", 0) for item in descriptors) > MAX_INPUT_BYTES:
        raise ValueError("combined input byte cap exceeds 32 MiB")
    paths = [item.get("path") for item in descriptors]
    if len(set(paths)) != 3:
        raise ValueError("train, validation, and tokenizer must be distinct exact files")
    identities = [tuple(item.get("identity", [])[0:2]) for item in descriptors]
    if len(set(identities)) != 3:
        raise ValueError("input descriptors alias the same device/inode")
    output = Path(plan["output_dir"])
    if (not output.is_absolute() or output.exists() or output.is_symlink()
            or not output.parent.is_dir() or output.parent.is_symlink()):
        raise ValueError("output must be a new leaf under an existing nonsymlink parent")
    return batch


def _read_jsonl_once(raw, descriptor, *, expected_count):
    if len(raw) != descriptor["size_bytes"] or not raw.endswith(b"\n"):
        raise ValueError("JSONL byte count or final newline is invalid")
    rows = []
    for line_number, line in enumerate(raw.splitlines(keepends=True), 1):
        if len(line) > MAX_ROW_BYTES or line in {b"\n", b"\r\n"}:
            raise ValueError("blank or oversized JSONL row")
        try:
            row = json.loads(line, object_pairs_hook=_unique_pairs, parse_constant=_reject_constant)
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            raise ValueError(f"malformed JSONL row {line_number}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"JSONL row {line_number} is not an object")
        rows.append(row)
    if len(rows) != expected_count:
        raise ValueError("JSONL row count differs from exact grant")
    return rows


def _tokenizer_from_controlled_bytes(raw, tokenizer_from_bytes):
    if not isinstance(raw, bytes) or not callable(tokenizer_from_bytes):
        raise ValueError("tokenizer must be constructed from bytes read under its exact Root descriptor")
    return tokenizer_from_bytes(raw.decode("utf-8"))


def _family_sha(a, operator, b):
    operands = [a, b]
    if operator in {"+", "*"}:
        operands.sort()
    raw = json.dumps({"operator": operator, "operands": operands}, sort_keys=True,
                     separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return _sha_bytes(raw)


def _diagnostic_family_hashes():
    state = 0
    result = set()
    for i in range(64):
        state = (1664525 * state + 1013904223) & 0xFFFFFFFF
        a = 2 + state % 97
        state = (1664525 * state + 1013904223) & 0xFFFFFFFF
        b = 1 + state % 89
        op = ("+", "-", "*")[i % 3]
        result.add(_family_sha(a, op, b))
    return result


def _expected_system(language, style):
    values = {
        "en": {
            "integer": "Compute the result. Reply with the integer only.",
            "result_line": "Compute the result. Reply exactly as Result: followed by the integer, with nothing else.",
            "json": 'Compute the result. Reply as a JSON object with exactly one integer field named "answer".',
            "tagged": "Compute the result. Reply exactly as <answer>integer</answer>, with nothing else.",
        },
        "zh": {
            "integer": "计算结果。只回复整数。",
            "result_line": "计算结果。只按 Result: 后接整数的格式回复，不要添加其他内容。",
            "json": '计算结果。只回复 JSON 对象，且仅含字段 "answer"，其值必须为整数。',
            "tagged": "计算结果。只按 <answer>整数</answer> 格式回复，不要添加其他内容。",
        },
    }
    return values[language][style]


def _decode_question(text, language):
    patterns = {
        "en": re.compile(r"What is (\d+) ([+*\-]) (\d+)\?"),
        "zh": re.compile(r"计算 (\d+) ([+*\-]) (\d+) 的结果是多少？"),
    }
    match = patterns[language].fullmatch(text)
    if not match:
        raise ValueError("question text differs from the pinned simple arithmetic grammar")
    return int(match.group(1)), match.group(2), int(match.group(3))


def _verify_answer(text, style, expected):
    if style == "integer":
        return text == str(expected)
    if style == "result_line":
        return text == f"Result: {expected}"
    if style == "tagged":
        return text == f"<answer>{expected}</answer>"
    if style == "json":
        try:
            obj = json.loads(text, object_pairs_hook=_unique_pairs, parse_constant=_reject_constant)
        except (json.JSONDecodeError, ValueError):
            return False
        if not isinstance(obj, dict):
            return False
        return set(obj) == {"answer"} and type(obj["answer"]) is int and obj["answer"] == expected
    raise ValueError("unknown response format")


def _verify_record(record, split, plan, validate_record):
    top_keys = {"sample_id", "source", "source_revision", "license", "split", "messages", "metadata"}
    if set(record) != top_keys:
        raise ValueError("record fields differ from procedural candidate schema")
    meta_keys = {"use", "quality", "source_id", "source_asset_sha256", "provenance_status",
                 "algorithm_sha256", "question_family_sha256", "language", "response_format",
                 "requires_math_verification"}
    if not isinstance(record["metadata"], dict) or set(record["metadata"]) != meta_keys:
        raise ValueError("record metadata fields differ from procedural generator contract")
    if validate_record(record):
        raise ValueError("record fails the Main SFT record contract")
    meta = record["metadata"]
    if (record["source"] != plan["source_id"] or record["source_revision"] != plan["source_revision"]
            or record["license"] != plan["license_id"] or record["split"] != split
            or meta["source_id"] != plan["source_id"]
            or meta["source_asset_sha256"] != plan["generator_sha256"]
            or meta["algorithm_sha256"] != plan["generator_sha256"]
            or meta["provenance_status"] != "CALLER_SOURCE_AND_LICENSE_UNVERIFIED_DIAGNOSTIC_ONLY"
            or meta["use"] != "sft_math" or meta["quality"] != {
                "decision": "candidate", "reasons": ["procedural_synthetic_diagnostic"]}
            or meta["requires_math_verification"] is not True):
        raise ValueError("record provenance or diagnostic-candidate identity mismatch")
    messages = record["messages"]
    if (not isinstance(messages, list) or len(messages) != 3
            or [row.get("role") for row in messages] != ["system", "user", "assistant"]
            or any("reasoning_content" in row or "tool_calls" in row or "tool_call_id" in row for row in messages)):
        raise ValueError("curriculum rows must be exactly system/user/single-final-assistant without CoT/tools")
    language = meta["language"]
    style = meta["response_format"]
    if language not in LANGUAGE_ORDER or style not in FORMAT_ORDER:
        raise ValueError("language or response format outside the curriculum roster")
    if messages[0].get("content") != _expected_system(language, style):
        raise ValueError("system format instruction does not match explicit metadata")
    a, op, b = _decode_question(messages[1].get("content", ""), language)
    expected = {"+": a + b, "-": a - b, "*": a * b}[op]
    if not _verify_answer(messages[2].get("content", ""), style, expected):
        raise ValueError("record answer fails independent Python-integer oracle or exact format")
    family = _family_sha(a, op, b)
    if meta["question_family_sha256"] != family:
        raise ValueError("question-family hash is inconsistent with parsed question")
    return family, language, style


def verify_rosters(train, validation, plan, validate_record):
    if len(train) != TRAIN_COUNT or len(validation) != VALIDATION_COUNT:
        raise ValueError("curriculum record counts differ from fixed 8192/512 population")
    all_ids = set()
    train_families = set()
    validation_families = set()
    stats = {}
    for split, rows, fams in (("train", train, train_families),
                              ("validation", validation, validation_families)):
        fmt_lang = Counter()
        target_turns = 0
        for row in rows:
            family, language, style = _verify_record(row, split, plan, validate_record)
            if row["sample_id"] in all_ids:
                raise ValueError("duplicate sample ID across train/validation")
            all_ids.add(row["sample_id"])
            if family in fams:
                raise ValueError("duplicate arithmetic family within a split")
            fams.add(family)
            fmt_lang[(style, language)] += 1
            target_turns += 1
        per_pair = len(rows) // (len(FORMAT_ORDER) * len(LANGUAGE_ORDER))
        expected = {(style, language): per_pair for style in FORMAT_ORDER for language in LANGUAGE_ORDER}
        if dict(fmt_lang) != expected:
            raise ValueError("format/language proportions differ from exact balanced roster")
        stats[split] = {"records": len(rows), "assistant_turns": target_turns,
                        "format_language_counts": {f"{style}/{lang}": fmt_lang[(style, lang)]
                                                    for style in FORMAT_ORDER for lang in LANGUAGE_ORDER}}
    _assert_family_separation(train_families, validation_families, _diagnostic_family_hashes())
    stats["train_family_roster_sha256"] = _family_roster_sha(train_families)
    stats["validation_family_roster_sha256"] = _family_roster_sha(validation_families)
    stats["diagnostic_family_exclusions"] = len(_diagnostic_family_hashes())
    return stats


def _assert_family_separation(train_families, validation_families, diagnostic_families):
    if train_families & validation_families:
        raise ValueError("train and heldout arithmetic families overlap")
    if train_families & diagnostic_families or validation_families & diagnostic_families:
        raise ValueError("original 64 synthetic generation-eval families must stay excluded")


def _pack_and_persist_qa(train, validation, tokenizer, stage, input_identity,
                         batch_size, preflight):
    from yuformer_sft.offline_dataset import build_packs
    manifests = {}
    for split, rows in (("train", train), ("validation", validation)):
        manifests[split] = build_packs(
            iter(rows), stage / split, tokenizer=tokenizer,
            tokenizer_sha256=preflight[split]["tokenizer_sha256"],
            input_identity=input_identity, seq_len=SEQ_LEN,
            alignment_packs=ALIGNMENT_PACKS, split=split,
        )
    tree_bytes = _tree_bytes(stage)
    read_estimate = tree_bytes * 4
    if read_estimate > MAX_OUTPUT_READ_BYTES:
        raise ValueError("conservative own-output QA read reservation exceeds 256 MiB")
    persisted = _persisted_qa(stage, manifests["train"], manifests["validation"], preflight, batch_size)
    for split in ("train", "validation"):
        if manifests[split]["counts"]["assistant_targets"] != preflight[split]["assistant_targets"]:
            raise ValueError("Main packer loss-target count differs from independent full encoding")
    return manifests, persisted, tree_bytes, read_estimate


def _publish_directory(stage, output):
    if output.exists() or output.is_symlink():
        raise ValueError("output leaf appeared before atomic publish")
    _fsync_directories(stage)
    os.rename(stage, output)
    parent_fd = os.open(output.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(parent_fd)
    finally:
        os.close(parent_fd)


def _family_roster_sha(families):
    digest = hashlib.sha256()
    for value in sorted(families):
        digest.update(value.encode("ascii")); digest.update(b"\n")
    return digest.hexdigest()


def _preflight_encode(rows, tokenizer, encode_chat, validate_tokenizer_contract, plan):
    from yuformer_sft.packing import EOS_TOKEN, IM_END
    special = validate_tokenizer_contract(tokenizer)
    eos = special[EOS_TOKEN]
    if eos != 0:
        raise ValueError("the production SFT tokenizer must use EOS ID zero")
    count_targets = 0
    format_targets = Counter(); language_targets = Counter()
    max_encoded = 0
    for row in rows:
        encoded = encode_chat(row["messages"], tokenizer)
        if len(encoded.input_ids) > SEQ_LEN:
            raise ValueError("full conversation encoding exceeds 512; refusing truncation")
        if len(encoded.input_ids) != len(encoded.labels) or encoded.labels[-1] != eos:
            raise ValueError("encoded assistant conversation does not terminate on supervised EOS zero")
        assistant_text = row["messages"][-1]["content"]
        body = tokenizer.encode(assistant_text, add_special_tokens=False)
        body_ids = body.ids if hasattr(body, "ids") else list(body)
        end = tokenizer.encode(IM_END + "\n", add_special_tokens=False)
        end_ids = end.ids if hasattr(end, "ids") else list(end)
        expected_targets = list(body_ids) + list(end_ids) + [eos]
        actual_targets = [value for value in encoded.labels if value != -100]
        if actual_targets != expected_targets:
            raise ValueError("assistant target mask does not cover the entire final answer/end/EOS")
        row_targets = sum(value != -100 for value in encoded.labels[1:])
        count_targets += row_targets
        format_targets[row["metadata"]["response_format"]] += row_targets
        language_targets[row["metadata"]["language"]] += row_targets
        max_encoded = max(max_encoded, len(encoded.input_ids))
    return {"assistant_targets": count_targets, "max_encoded_tokens": max_encoded,
            "eos_id": eos, "tokenizer_sha256": plan["inputs"]["tokenizer_json"]["sha256"],
            "assistant_targets_by_format": dict(format_targets), "assistant_targets_by_language": dict(language_targets)}


def _tree_bytes(root):
    total = 0
    for directory, _dirs, files in os.walk(root, followlinks=False):
        for name in files:
            path = Path(directory) / name
            item = path.lstat()
            if not stat.S_ISREG(item.st_mode) or path.is_symlink():
                raise ValueError("staging output contains a nonregular or symlink file")
            total += item.st_size
    return total


def _fsync_directories(root):
    directories = [Path(directory) for directory, _dirs, _files in os.walk(root, topdown=False)]
    for path in directories:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _persisted_qa(path, train_manifest, validation_manifest, preflight_stats, batch_size):
    from yuformer_sft.offline_dataset import PackedDataset
    all_rows = []
    for split, manifest in (("train", train_manifest), ("validation", validation_manifest)):
        if manifest.get("status") != "PACKED_CANDIDATE_NOT_TRAINING_RELEASE":
            raise ValueError("Main packer did not preserve candidate-only status")
        dataset = PackedDataset(path / split / "manifest.json")
        if len(dataset) != manifest["num_packs"]:
            raise ValueError("persisted PackedDataset length differs from pack manifest")
        if manifest["counts"]["records"] != preflight_stats[split]["records"]:
            raise ValueError("packer consumed a different number of candidate records")
        if manifest["counts"]["assistant_turns"] != preflight_stats[split]["assistant_turns"]:
            raise ValueError("packer assistant-turn count differs from the checked roster")
        if manifest["counts"]["overlength_records"] != 0:
            raise ValueError("packer overlength skip is forbidden for this selected curriculum")
        if manifest["counts"]["padding_packs"] >= ALIGNMENT_PACKS:
            raise ValueError("padding count must remain below the eight-pack alignment")
        if manifest["num_packs"] % batch_size:
            raise ValueError("packed set has a tail that global cursor would omit")
        actual_targets = 0
        supervised_eos = 0
        for index in range(len(dataset)):
            values, labels = dataset.item(index)
            if (values["input"].shape != (SEQ_LEN,) or values["position_ids"].shape != (SEQ_LEN,)
                    or values["segment_ids"].shape != (SEQ_LEN,) or labels.shape != (SEQ_LEN,)):
                raise ValueError("persisted pack geometry is not exactly 512 tokens")
            actual_targets += int((labels != -100).sum().item())
            supervised_eos += int((labels == 0).sum().item())
        if actual_targets != manifest["counts"]["assistant_targets"]:
            raise ValueError("persisted dataset assistant-target count differs from Main packer")
        if actual_targets <= 0 or supervised_eos < manifest["counts"]["records"]:
            raise ValueError("persisted set lost final supervised EOS-zero targets")
        steps = manifest["num_packs"] // batch_size if split == "train" else None
        if steps is not None and steps > MAX_PACK_STEPS:
            raise ValueError("training pack horizon exceeds 256 updates")
        all_rows.append({
            "split": split, "manifest_sha256": dataset.identity,
            "records": manifest["counts"]["records"],
            "assistant_turns": manifest["counts"]["assistant_turns"],
            "assistant_targets": actual_targets,
            "real_packs": manifest["counts"]["real_packs"],
            "padding_packs": manifest["counts"]["padding_packs"],
            "num_packs": manifest["num_packs"], "steps_at_explicit_global_batch": steps,
            "supervised_eos_zero_count": supervised_eos,
        })
    return all_rows


def execute(plan_path, plan_sha256, *, tokenizer_from_bytes=None):
    plan, _plan_raw = _read_plan(plan_path, plan_sha256)
    batch_size = _validate_plan(plan, Path(__file__))
    inputs = plan["inputs"]
    total_input_bytes = sum(desc["size_bytes"] for desc in inputs.values())
    if total_input_bytes > MAX_INPUT_BYTES:
        raise ValueError("32 MiB combined input budget exceeded")
    train_raw = _read_pinned_bytes(inputs["train_jsonl"], cap=MAX_INPUT_BYTES)
    validation_raw = _read_pinned_bytes(inputs["validation_jsonl"], cap=MAX_INPUT_BYTES)
    tokenizer_raw = _read_pinned_bytes(inputs["tokenizer_json"], cap=MAX_INPUT_BYTES)
    if len(train_raw) + len(validation_raw) + len(tokenizer_raw) != total_input_bytes:
        raise ValueError("one-pass input byte accounting differs from Root grant")
    train = _read_jsonl_once(train_raw, inputs["train_jsonl"], expected_count=TRAIN_COUNT)
    validation = _read_jsonl_once(validation_raw, inputs["validation_jsonl"], expected_count=VALIDATION_COUNT)
    del train_raw, validation_raw

    if tokenizer_from_bytes is None:
        from tokenizers import Tokenizer
        tokenizer_from_bytes = Tokenizer.from_str
    tokenizer = _tokenizer_from_controlled_bytes(tokenizer_raw, tokenizer_from_bytes)
    del tokenizer_raw
    from yuformer_sft.data_contract import validate_record
    from yuformer_sft.packing import encode_chat, validate_tokenizer_contract

    roster = verify_rosters(train, validation, plan, validate_record)
    # Stable per-split mixing, independent of source row grouping.
    def mixed(rows, split):
        return sorted(rows, key=lambda row: hashlib.sha256(
            ("1729|" + split + "|" + row["sample_id"]).encode()).digest())
    train, validation = mixed(train, "train"), mixed(validation, "validation")
    train_encoding = _preflight_encode(train, tokenizer, encode_chat, validate_tokenizer_contract, plan)
    validation_encoding = _preflight_encode(validation, tokenizer, encode_chat, validate_tokenizer_contract, plan)
    if (train_encoding["assistant_targets"] <= 0 or validation_encoding["assistant_targets"] <= 0):
        raise ValueError("each split requires assistant targets")
    preflight = {
        "train": {**roster["train"], **train_encoding},
        "validation": {**roster["validation"], **validation_encoding},
    }
    input_identity = {
        **plan["input_identity"],
        "source_id": plan["source_id"], "source_revision": plan["source_revision"],
        "license_assertion": plan["license_id"], "generator_sha256": plan["generator_sha256"],
        "train_jsonl_sha256": inputs["train_jsonl"]["sha256"],
        "validation_jsonl_sha256": inputs["validation_jsonl"]["sha256"],
        "final_tokenizer_sha256": inputs["tokenizer_json"]["sha256"],
        "seed": SEED, "pack_order_seed": 1729, "source_profile": "OWN_PROCEDURAL_FORMAT_CURRICULUM",
    }
    output = Path(plan["output_dir"])
    stage = output.with_name(".partial-" + output.name + "-" + uuid.uuid4().hex)
    if output.exists() or stage.exists():
        raise ValueError("fresh final/staging directory requirement failed")
    stage.mkdir(mode=0o700)
    try:
        manifests, persisted, output_tree_bytes, read_estimate = _pack_and_persist_qa(
            train, validation, tokenizer, stage, input_identity, batch_size, preflight)
        summary = {
            "schema": "yuformer.sft-format-pack-diagnostic.v1",
            "status": "PACKED_CANDIDATE_DIAGNOSTIC_NOT_TRAINING_RELEASE",
            "formal_release": False,
            "general_capability_claim": False,
            "stage_recipe_id": STAGE_RECIPE,
            "heldout_policy": DIAGNOSTIC_POLICY,
            "posttrain_lineage_status": "UNBOUND_SYNTHETIC_CANDIDATE",
            "source_id": plan["source_id"], "source_revision": plan["source_revision"],
            "license_assertion": plan["license_id"],
            "provenance_status": "CALLER_SOURCE_AND_LICENSE_UNVERIFIED_DIAGNOSTIC_ONLY",
            "generator_sha256": plan["generator_sha256"],
            "tokenizer_sha256": inputs["tokenizer_json"]["sha256"],
            "seq_len": SEQ_LEN, "alignment_packs": ALIGNMENT_PACKS,
            "global_packs_per_update": batch_size,
            "seed": SEED, "languages": LANGUAGE_ORDER, "formats": FORMAT_ORDER,
            "train_heldout_family_overlap": 0,
            "original_64_eval_families_in_train": 0,
            "full_record_oracle": "procedural arithmetic only; not broad benchmark",
            "input_bytes_read_once": total_input_bytes,
            "output_tree_bytes": output_tree_bytes,
            "conservative_output_qa_read_reservation": read_estimate,
            "preflight": preflight,
            "persisted_packs": persisted,
        }
        summary_raw = (json.dumps(summary, sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode()
        if len(summary_raw) > 64 << 10:
            raise ValueError("pack summary exceeds bounded metadata cap")
        with (stage / "summary.json").open("xb") as stream:
            stream.write(summary_raw); stream.flush(); os.fsync(stream.fileno())
        _publish_directory(stage, output)
        return summary
    except BaseException:
        if stage.exists() and not stage.is_symlink():
            shutil.rmtree(stage)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--plan-sha256", required=True)
    args = parser.parse_args()
    result = execute(args.plan, args.plan_sha256)
    print(json.dumps({"status": result["status"], "train_packs": result["persisted_packs"][0]["num_packs"],
                      "train_steps": result["persisted_packs"][0]["steps_at_explicit_global_batch"],
                      "validation_packs": result["persisted_packs"][1]["num_packs"]}, sort_keys=True))


if __name__ == "__main__":
    main()
