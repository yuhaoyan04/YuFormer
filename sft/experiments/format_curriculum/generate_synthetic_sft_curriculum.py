#!/usr/bin/env python3
"""Generate a bounded procedural arithmetic SFT diagnostic corpus; never a release."""
import argparse
import hashlib
import json
import os
import re
import resource
import uuid
from collections import Counter
from pathlib import Path


SEED = 20261215
TRAIN_COUNT = 8192
HELDOUT_COUNT = 512
STYLES = ("integer", "result_line", "json", "tagged")
LANGUAGES = ("en", "zh")
MAX_ROW_BYTES = 4096
MAX_TOTAL_BYTES = 32 << 20
MAX_SUMMARY_BYTES = 64 << 10
SCHEMA = "yuformer.procedural-arithmetic-diagnostic-records.v1"


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def algorithm_sha256():
    return sha256_file(__file__)


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def family_sha256(a, operator, b):
    """Fingerprint an arithmetic question independent of style/language/order."""
    if type(a) is not int or type(b) is not int or operator not in {"+", "-", "*"}:
        raise ValueError("invalid arithmetic family")
    operands = [a, b]
    if operator in {"+", "*"}:
        operands.sort()
    return hashlib.sha256(_canonical({"operator": operator, "operands": operands})).hexdigest()


def _diagnostic_family_hashes():
    """Reproduce the original V4.3 seed-zero 64 procedural arithmetic prompts."""
    state = 0
    output = set()
    pattern = re.compile(r"What is (\d+) ([+*\-]) (\d+)\?")
    for index in range(64):
        state = (1664525 * state + 1013904223) & 0xFFFFFFFF
        a = 2 + state % 97
        state = (1664525 * state + 1013904223) & 0xFFFFFFFF
        b = 1 + state % 89
        operator = ("+", "-", "*")[index % 3]
        question = f"What is {a} {operator} {b}?"
        match = pattern.fullmatch(question)
        if not match:
            raise AssertionError("diagnostic prompt generator contract diverged")
        output.add(family_sha256(int(match.group(1)), match.group(2), int(match.group(3))))
    return output


class _XorShift64:
    def __init__(self, seed):
        if type(seed) is not int or seed <= 0:
            raise ValueError("seed must be a positive integer")
        self.state = seed & 0xFFFFFFFFFFFFFFFF

    def next(self):
        value = self.state
        value ^= value >> 12
        value ^= (value << 25) & 0xFFFFFFFFFFFFFFFF
        value ^= value >> 27
        self.state = value & 0xFFFFFFFFFFFFFFFF
        return (self.state * 2685821657736338717) & 0xFFFFFFFFFFFFFFFF


def _unique_families(count, seed, excluded):
    rng = _XorShift64(seed)
    seen = set(excluded)
    operators = ("+", "-", "*")
    result = []
    for _attempt in range(1_000_000):
        operator = operators[rng.next() % len(operators)]
        a = 2 + rng.next() % 98
        b = 2 + rng.next() % 98
        if operator in {"+", "*"} and b < a:
            a, b = b, a
        fingerprint = family_sha256(a, operator, b)
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        answer = {"+": a + b, "-": a - b, "*": a * b}[operator]
        result.append((a, operator, b, answer, fingerprint))
        if len(result) == count:
            return result
    raise RuntimeError("could not construct the requested unique family roster")


def _instruction(style, language):
    instructions = {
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
    return instructions[language][style]


def _question(a, operator, b, language):
    if language == "en":
        return f"What is {a} {operator} {b}?"
    return f"计算 {a} {operator} {b} 的结果是多少？"


def _answer(style, value):
    if style == "integer":
        return str(value)
    if style == "result_line":
        return f"Result: {value}"
    if style == "json":
        return json.dumps({"answer": value}, separators=(",", ":"))
    if style == "tagged":
        return f"<answer>{value}</answer>"
    raise ValueError("unknown answer style")


def build_record(index, split, family, style, language, *, source_id,
                 source_revision, license_id, generator_sha256):
    if split not in {"train", "validation"} or style not in STYLES or language not in LANGUAGES:
        raise ValueError("invalid split, response format, or language")
    a, operator, b, answer, family_hash = family
    return {
        "sample_id": f"procedural-arithmetic-{split}-{index:05d}",
        "source": source_id,
        "source_revision": source_revision,
        "license": license_id,
        "split": split,
        "messages": [
            {"role": "system", "content": _instruction(style, language)},
            {"role": "user", "content": _question(a, operator, b, language)},
            {"role": "assistant", "content": _answer(style, answer)},
        ],
        "metadata": {
            "use": "sft_math",
            "quality": {"decision": "candidate", "reasons": ["procedural_synthetic_diagnostic"]},
            "source_id": source_id,
            "source_asset_sha256": generator_sha256,
            "provenance_status": "CALLER_SOURCE_AND_LICENSE_UNVERIFIED_DIAGNOSTIC_ONLY",
            "algorithm_sha256": generator_sha256,
            "question_family_sha256": family_hash,
            "language": language,
            "response_format": style,
            "requires_math_verification": True,
        },
    }


def validate_provenance(*, source_id, source_revision, license_id, supplied_algorithm_sha256):
    if not isinstance(source_id, str) or not source_id.strip() or len(source_id) > 256:
        raise ValueError("explicit source identity is required")
    if not isinstance(license_id, str) or not license_id.strip() or len(license_id) > 128:
        raise ValueError("explicit license assertion is required; generator supplies no default")
    if (not isinstance(source_revision, str) or len(source_revision) != 64
            or any(ch not in "0123456789abcdef" for ch in source_revision)):
        raise ValueError("source_revision must be an explicit lowercase SHA-256 identity")
    actual_algorithm_sha256 = algorithm_sha256()
    if (not isinstance(supplied_algorithm_sha256, str)
            or supplied_algorithm_sha256 != actual_algorithm_sha256
            or source_revision != actual_algorithm_sha256):
        raise ValueError("source revision and explicit algorithm SHA must match this generator's bytes")
    return actual_algorithm_sha256


def generate_records(*, source_id, source_revision, license_id, supplied_algorithm_sha256,
                     languages=LANGUAGES, seed=SEED):
    algorithm = validate_provenance(
        source_id=source_id, source_revision=source_revision, license_id=license_id,
        supplied_algorithm_sha256=supplied_algorithm_sha256,
    )
    if type(seed) is not int or seed != SEED:
        raise ValueError("this diagnostic uses the fixed seed")
    if (not isinstance(languages, (tuple, list)) or not languages or len(set(languages)) != len(languages)
            or not set(languages).issubset(set(LANGUAGES))):
        raise ValueError("languages must be an explicit nonempty unique subset of en/zh")
    excluded = _diagnostic_family_hashes()
    all_families = _unique_families(TRAIN_COUNT + HELDOUT_COUNT, seed, excluded)
    train_families = all_families[:TRAIN_COUNT]
    heldout_families = all_families[TRAIN_COUNT:]
    train = []
    validation = []
    for split, families, count, output in (
        ("train", train_families, TRAIN_COUNT, train),
        ("validation", heldout_families, HELDOUT_COUNT, validation),
    ):
        for i, family in enumerate(families):
            style = STYLES[i % len(STYLES)]
            language = languages[(i // len(STYLES)) % len(languages)]
            record = build_record(
                i, split, family, style, language, source_id=source_id,
                source_revision=source_revision, license_id=license_id,
                generator_sha256=algorithm,
            )
            if len(serialize_record(record)) > MAX_ROW_BYTES:
                raise ValueError("record exceeds bounded row size; no truncation is performed")
            output.append(record)
        if len(output) != count:
            raise AssertionError("fixed split roster length changed")
    return train, validation


def serialize_record(record):
    raw = _canonical(record) + b"\n"
    if len(raw) > MAX_ROW_BYTES:
        raise ValueError("record exceeds bounded row size; refusing truncation")
    return raw


def _write_jsonl(path, records):
    total = 0
    digest = hashlib.sha256()
    with Path(path).open("xb") as stream:
        for record in records:
            raw = serialize_record(record)
            total += len(raw)
            if total > MAX_TOTAL_BYTES:
                raise ValueError("aggregate generated-record byte cap exceeded")
            stream.write(raw)
            digest.update(raw)
        stream.flush()
        os.fsync(stream.fileno())
    return total, digest.hexdigest()


def summarize(records):
    family_digest = hashlib.sha256()
    for family in sorted(row["metadata"]["question_family_sha256"] for row in records):
        family_digest.update(family.encode("ascii"))
        family_digest.update(b"\n")
    return {
        "count": len(records),
        "formats": dict(sorted(Counter(row["metadata"]["response_format"] for row in records).items())),
        "languages": dict(sorted(Counter(row["metadata"]["language"] for row in records).items())),
        "family_roster_sha256": family_digest.hexdigest(),
    }


def write_dataset(output, train, validation, *, source_id, source_revision, license_id,
                  algorithm, seed):
    destination = Path(output)
    if (not destination.is_absolute() or not destination.parent.is_dir()
            or destination.parent.is_symlink() or destination.exists() or destination.is_symlink()):
        raise ValueError("output must be a fresh absolute leaf under an existing nonsymlink parent")
    train_families = {row["metadata"]["question_family_sha256"] for row in train}
    val_families = {row["metadata"]["question_family_sha256"] for row in validation}
    diagnostic = _diagnostic_family_hashes()
    if train_families & val_families or train_families & diagnostic:
        raise RuntimeError("family leakage or diagnostic-family training detected")
    planned_bytes = sum(len(serialize_record(row)) for row in train)
    planned_bytes += sum(len(serialize_record(row)) for row in validation)
    if planned_bytes > MAX_TOTAL_BYTES:
        raise ValueError("aggregate generated-record byte cap exceeded")
    final_destination = destination
    destination = destination.with_name(".partial-" + destination.name + "-" + uuid.uuid4().hex)
    destination.mkdir(mode=0o700)
    train_bytes, train_sha = _write_jsonl(destination / "train.jsonl", train)
    validation_bytes, validation_sha = _write_jsonl(destination / "validation.jsonl", validation)
    summary = {
        "schema": SCHEMA,
        "status": "PROCEDURAL_SYNTHETIC_DIAGNOSTIC_ONLY_NOT_RELEASE",
        "seed": seed,
        "source_id": source_id,
        "source_revision": source_revision,
        "license_assertion": license_id,
        "provenance_status": "CALLER_SOURCE_AND_LICENSE_UNVERIFIED_DIAGNOSTIC_ONLY",
        "generator_sha256": algorithm,
        "train": {**summarize(train), "bytes": train_bytes, "sha256": train_sha},
        "validation": {**summarize(validation), "bytes": validation_bytes, "sha256": validation_sha},
        "train_heldout_family_overlap": 0,
        "original_diagnostic_families_in_train": 0,
        "records_contain_reasoning_or_teacher_output": False,
        "tokenizer_or_retokenization_checked": False,
        "formal_quality_or_capability_release": False,
    }
    raw = (json.dumps(summary, sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode()
    if len(raw) > MAX_SUMMARY_BYTES:
        raise ValueError("summary cap exceeded")
    summary_path = destination / "summary.json"
    with summary_path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    directory_fd = os.open(destination, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)
    if final_destination.exists() or final_destination.is_symlink():
        raise FileExistsError("final destination appeared before atomic publication")
    os.rename(destination, final_destination)
    parent_fd = os.open(final_destination.parent, os.O_RDONLY | os.O_DIRECTORY)
    try: os.fsync(parent_fd)
    finally: os.close(parent_fd)
    return summary


def main():
    resource.setrlimit(resource.RLIMIT_AS, (128 << 20, 128 << 20))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--source-id", required=True)
    parser.add_argument("--source-revision", required=True)
    parser.add_argument("--license-id", required=True)
    parser.add_argument("--algorithm-sha256", required=True)
    parser.add_argument("--languages", nargs="+", choices=LANGUAGES, default=list(LANGUAGES))
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    train, validation = generate_records(
        source_id=args.source_id, source_revision=args.source_revision,
        license_id=args.license_id, supplied_algorithm_sha256=args.algorithm_sha256,
        languages=args.languages, seed=args.seed,
    )
    result = write_dataset(
        args.output, train, validation, source_id=args.source_id,
        source_revision=args.source_revision, license_id=args.license_id,
        algorithm=args.algorithm_sha256, seed=args.seed,
    )
    print(json.dumps({"status": result["status"], "train": result["train"]["count"],
                      "validation": result["validation"]["count"]}, sort_keys=True))


if __name__ == "__main__":
    main()
