#!/usr/bin/env python3
"""Narrow, source-bound compatibility proof for the frozen EOS=0 SFT guard.

This checks that packing.py differs from the pinned historical source only by
the exact EOS-ID rejection, verifies the indexed pilot receipts and their old
source pins, then probes the pinned tokenizer through the Rust Tokenizer API.
It does not read or re-encode old packs or claim a renewed pack/origin audit.
"""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import importlib
import inspect
from importlib.machinery import EXTENSION_SUFFIXES
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


BASELINE_REV = "a9b74161a6c3f117e48447a8901d18f5211f64ec"
PACKING_REL = "sft/src/yuformer_sft/packing.py"
BASELINE_PACKING_SHA256 = "6e9e28b5d6560f87135e46c3fa2c2fce6d71f400ec74e8e37d0efe77c3d9d2ab"
TOKENIZER_REL = "tokenizer/tokenizers/m3_20261020/yf-64k-bpe/tokenizer.json"
TOKENIZER_SHA256 = "5dd6bb3f9f587c301e2bb6bb8c987b725fa04d5c49230849038c7d7ec8c5cf9e"
PUBLICATION_HELPER_REL = "sft/src/yuformer_sft/publication.py"
PUBLICATION_HELPER_TEST_REL = "sft/tests/test_publication.py"
PUBLICATION_HELPER_API = "publish_partial_once(partial_path, destination_path) -> str"
PUBLICATION_HELPER_CONTRACT = (
    "same-directory regular partial; persistent per-destination flock; recheck and never overwrite "
    "an existing destination; hardlink first, atomic replace fallback for unsupported-link errors "
    "including EPERM; cooperating writers only"
)
PILOT_INDEX_REL = "data/posttrain/qualifications/v5-pilot-packs-complete-20261206-v1.json"
PILOT_INDEX_SHA256 = "20e788ea0ca28c660091e3e10b5822511891e1849b21394649e0969941649120"
MAX_METADATA_BYTES = 1 << 20
EXPECTED_PRODUCER_STATUS = "PACKED_EXPERIMENTAL_WHOLE_RECORD_PHASE_NOT_RECIPE_OR_RELEASE"
EXPECTED_AUDIT_STATUS = "PASS_EXPERIMENTAL_PHASE_ACCOUNTING_AND_EVERY_SOURCE_REENCODING_NOT_RELEASE"


class QualificationError(ValueError):
    """The frozen compatibility boundary was not satisfied."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def _function(module: ast.Module, name: str) -> ast.FunctionDef:
    matches = [node for node in module.body
               if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name]
    if len(matches) != 1 or not isinstance(matches[0], ast.FunctionDef):
        raise QualificationError(f"expected exactly one synchronous {name} function")
    return matches[0]


def _dump(node: ast.AST) -> str:
    return ast.dump(node, annotate_fields=True, include_attributes=False)


def check_only_exact_eos_guard(baseline_source: str, current_source: str) -> dict[str, object]:
    """Prove current module AST = baseline AST + the one exact guard node."""
    try:
        baseline = ast.parse(baseline_source, filename=PACKING_REL)
        current = ast.parse(current_source, filename=PACKING_REL)
        expected_guard = ast.parse(
            'if ids[EOS_TOKEN] != 0:\n'
            '    raise ValueError("the frozen YuFormer tokenizer contract requires EOS token ID 0")\n'
        ).body[0]
    except SyntaxError as exc:
        raise QualificationError(f"packing source is not valid Python: {exc}") from exc

    baseline_function = _function(baseline, "validate_tokenizer_contract")
    current_function = _function(current, "validate_tokenizer_contract")
    expected_dump = _dump(expected_guard)
    locations = [i for i, statement in enumerate(current_function.body)
                 if _dump(statement) == expected_dump]
    if len(locations) != 1:
        raise QualificationError("current validator must contain exactly one exact EOS-ID-0 guard")
    guard_index = locations[0]
    if guard_index + 1 >= len(current_function.body):
        raise QualificationError("EOS guard must precede the existing return")
    following = current_function.body[guard_index + 1]
    if not isinstance(following, ast.Return) or not isinstance(following.value, ast.Name) or following.value.id != "ids":
        raise QualificationError("EOS guard must be immediately before the existing return ids")

    normalized = copy.deepcopy(current)
    normalized_function = _function(normalized, "validate_tokenizer_contract")
    del normalized_function.body[guard_index]
    if _dump(normalized) != _dump(baseline):
        raise QualificationError("current packing AST has changes beyond the exact EOS guard")
    return {"only_added_guard": True, "guard": _dump(expected_guard),
            "baseline_ast_sha256": sha256_bytes(_dump(baseline).encode("utf-8")),
            "current_ast_sha256": sha256_bytes(_dump(current).encode("utf-8"))}


def read_pinned_baseline(repo_root: Path) -> bytes:
    target = f"{BASELINE_REV}:{PACKING_REL}"
    try:
        result = subprocess.run(["git", "show", target], cwd=repo_root,
                                check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise QualificationError(f"cannot read pinned baseline {target}: {exc}") from exc
    if sha256_bytes(result.stdout) != BASELINE_PACKING_SHA256:
        raise QualificationError("pinned historical packing.py SHA does not match the expected baseline")
    return result.stdout


def _repo_file(repo_root: Path, raw_path: str) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        try:
            path = path.resolve().relative_to(repo_root.resolve())
        except ValueError as exc:
            raise QualificationError(f"receipt source pin escapes repository: {raw_path}") from exc
    resolved = (repo_root / path).resolve()
    try:
        resolved.relative_to(repo_root.resolve())
    except ValueError as exc:
        raise QualificationError(f"receipt source pin escapes repository: {raw_path}") from exc
    return resolved


def verify_indexed_pilot_receipts(repo_root: Path) -> dict[str, object]:
    """Verify only the twelve small JSON receipt files and their source pins."""
    index_path = repo_root / PILOT_INDEX_REL
    if index_path.stat().st_size > MAX_METADATA_BYTES:
        raise QualificationError("pilot index exceeds metadata byte bound")
    index_bytes = index_path.read_bytes()
    if sha256_bytes(index_bytes) != PILOT_INDEX_SHA256:
        raise QualificationError("pilot index SHA differs from the frozen metadata source")
    index = json.loads(index_bytes)
    variants = index.get("variants")
    if not isinstance(variants, dict) or len(variants) != 3:
        raise QualificationError("expected three indexed pilot variants")

    receipts: list[dict[str, str]] = []
    common_source_pins: dict[str, str] | None = None
    for variant, phases in sorted(variants.items()):
        if not isinstance(phases, dict) or set(phases) != {"8k", "32k"}:
            raise QualificationError(f"unexpected indexed pilot phases for {variant}")
        for phase, entry in sorted(phases.items()):
            identity = f"{variant}/{phase}"
            for kind, expected_status in (("producer", EXPECTED_PRODUCER_STATUS),
                                          ("independent_audit", EXPECTED_AUDIT_STATUS)):
                record = entry.get(kind)
                if not isinstance(record, dict) or not isinstance(record.get("path"), str):
                    raise QualificationError(f"missing indexed {kind} receipt: {identity}")
                receipt_path = Path(record["path"])
                if not receipt_path.is_absolute():
                    receipt_path = repo_root / receipt_path
                if receipt_path.stat().st_size > MAX_METADATA_BYTES:
                    raise QualificationError(f"indexed receipt exceeds metadata byte bound: {receipt_path}")
                raw = receipt_path.read_bytes()
                receipt_sha = sha256_bytes(raw)
                if receipt_sha != record.get("sha256"):
                    raise QualificationError(f"indexed receipt SHA mismatch: {receipt_path}")
                receipt = json.loads(raw)
                if receipt.get("status") != expected_status:
                    raise QualificationError(f"unexpected {kind} status in indexed receipt: {identity}")
                if receipt.get("final_data_release_issued") is not False or receipt.get("final_recipe_frozen") is not False:
                    raise QualificationError(f"pilot receipt scope is not experimental-only: {identity}")
                receipt_identity = receipt.get("identity", {})
                if receipt_identity.get("variant") != variant or receipt_identity.get("phase") != phase:
                    raise QualificationError(f"pilot receipt identity mismatch: {identity}")
                raw_source_pins = receipt.get("source_pins")
                if not isinstance(raw_source_pins, dict):
                    raise QualificationError(f"pilot receipt has no source pins: {identity}")
                source_pins: dict[str, str] = {}
                for raw_path, source_sha in raw_source_pins.items():
                    source_path = _repo_file(repo_root, raw_path)
                    source_pins[source_path.relative_to(repo_root.resolve()).as_posix()] = source_sha
                if source_pins.get(PACKING_REL) != BASELINE_PACKING_SHA256:
                    raise QualificationError(f"pilot receipt does not pin historical packing.py: {identity}")
                if common_source_pins is None:
                    common_source_pins = dict(source_pins)
                elif source_pins != common_source_pins:
                    raise QualificationError("indexed pilot source pins differ between receipts")
                receipts.append({"identity": identity, "kind": kind,
                                 "path": str(receipt_path), "sha256": receipt_sha,
                                 "status": expected_status})

    if len(receipts) != 12 or common_source_pins is None:
        raise QualificationError("expected exactly twelve indexed producer/audit receipts")
    verified_sources: dict[str, str] = {}
    for raw_path, expected_sha in sorted(common_source_pins.items()):
        if raw_path == PACKING_REL:
            continue  # Current packing is separately bound to the AST proof.
        source_path = _repo_file(repo_root, raw_path)
        actual_sha = sha256_file(source_path)
        if actual_sha != expected_sha:
            raise QualificationError(f"historical pilot source changed: {raw_path}")
        verified_sources[raw_path] = actual_sha
    return {"index_path": PILOT_INDEX_REL, "index_sha256": sha256_bytes(index_bytes),
            "receipt_count": len(receipts), "receipts": receipts,
            "historical_packing_sha256": BASELINE_PACKING_SHA256,
            "other_historical_sources_verified": verified_sources}


def rust_tokenizer_probe(repo_root: Path) -> dict[str, object]:
    tokenizer_path = repo_root / TOKENIZER_REL
    actual_sha = sha256_file(tokenizer_path)
    if actual_sha != TOKENIZER_SHA256:
        raise QualificationError("tokenizer JSON SHA differs from the frozen probe input")

    try:
        from tokenizers import Tokenizer
        import tokenizers
        import tokenizers.tokenizers as rust_extension
    except ImportError as exc:
        raise QualificationError("Rust-backed tokenizers package is unavailable") from exc
    rust_tokenizer = Tokenizer.from_file(str(tokenizer_path))
    if not isinstance(rust_tokenizer, Tokenizer):
        raise QualificationError("tokenizer loader did not return the Rust Tokenizer API")
    sys.path.insert(0, str(repo_root / "sft" / "src"))
    try:
        import yuformer_sft.packing as packing
        packing_path = Path(packing.__file__).resolve()
        expected_packing_path = (repo_root / PACKING_REL).resolve()
        if packing_path != expected_packing_path:
            raise QualificationError("Rust probe imported packing.py outside the pinned workspace")
        loaded_packing_sha = sha256_file(packing_path)
        ids = packing.validate_tokenizer_contract(rust_tokenizer)
    finally:
        sys.path.pop(0)
    extension_path = Path(rust_extension.__file__).resolve()
    if not any(str(extension_path).endswith(suffix) for suffix in EXTENSION_SUFFIXES):
        raise QualificationError("tokenizers.tokenizers is not a native Rust extension module")
    return {"tokenizer_json": TOKENIZER_REL, "tokenizer_json_sha256": actual_sha,
            "api": "tokenizers.Tokenizer.from_file (Rust-backed)",
            "tokenizers_version": getattr(tokenizers, "__version__", "unknown"),
            "packing_module_sha256": loaded_packing_sha,
            "rust_extension_path": str(extension_path),
            "rust_extension_sha256": sha256_file(extension_path),
            "required_special_ids": ids, "eos_id": ids.get("<|endoftext|>")}


def qualify(repo_root: Path) -> dict[str, object]:
    repo_root = repo_root.resolve()
    baseline_bytes = read_pinned_baseline(repo_root)
    current_path = repo_root / PACKING_REL
    current_bytes = current_path.read_bytes()
    ast_proof = check_only_exact_eos_guard(
        baseline_bytes.decode("utf-8"), current_bytes.decode("utf-8"))
    history = verify_indexed_pilot_receipts(repo_root)
    probe = rust_tokenizer_probe(repo_root)
    if probe.get("packing_module_sha256") != sha256_bytes(current_bytes):
        raise QualificationError("packing.py changed between AST proof and Rust tokenizer probe")
    if probe.get("eos_id") != 0:
        raise QualificationError("Rust tokenizer probe did not report EOS ID 0")
    helper_path = repo_root / PUBLICATION_HELPER_REL
    helper_sha = sha256_file(helper_path)
    helper_test_path = repo_root / PUBLICATION_HELPER_TEST_REL
    helper_test_sha = sha256_file(helper_test_path)
    tool_path = repo_root / "tools/qualify_sft_eos_guard_compatibility.py"
    test_path = repo_root / "tools/tests/test_sft_eos_guard_compatibility.py"
    return {"schema_version": 1,
            "status": "PASS_EOS_GUARD_COMPATIBILITY_NARROW_NOT_REENCODING",
            "scope": ("Only the pinned current tokenizer's required special-token IDs, atomic encodings, "
                      "uniqueness and EOS=0 are checked under the current packing module. The historical "
                      "pilot receipts remain bound to their old packing.py SHA; no old pack bytes, databases, "
                      "or arrays are rescanned or re-encoded."),
            "baseline": {"git_revision": BASELINE_REV, "path": PACKING_REL,
                         "sha256": BASELINE_PACKING_SHA256},
            "current_packing": {"path": PACKING_REL, "sha256": sha256_bytes(current_bytes),
                                "ast_proof": ast_proof},
            "pilot_history": history, "tokenizer_probe": probe,
            "receipt_publisher": {"path": PUBLICATION_HELPER_REL,
                                  "sha256": helper_sha,
                                  "api": PUBLICATION_HELPER_API,
                                  "contract": PUBLICATION_HELPER_CONTRACT,
                                  "test_path": PUBLICATION_HELPER_TEST_REL,
                                  "test_sha256": helper_test_sha},
            "tool": {"path": "tools/qualify_sft_eos_guard_compatibility.py",
                     "sha256": sha256_file(tool_path)},
            "test": {"path": "tools/tests/test_sft_eos_guard_compatibility.py",
                     "sha256": sha256_file(test_path)}}


def _load_receipt_publisher(repo_root: Path, expected_sha256: str):
    helper_path = repo_root / PUBLICATION_HELPER_REL
    if sha256_file(helper_path) != expected_sha256:
        raise QualificationError("receipt publisher source changed after qualification")
    package_root = str((repo_root / "sft" / "src").resolve())
    sys.path.insert(0, package_root)
    try:
        module = importlib.import_module("yuformer_sft.publication")
    except ImportError as exc:
        raise QualificationError("cannot import the shared SFT receipt publisher") from exc
    finally:
        try:
            sys.path.remove(package_root)
        except ValueError:
            pass
    imported_path = Path(module.__file__).resolve()
    if imported_path != helper_path.resolve():
        raise QualificationError("imported receipt publisher is not the pinned workspace module")
    function = getattr(module, "publish_partial_once", None)
    if not callable(function):
        raise QualificationError("shared SFT receipt publisher API is missing")
    parameters = list(inspect.signature(function).parameters.values())
    if ([p.name for p in parameters] != ["partial_path", "destination_path"]
            or any(p.kind not in (inspect.Parameter.POSITIONAL_ONLY,
                                  inspect.Parameter.POSITIONAL_OR_KEYWORD) for p in parameters)):
        raise QualificationError("shared receipt publisher signature differs from its pinned API")
    return function


def write_receipt_once(repo_root: Path, path: Path, receipt: dict[str, object]) -> str:
    publisher_record = receipt.get("receipt_publisher")
    if (not isinstance(publisher_record, dict)
            or publisher_record.get("path") != PUBLICATION_HELPER_REL
            or publisher_record.get("api") != PUBLICATION_HELPER_API
            or publisher_record.get("contract") != PUBLICATION_HELPER_CONTRACT
            or publisher_record.get("test_path") != PUBLICATION_HELPER_TEST_REL):
        raise QualificationError("receipt does not bind the shared writer contract")
    if sha256_file(repo_root / PUBLICATION_HELPER_TEST_REL) != publisher_record.get("test_sha256"):
        raise QualificationError("shared receipt publisher test source changed after qualification")
    destination = Path(os.path.abspath(path))
    destination.parent.mkdir(parents=True, exist_ok=True)
    parent = destination.parent.resolve()
    destination = parent / destination.name
    encoded = (json.dumps(receipt, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    fd, temporary_name = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".partial", dir=parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        publisher = _load_receipt_publisher(repo_root,
                                            str(publisher_record.get("sha256", "")))
        method = publisher(temporary, destination)
        if not isinstance(method, str) or not method:
            raise QualificationError("shared receipt publisher returned no publication method")
        return method
    except BaseException:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
        raise
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path,
                        default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out", type=Path, required=True,
                        help="new receipt path; existing files are never overwritten")
    args = parser.parse_args(argv)
    try:
        receipt = qualify(args.repo_root)
        publication_method = write_receipt_once(args.repo_root.resolve(), args.out, receipt)
    except (QualificationError, OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        parser.error(str(exc))
    print(json.dumps({"status": receipt["status"], "receipt": str(args.out),
                      "publication_method": publication_method}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
