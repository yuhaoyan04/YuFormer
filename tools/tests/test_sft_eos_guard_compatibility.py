import errno
import importlib
import json
import os
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qualify_sft_eos_guard_compatibility import (  # noqa: E402
    QualificationError,
    check_only_exact_eos_guard,
    write_receipt_once,
)


BASELINE = '''\
EOS_TOKEN = "<|endoftext|>"

def validate_tokenizer_contract(tokenizer):
    ids = {}
    for token in REQUIRED_SPECIAL_TOKENS:
        token_id = tokenizer.token_to_id(token)
        if token_id is None:
            raise ValueError("missing token")
        ids[token] = int(token_id)
    if len(set(ids.values())) != len(ids):
        raise ValueError("required special tokens do not have distinct IDs")
    return ids
'''

GUARD = '''\
    if ids[EOS_TOKEN] != 0:
        raise ValueError("the frozen YuFormer tokenizer contract requires EOS token ID 0")
'''


def with_guard(guard=GUARD, insertion="before_return"):
    if insertion == "before_return":
        return BASELINE.replace("    return ids\n", guard + "    return ids\n")
    if insertion == "before_unique_check":
        marker = "    if len(set(ids.values())) != len(ids):\n"
        return BASELINE.replace(marker, guard + marker)
    raise AssertionError(insertion)


def test_exact_eos_zero_guard_is_the_only_ast_change():
    proof = check_only_exact_eos_guard(BASELINE, with_guard())
    assert proof["only_added_guard"] is True
    assert proof["baseline_ast_sha256"] != proof["current_ast_sha256"]


def test_missing_guard_is_rejected():
    with pytest.raises(QualificationError, match="exact EOS-ID-0 guard"):
        check_only_exact_eos_guard(BASELINE, BASELINE)


@pytest.mark.parametrize("guard", [
    '''\
    if ids[EOS_TOKEN] == 0:
        raise ValueError("the frozen YuFormer tokenizer contract requires EOS token ID 0")
''',
    '''\
    if ids[IM_END] != 0:
        raise ValueError("the frozen YuFormer tokenizer contract requires EOS token ID 0")
''',
    '''\
    if ids[EOS_TOKEN] != 1:
        raise ValueError("the frozen YuFormer tokenizer contract requires EOS token ID 0")
''',
    '''\
    if ids[EOS_TOKEN] != 0:
        raise RuntimeError("the frozen YuFormer tokenizer contract requires EOS token ID 0")
''',
])
def test_reversed_or_changed_guard_is_rejected(guard):
    with pytest.raises(QualificationError, match="exact EOS-ID-0 guard"):
        check_only_exact_eos_guard(BASELINE, with_guard(guard))


def test_unrelated_encoding_or_module_ast_change_is_rejected():
    changed = with_guard().replace("    ids = {}\n", "    ids = {}\n    touched = True\n")
    with pytest.raises(QualificationError, match="beyond the exact EOS guard"):
        check_only_exact_eos_guard(BASELINE, changed)


def test_guard_inserted_before_existing_id_uniqueness_check_is_rejected():
    with pytest.raises(QualificationError, match="immediately before the existing return ids"):
        check_only_exact_eos_guard(BASELINE, with_guard(insertion="before_unique_check"))


def _publisher_record():
    import qualify_sft_eos_guard_compatibility as compatibility
    repo_root = Path(__file__).resolve().parents[2]
    return {
        "path": compatibility.PUBLICATION_HELPER_REL,
        "sha256": compatibility.sha256_file(repo_root / compatibility.PUBLICATION_HELPER_REL),
        "api": compatibility.PUBLICATION_HELPER_API,
        "contract": compatibility.PUBLICATION_HELPER_CONTRACT,
        "test_path": compatibility.PUBLICATION_HELPER_TEST_REL,
        "test_sha256": compatibility.sha256_file(repo_root / compatibility.PUBLICATION_HELPER_TEST_REL),
    }


def test_receipt_writer_delegates_same_directory_publish_and_returns_method(tmp_path, monkeypatch):
    import qualify_sft_eos_guard_compatibility as compatibility

    seen = {}
    def publisher(partial_path, destination_path):
        assert partial_path.parent == destination_path.parent
        seen["partial"] = partial_path
        os.link(partial_path, destination_path)
        return "hardlink"

    monkeypatch.setattr(compatibility, "_load_receipt_publisher", lambda *_: publisher)
    destination = tmp_path / "receipt.json"
    receipt = {"receipt_publisher": _publisher_record(), "status": "PASS"}
    repo_root = Path(__file__).resolve().parents[2]
    method = write_receipt_once(repo_root, destination, receipt)
    assert method == "hardlink"
    assert json.loads(destination.read_text()) == receipt
    assert not seen["partial"].exists()


def test_receipt_writer_preserves_existing_destination_on_publisher_rejection(tmp_path, monkeypatch):
    import qualify_sft_eos_guard_compatibility as compatibility

    def refuse(partial_path, destination_path):
        if destination_path.exists():
            raise FileExistsError(destination_path)
        raise AssertionError("test requires an existing destination")

    monkeypatch.setattr(compatibility, "_load_receipt_publisher", lambda *_: refuse)
    destination = tmp_path / "receipt.json"
    destination.write_text("prior receipt\n")
    receipt = {"receipt_publisher": _publisher_record(), "status": "PASS"}
    repo_root = Path(__file__).resolve().parents[2]
    with pytest.raises(FileExistsError):
        write_receipt_once(repo_root, destination, receipt)
    assert destination.read_text() == "prior receipt\n"
    assert not list(tmp_path.glob(".receipt.json.*.partial"))


def test_receipt_writer_uses_shared_eperm_fallback_and_refuses_overwrite(tmp_path, monkeypatch):
    import qualify_sft_eos_guard_compatibility as compatibility

    repo_root = Path(__file__).resolve().parents[2]
    package_root = str(repo_root / "sft" / "src")
    sys.path.insert(0, package_root)
    try:
        publication = importlib.import_module("yuformer_sft.publication")
    finally:
        sys.path.remove(package_root)
    assert Path(publication.__file__).resolve() == repo_root / "sft/src/yuformer_sft/publication.py"

    def unsupported_link(*args, **kwargs):
        raise OSError(errno.EPERM, "fixture: hardlink denied")

    monkeypatch.setattr(publication.os, "link", unsupported_link)
    destination = tmp_path / "receipt.json"
    publisher_record = _publisher_record()
    receipt = {"status": "PASS", "receipt_publisher": publisher_record}
    method = compatibility.write_receipt_once(repo_root, destination, receipt)
    assert method == "replace_fallback"
    assert json.loads(destination.read_text()) == receipt
    assert (tmp_path / ".receipt.json.publication.lock").is_file()

    with pytest.raises(FileExistsError):
        compatibility.write_receipt_once(repo_root, destination,
            {"status": "REPLACEMENT", "receipt_publisher": publisher_record})
    assert json.loads(destination.read_text()) == receipt
    assert not list(tmp_path.glob(".receipt.json.*.partial"))
