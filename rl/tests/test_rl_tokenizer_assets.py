"""Synthetic boundary fixtures for V2 tokenizer asset identity.

These tests are proposed but unrun. The real-load fixture uses a tiny valid
HuggingFace tokenizers JSON and the pinned TorchTitan HuggingFaceTokenizer; it
does not claim any production tokenizer or model qualification.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from yuformer_rl_ext.rl_tokenizer_assets import (
    BoundRLTokenizer,
    TokenizerAssetError,
    TokenizerAssetManifest,
)
from torchtitan.components.tokenizer import HuggingFaceTokenizer


_TINY_TOKENIZER = {
    "version": "1.0",
    "truncation": None,
    "padding": None,
    "added_tokens": [],
    "normalizer": None,
    "pre_tokenizer": {"type": "Whitespace"},
    "post_processor": None,
    "decoder": None,
    "model": {
        "type": "WordLevel",
        "vocab": {"[UNK]": 0, "hello": 1, "world": 2},
        "unk_token": "[UNK]",
    },
}
_INLINE = "{{ messages[0]['content'] }}"
_STANDALONE = "{{ messages[0]['content'] }} | standalone"


def _assets(root: Path, *, standalone: bool = True) -> None:
    root.mkdir(parents=True)
    (root / "tokenizer.json").write_text(json.dumps(_TINY_TOKENIZER), encoding="utf-8")
    (root / "tokenizer_config.json").write_text(json.dumps({
        "bos_token": "[UNK]",
        "eos_token": "[UNK]",
        "chat_template": _INLINE,
    }), encoding="utf-8")
    if standalone:
        (root / "chat_template.jinja").write_text(_STANDALONE, encoding="utf-8")
    # TT's tokenizer.py does not read this model-weight file. It must not enter
    # the tokenizer identity or be opened by the asset scanner.
    (root / "model.safetensors").write_bytes(b"not-read-by-tokenizer-fixture")


def test_manifest_hashes_effective_assets_and_uses_tt_template_precedence(tmp_path):
    root_a = tmp_path / "assets-a"
    root_b = tmp_path / "assets-b"
    _assets(root_a, standalone=True)
    _assets(root_b, standalone=True)
    a = TokenizerAssetManifest.scan(root_a)
    b = TokenizerAssetManifest.scan(root_b)
    assert a.sha256 == b.sha256
    assert "model.safetensors" not in {item.name for item in a.files}
    assert a.backend_strategy == "tokenizer_json"
    assert a.selected_template is not None
    assert a.selected_template.kind == "standalone_jinja"
    assert a.selected_template.source_file == "chat_template.jinja"


def test_inline_template_is_selected_only_when_standalone_is_absent(tmp_path):
    root = tmp_path / "assets"
    _assets(root, standalone=False)
    manifest = TokenizerAssetManifest.scan(root)
    assert manifest.selected_template is not None
    assert manifest.selected_template.kind == "tokenizer_config_inline"
    assert manifest.selected_template.source_file == "tokenizer_config.json"


def test_inline_template_is_loaded_by_real_pinned_torchtitan_constructor(tmp_path):
    root = tmp_path / "assets"
    _assets(root, standalone=False)
    manifest = TokenizerAssetManifest.scan(root)
    config = BoundRLTokenizer.Config(
        asset_manifest=manifest,
        delegate_config=HuggingFaceTokenizer.Config(),
    )
    tokenizer = config.build(tokenizer_path=str(root))
    assert isinstance(tokenizer, BoundRLTokenizer)
    assert tokenizer.apply_chat_template([{"role": "user", "content": "hello"}]) == "hello"


def test_bound_proxy_rejects_postload_special_token_and_template_changes(tmp_path):
    root = tmp_path / "assets"
    _assets(root, standalone=True)
    manifest = TokenizerAssetManifest.scan(root)
    tokenizer = BoundRLTokenizer.Config(
        asset_manifest=manifest,
        delegate_config=HuggingFaceTokenizer.Config(),
    ).build(tokenizer_path=str(root))

    # Same-value assignments are harmless no-ops; changed values would make
    # the live tokenizer disagree with its content identity.
    tokenizer.bos_id = tokenizer.bos_id
    tokenizer.eos_token = tokenizer.eos_token
    with pytest.raises(TokenizerAssetError, match="bos_id cannot change"):
        tokenizer.bos_id = 7
    with pytest.raises(TokenizerAssetError, match="eos_token cannot change"):
        tokenizer.eos_token = "<different-eos>"
    with pytest.raises(TokenizerAssetError, match="chat template cannot change"):
        tokenizer.set_chat_template("{{ 'different' }}")
    assert tokenizer.apply_chat_template([{"role": "user", "content": "hello"}]).endswith(
        "standalone")


def test_proxy_does_not_expose_mutable_tokenizer_internals(tmp_path):
    root = tmp_path / "assets"
    _assets(root)
    tokenizer = BoundRLTokenizer.Config(
        asset_manifest=TokenizerAssetManifest.scan(root),
        delegate_config=HuggingFaceTokenizer.Config(),
    ).build(tokenizer_path=str(root))
    with pytest.raises(AttributeError, match="tokenizer"):
        _ = tokenizer.tokenizer


def test_tokenizer_config_rejects_overflowing_json_float(tmp_path):
    root = tmp_path / "assets"
    root.mkdir()
    (root / "tokenizer.json").write_text(json.dumps(_TINY_TOKENIZER), encoding="utf-8")
    (root / "tokenizer_config.json").write_text('{"unexpected":1e999}', encoding="utf-8")
    with pytest.raises(TokenizerAssetError, match="non-finite JSON number"):
        TokenizerAssetManifest.scan(root)


def test_asset_content_change_breaks_bound_manifest_before_real_load(tmp_path):
    root = tmp_path / "assets"
    _assets(root)
    manifest = TokenizerAssetManifest.scan(root)
    (root / "tokenizer_config.json").write_text(json.dumps({"chat_template": "changed"}), encoding="utf-8")
    config = BoundRLTokenizer.Config(asset_manifest=manifest)
    with pytest.raises(TokenizerAssetError, match="differ from the recipe-bound manifest"):
        config.build(tokenizer_path=str(root))


def test_symlinked_allowed_asset_is_rejected(tmp_path):
    root = tmp_path / "assets"
    root.mkdir()
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps(_TINY_TOKENIZER), encoding="utf-8")
    (root / "tokenizer.json").symlink_to(outside)
    with pytest.raises(TokenizerAssetError, match="single-link regular"):
        TokenizerAssetManifest.scan(root)


def test_bound_config_builds_real_torchtitan_tokenizer_and_hot_path_is_memory_only(tmp_path, monkeypatch):
    root = tmp_path / "assets"
    _assets(root)
    manifest = TokenizerAssetManifest.scan(root)
    config = BoundRLTokenizer.Config(
        asset_manifest=manifest,
        delegate_config=HuggingFaceTokenizer.Config(),
    )
    tokenizer = config.build(tokenizer_path=str(root))
    assert isinstance(tokenizer, BoundRLTokenizer)
    assert tokenizer.get_vocab_size() == 3
    token_ids = tokenizer.encode("hello", add_bos=False, add_eos=False)
    assert token_ids == [1]
    assert tokenizer.decode(token_ids) == "hello"
    assert tokenizer.apply_chat_template([{"role": "user", "content": "hello"}]) == _STANDALONE.replace(
        "{{ messages[0]['content'] }}", "hello")

    # The pinned TT tokenizer eagerly loads tokenizer.json, tokenizer_config,
    # and the chosen template in its constructor. The proxy forwards methods
    # to that in-memory delegate; it must not hash the asset files per token.
    def no_rescan(_root):
        raise AssertionError("hot-path methods must not perform full asset hashing")

    monkeypatch.setattr(TokenizerAssetManifest, "scan", no_rescan)
    assert tokenizer.encode("world", add_bos=False, add_eos=False) == [2]
    assert tokenizer.decode([2]) == "world"
    assert tokenizer.apply_chat_template([{"role": "user", "content": "hello"}]).endswith("standalone")

