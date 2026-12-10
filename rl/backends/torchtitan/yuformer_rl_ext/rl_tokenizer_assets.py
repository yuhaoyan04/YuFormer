"""Content identity for the files read by the pinned TorchTitan HF tokenizer.

The manifest deliberately excludes the physical asset-directory path and file
stat tuples. Those are operational observations; semantic identity is the
logical filename set plus byte sizes and SHA256 digests. ``BoundRLTokenizer``
checks that identity before and after TorchTitan's eager tokenizer constructor,
then keeps the already-loaded object in memory. It does not hash files in the
encode/decode/chat-template hot path.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
from typing import Any

from torchtitan.components.tokenizer import BaseTokenizer, HuggingFaceTokenizer

SCHEMA = "yuformer-tt-hf-tokenizer-assets-v1"
MAX_TOKENIZER_JSON_BYTES = 128 << 20
MAX_VOCAB_BYTES = 128 << 20
MAX_CONFIG_BYTES = 8 << 20
MAX_TEMPLATE_BYTES = 8 << 20
MAX_MERGES_BYTES = 128 << 20
MAX_TOTAL_ASSET_BYTES = 256 << 20
CHUNK_BYTES = 1 << 20
_SHA256 = re.compile(r"^[0-9a-f]{64}$")

# These names cover files opened by the pinned TorchTitan tokenizer.py. Other
# files in an HF assets directory (weights/configs) are intentionally ignored.
_LIMITS = {
    "tokenizer.json": MAX_TOKENIZER_JSON_BYTES,
    "vocab.json": MAX_VOCAB_BYTES,
    "vocab.txt": MAX_VOCAB_BYTES,
    "merges.txt": MAX_MERGES_BYTES,
    "tokenizer_config.json": MAX_CONFIG_BYTES,
    "chat_template.jinja": MAX_TEMPLATE_BYTES,
}


class TokenizerAssetError(ValueError):
    """Tokenizer asset set is unsupported, unstable, or differs from its pin."""


def _canonical_sha256(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                     allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _json_unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise TokenizerAssetError("duplicate key in tokenizer_config.json")
        result[key] = value
    return result


def _reject_constant(_value):
    raise TokenizerAssetError("non-finite JSON constant in tokenizer_config.json")


def _parse_finite_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise TokenizerAssetError("non-finite JSON number in tokenizer_config.json")
    return parsed


def _identity(st: os.stat_result) -> tuple[int, ...]:
    return (st.st_dev, st.st_ino, st.st_size, st.st_mode, st.st_nlink,
            st.st_mtime_ns, st.st_ctime_ns)


@dataclass(frozen=True, slots=True)
class TokenizerAssetFile:
    name: str
    size_bytes: int
    sha256: str

    def __post_init__(self) -> None:
        if self.name not in _LIMITS:
            raise TokenizerAssetError("asset filename is outside the pinned TT allowlist")
        if type(self.size_bytes) is not int or not 0 <= self.size_bytes <= _LIMITS[self.name]:
            raise TokenizerAssetError("asset size is outside its per-file bound")
        if type(self.sha256) is not str or not _SHA256.fullmatch(self.sha256):
            raise TokenizerAssetError("asset SHA256 is malformed")


@dataclass(frozen=True, slots=True)
class TemplateBinding:
    kind: str
    source_file: str
    text_sha256: str

    def __post_init__(self) -> None:
        if self.kind not in {"standalone_jinja", "tokenizer_config_inline"}:
            raise TokenizerAssetError("unsupported selected template kind")
        if self.source_file not in {"chat_template.jinja", "tokenizer_config.json"}:
            raise TokenizerAssetError("selected template source is not a TT tokenizer input")
        if type(self.text_sha256) is not str or not _SHA256.fullmatch(self.text_sha256):
            raise TokenizerAssetError("selected template digest is malformed")


@dataclass(frozen=True, slots=True)
class TokenizerAssetManifest:
    schema_version: str
    backend_strategy: str
    files: tuple[TokenizerAssetFile, ...]
    selected_template: TemplateBinding | None

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA:
            raise TokenizerAssetError("unsupported tokenizer asset manifest schema")
        if self.backend_strategy not in {
            "tokenizer_json", "vocab_json_with_merges", "vocab_json_wordlevel",
            "vocab_txt_with_merges", "vocab_txt_wordlevel",
        }:
            raise TokenizerAssetError("unsupported pinned TorchTitan tokenizer backend")
        names = [item.name for item in self.files]
        if names != sorted(set(names)):
            raise TokenizerAssetError("asset entries must be sorted and unique")
        total = sum(item.size_bytes for item in self.files)
        if total > MAX_TOTAL_ASSET_BYTES:
            raise TokenizerAssetError("tokenizer asset set exceeds its aggregate bound")
        present = set(names)
        if self.backend_strategy == "tokenizer_json" and "tokenizer.json" not in present:
            raise TokenizerAssetError("tokenizer.json backend lacks its required file")
        if self.backend_strategy.startswith("vocab_json") and "vocab.json" not in present:
            raise TokenizerAssetError("vocab.json backend lacks its required file")
        if self.backend_strategy.startswith("vocab_txt") and "vocab.txt" not in present:
            raise TokenizerAssetError("vocab.txt backend lacks its required file")
        if self.backend_strategy.endswith("with_merges") and "merges.txt" not in present:
            raise TokenizerAssetError("BPE backend lacks its merges file")
        if self.selected_template is not None:
            if self.selected_template.source_file not in present:
                raise TokenizerAssetError("selected template source is absent from the manifest")

    def identity_dict(self) -> dict[str, Any]:
        """Stable semantic binding; contains no absolute path or filesystem stat."""
        return {
            "schema_version": self.schema_version,
            "backend_strategy": self.backend_strategy,
            "files": [
                {"name": item.name, "size_bytes": item.size_bytes, "sha256": item.sha256}
                for item in self.files
            ],
            "selected_template": None if self.selected_template is None else {
                "kind": self.selected_template.kind,
                "source_file": self.selected_template.source_file,
                "text_sha256": self.selected_template.text_sha256,
            },
        }

    @property
    def sha256(self) -> str:
        return _canonical_sha256(self.identity_dict())

    @classmethod
    def scan(cls, root: str | Path) -> "TokenizerAssetManifest":
        """Hash only actual TT tokenizer allowlist assets under ``root``.

        A single-link regular file is opened relative to a pinned directory fd,
        streamed with a fixed cap, and checked against before/after fstat and
        directory-entry identity. Physical paths and stat tuples are not stored.
        """
        asset_root = Path(root)
        try:
            root_before = asset_root.lstat()
        except OSError as exc:
            raise TokenizerAssetError("tokenizer asset directory is missing") from exc
        if not stat.S_ISDIR(root_before.st_mode) or stat.S_ISLNK(root_before.st_mode):
            raise TokenizerAssetError("tokenizer asset root must be a real directory")
        resolved_root = asset_root.resolve(strict=True)
        flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
        try:
            dirfd = os.open(resolved_root, flags)
        except OSError as exc:
            raise TokenizerAssetError("tokenizer asset directory could not be pinned") from exc
        entries: list[TokenizerAssetFile] = []
        retained_config: bytes | None = None
        retained_template: bytes | None = None
        total = 0
        try:
            root_fd_before = _identity(os.fstat(dirfd))
            if root_fd_before != _identity(root_before):
                raise TokenizerAssetError("tokenizer asset root changed before directory scan")
            try:
                names = set(os.listdir(dirfd))
            except OSError as exc:
                raise TokenizerAssetError("tokenizer asset directory enumeration failed") from exc
            for name in sorted(names & set(_LIMITS)):
                before_stat = os.stat(name, dir_fd=dirfd, follow_symlinks=False)
                if not stat.S_ISREG(before_stat.st_mode) or before_stat.st_nlink != 1:
                    raise TokenizerAssetError(f"tokenizer asset {name} must be a single-link regular file")
                cap = _LIMITS[name]
                if before_stat.st_size > cap:
                    raise TokenizerAssetError(f"tokenizer asset {name} exceeds its byte cap")
                total += before_stat.st_size
                if total > MAX_TOTAL_ASSET_BYTES:
                    raise TokenizerAssetError("tokenizer asset set exceeds its aggregate byte cap")
                fd = os.open(name, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) |
                             getattr(os, "O_CLOEXEC", 0), dir_fd=dirfd)
                try:
                    fd_before = _identity(os.fstat(fd))
                    if fd_before != _identity(before_stat):
                        raise TokenizerAssetError(f"tokenizer asset {name} changed before open")
                    digest = hashlib.sha256()
                    count = 0
                    keep: bytearray | None = bytearray() if name in {
                        "tokenizer_config.json", "chat_template.jinja"
                    } else None
                    while True:
                        block = os.read(fd, CHUNK_BYTES)
                        if not block:
                            break
                        count += len(block)
                        if count > cap or count > before_stat.st_size:
                            raise TokenizerAssetError(f"tokenizer asset {name} grew while hashing")
                        digest.update(block)
                        if keep is not None:
                            keep.extend(block)
                    fd_after = _identity(os.fstat(fd))
                finally:
                    os.close(fd)
                after_stat = os.stat(name, dir_fd=dirfd, follow_symlinks=False)
                if (count != before_stat.st_size or fd_after != fd_before or
                        _identity(after_stat) != fd_before):
                    raise TokenizerAssetError(f"tokenizer asset {name} changed during hashing")
                entries.append(TokenizerAssetFile(name=name, size_bytes=count,
                                                   sha256=digest.hexdigest()))
                if name == "tokenizer_config.json" and keep is not None:
                    retained_config = bytes(keep)
                elif name == "chat_template.jinja" and keep is not None:
                    retained_template = bytes(keep)
            root_fd_after = _identity(os.fstat(dirfd))
            root_path_after = asset_root.lstat()
            if (root_fd_after != root_fd_before or
                    _identity(root_path_after) != _identity(root_before)):
                raise TokenizerAssetError("tokenizer asset directory changed during scan")
        finally:
            os.close(dirfd)

        present = {entry.name for entry in entries}
        if "tokenizer.json" in present:
            strategy = "tokenizer_json"
        elif "vocab.json" in present:
            strategy = "vocab_json_with_merges" if "merges.txt" in present else "vocab_json_wordlevel"
        elif "vocab.txt" in present:
            strategy = "vocab_txt_with_merges" if "merges.txt" in present else "vocab_txt_wordlevel"
        else:
            raise TokenizerAssetError("no supported tokenizer.json, vocab.json, or vocab.txt found")

        selected: TemplateBinding | None = None
        config: dict[str, Any] | None = None
        if retained_config is not None:
            try:
                config = json.loads(retained_config, object_pairs_hook=_json_unique,
                                    parse_constant=_reject_constant,
                                    parse_float=_parse_finite_float)
            except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
                raise TokenizerAssetError("tokenizer_config.json is invalid strict UTF-8 JSON") from exc
            if not isinstance(config, dict):
                raise TokenizerAssetError("tokenizer_config.json must be an object")
        if retained_template is not None:
            try:
                template_text = retained_template.decode("utf-8", errors="strict")
            except UnicodeDecodeError as exc:
                raise TokenizerAssetError("chat_template.jinja is not valid UTF-8") from exc
            selected = TemplateBinding(
                kind="standalone_jinja", source_file="chat_template.jinja",
                text_sha256=hashlib.sha256(template_text.encode("utf-8")).hexdigest(),
            )
        elif config is not None:
            inline = config.get("chat_template")
            if inline is not None:
                if type(inline) is not str:
                    raise TokenizerAssetError("pinned TorchTitan requires chat_template to be one string")
                selected = TemplateBinding(
                    kind="tokenizer_config_inline", source_file="tokenizer_config.json",
                    text_sha256=hashlib.sha256(inline.encode("utf-8")).hexdigest(),
                )

        return cls(schema_version=SCHEMA, backend_strategy=strategy,
                   files=tuple(sorted(entries, key=lambda item: item.name)),
                   selected_template=selected)


class BoundRLTokenizer(BaseTokenizer):
    """TT-compatible proxy around the real eagerly constructed HF tokenizer."""

    @dataclass(kw_only=True, slots=True)
    class Config(HuggingFaceTokenizer.Config):
        asset_manifest: TokenizerAssetManifest
        delegate_config: HuggingFaceTokenizer.Config = field(
            default_factory=HuggingFaceTokenizer.Config
        )

        def __post_init__(self) -> None:
            if not isinstance(self.asset_manifest, TokenizerAssetManifest):
                raise TypeError("BoundRLTokenizer.Config requires a typed asset manifest")
            if not isinstance(self.delegate_config, HuggingFaceTokenizer.Config):
                raise TypeError("delegate_config must be the pinned TorchTitan HuggingFaceTokenizer.Config")

        def build(self, *, tokenizer_path: str, **kwargs):
            root = Path(tokenizer_path)
            before = TokenizerAssetManifest.scan(root)
            if before != self.asset_manifest:
                raise TokenizerAssetError("tokenizer assets differ from the recipe-bound manifest before load")
            delegate = HuggingFaceTokenizer(config=self.delegate_config, tokenizer_path=str(root))
            after = TokenizerAssetManifest.scan(root)
            if after != self.asset_manifest:
                raise TokenizerAssetError("tokenizer assets changed during TorchTitan tokenizer construction")
            _validate_loaded_template(delegate, self.asset_manifest)
            return BoundRLTokenizer(delegate, self.asset_manifest)

    def __init__(self, delegate: HuggingFaceTokenizer, manifest: TokenizerAssetManifest):
        if not isinstance(delegate, HuggingFaceTokenizer):
            raise TypeError("BoundRLTokenizer wraps the actual pinned HuggingFaceTokenizer")
        if not isinstance(manifest, TokenizerAssetManifest):
            raise TypeError("BoundRLTokenizer requires a typed asset manifest")
        object.__setattr__(self, "_BoundRLTokenizer__delegate", delegate)
        object.__setattr__(self, "asset_manifest", manifest)
        object.__setattr__(self, "_chat_template", delegate._chat_template)
        # This wrapper is a proxy; expose the compiled template object and
        # special-token properties through methods/properties below.

    def __setattr__(self, name: str, value: Any) -> None:
        if name in {"asset_manifest", "_BoundRLTokenizer__delegate"} and hasattr(self, name):
            raise TokenizerAssetError("tokenizer asset binding cannot be replaced after construction")
        if name == "_chat_template" and hasattr(self, "_chat_template"):
            raise TokenizerAssetError("compiled chat template is immutable after asset binding")
        object.__setattr__(self, name, value)

    def _delegate(self) -> HuggingFaceTokenizer:
        try:
            return object.__getattribute__(self, "_BoundRLTokenizer__delegate")
        except AttributeError as exc:
            raise AttributeError("BoundRLTokenizer delegate is not initialized") from exc

    def __getattr__(self, name: str):
        # Never recurse through self.__getattr__ while the proxy is being
        # initialized. Do not expose mutable tokenizer/config internals.
        delegate = object.__getattribute__(self, "_delegate")()
        if name.startswith("_") or name in {"tokenizer", "_hf_config", "tokenizer_path"}:
            raise AttributeError(name)
        return getattr(delegate, name)

    @staticmethod
    def _same_bound_value(current: Any, value: Any) -> bool:
        return type(current) is type(value) and current == value

    def _set_bound_special(self, field_name: str, value: Any) -> None:
        current = getattr(self._delegate(), field_name)
        if not self._same_bound_value(current, value):
            raise TokenizerAssetError(f"{field_name} cannot change after tokenizer asset binding")

    @property
    def bos_id(self):
        return self._delegate().bos_id

    @bos_id.setter
    def bos_id(self, value):
        self._set_bound_special("bos_id", value)

    @property
    def eos_id(self):
        return self._delegate().eos_id

    @eos_id.setter
    def eos_id(self, value):
        self._set_bound_special("eos_id", value)

    @property
    def bos_token(self):
        return self._delegate().bos_token

    @bos_token.setter
    def bos_token(self, value):
        self._set_bound_special("bos_token", value)

    @property
    def eos_token(self):
        return self._delegate().eos_token

    @eos_token.setter
    def eos_token(self, value):
        self._set_bound_special("eos_token", value)

    def encode(self, *args, **kwargs):
        return self._delegate().encode(*args, **kwargs)

    def decode(self, *args, **kwargs):
        return self._delegate().decode(*args, **kwargs)

    def get_vocab_size(self):
        return self._delegate().get_vocab_size()

    def get_vocab(self):
        return self._delegate().get_vocab()

    def token_to_id(self, token: str):
        return self._delegate().token_to_id(token)

    def id_to_token(self, token_id: int):
        return self._delegate().id_to_token(token_id)

    def apply_chat_template(self, messages: list[dict[str, Any]], **kwargs) -> str:
        return self._delegate().apply_chat_template(messages, **kwargs)

    def set_chat_template(self, template: str) -> None:
        selected = self.asset_manifest.selected_template
        if (selected is None or type(template) is not str or
                hashlib.sha256(template.encode("utf-8")).hexdigest() != selected.text_sha256):
            raise TokenizerAssetError("chat template cannot change after tokenizer asset binding")
        # Equal content is already compiled by the pinned TT constructor.
        # Keep this operation a no-op to avoid mutating the loaded delegate.


def _validate_loaded_template(delegate: HuggingFaceTokenizer,
                              manifest: TokenizerAssetManifest) -> None:
    selected = manifest.selected_template
    loaded_config = getattr(delegate, "_hf_config", None)
    loaded_template = getattr(delegate, "_chat_template", None)
    if selected is None:
        if loaded_template is not None:
            raise TokenizerAssetError("TorchTitan loaded an unexpected chat template")
        return
    if loaded_template is None:
        raise TokenizerAssetError("TorchTitan did not load the selected bound chat template")
    if selected.kind == "standalone_jinja":
        if selected.source_file != HuggingFaceTokenizer.CHAT_TEMPLATE_FILE:
            raise TokenizerAssetError("standalone template does not match TorchTitan priority")
        return
    if selected.kind == "tokenizer_config_inline":
        if not isinstance(loaded_config, dict) or type(loaded_config.get("chat_template")) is not str:
            raise TokenizerAssetError("inline template binding differs from loaded tokenizer config")
        actual = hashlib.sha256(loaded_config["chat_template"].encode("utf-8")).hexdigest()
        if actual != selected.text_sha256:
            raise TokenizerAssetError("loaded inline chat template differs from the bound asset manifest")
