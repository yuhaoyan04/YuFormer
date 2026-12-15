#!/usr/bin/env python3
"""Root-invoked fresh, positive-resume and zero-work-restore DP8 diagnostic; never a release."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import sys
import tempfile

FACTORY = "yuformer_rl_ext.rl_online_gpu_config:build_config"
FACTORY_DEPS = (
    "yuformer_rl_ext.rl_dcp_recipe:build_rl_dcp_trainer_config",
    "yuformer_rl_ext.rl_production_launcher:build_verified_trainer_config",
    "yuformer_rl_ext.rl_config_seal:issue_builder_entry_seal",
    "yuformer_rl_ext.rl_online_gpu_worker:run_fresh_then_resume",
    "yuformer_rl_ext.rl_online_gpu_worker:run_restore_only",
    "yuformer_rl_ext.rl_online_gpu_rankzero_callbacks:configure_sampler_model",
    "yuformer_rl_ext.rl_online_gpu_phases:run_fresh_step1",
    "yuformer_rl_ext.rl_online_gpu_phases:run_continue_step1_to_step2",
    "yuformer_rl_ext.rl_online_gpu_phases:run_restore_step2",
)
SYNTHETIC_CONTEXT = hashlib.sha256(
    b"yuformer-online-dp8-synthetic-diagnostic-v5-no-production-prompt-or-reward"
).hexdigest()


def _short_tmp():
    path = Path(tempfile.mkdtemp(prefix="yf-rlo-", dir="/tmp"))
    os.chmod(path, 0o700)
    st = path.lstat()
    identity = (st.st_dev, st.st_ino, st.st_uid, stat.S_IMODE(st.st_mode))
    if (not stat.S_ISDIR(st.st_mode) or stat.S_ISLNK(st.st_mode)
            or st.st_uid != os.geteuid() or stat.S_IMODE(st.st_mode) != 0o700
            or len(os.fsencode(str(path))) > 48):
        shutil.rmtree(path, ignore_errors=True)
        raise RuntimeError("E_SHORT_TMPDIR")
    return path, identity


def _cleanup_tmp(path, identity):
    st = path.lstat()
    if ((st.st_dev, st.st_ino, st.st_uid, stat.S_IMODE(st.st_mode)) != identity
            or not stat.S_ISDIR(st.st_mode) or stat.S_ISLNK(st.st_mode)):
        raise RuntimeError("E_TMPDIR_IDENTITY_CHANGED")
    shutil.rmtree(path)


def _write(path, payload):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL |
                 getattr(os, "O_NOFOLLOW", 0), 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def _fixture_files(tmp):
    tokenizer = tmp / "tokenizer"
    tokenizer.mkdir(mode=0o700)
    vocab = {"[EOS]": 0, "[BOS]": 1, "[UNK]": 2}
    vocab.update({f"t{i}": i for i in range(3, 64)})
    added = []
    for token_id, text in ((0, "[EOS]"), (1, "[BOS]"), (2, "[UNK]")):
        added.append({"id": token_id, "content": text, "single_word": False,
            "lstrip": False, "rstrip": False, "normalized": False, "special": True})
    tokenizer_json = {"version": "1.0", "truncation": None, "padding": None,
        "added_tokens": added, "normalizer": None,
        "pre_tokenizer": {"type": "Whitespace"}, "post_processor": None,
        "decoder": None, "model": {"type": "WordLevel", "vocab": vocab,
                                      "unk_token": "[UNK]"}}
    tokenizer_config = {"tokenizer_class": "PreTrainedTokenizerFast", "unk_token": "[UNK]",
        "pad_token": "[EOS]", "bos_token": "[BOS]", "eos_token": "[EOS]",
        "add_bos_token": False, "add_eos_token": False}
    encode = lambda obj: json.dumps(obj, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode("utf-8")
    _write(tokenizer / "tokenizer.json", encode(tokenizer_json))
    _write(tokenizer / "tokenizer_config.json", encode(tokenizer_config))
    model_config = tmp / "model_configs.yaml"
    _write(model_config, (
        "presets:\n  tiny:\n"
        "    vocab_size: 64\n    hidden_size: 256\n    intermediate_size: 512\n"
        "    num_layers: 2\n    num_heads: 4\n    num_kv_heads: 2\n"
        "    max_seq_len: 16\n    window_size: 4\n    attention_every: 2\n"
        "    rope_every: 1\n    rope_percent: 0.334\n    qk_norm: true\n"
        "    attention_output_gate: true\n    tie_word_embeddings: true\n"
        "    pad_token_id: 0\n    eos_token_id: 0\n    attn_impl: sdpa\n").encode("utf-8"))
    return tokenizer, model_config


def _fixture_root_for(run_root):
    return run_root.parent / ("." + run_root.name + ".rl-online-fixtures")


def _create_persistent_fixtures(run_root):
    root = _fixture_root_for(run_root)
    parent = root.parent.lstat()
    if (not stat.S_ISDIR(parent.st_mode) or stat.S_ISLNK(parent.st_mode)
            or parent.st_uid != os.geteuid()):
        raise ValueError("E_FIXTURE_PARENT_IDENTITY")
    if root.exists() or root.is_symlink():
        raise ValueError("E_FIXTURE_ROOT_ALREADY_EXISTS")
    root.mkdir(mode=0o700)
    tokenizer, model_yaml = _fixture_files(root)
    _validate_persistent_fixtures(root)
    return tokenizer, model_yaml


def _validate_persistent_fixtures(root):
    root = Path(root)
    st = root.lstat()
    if (not stat.S_ISDIR(st.st_mode) or stat.S_ISLNK(st.st_mode)
            or st.st_uid != os.geteuid() or stat.S_IMODE(st.st_mode) != 0o700):
        raise ValueError("E_FIXTURE_ROOT_IDENTITY")
    if {p.name for p in root.iterdir()} != {"tokenizer", "model_configs.yaml"}:
        raise ValueError("E_FIXTURE_ROOT_ROSTER")
    tokenizer = root / "tokenizer"
    ts = tokenizer.lstat()
    if (not stat.S_ISDIR(ts.st_mode) or stat.S_ISLNK(ts.st_mode)
            or ts.st_uid != os.geteuid() or stat.S_IMODE(ts.st_mode) != 0o700):
        raise ValueError("E_FIXTURE_TOKENIZER_DIR")
    required = (tokenizer / "tokenizer.json", tokenizer / "tokenizer_config.json",
                root / "model_configs.yaml")
    for path in required:
        item = path.lstat()
        limit = 65536 if path.name != "model_configs.yaml" else 16384
        if (not stat.S_ISREG(item.st_mode) or stat.S_ISLNK(item.st_mode)
                or item.st_uid != os.geteuid() or item.st_size <= 0 or item.st_size > limit):
            raise ValueError("E_FIXTURE_FILE_IDENTITY_OR_SIZE")
    names = {p.name for p in tokenizer.iterdir()}
    if names != {"tokenizer.json", "tokenizer_config.json"}:
        raise ValueError("E_FIXTURE_TOKENIZER_ROSTER")
    return tokenizer, root / "model_configs.yaml"


def _add_paths(repo, candidate):
    paths = [candidate, (repo / "rl/src" if candidate == repo / "rl/backends/torchtitan" else candidate.parent / "src"), repo / "data/posttrain-backends/torchtitan-v0.3.0-sft-padding-v1",
        repo / "rl/backends/torchtitan", repo / "rl/src", repo / "model/src",
        repo / "pretrain/backends/torchtitan", repo / "pretrain/src"]
    if any(not p.is_dir() or p.is_symlink() for p in paths):
        raise RuntimeError("E_SOURCE_ROOT_MISSING_OR_SYMLINK")
    for item in reversed(paths):
        sys.path.insert(0, str(item))
    inherited = [x for x in os.environ.get("PYTHONPATH", "").split(os.pathsep) if x]
    os.environ["PYTHONPATH"] = os.pathsep.join(
        [str(p) for p in paths] + [x for x in inherited if x not in {str(p) for p in paths}])
    os.environ["YUFORMER_ROOT"] = str(repo)


def _verify_restore_result_heads(prior, result):
    from yuformer_rl_ext.rl_online_gpu_worker import _verify_restored_policy_head
    for row in (prior,result):
        head=row.get("policy_head")
        if type(head) is not dict or row.get("policy_head_sha256")!=head.get("policy_head_sha256"):
            raise ValueError("E_RESULT_STRUCTURED_POLICY_HEAD")
    return _verify_restored_policy_head(prior["policy_head"],result["policy_head"])


def _read_result(path: Path):
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode) or before.st_size > 65536:
            raise ValueError("E_PHASE_RESULT_FILE")
        raw = bytearray()
        while len(raw) <= 65536:
            piece = os.read(fd, min(4096, 65537 - len(raw)))
            if not piece:
                break
            raw.extend(piece)
        after = os.fstat(fd)
        ident = lambda x: (x.st_dev, x.st_ino, x.st_size, x.st_mtime_ns, x.st_ctime_ns)
        if len(raw) != before.st_size or ident(before) != ident(after):
            raise ValueError("E_PHASE_RESULT_CHANGED")
    finally:
        os.close(fd)
    value = json.loads(raw)
    if type(value) is not dict or json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n" != bytes(raw):
        raise ValueError("E_PHASE_RESULT_NONCANONICAL")
    return value, bytes(raw)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("fresh", "continue", "restore"), required=True)
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--candidate-backend-root", default=None,
                        help="optional isolated backend; defaults to repository RL backend")
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--node-control-source-root", required=True)
    parser.add_argument("--node-control-identity-sha256", required=True)
    parser.add_argument("--gpu-indices", required=True)
    parser.add_argument("--training-seed", type=int, default=1729)
    parser.add_argument("--timeout-seconds", type=int, default=540)
    args = parser.parse_args()
    repo, root, node_root = Path(args.repo_root), Path(args.run_root), Path(args.node_control_source_root)
    candidate = Path(args.candidate_backend_root) if args.candidate_backend_root else repo / "rl/backends/torchtitan"
    prefix_path = root / "online-prefix-step1.json"
    step2_path = root / "online-diagnostic-result.json"
    restore_path = root / "online-fresh-process-restore-result.json"
    if (not repo.is_absolute() or repo.is_symlink() or not repo.is_dir()
            or not root.is_absolute() or os.path.normpath(str(root)) != str(root)
            or root.is_symlink() or not root.parent.is_dir()
            or not node_root.is_absolute() or node_root.is_symlink() or not node_root.is_dir()
            or os.path.normpath(str(node_root)) != str(node_root)):
        raise ValueError("E_PHASE_PATH_BINDING")
    if args.phase == "fresh":
        if root.exists() or prefix_path.exists() or step2_path.exists() or restore_path.exists():
            raise ValueError("E_FRESH_OUTPUT_PRESENT")
    elif args.phase == "continue":
        if (not root.is_dir() or step2_path.exists() or restore_path.exists()):
            raise ValueError("E_CONTINUE_REQUIRES_STEP1_ONLY")
    elif not (root.is_dir() and prefix_path.is_file() and step2_path.is_file()
              and not restore_path.exists()):
        raise ValueError("E_RESTORE_REQUIRES_PREFIX_AND_STEP2")
    try:
        indices = [int(value) for value in args.gpu_indices.split(",")]
    except ValueError as exc:
        raise ValueError("E_GPU_ROSTER") from exc
    if (len(indices) != 8 or len(set(indices)) != 8 or any(i < 0 or i > 7 for i in indices)
            or os.environ.get("CUDA_VISIBLE_DEVICES") != ",".join(map(str, indices))
            or len(args.node_control_identity_sha256) != 64
            or any(c not in "0123456789abcdef" for c in args.node_control_identity_sha256)
            or not 120 <= args.timeout_seconds <= 540 or args.training_seed < 0):
        raise ValueError("E_PHASE_INPUT_CONTRACT")
    tmp, tmp_identity = _short_tmp()
    os.environ["TMPDIR"] = str(tmp)
    tempfile.tempdir = str(tmp)
    success = False
    try:
        _add_paths(repo, candidate)
        if args.phase == "fresh":
            tokenizer, model_yaml = _create_persistent_fixtures(root)
        else:
            tokenizer, model_yaml = _validate_persistent_fixtures(_fixture_root_for(root))
        from yuformer_rl_ext.rl_online_gpu_config import make_source_attestation
        from yuformer_rl_ext.rl_origin_launcher import make_fresh_origin, load_same_run_origin
        from yuformer_rl_ext.rl_online_gpu_phases import intent_for_phase, read_step1_prefix
        from yuformer_rl_ext.rl_production_launcher import _factory_identity, launch
        attestation = make_source_attestation(tokenizer_path=str(tokenizer),
            model_config_path=str(model_yaml), context_handoff_sha256=SYNTHETIC_CONTEXT)
        if args.phase == "fresh":
            origin = make_fresh_origin(model_config_path=str(model_yaml),
                source_attestation_sha256=attestation.sha256, training_seed=args.training_seed,
                initial_load_path=None, model_only=False, hf_load=False)
        else:
            prior = load_same_run_origin(root, source_attestation_sha256=attestation.sha256,
                                         model_config_path=str(model_yaml))
            if prior.manifest.training_seed != args.training_seed:
                raise ValueError("E_PHASE_ORIGIN_SEED")
            origin = None
        if args.phase != "fresh":
            prefix, prefix_sha = read_step1_prefix(prefix_path, run_root=str(root))
        else:
            prefix = prefix_sha = None
        if args.phase == "restore":
            step2, _ = _read_result(step2_path)
            if (step2.get("schema") != "rl-online-native-diagnostic-v3"
                    or step2.get("phase") != "continue" or step2.get("step") != 2
                    or step2.get("formal_release") is not False
                    or step2.get("step1_prefix_sha256") != prefix_sha
                    or step2.get("step1_manifest_sha256") != prefix["step1_manifest_sha256"]
                    or step2.get("recipe_identity_sha256") != prefix["recipe_identity_sha256"]):
                raise ValueError("E_RESTORE_PREFIX_RESULT_BINDING")
        _factory_identity(FACTORY, FACTORY_DEPS)
        factory_kwargs = {
            "model_config_path": str(model_yaml), "tokenizer_path": str(tokenizer),
            "training_seed": args.training_seed, "source_attestation_sha256": attestation.sha256,
            "world_size": 8, "context_handoff_sha256": SYNTHETIC_CONTEXT,
            "selected_gpu_indices": indices,
        }
        intent = intent_for_phase(args.phase)
        code = launch(run_root=root, run_intent=intent, origin=origin,
            config_factory_selector=FACTORY, config_factory_dependencies=FACTORY_DEPS,
            factory_kwargs=factory_kwargs, nproc_per_node=8, timeout_seconds=args.timeout_seconds,
            mode="gpu_qualification", gpu_indices=tuple(indices),
            node_control_source_root=str(node_root),
            node_control_identity_sha256=args.node_control_identity_sha256,
            node_output_dir=str(root), diagnostic_phase=args.phase)
        if code != 0:
            raise RuntimeError("E_PHASE_LAUNCH_RETURN")
        if args.phase == "fresh":
            prefix, _ = read_step1_prefix(prefix_path, run_root=str(root))
        elif args.phase == "continue":
            step2, _ = _read_result(step2_path)
            if (step2.get("schema") != "rl-online-native-diagnostic-v3"
                    or step2.get("phase") != "continue" or step2.get("step") != 2
                    or step2.get("step1_prefix_sha256") != prefix_sha
                    or step2.get("step1_manifest_sha256") != prefix["step1_manifest_sha256"]
                    or step2.get("optimizer_updates_in_phase") != 1
                    or step2.get("formal_release") is not False):
                raise ValueError("E_CONTINUE_RESULT_CONTRACT")
        else:
            restored, _ = _read_result(restore_path)
            _verify_restore_result_heads(step2, restored)
            prior_ids = {(x["pid"], x["start_ticks"]) for x in step2["worker_process_identities"]}
            current_ids = {(x["pid"], x["start_ticks"]) for x in restored["worker_process_identities"]}
            if (restored.get("schema") != "rl-online-fresh-process-restore-v1"
                    or restored.get("phase") != "restore_only" or restored.get("step") != 2
                    or restored.get("optimizer_updates") != 0 or restored.get("rollout_requests") != 0
                    or restored.get("formal_release") is not False or len(current_ids) != 8
                    or prior_ids.intersection(current_ids)):
                raise ValueError("E_RESTORE_RESULT_CONTRACT")
        success = True
        print(json.dumps({"phase": args.phase,
            "status": "SYNTHETIC_ONLINE_POSITIVE_RESUME_DIAGNOSTIC_NOT_RELEASE",
            "formal_release": False, "run_root": str(root)}, sort_keys=True))
        return 0
    finally:
        if success:
            _cleanup_tmp(tmp, tmp_identity)
        else:
            print("preserving owned short tmpdir for diagnosis", file=sys.stderr)


if __name__ == "__main__":
    main()
