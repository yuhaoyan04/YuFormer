#!/usr/bin/env python3
"""Root-invoked synthetic eight-rank online diagnostic; never a release."""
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("fresh", "restore"), required=True)
    ap.add_argument("--repo-root", required=True)
    ap.add_argument("--candidate-backend-root", default=None,
                    help="optional isolated backend; defaults to repository RL backend")
    ap.add_argument("--run-root", required=True, help="Root-owned run; fresh creates it, restore reuses it")
    ap.add_argument("--node-control-source-root", required=True)
    ap.add_argument("--node-control-identity-sha256", required=True)
    ap.add_argument("--gpu-indices", required=True, help="exact visible 8-GPU roster")
    ap.add_argument("--training-seed", type=int, default=1729)
    ap.add_argument("--timeout-seconds", type=int, default=540)
    args = ap.parse_args()
    repo = Path(args.repo_root)
    candidate = Path(args.candidate_backend_root) if args.candidate_backend_root else repo / "rl/backends/torchtitan"
    run_root, node_root = Path(args.run_root), Path(args.node_control_source_root)
    fixture_root = _fixture_root_for(run_root)
    indices = [int(x) for x in args.gpu_indices.split(",")]
    fresh = args.phase == "fresh"
    if (not repo.is_absolute() or repo.is_symlink() or not repo.is_dir()
            or not candidate.is_absolute() or candidate.is_symlink() or not candidate.is_dir()
            or not run_root.is_absolute() or os.path.normpath(str(run_root)) != str(run_root)
            or run_root.is_symlink() or not run_root.parent.is_dir()
            or (fresh and run_root.exists())
            or (not fresh and (not run_root.is_dir() or not (run_root / "online-diagnostic-result.json").is_file()))
            or not node_root.is_absolute() or node_root.is_symlink() or not node_root.is_dir()
            or os.path.normpath(str(node_root)) != str(node_root)
            or len(indices) != 8 or len(set(indices)) != 8
            or any(i < 0 or i > 7 for i in indices)
            or os.environ.get("CUDA_VISIBLE_DEVICES") != ",".join(map(str, indices))
            or len(args.node_control_identity_sha256) != 64
            or any(c not in "0123456789abcdef" for c in args.node_control_identity_sha256)
            or not 120 <= args.timeout_seconds <= 540 or args.training_seed < 0):
        raise ValueError("E_DIAGNOSTIC_INPUT_BOUND")
    tmp, tmp_identity = _short_tmp()
    os.environ["TMPDIR"] = str(tmp)
    tempfile.tempdir = str(tmp)
    success = False
    try:
        _add_paths(repo, candidate)
        if fresh:
            tokenizer, model_yaml = _create_persistent_fixtures(run_root)
        else:
            tokenizer, model_yaml = _validate_persistent_fixtures(fixture_root)
        from yuformer_rl_ext.rl_online_gpu_config import make_source_attestation
        from yuformer_rl_ext.rl_origin_launcher import make_fresh_origin, load_same_run_origin
        from yuformer_rl_ext.rl_production_launcher import _factory_identity, launch
        attestation = make_source_attestation(tokenizer_path=str(tokenizer),
            model_config_path=str(model_yaml), context_handoff_sha256=SYNTHETIC_CONTEXT)
        if fresh:
            origin = make_fresh_origin(model_config_path=str(model_yaml),
                source_attestation_sha256=attestation.sha256, training_seed=args.training_seed,
                initial_load_path=None, model_only=False, hf_load=False)
            run_intent = "new_run"
        else:
            prior_origin = load_same_run_origin(run_root,
                source_attestation_sha256=attestation.sha256,
                model_config_path=str(model_yaml))
            if prior_origin.manifest.training_seed != args.training_seed:
                raise ValueError("E_RESTORE_SEED_DIFFERS_FROM_STORED_ORIGIN")
            origin = None
            run_intent = "same_run_resume"
        _factory_identity(FACTORY, FACTORY_DEPS)
        kwargs = {"model_config_path": str(model_yaml), "tokenizer_path": str(tokenizer),
            "training_seed": args.training_seed, "source_attestation_sha256": attestation.sha256,
            "world_size": 8, "context_handoff_sha256": SYNTHETIC_CONTEXT,
            "selected_gpu_indices": indices}
        rc = launch(run_root=run_root, run_intent=run_intent, origin=origin,
            config_factory_selector=FACTORY, config_factory_dependencies=FACTORY_DEPS,
            factory_kwargs=kwargs, nproc_per_node=8, timeout_seconds=args.timeout_seconds,
            mode="gpu_qualification", gpu_indices=tuple(indices),
            node_control_source_root=str(node_root),
            node_control_identity_sha256=args.node_control_identity_sha256,
            node_output_dir=str(run_root))
        if rc != 0:
            raise RuntimeError("E_ONLINE_LAUNCH_RETURN")
        result_path = run_root / ("online-diagnostic-result.json" if fresh
                                  else "online-fresh-process-restore-result.json")
        st = result_path.lstat()
        if not stat.S_ISREG(st.st_mode) or stat.S_ISLNK(st.st_mode) or st.st_size > 65536:
            raise RuntimeError("E_RESULT_FILE")
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if fresh:
            if (result.get("schema") != "rl-online-native-diagnostic-v3"
                    or result.get("step") != 2 or result.get("world_size") != 8
                    or result.get("checked_grpo_groups") != 16
                    or result.get("checked_nonzero_advantage_groups") != 16
                    or result.get("reference_kl_mode") != "DISABLED_KL_BETA_ZERO"
                    or result.get("formal_release") is not False
                    or len(result.get("worker_process_identities", ())) != 8):
                raise RuntimeError("E_FRESH_RESULT_CONTRACT")
        else:
            prior_path = run_root / "online-diagnostic-result.json"
            prior_stat = prior_path.lstat()
            if (not stat.S_ISREG(prior_stat.st_mode) or stat.S_ISLNK(prior_stat.st_mode)
                    or prior_stat.st_size > 65536):
                raise RuntimeError("E_PRIOR_RESULT_FILE")
            prior = json.loads(prior_path.read_text(encoding="utf-8"))
            _verify_restore_result_heads(prior,result)
            prior_pids = {(x["pid"], x["start_ticks"]) for x in prior["worker_process_identities"]}
            current_pids = {(x["pid"], x["start_ticks"]) for x in result.get("worker_process_identities", ())}
            if (result.get("schema") != "rl-online-fresh-process-restore-v1"
                    or result.get("phase") != "restore_only" or result.get("step") != 2
                    or result.get("world_size") != 8 or result.get("optimizer_updates") != 0
                    or result.get("rollout_requests") != 0
                    or result.get("fresh_process_restore") is not True
                    or result.get("formal_release") is not False
                    or result.get("step2_checkpoint_manifest_sha256") != prior.get("step2_checkpoint_manifest_sha256")
                    or len(current_pids) != 8 or current_pids & prior_pids):
                raise RuntimeError("E_FRESH_PROCESS_RESTORE_RESULT_CONTRACT")
        success = True
        print(json.dumps({"status": ("SYNTHETIC_ONLINE_RL_DP8_DIAGNOSTIC_COMPLETE_NOT_RELEASE"
            if fresh else "SYNTHETIC_ONLINE_RL_FRESH_PROCESS_RESTORE_COMPLETE_NOT_RELEASE"),
            "phase": args.phase, "formal_release": False, "result": str(result_path), "step": 2,
            "fixture_root_retained": str(fixture_root),
            "rollout_scalability": "OPEN_TINY_CPU_WORKER_ONLY"}, sort_keys=True))
        return 0
    finally:
        if success:
            _cleanup_tmp(tmp, tmp_identity)
        else:
            print("preserving owned short tmpdir for diagnosis", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
