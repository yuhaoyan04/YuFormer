#!/usr/bin/env python3
"""One-arm, synthetic-only native CUDA generation diagnostic; not a benchmark."""
import argparse
import hashlib
import json
import os
from pathlib import Path


SCHEMA = "yuformer.sft-synthetic-generation-arm-plan.v4"
CASE_SCHEMA = "yuformer.sft-synthetic-generation-cases.v1"
N_CASES = 64
N_RANKS = 8
EXPECTED_PARAMS = 1_516_600_064


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _sha_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def make_cases(seed=0):
    """Generate a stable local arithmetic roster; no external dataset or tokenizer."""
    if type(seed) is not int or seed != 0:
        raise ValueError("this diagnostic fixes seed=0")
    state = 0
    cases = []
    styles = ("integer", "result_line", "json", "tagged")
    for i in range(N_CASES):
        state = (1664525 * state + 1013904223) & 0xFFFFFFFF
        a = 2 + state % 97
        state = (1664525 * state + 1013904223) & 0xFFFFFFFF
        b = 1 + state % 89
        op = ("+", "-", "*")[i % 3]
        answer = {"+": a + b, "-": a - b, "*": a * b}[op]
        style = styles[i % len(styles)]
        instruction = {
            "integer": "Compute the result. Reply with the integer only.",
            "result_line": "Compute the result. Reply exactly as Result: <integer>.",
            "json": 'Compute the result. Reply as JSON with one integer field named "answer".',
            "tagged": "Compute the result. Reply exactly as <answer><integer></answer>.",
        }[style]
        cases.append({
            "index": i,
            "style": style,
            "messages": [
                {"role": "system", "content": instruction},
                {"role": "user", "content": f"What is {a} {op} {b}?"},
            ],
            "expected": str(answer),
        })
    return {"schema": CASE_SCHEMA, "seed": seed, "cases": cases}


def _unique_json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON response field")
        result[key] = value
    return result


def grade(style, text):
    """Exact, conservative format and arithmetic grading for synthetic cases."""
    import re

    value = text.strip()
    if style == "integer":
        candidate = value if re.fullmatch(r"-?\d+", value) else None
    elif style == "result_line":
        match = re.fullmatch(r"Result: (-?\d+)", value)
        candidate = match.group(1) if match else None
    elif style == "json":
        try:
            obj = json.loads(value, object_pairs_hook=_unique_json_object)
            candidate = str(obj["answer"]) if set(obj) == {"answer"} and type(obj["answer"]) is int else None
        except (ValueError, TypeError, KeyError):
            candidate = None
    elif style == "tagged":
        match = re.fullmatch(r"<answer>(-?\d+)</answer>", value)
        candidate = match.group(1) if match else None
    else:
        raise ValueError("unknown synthetic response style")
    return candidate is not None, candidate


def local_rank_from_env(env=None):
    values = os.environ if env is None else env
    try:
        local_rank = int(values["LOCAL_RANK"])
        rank = int(values["RANK"])
        world = int(values["WORLD_SIZE"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("torchrun LOCAL_RANK, RANK, and WORLD_SIZE are required") from exc
    if world != N_RANKS or not 0 <= rank < world or not 0 <= local_rank < N_RANKS:
        raise ValueError("expected eight torchrun ranks and a valid local CUDA rank")
    return local_rank, rank, world


def model_only_checkpoint_state(model):
    """Match the actual TorchTitan flattened on-disk model namespace."""
    return model.state_dict()


def validate_plan(plan):
    required = {
        "schema", "arm", "pair_id", "out_parent", "run_name", "preset",
        "model_config", "model_config_sha256", "tokenizer", "tokenizer_sha256",
        "checkpoint", "checkpoint_metadata_sha256", "base_model_metadata_sha256", "checkpoint_kind",
        "worker_sha256", "seed", "case_count", "max_new_tokens", "seq_len", "parameter_count",
    }
    if not isinstance(plan, dict) or set(plan) != required:
        raise ValueError("plan keys must exactly match the v4 schema")
    if plan["schema"] != SCHEMA or plan["arm"] not in {"baseline", "sft"}:
        raise ValueError("unsupported schema or arm")
    if plan["checkpoint_kind"] != ("base_model_only" if plan["arm"] == "baseline" else "sft_model_weights_only"):
        raise ValueError("checkpoint kind does not match selected arm")
    if plan["arm"] == "baseline" and plan["checkpoint_metadata_sha256"] != plan["base_model_metadata_sha256"]:
        raise ValueError("baseline must load exactly the paired base-model checkpoint")
    if any(type(plan[k]) is not int for k in ("seed","case_count","parameter_count","max_new_tokens","seq_len")) or plan["seed"] != 0 or plan["case_count"] != N_CASES or plan["parameter_count"] != EXPECTED_PARAMS:
        raise ValueError("case seed/count or fixed model size differs")
    if plan["max_new_tokens"] not in {64, 128} or plan["seq_len"] != 4096:
        raise ValueError("only context 4096 and generation cap 64/128 are supported")
    for key in ("model_config_sha256", "tokenizer_sha256", "checkpoint_metadata_sha256",
                "base_model_metadata_sha256", "worker_sha256"):
        if not isinstance(plan[key], str) or len(plan[key]) != 64 or any(c not in "0123456789abcdef" for c in plan[key]):
            raise ValueError(f"invalid {key}")
    if not all(isinstance(plan[k], str) and plan[k] for k in ("pair_id", "run_name", "preset")):
        raise ValueError("pair/run/preset identity is required")
    if "/" in plan["run_name"] or plan["run_name"] in {".", ".."}:
        raise ValueError("run_name must be one safe path component")


def _stable_file(path, expected):
    p = Path(path)
    if p.is_symlink() or not p.is_file():
        raise ValueError(f"expected regular non-symlink file: {p}")
    before = p.stat()
    actual = _sha_file(p)
    after = p.stat()
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns) or actual != expected:
        raise ValueError(f"file identity/hash changed: {p}")
    return p


def run(plan_path):
    plan_bytes = Path(plan_path).read_bytes()
    plan = json.loads(plan_bytes)
    validate_plan(plan)
    if _sha_file(__file__) != plan["worker_sha256"]:
        raise ValueError("worker source differs from the Root-pinned implementation")
    config_path = _stable_file(plan["model_config"], plan["model_config_sha256"])
    tokenizer_path = _stable_file(plan["tokenizer"], plan["tokenizer_sha256"])
    metadata = Path(plan["checkpoint"]) / ".metadata"
    _stable_file(metadata, plan["checkpoint_metadata_sha256"])
    cases = make_cases(0)
    cases_sha = _sha_bytes(_canonical(cases))

    import torch
    import torch.distributed as dist
    import torch.distributed.checkpoint as dcp
    from tokenizers import Tokenizer
    from yuformer_sft.generation import generation_prompt, parse_generated_response
    from yuformer_sft.packing import validate_tokenizer_contract
    from yuformer_posttrain_control.runtime_context import require_node_context
    from yuformer_model.attention import _MASK_CACHE
    from yuformer_ext.model import YuFormerTitanModel

    if not torch.cuda.is_available() or torch.cuda.device_count() < N_RANKS:
        raise RuntimeError("the Root-managed torchrun must expose all eight CUDA devices")
    if not dist.is_initialized():
        raise RuntimeError("main must initialize the eight-rank NCCL process group")
    local_rank, env_rank, env_world = local_rank_from_env()
    rank, world = dist.get_rank(), dist.get_world_size()
    if (world != N_RANKS or env_world != world or env_rank != rank
            or not 0 <= local_rank < torch.cuda.device_count()):
        raise RuntimeError("torchrun environment and initialized process group disagree")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    eos = validate_tokenizer_contract(tokenizer)["<|endoftext|>"]
    if eos != 0:
        raise ValueError("frozen YuFormer tokenizer contract requires EOS id zero")

    out_parent = Path(plan["out_parent"])
    if not out_parent.is_absolute() or out_parent.is_symlink() or not out_parent.is_dir():
        raise ValueError("Root-managed output parent must already exist and be a real directory")
    run_dir = out_parent / plan["run_name"]
    if rank == 0:
        run_dir.mkdir(mode=0o700, exist_ok=False)
    dist.barrier()
    context = require_node_context({"out_dir": str(run_dir)})

    # Config is constructed on meta; all parameter storage is allocated on CUDA.
    titan_cfg = YuFormerTitanModel.Config(
        preset=plan["preset"], config_path=str(config_path), sdpa_backend="auto"
    )
    with torch.device("meta"):
        model = YuFormerTitanModel(titan_cfg)
    model.to_empty(device=device)
    model.init_states(buffer_device=device)
    if model.model_config.attn_impl != "sdpa" or model.model_config.max_seq_len < plan["seq_len"]:
        raise ValueError("native eager-SDPA model or required RoPE context is unavailable")
    params = sum(p.numel() for p in model.parameters())
    if params != EXPECTED_PARAMS:
        raise ValueError("model parameter count differs from the frozen full-size profile")
    context.assert_current()
    state = model_only_checkpoint_state(model)
    dcp.load(state, checkpoint_id=plan["checkpoint"], no_dist=True)
    model.load_state_dict(state, strict=True)
    if model.lm_head.weight is not model.core.embed_tokens.weight:
        raise ValueError("expected tied embeddings were not preserved")
    model.eval()
    model._skip_lm_head = True
    head = model.lm_head

    local = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for case in cases["cases"][rank::N_RANKS]:
            context.assert_current()
            prompt = generation_prompt(case["messages"], tokenizer)
            if len(prompt) + plan["max_new_tokens"] > plan["seq_len"]:
                raise ValueError("synthetic prompt plus generation cap exceeds fixed context")
            token_ids = list(prompt)
            for _ in range(plan["max_new_tokens"]):
                context.assert_current()
                input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
                hidden = model(input_ids)
                logits = head(hidden[:, -1:, :])
                next_id = int(torch.argmax(logits[0, 0], dim=-1).item())
                token_ids.append(next_id)
                # SDPA may cache a sequence-shaped SWA mask; keep only one step's mask.
                _MASK_CACHE.clear()
                if next_id == eos:
                    break
            generated = token_ids[len(prompt):]
            parsed = {}
            parse_error = None
            try:
                parsed = parse_generated_response(generated, tokenizer)
                body = parsed["content"]
                valid = True
            except ValueError as exc:
                body, valid = "", False
                parse_error = str(exc)[:160]
            format_ok, answer = grade(case["style"], body)
            local.append({"index": case["index"], "style": case["style"],
                          "valid": valid, "format": bool(valid and format_ok),
                          "correct": bool(valid and format_ok and answer == case["expected"]),
                          "expected": case["expected"], "generated_tokens": len(generated),
                          "terminated_eos": bool(generated and generated[-1] == eos),
                          "parse_error": parse_error,
                          "raw_text": tokenizer.decode(generated, skip_special_tokens=False)[:2048],
                          "content": parsed.get("content", "")[:2048],
                          "reasoning": parsed.get("reasoning_content", "")[:2048]})
    gathered = [None] * N_RANKS if rank == 0 else None
    dist.gather_object(local, gathered, dst=0)
    context.assert_current()
    if rank == 0:
        results = sorted((item for part in gathered for item in part), key=lambda x: x["index"])
        if [x["index"] for x in results] != list(range(N_CASES)):
            raise RuntimeError("rank partition did not cover the exact synthetic roster")
        report = {
            "status": "SYNTHETIC_GENERATION_DIAGNOSTIC_COMPLETE_NOT_BENCHMARK",
            "scope": "synthetic_arithmetic_and_instruction_format_only",
            "arm": plan["arm"], "pair_id": plan["pair_id"],
            "model_config_sha256": plan["model_config_sha256"],
            "tokenizer_sha256": plan["tokenizer_sha256"],
            "checkpoint_metadata_sha256": plan["checkpoint_metadata_sha256"],
            "base_model_metadata_sha256": plan["base_model_metadata_sha256"],
            "synthetic_cases_sha256": cases_sha, "case_count": N_CASES,
            "generated_count": len(results), "valid_response_count": sum(x["valid"] for x in results),
            "format_valid_count": sum(x["format"] for x in results),
            "exact_answer_count": sum(x["correct"] for x in results),
            "max_new_tokens": plan["max_new_tokens"], "context": plan["seq_len"],
            "diagnostic_scope": "OWN_PROCEDURAL_SYNTHETIC_OUTPUTS_ONLY_NOT_TRAINING_CORPUS",
            "eos_terminated_count": sum(x["terminated_eos"] for x in results),
            "response_diagnostics": results,
            "attention": "native eager SDPA selected by backend=auto; run fails closed otherwise",
            "evaluation_claim": "diagnostic only; not HF benchmark, formal release, or capability proof",
            "by_format": {style: {"count": sum(x["style"] == style for x in results),
                                  "format_valid": sum(x["style"] == style and x["format"] for x in results),
                                  "exact": sum(x["style"] == style and x["correct"] for x in results)}
                          for style in ("integer", "result_line", "json", "tagged")},
        }
        final = run_dir / "synthetic_generation_result.json"
        temp = run_dir / "synthetic_generation_result.json.tmp"
        with temp.open("xb") as f:
            payload = (json.dumps(report, sort_keys=True, indent=2) + "\n").encode()
            if len(payload) > 2 << 20:
                raise RuntimeError("synthetic output diagnostic exceeds fixed 2MiB cap")
            f.write(payload)
            f.flush(); os.fsync(f.fileno())
        os.replace(temp, final)
        fd = os.open(run_dir, os.O_RDONLY | os.O_DIRECTORY)
        try: os.fsync(fd)
        finally: os.close(fd)
    dist.barrier()
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    args = parser.parse_args()
    import torch
    import torch.distributed as dist

    local_rank, _, _ = local_rank_from_env()
    if not torch.cuda.is_available() or torch.cuda.device_count() < N_RANKS:
        raise RuntimeError("eight visible CUDA devices are required")
    torch.cuda.set_device(local_rank)
    initialized_here = False
    try:
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl", init_method="env://", device_id=torch.device("cuda", local_rank))
            initialized_here = True
        return run(args.plan)
    finally:
        if initialized_here and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    raise SystemExit(main())
