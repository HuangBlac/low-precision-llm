#!/usr/bin/env python3
"""Phase 1 paired behavioral chain & 2x2 budget/bias control on exogenous prefixes."""
import argparse
import hashlib
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path

from run_vllm_overthinking import (
    THINK_END,
    answers_equal,
    last_boxed,
    percentile,
    read_rows,
    write_json,
    write_rows,
)

CONTRADICTION_RE = re.compile(
    r"\b(?:wait|hold\s+on|incorrect|wrong|mistake|error|contradict|conflict|doesn't\s+match|"
    r"does\s+not\s+match|actually|let\s+me\s+recheck|let\s+me\s+double-check|alternatively)\b",
    re.IGNORECASE,
)


def cluster_bootstrap_rd(bf_vals, w3_vals, cluster_ids, seed=135725581, draws=5000):
    by_cluster = defaultdict(list)
    for b, w, cid in zip(bf_vals, w3_vals, cluster_ids):
        by_cluster[cid].append(int(w) - int(b))
    cids = sorted(by_cluster)
    n_c = len(cids)
    if n_c == 0:
        return [0.0, 0.0]
    rng = random.Random(seed)
    samples = []
    for _ in range(draws):
        chosen = rng.choices(cids, k=n_c)
        vals = [d for cid in chosen for d in by_cluster[cid]]
        samples.append(sum(vals) / len(vals))
    samples.sort()
    return [percentile(samples, 0.025), percentile(samples, 0.975)]


def mcnemar_exact_p(bf_vals, w3_vals):
    bf_only = sum(1 for b, w in zip(bf_vals, w3_vals) if b and not w)
    w3_only = sum(1 for b, w in zip(bf_vals, w3_vals) if w and not b)
    disc = bf_only + w3_only
    if disc == 0:
        return 1.0, bf_only, w3_only
    p = min(1.0, 2 * sum(math.comb(disc, k) for k in range(min(bf_only, w3_only) + 1)) / (2**disc))
    return p, bf_only, w3_only


def evaluate_completion(text, token_ids, finish_reason, gold_answer, close_id):
    think_closed = (close_id in token_ids) or (THINK_END in text)
    post_text = text.partition(THINK_END)[2] if THINK_END in text else text
    boxed = last_boxed(post_text) if think_closed else None
    correct = bool(think_closed and boxed is not None and answers_equal(gold_answer, boxed))
    unclosed_trunc = (not think_closed) and (finish_reason == "length")
    detected = bool(CONTRADICTION_RE.search(text))
    return {
        "think_closed": think_closed,
        "correct_complete": correct,
        "unclosed_truncation": unclosed_trunc,
        "detected_contradiction": detected,
        "joint_detected_and_corrected": bool(detected and correct),
        "boxed_answer": boxed,
    }


def build_engine(model_name, base_model, checkpoint, max_model_len, seed):
    import os
    from vllm import LLM

    options = {}
    if model_name.startswith("w3"):
        if any(
            os.environ.get(key)
            for key in ("VLLM_HUMMING_ONLINE_QUANT_CONFIG", "VLLM_HUMMING_INPUT_QUANT_CONFIG")
        ):
            raise RuntimeError("Unset Humming quantization overrides for W3A16")
        options["quantization"] = "humming"
    return LLM(
        model=checkpoint,
        tokenizer=base_model,
        dtype="bfloat16",
        max_model_len=max_model_len,
        gpu_memory_utilization=0.90,
        kv_cache_dtype="auto",
        enforce_eager=False,
        max_num_seqs=32,
        enable_prefix_caching=False,
        generation_config="vllm",
        seed=seed,
        **options,
    )


def run_model_modes(
    model_name, base_model, checkpoint, prefixes, modes, max_model_len, seed, close_bias,
    save_mode=None,
):
    from transformers import AutoTokenizer
    from vllm import SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    close_id = tokenizer.get_vocab()[THINK_END]
    engine = build_engine(model_name, base_model, checkpoint, max_model_len, seed)
    results = []
    for mode in modes:
        bias = {close_id: close_bias} if mode == "close_bias" else None
        prompt_inputs = []
        params_list = []
        valid_prefixes = []
        for pref in prefixes:
            budget = max_model_len - pref["input_tokens"]
            if budget <= 64:
                continue
            valid_prefixes.append(pref)
            prompt_inputs.append({"prompt_token_ids": pref["input_token_ids"]})
            params_list.append(
                SamplingParams(
                    temperature=0.6,
                    top_p=0.95,
                    top_k=20,
                    seed=seed,
                    max_tokens=budget,
                    logit_bias=bias,
                )
            )
        if not valid_prefixes:
            continue
        outputs = engine.generate(prompt_inputs, params_list, use_tqdm=True)
        if len(outputs) != len(valid_prefixes):
            raise RuntimeError(f"Incomplete generation for {model_name}/{mode}")
        mode_rows = []
        for pref, req_out in zip(valid_prefixes, outputs):
            out = req_out.outputs[0]
            ev = evaluate_completion(
                out.text, list(out.token_ids), out.finish_reason, pref["answer"], close_id
            )
            mode_rows.append(
                {
                    "prefix_id": pref["prefix_id"],
                    "problem_id": pref["problem_id"],
                    "pool_tier": pref["pool_tier"],
                    "exogenous_group": pref["exogenous_group"],
                    "cut_thinking_tokens": pref["cut_thinking_tokens"],
                    "target_model": model_name,
                    "mode": mode,
                    "max_model_len": max_model_len,
                    "generated_tokens": len(out.token_ids),
                    "finish_reason": out.finish_reason,
                    "completion": out.text,
                    **ev,
                }
            )
        if save_mode is not None:
            save_mode(model_name, mode, mode_rows)
        results.extend(mode_rows)
    return results


def summarize_results(rows):
    by_mode = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        by_mode[r["mode"]][(r["prefix_id"], r["target_model"])] = r

    summary = {}
    for mode, items in sorted(by_mode.items()):
        pids = sorted({pid for pid, m in items if (pid, "bf16") in items and (pid, "w3a16_gptq_cot") in items})
        if not pids:
            continue
        bf_list = [items[(pid, "bf16")] for pid in pids]
        w3_list = [items[(pid, "w3a16_gptq_cot")] for pid in pids]
        cids = [r["problem_id"] for r in bf_list]
        metrics = {}
        for key in (
            "correct_complete",
            "unclosed_truncation",
            "detected_contradiction",
            "joint_detected_and_corrected",
        ):
            bv = [r[key] for r in bf_list]
            wv = [r[key] for r in w3_list]
            p, b_only, w_only = mcnemar_exact_p(bv, wv)
            metrics[key] = {
                "n_prefixes": len(pids),
                "n_problems": len(set(cids)),
                "bf16_rate": sum(bv) / len(bv),
                "w3_rate": sum(wv) / len(wv),
                "risk_difference": (sum(wv) - sum(bv)) / len(bv),
                "bf16_only": b_only,
                "w3_only": w_only,
                "mcnemar_exact_p": p,
                "cluster_bootstrap_ci95": cluster_bootstrap_rd(bv, wv, cids),
            }
        # Conditional correction among detected (descriptive only)
        bf_det = [r["correct_complete"] for r in bf_list if r["detected_contradiction"]]
        w3_det = [r["correct_complete"] for r in w3_list if r["detected_contradiction"]]
        metrics["descriptive_conditional_correct_given_detected"] = {
            "bf16_n": len(bf_det),
            "bf16_rate": (sum(bf_det) / len(bf_det)) if bf_det else None,
            "w3_n": len(w3_det),
            "w3_rate": (sum(w3_det) / len(w3_det)) if w3_det else None,
        }
        summary[mode] = metrics
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--base", required=True)
    parser.add_argument("--w3-checkpoint", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pool-tier", default="primary_exogenous")
    parser.add_argument("--cuts", default="4096,8192")
    parser.add_argument("--modes", default="natural,close_bias")
    parser.add_argument("--max-model-len", type=int, default=18432)
    parser.add_argument("--close-bias", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=135725581)
    parser.add_argument("--max-prefixes", type=int, default=0)
    parser.add_argument("--checkpoint-modes", action="store_true",
                        help="Persist and resume each completed model/mode batch")
    args = parser.parse_args()

    cuts = {int(c) for c in args.cuts.split(",") if c.strip()}
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    if not modes or len(set(modes)) != len(modes) or set(modes) - {"natural", "close_bias"}:
        parser.error("--modes must select natural and/or close_bias without duplicates")
    prefixes = [
        r
        for r in read_rows(args.pool)
        if r["pool_tier"] == args.pool_tier and r["cut_thinking_tokens"] in cuts
    ]
    if args.max_prefixes > 0:
        prefixes = prefixes[: args.max_prefixes]
    if not prefixes:
        raise ValueError("No prefixes matched the filter")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    shard_dir = None
    if args.checkpoint_modes:
        config_path = args.output_dir / "phase1_run_config.json"
        config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
        config["pool_sha256"] = hashlib.sha256(args.pool.read_bytes()).hexdigest()
        config["runner_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        shard_dir = args.output_dir / "batches"
        if config_path.exists():
            if json.loads(config_path.read_text(encoding="utf-8")) != config:
                raise ValueError("Saved Phase 1 configuration differs; use a new output directory")
        elif any(args.output_dir.iterdir()):
            raise ValueError("Cannot start checkpointing in a nonempty output directory without configuration")
        else:
            write_json(config_path, config)
        shard_dir.mkdir(exist_ok=True)

    expected_ids = [
        pref["prefix_id"] for pref in prefixes if args.max_model_len - pref["input_tokens"] > 64
    ]
    if not expected_ids or len(expected_ids) != len(set(expected_ids)):
        raise ValueError("Expected a nonempty batch with unique prefix IDs")

    def save_mode(model_name, mode, rows):
        path = shard_dir / f"{model_name}-{mode}.jsonl"
        if path.exists():
            raise FileExistsError(f"Batch already exists: {path}")
        write_rows(path, rows)
        print(f"Saved {model_name}/{mode}: {len(rows)} rows", flush=True)

    all_rows = []
    for model_name, ckpt in (("bf16", args.base), ("w3a16_gptq_cot", args.w3_checkpoint)):
        completed = {}
        if shard_dir is not None:
            for mode in modes:
                path = shard_dir / f"{model_name}-{mode}.jsonl"
                if not path.exists():
                    continue
                rows = read_rows(path)
                if [row["prefix_id"] for row in rows] != expected_ids or any(
                    row["target_model"] != model_name or row["mode"] != mode
                    or row["max_model_len"] != args.max_model_len for row in rows
                ):
                    raise ValueError(f"Saved batch failed verification: {path}")
                completed[mode] = rows
                print(f"Reusing {model_name}/{mode}: {len(rows)} rows", flush=True)
        pending = [mode for mode in modes if mode not in completed]
        if pending:
            generated = run_model_modes(
                model_name, args.base, ckpt, prefixes, pending, args.max_model_len, args.seed,
                args.close_bias, save_mode=save_mode if shard_dir is not None else None,
            )
            for row in generated:
                completed.setdefault(row["mode"], []).append(row)
        for mode in modes:
            all_rows.extend(completed[mode])
    write_rows(args.output_dir / "phase1_results.jsonl", all_rows)
    summary = summarize_results(all_rows)
    write_json(args.output_dir / "phase1_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
