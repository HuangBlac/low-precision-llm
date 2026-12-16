#!/usr/bin/env python3
"""Run Qwen3-4B BF16 vs W3A16-GPTQ-MATH baseline on AIME 2024 + 2025 (60 problems).

Reuses the exact prompt template, sampling parameters, Humming native W3 backend,
and diagnosis/grading logic from run_vllm_overthinking.py, across the four standard
project seeds (tomori, sakiko, miyako, mahoro) with 32,768 max generation tokens.
"""
import argparse
from collections import defaultdict
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import subprocess
import sys
import tempfile
import time

DEFAULT_SEEDS = (174438191, 135725581, 192268709, 13918010)
DEFAULT_MAX_TOKENS = 32768
DEFAULT_MAX_MODEL_LEN = 36864
THINK_START = "<think>"
THINK_END = "</think>"
INSTRUCTION = r"Solve the problem and put your final answer in \boxed{...}."
HEDGE = re.compile(
    r"\b(?:wait\s+a\s+second|let\s+me\s+double-check|hold\s+on|alternatively|wait)\b",
    re.IGNORECASE,
)
BOX = re.compile(r"\\boxed\s*\{")
BRACES = re.compile(r"\\[{}]|[{}]")


def json_text(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def atomic_write(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.",
        delete=False,
    ) as handle:
        tmp = Path(handle.name)
        try:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def read_rows(path: Path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_rows(path: Path, rows):
    atomic_write(path, "".join(json_text(row) + "\n" for row in rows))


def write_json(path: Path, value):
    atomic_write(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def last_boxed(text: str):
    start = None
    for match in BOX.finditer(text):
        start = match.end()
    if start is None:
        return None
    depth = 1
    for match in BRACES.finditer(text, start):
        brace = match.group()
        depth += (brace == "{") - (brace == "}")
        if depth == 0:
            return text[start:match.start()].strip() or None
    return None


def answers_equal(gold: str, prediction: str):
    if not prediction:
        return False
    gold_s = gold.strip().strip("$").strip()
    pred_s = prediction.strip().strip("$").strip()
    if gold_s == pred_s:
        return True
    # Handle AIME leading zeros (e.g. "070" vs "70") or plain integer strings.
    if re.fullmatch(r"\d+", gold_s) and re.fullmatch(r"0*\d+", pred_s):
        return int(gold_s) == int(pred_s)
    try:
        from math_verify import LatexExtractionConfig, parse, verify
        config = (LatexExtractionConfig(),)
        references = parse(
            r"\[" + gold_s + r"\]",
            extraction_config=config,
            fallback_mode="no_fallback",
            extraction_mode="first_match",
        )
        predicted = parse(
            r"\[" + pred_s + r"\]",
            extraction_config=config,
            fallback_mode="no_fallback",
            extraction_mode="first_match",
        )
        return bool(references and predicted and verify(references, predicted))
    except Exception:
        return False


def repetition_start(token_ids):
    previous = None
    for start in range(0, len(token_ids) - 127, 64):
        repeats = defaultdict(list)
        triggered = False
        for offset in range(start, start + 121):
            gram = tuple(token_ids[offset:offset + 8])
            starts = repeats[gram]
            if not starts or offset - starts[-1] >= 8:
                starts.append(offset)
                if len(starts) == 3:
                    triggered = True
                    break
        if triggered and previous == start - 64:
            return previous
        previous = start if triggered else None
    return None


def think_token_count(tokenizer, ids, marker, prefix, closed):
    if not closed:
        return len(ids)
    if marker in ids:
        return ids.index(marker)
    low, high = 0, len(ids)
    while low < high:
        mid = (low + high + 1) // 2
        decoded = tokenizer.decode(
            ids[:mid], skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        if len(decoded) <= len(prefix):
            low = mid
        else:
            high = mid - 1
    return low


def diagnose(problem, completion, tokenizer, open_id, close_id):
    ids = list(completion.token_ids)
    thinking, closing, final = completion.text.partition(THINK_END)
    think_count = think_token_count(tokenizer, ids, close_id, thinking, bool(closing))
    thinking = thinking.removeprefix(THINK_START)
    think_start = int(bool(ids) and ids[0] == open_id)
    loop = repetition_start(ids[think_start:think_count])
    finish = completion.finish_reason
    boxed = last_boxed(final)
    correct = bool(closing and finish == "stop" and answers_equal(problem["answer"], boxed))
    return {
        "problem_id": problem["problem_id"],
        "year": problem["year"],
        "answer": problem["answer"],
        "completion": completion.text,
        "finish_reason": finish,
        "stop_reason": completion.stop_reason,
        "generated_tokens": len(ids),
        "thinking_tokens": think_count - think_start,
        "boxed_answer": boxed,
        "think_closed": bool(closing),
        "correct_complete": correct,
        "correct_within_16k": bool(correct and len(ids) <= 16384),
        "unclosed_truncation": finish == "length" and not closing,
        "post_think_truncation": finish == "length" and bool(closing),
        "repetition_loop": loop is not None,
        "loop_start_thinking_token": loop,
        "hedge_count": len(HEDGE.findall(thinking)),
    }


def render_prompts(problems, tokenizer, max_tokens, max_model_len):
    rendered = []
    for row in problems:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": row["problem"] + "\n\n" + INSTRUCTION}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        if len(ids) + max_tokens > max_model_len:
            raise RuntimeError(
                f"{row['problem_id']} prompt ({len(ids)}) + max_tokens ({max_tokens}) > {max_model_len}"
            )
        rendered.append({
            "problem_id": row["problem_id"],
            "year": row["year"],
            "source": row.get("source", ""),
            "problem": row["problem"],
            "answer": str(row["answer"]),
            "prompt": prompt,
            "prompt_token_ids": ids,
        })
    return rendered


def run_group_worker(args):
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    if args.group.startswith("w3"):
        for k in ("VLLM_HUMMING_ONLINE_QUANT_CONFIG", "VLLM_HUMMING_INPUT_QUANT_CONFIG"):
            os.environ.pop(k, None)

    import torch
    from transformers import AutoTokenizer, GenerationConfig
    from vllm import LLM, SamplingParams

    out_dir = Path(args.output_dir)
    prompts = read_rows(out_dir / "prompts.jsonl")
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    pending_seeds = []
    for seed in seeds:
        pred_path = out_dir / f"predictions_{args.group}_seed{seed}.jsonl"
        if pred_path.is_file():
            existing = read_rows(pred_path)
            if len(existing) == len(prompts) and [r["problem_id"] for r in existing] == [p["problem_id"] for p in prompts]:
                print(f"[skip] {pred_path.name} already complete ({len(existing)} rows)", flush=True)
                continue
        pending_seeds.append(seed)

    if not pending_seeds:
        print(f"[done] All seeds already complete for {args.group}", flush=True)
        return

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path)
    open_id = tokenizer.get_vocab().get(THINK_START)
    close_id = tokenizer.get_vocab().get(THINK_END)
    try:
        eos = GenerationConfig.from_pretrained(args.tokenizer_path).eos_token_id
    except OSError:
        eos = tokenizer.eos_token_id
    stop_ids = eos if isinstance(eos, list) else ([] if eos is None else [eos])

    options = {}
    if args.group.startswith("w3"):
        options["quantization"] = "humming"
    elif args.group != "bf16":
        options["quantization"] = "compressed-tensors"

    print(
        f"[load] group={args.group} model={args.model_path} max_model_len={args.max_model_len} "
        f"max_num_seqs={args.max_num_seqs} options={options}",
        flush=True,
    )
    t_load = time.perf_counter()
    engine = LLM(
        model=args.model_path,
        tokenizer=args.tokenizer_path,
        dtype="bfloat16",
        max_model_len=args.max_model_len,
        gpu_memory_utilization=0.90,
        kv_cache_dtype="auto",
        enforce_eager=False,
        max_num_seqs=args.max_num_seqs,
        enable_prefix_caching=False,
        generation_config="vllm",
        seed=pending_seeds[0],
        **options,
    )
    load_s = time.perf_counter() - t_load
    print(
        f"[loaded] {args.group} in {load_s:.1f}s | backend={engine.model_config.quantization} "
        f"| gpu={torch.cuda.get_device_name(0)}",
        flush=True,
    )

    vllm_prompts = [{"prompt_token_ids": p["prompt_token_ids"]} for p in prompts]
    for seed in pending_seeds:
        params = SamplingParams(
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            max_tokens=args.max_tokens,
            seed=seed,
            skip_special_tokens=False,
            stop_token_ids=stop_ids,
        )
        t0 = time.perf_counter()
        outputs = engine.generate(vllm_prompts, sampling_params=params)
        elapsed = time.perf_counter() - t0
        if len(outputs) != len(prompts):
            raise RuntimeError(f"Expected {len(prompts)} outputs, got {len(outputs)}")

        rows = []
        for prob, out in zip(prompts, outputs, strict=True):
            if out.prompt_token_ids != prob["prompt_token_ids"] or not out.finished:
                raise RuntimeError(f"Incomplete output for {prob['problem_id']}")
            row = diagnose(prob, out.outputs[0], tokenizer, open_id, close_id)
            row["group"] = args.group
            row["seed"] = seed
            rows.append(row)

        total_tok = sum(r["generated_tokens"] for r in rows)
        n_ok = sum(r["correct_complete"] for r in rows)
        n_ok16 = sum(r["correct_within_16k"] for r in rows)
        n_unclosed = sum(r["unclosed_truncation"] for r in rows)
        rows[0]["run_meta"] = {
            "wall_time_s": elapsed,
            "load_time_s": load_s,
            "throughput_tok_s": total_tok / elapsed if elapsed > 0 else 0.0,
            "gpu": torch.cuda.get_device_name(0),
            "cuda": torch.version.cuda,
            "quantization_backend": engine.model_config.quantization,
            "model_path": str(args.model_path),
            "max_tokens": args.max_tokens,
            "max_model_len": args.max_model_len,
        }
        pred_path = out_dir / f"predictions_{args.group}_seed{seed}.jsonl"
        write_rows(pred_path, rows)
        print(
            f"[seed done] group={args.group} seed={seed} | 32k={n_ok}/{len(rows)} "
            f"({100*n_ok/len(rows):.2f}%) | 16k={n_ok16}/{len(rows)} "
            f"| unclosed={n_unclosed} | mean_tok={total_tok/len(rows):.1f} "
            f"| wall={elapsed:.1f}s ({total_tok/elapsed:.1f} tok/s)",
            flush=True,
        )

    del engine
    gc.collect()
    torch.cuda.empty_cache()


def percentile(sorted_values, p):
    pos = (len(sorted_values) - 1) * p
    lo, hi = math.floor(pos), math.ceil(pos)
    return sorted_values[lo] + (pos - lo) * (sorted_values[hi] - sorted_values[lo])


def paired_bootstrap_ci(diffs, n_boot=20000, seed=174438191):
    rng = random.Random(seed)
    n = len(diffs)
    means = []
    for _ in range(n_boot):
        s = sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        means.append(s)
    means.sort()
    return means[int(0.025 * n_boot)], means[int(0.975 * n_boot)]


def summarize_all(out_dir: Path, groups, seeds):
    summary = {"groups": {}, "paired": {}}
    all_data = {}
    for g in groups:
        per_seed = {}
        combined = []
        for s in seeds:
            p = out_dir / f"predictions_{g}_seed{s}.jsonl"
            if not p.is_file():
                continue
            rows = read_rows(p)
            combined.extend(rows)
            lens = sorted(r["generated_tokens"] for r in rows)
            per_seed[str(s)] = {
                "n": len(rows),
                "correct_complete": sum(r["correct_complete"] for r in rows),
                "correct_complete_rate": statistics.mean(r["correct_complete"] for r in rows),
                "correct_within_16k": sum(r["correct_within_16k"] for r in rows),
                "correct_within_16k_rate": statistics.mean(r["correct_within_16k"] for r in rows),
                "unclosed_truncation": sum(r["unclosed_truncation"] for r in rows),
                "post_think_truncation": sum(r["post_think_truncation"] for r in rows),
                "repetition_loop": sum(r["repetition_loop"] for r in rows),
                "mean_tokens": statistics.mean(lens),
                "p50_tokens": percentile(lens, 0.50),
                "p95_tokens": percentile(lens, 0.95),
                "wall_time_s": rows[0].get("run_meta", {}).get("wall_time_s"),
                "throughput_tok_s": rows[0].get("run_meta", {}).get("throughput_tok_s"),
                "quantization_backend": rows[0].get("run_meta", {}).get("quantization_backend"),
            }
        if not combined:
            continue
        all_data[g] = combined
        lens = sorted(r["generated_tokens"] for r in combined)
        by_year = {}
        for y in (2024, 2025):
            yr = [r for r in combined if r["year"] == y]
            if yr:
                by_year[str(y)] = {
                    "n": len(yr),
                    "correct_complete": sum(r["correct_complete"] for r in yr),
                    "correct_complete_rate": statistics.mean(r["correct_complete"] for r in yr),
                    "correct_within_16k_rate": statistics.mean(r["correct_within_16k"] for r in yr),
                    "unclosed_truncation_rate": statistics.mean(r["unclosed_truncation"] for r in yr),
                    "mean_tokens": statistics.mean(r["generated_tokens"] for r in yr),
                }
        summary["groups"][g] = {
            "total_samples": len(combined),
            "correct_complete": sum(r["correct_complete"] for r in combined),
            "correct_complete_rate": statistics.mean(r["correct_complete"] for r in combined),
            "correct_within_16k": sum(r["correct_within_16k"] for r in combined),
            "correct_within_16k_rate": statistics.mean(r["correct_within_16k"] for r in combined),
            "unclosed_truncation_rate": statistics.mean(r["unclosed_truncation"] for r in combined),
            "post_think_truncation_rate": statistics.mean(r["post_think_truncation"] for r in combined),
            "repetition_loop_rate": statistics.mean(r["repetition_loop"] for r in combined),
            "mean_tokens": statistics.mean(lens),
            "p50_tokens": percentile(lens, 0.50),
            "p95_tokens": percentile(lens, 0.95),
            "by_year": by_year,
            "per_seed": per_seed,
        }

    if "bf16" in all_data:
        bf_by_ps = {(r["problem_id"], r["seed"]): r for r in all_data["bf16"]}
        problem_ids = sorted({r["problem_id"] for r in all_data["bf16"]})
        for g, rows in all_data.items():
            if g == "bf16":
                continue
            g_by_ps = {(r["problem_id"], r["seed"]): r for r in rows}
            shared = sorted(set(bf_by_ps) & set(g_by_ps))
            if not shared:
                continue
            # Per-problem average difference (group - bf16)
            prob_diffs_32k = []
            prob_diffs_16k = []
            both_ok = bf_only = g_only = both_fail = 0
            for pid in problem_ids:
                p_seeds = [s for (p, s) in shared if p == pid]
                if not p_seeds:
                    continue
                d32 = statistics.mean(
                    int(g_by_ps[(pid, s)]["correct_complete"]) - int(bf_by_ps[(pid, s)]["correct_complete"])
                    for s in p_seeds
                )
                d16 = statistics.mean(
                    int(g_by_ps[(pid, s)]["correct_within_16k"]) - int(bf_by_ps[(pid, s)]["correct_within_16k"])
                    for s in p_seeds
                )
                prob_diffs_32k.append(d32)
                prob_diffs_16k.append(d16)
            for key in shared:
                b = bf_by_ps[key]["correct_complete"]
                q = g_by_ps[key]["correct_complete"]
                if b and q:
                    both_ok += 1
                elif b and not q:
                    bf_only += 1
                elif not b and q:
                    g_only += 1
                else:
                    both_fail += 1
            ci32 = paired_bootstrap_ci(prob_diffs_32k)
            ci16 = paired_bootstrap_ci(prob_diffs_16k)
            summary["paired"][f"{g}_minus_bf16"] = {
                "num_problems": len(prob_diffs_32k),
                "num_pairs": len(shared),
                "delta_32k_pp": 100.0 * statistics.mean(prob_diffs_32k),
                "ci95_32k_pp": [100.0 * ci32[0], 100.0 * ci32[1]],
                "delta_16k_pp": 100.0 * statistics.mean(prob_diffs_16k),
                "ci95_16k_pp": [100.0 * ci16[0], 100.0 * ci16[1]],
                "pair_counts_32k": {
                    "both_ok": both_ok,
                    "bf16_only": bf_only,
                    "group_only": g_only,
                    "both_fail": both_fail,
                },
            }
    write_json(out_dir / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--bf16-model", type=Path, required=True)
    parser.add_argument("--w3-model", type=Path, default=None)
    parser.add_argument("--groups", default="bf16,w3a16_gptq_cot")
    parser.add_argument("--seeds", default=",".join(str(s) for s in DEFAULT_SEEDS))
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--max-model-len", type=int, default=DEFAULT_MAX_MODEL_LEN)
    parser.add_argument("--max-num-seqs", type=int, default=32)
    parser.add_argument("--limit", type=int, default=0, help="Optional problem limit for smoke test")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--group", default="")
    parser.add_argument("--model-path", default="")
    parser.add_argument("--tokenizer-path", default="")
    args = parser.parse_args()

    if args.worker:
        run_group_worker(args)
        return

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    prompt_path = out_dir / "prompts.jsonl"
    config_path = out_dir / "run_config.json"
    dataset_sha = hashlib.sha256(args.dataset.read_bytes()).hexdigest()

    if not prompt_path.is_file():
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(args.bf16_model))
        problems = read_rows(args.dataset)
        if args.limit > 0:
            problems = problems[:args.limit]
        prompts = render_prompts(problems, tokenizer, args.max_tokens, args.max_model_len)
        write_rows(prompt_path, prompts)
        write_json(config_path, {
            "dataset": str(args.dataset),
            "dataset_sha256": dataset_sha,
            "num_problems": len(prompts),
            "groups": groups,
            "seeds": seeds,
            "max_tokens": args.max_tokens,
            "max_model_len": args.max_model_len,
            "max_num_seqs": args.max_num_seqs,
            "bf16_model": str(args.bf16_model),
            "w3_model": str(args.w3_model) if args.w3_model else None,
        })
        print(f"[prepared] {len(prompts)} prompts -> {prompt_path}", flush=True)

    if args.prepare_only:
        return

    model_map = {
        "bf16": args.bf16_model,
        "w3a16_gptq_cot": args.w3_model,
    }
    for g in groups:
        mpath = model_map.get(g)
        if not mpath:
            raise ValueError(f"Missing model path for group {g}")
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            "--dataset", str(args.dataset),
            "--bf16-model", str(args.bf16_model),
            "--group", g,
            "--model-path", str(mpath),
            "--tokenizer-path", str(args.bf16_model),
            "--seeds", ",".join(str(s) for s in seeds),
            "--max-tokens", str(args.max_tokens),
            "--max-model-len", str(args.max_model_len),
            "--max-num-seqs", str(args.max_num_seqs),
            "--output-dir", str(out_dir),
        ]
        subprocess.run(cmd, check=True)
        summarize_all(out_dir, groups, seeds)

    summary = summarize_all(out_dir, groups, seeds)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
