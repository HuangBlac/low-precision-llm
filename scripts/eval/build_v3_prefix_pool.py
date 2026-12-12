#!/usr/bin/env python3
"""Build Phase 0C exogenous fixed-length prefix pool without post-hoc W3 filtering."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def read_rows(path: Path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha256_ids(ids):
    return hashlib.sha256(json.dumps(ids).encode("utf-8")).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("results/2026-12-09-v03-phase0/full"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/2026-12-09-v03-phase0/exogenous_prefix_pool.jsonl"),
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=Path("results/2026-12-09-v03-phase0/exogenous_prefix_pool_summary.json"),
    )
    parser.add_argument("--max-model-len", type=int, default=18432)
    parser.add_argument("--answer-reserve", type=int, default=512)
    parser.add_argument("--cuts", default="4096,8192,12288")
    args = parser.parse_args()

    cuts = [int(x) for x in args.cuts.split(",") if x.strip()]
    prompts = {r["problem_id"]: r for r in read_rows(args.run / "prompts.jsonl")}
    bf_rows = {r["problem_id"]: r for r in read_rows(args.run / "predictions_bf16.jsonl")}
    w3_rows = {r["problem_id"]: r for r in read_rows(args.run / "predictions_w3a16_gptq_cot.jsonl")}

    pool = []
    counts = Counter()
    for pid, p_row in prompts.items():
        bf = bf_rows[pid]
        w3 = w3_rows[pid]
        exo_group = (
            "exogenous_hard_or_long"
            if (p_row["level"] >= 4 or bf["thinking_tokens"] >= 4096)
            else "exogenous_standard"
        )
        # Think start token id is the first generated token in Qwen3 thinking mode (<think> = 151667)
        for source_name, src in (("bf16", bf), ("w3a16_gptq_cot", w3)):
            gen_ids = src["token_ids"]
            if not gen_ids:
                continue
            for cut in cuts:
                if src["thinking_tokens"] < cut:
                    continue
                # prompt + <think> (1 token) + cut thinking tokens
                prefix_ids = list(p_row["prompt_token_ids"]) + list(gen_ids[: cut + 1])
                avail_total = args.max_model_len - len(prefix_ids)
                if avail_total <= args.answer_reserve + 256:
                    continue
                entry = {
                    "schema": 1,
                    "prefix_id": f"{pid}::{source_name}::{cut}",
                    "problem_id": pid,
                    "level": p_row["level"],
                    "subject": p_row["subject"],
                    "answer": p_row["answer"],
                    "exogenous_group": exo_group,
                    "pool_tier": "primary_exogenous" if source_name == "bf16" else "secondary_self_source",
                    "source": source_name,
                    "cut_thinking_tokens": cut,
                    "prompt_tokens": len(p_row["prompt_token_ids"]),
                    "input_tokens": len(prefix_ids),
                    "max_continuation_tokens": avail_total,
                    "thinking_budget_tokens": avail_total - args.answer_reserve,
                    "answer_reserve_tokens": args.answer_reserve,
                    "input_token_ids_sha256": sha256_ids(prefix_ids),
                    "input_token_ids": prefix_ids,
                }
                pool.append(entry)
                counts[(entry["pool_tier"], exo_group, cut)] += 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in pool:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "total_prefixes": len(pool),
        "unique_problems": len({r["problem_id"] for r in pool}),
        "by_tier_group_cut": {
            f"{k[0]}|{k[1]}|{k[2]}": v for k, v in sorted(counts.items())
        },
    }
    args.summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
