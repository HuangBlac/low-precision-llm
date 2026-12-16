#!/usr/bin/env python3
"""Phase 1A offline audit of the 7 exploratory failure prefixes."""
import argparse
import json
import re
from pathlib import Path

ANOMALY_PATTERNS = {
    "pi_mary": re.compile(r"π/MARY"),
    "qunali": re.compile(r"去哪里"),
    "nadaole": re.compile(r"拿到了"),
    "dash_wide": re.compile(r"-wide"),
    "non_ascii_cjk": re.compile(r"[\u4e00-\u9fff]"),
}
HEDGE_RE = re.compile(
    r"\b(?:wait\s+a\s+second|let\s+me\s+double-check|hold\s+on|alternatively|wait)\b",
    re.IGNORECASE,
)


def read_rows(path: Path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def count_patterns(text: str):
    return {name: len(pat.findall(text)) for name, pat in ANOMALY_PATTERNS.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prefixes",
        type=Path,
        default=Path("docs/experiment-plans/03c-探索性前缀回放清单.jsonl"),
    )
    parser.add_argument(
        "--probe-results",
        type=Path,
        default=Path("results/2026-12-09-paired-close-probe-core/paired_probe_results.jsonl"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/2026-12-09-v03-phase1/phase1a_7prefixes_audit.json"),
    )
    args = parser.parse_args()

    prefixes = read_rows(args.prefixes)
    probe_rows = read_rows(args.probe_results)
    by_key = {
        (row["prefix_id"], row["target_model"], row["intervention"]): row
        for row in probe_rows
    }

    records = []
    totals = {
        "bf16": {"tokens": 0, "hedges": 0, "anomalies": {k: 0 for k in ANOMALY_PATTERNS}},
        "w3a16_gptq_cot": {"tokens": 0, "hedges": 0, "anomalies": {k: 0 for k in ANOMALY_PATTERNS}},
    }
    for pref in prefixes:
        pid = pref["prefix_id"]
        div = pref["division"]
        row_entry = {
            "prefix_id": pid,
            "problem_id": pref["problem_id"],
            "progress": pref["progress"],
            "prefix_thinking_tokens": pref["prefix_token_count"],
            "shared_continuation_tokens": pref["shared_continuation_token_count"],
            "divergence_abs_token": div["input_token_index_0based"],
            "branches": {},
        }
        for model in ("bf16", "w3a16_gptq_cot"):
            res = by_key[(pid, model, "natural")]
            comp = res["completion"]
            tok_count = max(1, res.get("generated_tokens", len(res.get("token_ids", []))))
            hedges = len(HEDGE_RE.findall(comp))
            anom = count_patterns(comp)
            totals[model]["tokens"] += tok_count
            totals[model]["hedges"] += hedges
            for k, v in anom.items():
                totals[model]["anomalies"][k] += v
            row_entry["branches"][model] = {
                "correct_complete": res["correct_complete"],
                "think_closed": res["think_closed"],
                "generated_tokens": tok_count,
                "first_think_end_char": comp.find("</think>"),
                "first_gold_match_char": res.get("first_gold_match_char"),
                "hedge_count": hedges,
                "hedge_per_1k_tok": round(1000.0 * hedges / tok_count, 3),
                "anomalies": anom,
                "cjk_per_1k_tok": round(1000.0 * anom["non_ascii_cjk"] / tok_count, 3),
            }
        records.append(row_entry)

    summary = {}
    for model, agg in totals.items():
        tok = max(1, agg["tokens"])
        summary[model] = {
            "total_generated_tokens": agg["tokens"],
            "hedge_per_1k_tok": round(1000.0 * agg["hedges"] / tok, 3),
            "anomalies_total": agg["anomalies"],
            "anomalies_per_1k_tok": {
                k: round(1000.0 * v / tok, 3) for k, v in agg["anomalies"].items()
            },
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"summary": summary, "records": records}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
