"""Compute Phase 0A statistics with paired question-level resampling."""
import argparse
import math
from pathlib import Path
import random

from run_vllm_overthinking import percentile, read_json, read_rows, write_json, write_rows


def paired_stats(bf, w3):
    if len(bf) != len(w3):
        raise ValueError("Paired lists must have equal length")
    differences = [int(w) - int(b) for b, w in zip(bf, w3)]
    n = len(differences)
    bf_only = differences.count(-1)
    w3_only = differences.count(1)
    discordance = bf_only + w3_only
    p = min(1.0, 2 * sum(math.comb(discordance, k) for k in
                         range(min(bf_only, w3_only) + 1)) / 2**discordance)
    rng = random.Random(135725581)
    draws = sorted(sum(rng.choices(differences, k=n)) / n for _ in range(10000))
    return dict(bf16_rate=sum(bf)/n, w3_rate=sum(w3)/n, risk_difference=sum(differences)/n,
                bf16_only=bf_only, w3_only=w3_only, mcnemar_exact_p=p,
                paired_bootstrap_ci95=[percentile(draws, 0.025), percentile(draws, 0.975)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    groups = ("bf16", "w3a16_gptq_cot")
    metrics = read_json(args.run / "summary.json")["groups"]
    ids = [row["problem_id"] for row in read_rows(args.run / "prompts.jsonl")]
    by_group = [{row["problem_id"]: row for row in read_rows(args.run / f"predictions_{group}.jsonl")}
                for group in groups]
    if not ids or len(ids) != len(set(ids)) or any(set(rows) != set(ids) for rows in by_group):
        raise ValueError("Incomplete or mismatched paired questions")
    report = {key: paired_stats(*[[rows[i][key] for i in ids] for rows in by_group])
              for key in ("correct_complete", "unclosed_truncation")}
    report["closed_incorrect_nontruncated"] = paired_stats(*[
        [rows[i]["think_closed"] and not rows[i]["correct_complete"]
         and not rows[i]["post_think_truncation"] for i in ids] for rows in by_group
    ])
    report["groups"] = {
        group: dict(metrics[group], correct_complete_per_minute=60 * sum(
            row["correct_complete"] for row in rows.values()) / metrics[group]["wall_time_s"])
        for group, rows in zip(groups, by_group)
    }
    write_json(args.output, report)
    # Record only coordinates. State and eligibility labels are assigned independently.
    coordinates = []
    for group, rows in zip(groups, by_group):
        for problem_id in ids:
            row = rows[problem_id]
            for cut in (4096, 8192, 12288):
                if row["thinking_tokens"] < cut:
                    continue
                coordinates.append(dict(problem_id=problem_id, source=group,
                                        thinking_offset_tokens=cut,
                                        trajectory_run_id=row["run_id"]))
    write_rows(args.output.with_name("prefix-candidates.jsonl"), coordinates)


if __name__ == "__main__":
    main()
