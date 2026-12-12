"""Compare complete matched 430M trajectories using the preregistered late validation mean."""
import argparse
import json
from pathlib import Path
from statistics import mean

SEEDS = (174438191, 135725581, 192268709)


def paired_results(records):
    completed = {}
    for seed in SEEDS:
        rows = {}
        for branch in ("A", "C", "F"):
            path = records / f"{seed}-{branch}" / "result.json"
            if not path.exists():
                continue
            run = json.loads(path.read_text())
            assert run["steps"] == 640 and run["branch"] == branch and run["seed"] == seed
            assert run["target_params"] == 443023360 and "L4" in run["gpu"]
            assert [r["step"] for r in run["evals"]] == [128, 256, 384, 512, 640]
            rows[branch] = dict(late_nll=mean(r["e4m3"] for r in run["evals"][-3:]),
                                sampled_peak_MiB=run["driver_sample_peak_MiB"],
                                peak_allocated_MiB=run["peak_allocated_bytes"]/2**20,
                                peak_reserved_MiB=run["peak_reserved_bytes"]/2**20,
                                target_storage_MiB=run["target_weight_and_moment_bytes"]/2**20)
        if rows:
            completed[str(seed)] = pair = {"branches": rows}
            if "C" in rows and "A" in rows:
                pair["feedback_minus_reference_nll"] = rows["C"]["late_nll"] - rows["A"]["late_nll"]
                pair["sampled_peak_saving_pct"] = 100 * (1-rows["C"]["sampled_peak_MiB"]/rows["A"]["sampled_peak_MiB"])
            if "F" in rows and "A" in rows:
                pair["no_feedback_minus_reference_nll"] = rows["F"]["late_nll"] - rows["A"]["late_nll"]
    complete = len(completed) == len(SEEDS) and all(len(p["branches"]) == 3 for p in completed.values())
    result = {"complete_three_seed_pairs":complete, "seeds":completed}
    if complete:
        result["direct_writeback_failure_and_feedback_recovery"] = all(
            p["no_feedback_minus_reference_nll"] >= 0.02 and abs(p["feedback_minus_reference_nll"]) <= 0.01
            for p in completed.values())
        result["feedback_meets_quality_and_sampled_peak_target"] = all(
            abs(p["feedback_minus_reference_nll"]) <= 0.01 and p["sampled_peak_saving_pct"] >= 10
            for p in completed.values())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    print(json.dumps(paired_results(parser.parse_args().records), indent=2))
