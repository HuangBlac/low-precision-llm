"""Recompute bounds and validate coverage from the archived A100 records."""
import json
import math
from pathlib import Path

root = Path(__file__).resolve().parent / "extended"
mib = 2**20


def read(path):
    return json.loads(path.read_text())


def sampled_peak(path, pid):
    samples = []
    for row in path.read_text().splitlines():
        parts = [s.strip() for s in row.split(",")]
        if len(parts) == 2 and parts[0] == str(pid) and parts[1].isdigit():
            samples.append(int(parts[1]))
    if not samples:
        raise ValueError(f"No process memory samples for PID {pid} in {path.name}")
    return max(samples)


def summarize(size):
    steady = read(root / f"{size}-steady.json")
    e = steady["eligible_bytes"]
    peak = sampled_peak(root / f"{size}-steady-process.csv", steady["pid"])
    assert steady["full_updates"] == 21 and steady["val_sequences"] == 256
    result = {"target_MiB": e / mib, "unconstrained_21_steps": {
        "driver_sample_max_MiB": peak, "mean_warm_step_seconds": steady["warm_mean_sec"],
        "share_upper_pct": 100 * e / max(peak*mib, steady["peak_reserved_bytes"]),
        "validation_nll": steady["val_loss"]}}
    folder = root / f"{size}-full"
    proof = read(folder / "guard.json")
    if proof.get("exit_code") != 0:
        result["bounded_640_steps"] = {"exit_code": proof.get("exit_code")}
        return result
    full = read(folder / "reference.json")
    assert full["seed"] == 174438191 and full["eligible_bytes"] == e
    assert full["pid"] == proof["training_pid"] != proof["guard_pid"]
    assert full["full_updates"] == 640 and full["train_tokens"] == 2621440
    assert full["val_sequences"] == 256
    steps = [128, 256, 384, 512, 640]
    assert [row["step"] for row in full["evaluations"]] == steps
    assert all(math.isfinite(r[k]) for r in full["evaluations"] for k in ("e4m3_nll", "bf16_nll"))
    updates = [json.loads(line) for line in (folder / "training.log").read_text().splitlines()
               if line.startswith('{"step"')]
    train = [r for r in updates if "train_loss" in r]
    assert [r["step"] for r in train] == list(range(1, 641))
    assert all(math.isfinite(r["train_loss"]) for r in train)
    assert proof["all_moments_materialized_before_release"]
    whole_device_upper = (proof["nvml_device_total_MiB"] + 1) * mib
    upper = whole_device_upper - proof["guard_fixed_MiB"] * mib
    initial_upper = upper - proof["guard_initial_extra_MiB"] * mib
    assert upper == proof["upper_bytes"] and initial_upper == proof["initial_upper_bytes"]
    seen = sampled_peak(folder / "process.csv", full["pid"])
    lower = max(seen*mib, full["peak_allocated_bytes"], full["peak_reserved_bytes"])
    assert lower <= upper
    result["bounded_640_steps"] = {
        "peak_process_lower_MiB": lower/mib, "peak_process_upper_MiB": upper/mib,
        "initial_phase_upper_MiB": initial_upper/mib,
        "peak_after_moments_initialized": lower > initial_upper,
        "share_upper_pct": 100*e/lower, "mean_warm_step_seconds": full["warm_mean_sec"],
        "validation_e4m3_last3_mean_nll": sum(r["e4m3_nll"] for r in full["evaluations"][-3:])/3,
        "validation_bf16_last3_mean_nll": sum(r["bf16_nll"] for r in full["evaluations"][-3:])/3}
    if lower > initial_upper:
        result["bounded_640_steps"]["share_lower_pct"] = 100*e/upper
    return result


def whole_card_800m():
    folder = root.parent / "unconstrained-800M"
    rows = [json.loads(s) for s in (folder / "training.log").read_text().splitlines() if s.startswith('{"step"') and s.endswith("}")]
    train = [r for r in rows if "train_loss" in r]
    validation = [r for r in rows if "e4m3_nll" in r]
    assert [r["step"] for r in train] == list(range(1, len(train)+1))
    assert all(math.isfinite(r["train_loss"]) for r in train)
    assert [r["step"] for r in validation] == [128*i for i in range(1, len(validation)+1)]
    assert all(math.isfinite(r[k]) for r in validation for k in ("e4m3_nll", "bf16_nll"))
    output = folder / "reference.json"
    pids = {l.split(",")[0].strip() for l in (folder / "process.csv").read_text().splitlines()
            if "," in l and l.split(",")[0].strip().isdigit()}
    if len(pids) != 1:
        raise ValueError(f"Expected one whole-card training PID, found {pids}")
    pid = int(next(iter(pids)))
    seen = sampled_peak(folder/"process.csv", pid)
    target = read(root / "800M-steady.json")["eligible_bytes"]
    result = dict(logged_updates=len(train), logged_train_tokens=len(train)*4096,
                  completed_evaluations=validation, driver_sample_max_MiB=seen,
                  has_final_record=output.exists())
    peak_lower = seen * mib
    if output.exists():
        full = read(output)
        assert full["pid"] == pid and full["eligible_bytes"] == target
        assert full["full_updates"] == len(train) == 640 and full["evaluations"] == validation
        peak_lower = max(peak_lower, full["peak_reserved_bytes"], full["peak_allocated_bytes"])
    result["share_upper_pct"] = 100 * target / peak_lower
    return result


if __name__ == "__main__":
    results = {size:summarize(size) for size in ("800M","1700M")}
    results["800M"]["whole_card_followup"] = whole_card_800m()
    print(json.dumps(results, indent=2))
