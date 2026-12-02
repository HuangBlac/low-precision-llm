"""Extrapolate the second-update memory footprint using the two L4 calibrations."""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
MIB = 2**20


def calibration(directory):
    gate = json.loads((HERE.parent / directory / "gate.json").read_text())
    gaps = []
    for sample in gate["samples"]:
        processes = dict(line.split(", ", 1) for line in sample["processes"].splitlines())
        gaps.append(float(processes[str(gate["pid"])]) - sample["reserved"] / MIB)
    assert len(set(gaps)) == 1
    return 16 * gate["params"] / MIB, gate["peak_reserved_bytes"] / MIB + gaps[0]


low_floor, low_peak = calibration("2026-12-01-eco-l4-gate")
high_floor, high_peak = calibration("2026-12-01-eco-l4-430m-gate")
with (HERE / "capacity.csv").open() as source:
    rows = list(csv.DictReader(source))
out = {}
for r in rows:
    floor = float(r["fp32_update_floor_MiB"])
    if floor <= high_floor:
        continue
    eligible = float(r["eligible_MiB"])
    estimates = {
        "200M_fraction": floor * low_peak / low_floor,
        "430M_fraction": floor * high_peak / high_floor,
        "two_point_line": low_peak + (high_peak - low_peak) * (floor - low_floor) / (high_floor - low_floor),
    }
    out[r["size"]] = {
        "update_floor_GiB": floor / 1024,
        "eligible_GiB": eligible / 1024,
        "peak_GiB_at_50pct": 2 * eligible / 1024,
        "strict_share_ceiling_pct_using_update_floor": 100 * eligible / floor,
        "scenarios": {name: {"process_GiB": peak / 1024, "target_share_pct": 100 * eligible / peak}
                      for name, peak in estimates.items()},
    }
print(json.dumps(out, indent=2))
