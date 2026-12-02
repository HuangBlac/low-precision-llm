"""Recompute memory-share bounds from the per-PID driver samples and PyTorch."""
import json
from pathlib import Path

base = Path(__file__).resolve().parent
records = base / "records"
result = {}
for row in (records / "status.txt").read_text().splitlines():
    label, status = row.split()
    entry = {"exit_code": int(status)}
    result[label] = entry
    if int(status):
        log = (records / f"{label}.log").read_text(errors="replace")
        entry["error"] = log.strip().splitlines()[-1]
        continue
    path = records / (f"{label}.json" if label.endswith("-steady") else f"{label}/gate.json")
    g = json.loads(path.read_text())
    mib = []
    for line in (records / f"{label}-process.csv").read_text().splitlines():
        columns = [v.strip() for v in line.split(",")]
        if len(columns) == 2 and columns[0] == str(g["pid"]) and columns[1].isdigit():
            mib.append(int(columns[1]))
    for sample in g.get("samples", []):
        for line in sample["processes"].splitlines():
            pid, value = line.split(",")
            if int(pid) == g["pid"]:
                mib.append(int(value))
    if not mib:
        raise ValueError(f"No usable GPU process sample found for {label}")
    eligible = g["eligible_bytes"]
    lower = max(max(mib) * 2**20, g["peak_reserved_bytes"], g["peak_allocated_bytes"])
    entry.update(eligible_MiB=eligible/2**20, driver_sample_max_MiB=max(mib),
                 peak_allocated_MiB=g["peak_allocated_bytes"]/2**20,
                 peak_reserved_MiB=g["peak_reserved_bytes"]/2**20,
                 max_target_share_pct=100*eligible/lower,
                 ruled_out_at_half=2*eligible<=lower)
    if "val_loss" in g:
        entry.update(validation_nll=g["val_loss"], mean_step_seconds=g["warm_mean_sec"])
print(json.dumps(result, indent=2, ensure_ascii=False))
