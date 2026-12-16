"""Recompute each cloud score directly from locally retained BF16 bit patterns."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from m1_topk_export import REF_HASH, SEED, W3_HASH


def check(condition, message):
    if not condition:
        raise ValueError(message)


def recompute(p, q):
    prob, alt = (a.double().softmax(-1) for a in (p, q))

    def kl(x, y):
        return (torch.special.xlogy(x, x) - torch.special.xlogy(x, y)).sum(-1)

    result = {"full": kl(prob, alt)}
    indices = p.float().argsort(dim=1, descending=True, stable=True)
    for k in (8, 32, 128, 512):
        ids = indices[:, :k]
        def compress(x):
            other = x.scatter(1, ids, 0.).sum(-1, keepdim=True)
            return torch.cat((x.gather(1, ids), other), 1)
        result[str(k)] = kl(compress(prob), compress(alt))
    return result


def verify(refs, folder, remote):
    torch.set_num_threads(4)
    meta = json.loads((folder / "index.json").read_text())
    check(hashlib.sha256(refs.read_bytes()).hexdigest() == meta["refs_sha256"] == REF_HASH, "refs")
    check(meta["w3_sha256"] == W3_HASH and meta["seed"] == SEED, "model or seed")
    result = json.loads((remote / "metrics.json").read_text())
    rows = [json.loads(line) for line in (remote / "positions.jsonl").read_text().splitlines()]
    prompts = [json.loads(line) for line in refs.read_text().splitlines()]
    check(len(prompts) == len(meta["records"]) == result["n_questions"] == len(result["questions"]) == 16, "coverage")
    check(result["seed"] == SEED and result["self_abs_mean"] <= 1e-6 and result["top1_matches"] == 48, "sanity")
    keys = ["8", "32", "128", "512", "full"]
    errors = {k: 0. for k in keys}

    def validate_summary(values, summary):
        check(len(values) == summary["n"], "size")
        sums = {k: math.fsum(v["kl"][k] for v in values) for k in keys}
        for k in keys:
            check(abs(sums[k]/len(values) - summary["mean_kl"][k]) < 1e-12, "mean")
            if k != "full":
                check(abs(sums[k]/sums["full"] - summary["retained"][k]) < 1e-12, "ratio")

    count = 0
    for i, r in enumerate(meta["records"]):
        pid = r["problem_id"]
        check(pid == prompts[i]["problem_id"] == result["questions"][i]["problem_id"], "order")
        check(r["replay_identical"] and r["top1_match"] == [True]*3, "replay")
        path = folder / f"{i:02d}.npz"
        check(hashlib.sha256(path.read_bytes()).hexdigest() == r["sha256"], "logits")
        with np.load(path, allow_pickle=False) as raw:
            p, q = (torch.from_numpy(raw[key]).view(torch.bfloat16) for key in ("p", "q"))
        n = len(r["tokens"])
        check(3 <= n <= 16 and p.shape == q.shape == (n, 151936), "shape")
        if n < 16:
            check(r["tokens"][-1] in (151643, 151645), "early stop")
        values = recompute(p, q)
        subset = rows[count:count+n]
        validate_summary(subset, result["questions"][i])
        for j, row in enumerate(subset):
            check((row["problem_id"], row["step"], row["token_id"]) == (pid, j+1, r["tokens"][j]), "position")
            previous = 0.
            for key in keys:
                score = row["kl"][key]
                diff = abs(score - values[key][j].item())
                check(diff <= 1e-6 and score >= previous-1e-8 and score >= -1e-8, "KL")
                errors[key] = max(errors[key], diff)
                previous = score
        count += n
    check(count == len(rows), "unused scores")
    validate_summary(rows, result["token_weighted"])
    worst = max(rows, key=lambda r: r["kl"]["full"]-r["kl"]["128"])
    check(result["max_loss_128"] == dict(problem_id=worst["problem_id"], step=worst["step"],
          nat=worst["kl"]["full"]-worst["kl"]["128"]), "maximum")
    check(result["retained_at_least_99pct"] == (result["token_weighted"]["retained"]["128"] >= .99), "threshold")
    print(json.dumps(dict(passed=True, positions=count, max_abs_error=errors, torch=torch.__version__), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("refs", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("remote", type=Path)
    args = parser.parse_args()
    verify(args.refs, args.folder, args.remote)
