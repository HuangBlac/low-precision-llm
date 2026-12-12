"""Estimate exact McNemar power under a 10 percentage point paired gap."""
import json
import math
import random
from pathlib import Path


def outcomes(directory, group):
    rows = [json.loads(line) for line in (directory / f"predictions_{group}.jsonl").read_text().splitlines()]
    result = {row["problem_id"]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate pilot problem")
    return result


def critical_counts(n):
    # Lower critical count of the two-sided exact binomial test conditional on m.
    limits = []
    for m in range(n + 1):
        tail = 0
        for k in range(m // 2 + 1):
            tail += math.comb(m, k)
            if 40 * tail > 2**m:
                break
        limits.append(k - 1)
    return limits


def estimate(b, c, pilot_n, n=256, trials=20000):
    # Preserve pilot total discordance where feasible under the target RD.
    q = max(0.10, (b + c) / pilot_n)
    p = (q + 0.10) / 2
    limits = critical_counts(n)
    randomizer = random.Random(135725581)
    rejected = 0
    for _ in range(trials):
        draws = [randomizer.random() for _ in range(n)]
        left = sum(u < p for u in draws)
        right = sum(p <= u < q for u in draws)
        rejected += min(left, right) <= limits[left + right]
    power = rejected / trials
    return dict(bf16_only=b, w3_only=c, pilot_discordance=(b+c)/pilot_n,
                assumed_discordance=q, simulated_power=power,
                monte_carlo_se=math.sqrt(power*(1-power)/trials))


if __name__ == "__main__":
    base = Path("results/2026-12-08-reasoning-quant-overthinking/a100-20261209/full")
    bf = outcomes(base, "bf16")
    w3 = outcomes(base, "w3a16_gptq_cot")
    if bf.keys() != w3.keys() or len(bf) != 64:
        raise ValueError("Expected 64 matched pilot problems")
    result = dict(pilot_n=64, planned_n=256, target_absolute_rd=0.10,
                  alpha=0.05, simulations=20000, seed=135725581)
    for field in ["correct_complete", "unclosed_truncation"]:
        b = sum(bf[i][field] and not w3[i][field] for i in bf)
        c = sum(w3[i][field] and not bf[i][field] for i in bf)
        result[field] = estimate(b, c, len(bf))
    print(json.dumps(result, indent=2))
