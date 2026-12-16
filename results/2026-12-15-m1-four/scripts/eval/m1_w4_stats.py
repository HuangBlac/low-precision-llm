"""Paired W4 AWQ/GPTQ statistics for the M1 mean-KL readout rules."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


PREDICTION_FILES = {
    "awq": "predictions_w4a16_awq.jsonl",
    "gptq": "predictions_w4a16_gptq.jsonl",
}
KL_FILES = {"awq": "kl_awq.jsonl", "gptq": "kl_gptq.jsonl"}
LEVELS = (4, 5)
BEHAVIOR_COUNT = 64
REFERENCE_COUNT = 16
BOOTSTRAP_REPLICATES = 20_000
KL_BOOTSTRAP_SEED = 20261214
BEHAVIOR_BOOTSTRAP_SEED = 20261215
HOLM_FAMILY_SIZE = 2
FAMILY_ALPHA = 0.05


def _read_jsonl(path, expected_count):
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                raise ValueError(f"{path}:{line_number}: blank JSONL line")
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc.msg}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            rows.append(row)
    if len(rows) != expected_count:
        raise ValueError(f"{path}: expected {expected_count} rows, found {len(rows)}")
    return rows


def _integer(value, label, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{label}: expected an integer >= {minimum}")
    return value


def _finite_number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label}: expected a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label}: expected a finite number")
    return number


def _problem_id(row, label):
    problem_id = row.get("problem_id")
    if not isinstance(problem_id, str) or not problem_id:
        raise ValueError(f"{label}: problem_id must be a nonempty string")
    return problem_id


def _unique_rows(rows, recipe):
    indexed = {}
    for index, row in enumerate(rows, 1):
        problem_id = _problem_id(row, f"{recipe} prediction {index}")
        if problem_id in indexed:
            raise ValueError(f"{recipe} predictions: duplicate problem_id {problem_id!r}")
        indexed[problem_id] = row
    return indexed


def _prediction_record(row, recipe):
    problem_id = _problem_id(row, f"{recipe} prediction")
    label = f"{recipe} prediction {problem_id!r}"
    length = _integer(row.get("generated_tokens"), f"{label} generated_tokens")
    token_ids = row.get("token_ids")
    if not isinstance(token_ids, list):
        raise ValueError(f"{label}: token_ids must be a list")
    if len(token_ids) != length:
        raise ValueError(f"{label}: generated_tokens does not match token_ids length")
    for token_id in token_ids:
        _integer(token_id, f"{label} token id")
    flags = {}
    for field in ("correct_complete", "unclosed_truncation", "post_think_truncation"):
        value = row.get(field)
        if not isinstance(value, bool):
            raise ValueError(f"{label}: {field} must be a boolean")
        flags[field] = value
    return {
        "problem_id": problem_id,
        "length": length,
        "delivered": flags["correct_complete"],
        "unclosed_truncation": flags["unclosed_truncation"],
        "post_think_truncation": flags["post_think_truncation"],
    }


def _kl_record(row, recipe):
    problem_id = _problem_id(row, f"{recipe} KL")
    label = f"{recipe} KL {problem_id!r}"
    level = row.get("level")
    if isinstance(level, bool) or not isinstance(level, int) or level not in LEVELS:
        raise ValueError(f"{label}: level must be 4 or 5")
    kl = row.get("kl")
    tokens = row.get("tokens")
    if not isinstance(kl, list) or not kl:
        raise ValueError(f"{label}: kl must be a nonempty list")
    if not isinstance(tokens, list) or not tokens:
        raise ValueError(f"{label}: tokens must be a nonempty list")
    if len(kl) != len(tokens):
        raise ValueError(f"{label}: kl and tokens lengths differ")
    values = [_finite_number(value, f"{label} kl value") for value in kl]
    token_ids = [_integer(value, f"{label} token id") for value in tokens]
    return {
        "problem_id": problem_id,
        "level": level,
        "kl": values,
        "tokens": token_ids,
        "token_count": len(token_ids),
        "kl_sum": math.fsum(values),
    }


def load_inputs(input_dir):
    input_dir = Path(input_dir)
    if not input_dir.is_dir():
        raise ValueError(f"Input directory does not exist: {input_dir}")
    predictions = {}
    for recipe, filename in PREDICTION_FILES.items():
        rows = _unique_rows(_read_jsonl(input_dir / filename, BEHAVIOR_COUNT), recipe)
        predictions[recipe] = {
            problem_id: _prediction_record(row, recipe)
            for problem_id, row in rows.items()
        }
    if predictions["awq"].keys() != predictions["gptq"].keys():
        missing_awq = sorted(predictions["gptq"].keys() - predictions["awq"].keys())
        missing_gptq = sorted(predictions["awq"].keys() - predictions["gptq"].keys())
        raise ValueError(
            "Prediction problem_id sets differ; "
            f"only in GPTQ={missing_awq}, only in AWQ={missing_gptq}"
        )

    kl_rows = {}
    for recipe, filename in KL_FILES.items():
        rows = _read_jsonl(input_dir / filename, REFERENCE_COUNT)
        indexed = {}
        for index, row in enumerate(rows, 1):
            record = _kl_record(row, recipe)
            if record["problem_id"] in indexed:
                raise ValueError(f"{recipe} KL: duplicate problem_id {record['problem_id']!r}")
            indexed[record["problem_id"]] = record
        kl_rows[recipe] = indexed
    if kl_rows["awq"].keys() != kl_rows["gptq"].keys():
        missing_awq = sorted(kl_rows["gptq"].keys() - kl_rows["awq"].keys())
        missing_gptq = sorted(kl_rows["awq"].keys() - kl_rows["gptq"].keys())
        raise ValueError(
            "KL problem_id sets differ; "
            f"only in GPTQ={missing_awq}, only in AWQ={missing_gptq}"
        )
    for problem_id in sorted(kl_rows["awq"]):
        awq = kl_rows["awq"][problem_id]
        gptq = kl_rows["gptq"][problem_id]
        if awq["level"] != gptq["level"]:
            raise ValueError(f"KL level mismatch for problem_id {problem_id!r}")
        if awq["tokens"] != gptq["tokens"]:
            raise ValueError(f"KL token mismatch for problem_id {problem_id!r}")
    if {row["level"] for row in kl_rows["awq"].values()} != set(LEVELS):
        raise ValueError("KL reference rows must contain both levels 4 and 5")

    reference = []
    for problem_id in sorted(kl_rows["awq"]):
        awq = kl_rows["awq"][problem_id]
        gptq = kl_rows["gptq"][problem_id]
        reference.append({
            "problem_id": problem_id,
            "level": awq["level"],
            "token_count": awq["token_count"],
            "awq_kl_sum": awq["kl_sum"],
            "gptq_kl_sum": gptq["kl_sum"],
            "awq_mean_kl": awq["kl_sum"] / awq["token_count"],
            "gptq_mean_kl": gptq["kl_sum"] / gptq["token_count"],
            "delta_kl_sum": awq["kl_sum"] - gptq["kl_sum"],
        })
    behavior = []
    for problem_id in sorted(predictions["awq"]):
        awq = predictions["awq"][problem_id]
        gptq = predictions["gptq"][problem_id]
        behavior.append({
            "problem_id": problem_id,
            "awq_length": awq["length"],
            "gptq_length": gptq["length"],
            "awq_delivered": awq["delivered"],
            "gptq_delivered": gptq["delivered"],
            "awq_unclosed_truncation": awq["unclosed_truncation"],
            "gptq_unclosed_truncation": gptq["unclosed_truncation"],
            "awq_post_think_truncation": awq["post_think_truncation"],
            "gptq_post_think_truncation": gptq["post_think_truncation"],
        })
    return reference, behavior


def _sign(value):
    return (value > 0) - (value < 0)


def _direction(value, positive, negative):
    sign = _sign(value)
    if sign > 0:
        return positive
    if sign < 0:
        return negative
    return "tie"


def _weighted_values(rows):
    token_count = sum(row["token_count"] for row in rows)
    if token_count <= 0:
        raise ValueError("Reference token count must be positive")
    awq_sum = math.fsum(row["awq_kl_sum"] for row in rows)
    gptq_sum = math.fsum(row["gptq_kl_sum"] for row in rows)
    return {
        "token_count": token_count,
        "awq_kl_sum": awq_sum,
        "gptq_kl_sum": gptq_sum,
        "awq_token_weighted_kl": awq_sum / token_count,
        "gptq_token_weighted_kl": gptq_sum / token_count,
        "delta_kl": awq_sum / token_count - gptq_sum / token_count,
    }


def weighted_kl(rows):
    return _weighted_values(rows)


def _interval(values):
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or not array.size or not np.isfinite(array).all():
        raise ValueError("Bootstrap values must be a nonempty finite vector")
    lower, upper = np.quantile(array, [0.025, 0.975])
    return [float(lower), float(upper)]


def stratified_kl_bootstrap(rows, replicates=BOOTSTRAP_REPLICATES,
                            seed=KL_BOOTSTRAP_SEED):
    replicates = _integer(replicates, "bootstrap replicates", minimum=1)
    rng = np.random.default_rng(seed)
    delta_sums = np.asarray([row["delta_kl_sum"] for row in rows], dtype=np.float64)
    token_counts = np.asarray([row["token_count"] for row in rows], dtype=np.int64)
    levels = np.asarray([row["level"] for row in rows])
    totals = np.zeros(replicates, dtype=np.float64)
    denominators = np.zeros(replicates, dtype=np.int64)
    members_by_level = [np.flatnonzero(levels == level) for level in LEVELS]
    if any(not members.size for members in members_by_level):
        raise ValueError("Missing reference level 4 or 5")
    stratum_sizes = np.asarray([members.size for members in members_by_level])
    draw_highs = np.concatenate([
        np.full(members.size, members.size, dtype=np.int64)
        for members in members_by_level
    ])
    draws = rng.integers(0, draw_highs, size=(replicates, draw_highs.size))
    offset = 0
    for members in members_by_level:
        sampled = draws[:, offset:offset + members.size]
        offset += members.size
        totals += delta_sums[members][sampled].sum(axis=1)
        denominators += token_counts[members][sampled].sum(axis=1)
    if np.any(denominators <= 0):
        raise ValueError("Bootstrap reference token count must be positive")
    return totals / denominators


def _kl_decision(point, interval, leave_one_out):
    point_sign = _sign(point)
    loo_signs = [_sign(value["delta_kl"]) for value in leave_one_out]
    reasons = []
    if point_sign == 0:
        reasons.append("point_estimate_zero")
    if interval[0] <= 0 <= interval[1]:
        reasons.append("bootstrap_ci_includes_zero")
    if any(sign == 0 for sign in loo_signs):
        reasons.append("leave_one_out_zero")
    if point_sign != 0 and any(sign == -point_sign for sign in loo_signs):
        reasons.append("leave_one_out_sign_change")
    decided = not reasons
    return {
        "status": "decided" if decided else "undecided",
        "direction": (
            _direction(point, "awq_greater_than_gptq", "awq_less_than_gptq")
            if decided else None
        ),
        "point_direction": _direction(
            point, "awq_greater_than_gptq", "awq_less_than_gptq"
        ),
        "bootstrap_ci95": interval,
        "bootstrap_ci_excludes_zero": not (interval[0] <= 0 <= interval[1]),
        "leave_one_out_stable": all(sign == point_sign for sign in loo_signs),
        "undecided_reasons": reasons,
    }


def _behavior_arrays(rows):
    awq = np.asarray([
        [row["awq_delivered"], row["awq_length"],
         row["awq_unclosed_truncation"], row["awq_post_think_truncation"]]
        for row in rows
    ], dtype=np.float64)
    gptq = np.asarray([
        [row["gptq_delivered"], row["gptq_length"],
         row["gptq_unclosed_truncation"], row["gptq_post_think_truncation"]]
        for row in rows
    ], dtype=np.float64)
    return awq, gptq, awq - gptq


def behavior_bootstrap(rows, replicates=BOOTSTRAP_REPLICATES,
                       seed=BEHAVIOR_BOOTSTRAP_SEED):
    replicates = _integer(replicates, "bootstrap replicates", minimum=1)
    _, _, deltas = _behavior_arrays(rows)
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, len(rows), size=(replicates, len(rows)))
    return deltas[sampled].mean(axis=1)


def exact_mcnemar(awq_only, gptq_only):
    awq_only = _integer(awq_only, "AWQ-only deliveries")
    gptq_only = _integer(gptq_only, "GPTQ-only deliveries")
    discordant = awq_only + gptq_only
    if discordant == 0:
        p_value = 1.0
    else:
        tail = sum(math.comb(discordant, count)
                   for count in range(min(awq_only, gptq_only) + 1))
        p_value = min(1.0, 2.0 * tail / (2 ** discordant))
    return {
        "discordant_pairs": discordant,
        "awq_only": awq_only,
        "gptq_only": gptq_only,
        "p_two_sided_exact": p_value,
    }


def holm_adjust(p_values):
    adjusted = [1.0 if value is None else _finite_number(value, "Holm p-value")
                for value in p_values]
    if any(not 0 <= value <= 1 for value in adjusted):
        raise ValueError("Holm p-values must be between zero and one")
    result = [1.0] * len(adjusted)
    running = 0.0
    order = sorted(range(len(adjusted)), key=lambda index: adjusted[index])
    for rank, index in enumerate(order):
        running = max(running, (len(adjusted) - rank) * adjusted[index])
        result[index] = min(1.0, running)
    return result


def _rate_stat(awq_values, gptq_values, samples):
    awq_count = int(np.sum(awq_values))
    gptq_count = int(np.sum(gptq_values))
    count = len(awq_values)
    delta = awq_count / count - gptq_count / count
    interval = _interval(samples)
    return {
        "awq_count": awq_count,
        "gptq_count": gptq_count,
        "awq_rate": awq_count / count,
        "gptq_rate": gptq_count / count,
        "delta_awq_minus_gptq": delta,
        "bootstrap_ci95": interval,
        "bootstrap_ci_excludes_zero": not (interval[0] <= 0 <= interval[1]),
        "bootstrap_direction": (
            _direction(interval[0], "awq_greater_than_gptq", "awq_less_than_gptq")
            if interval[0] > 0 or interval[1] < 0 else "undecided"
        ),
    }


def _behavior_statistics(rows, replicates, seed):
    awq, gptq, deltas = _behavior_arrays(rows)
    samples = behavior_bootstrap(rows, replicates=replicates, seed=seed)
    delivery = _rate_stat(awq[:, 0], gptq[:, 0], samples[:, 0])
    unclosed = _rate_stat(awq[:, 2], gptq[:, 2], samples[:, 2])
    post_think = _rate_stat(awq[:, 3], gptq[:, 3], samples[:, 3])
    length_interval = _interval(samples[:, 1])
    length = {
        "awq_mean_tokens": float(awq[:, 1].mean()),
        "gptq_mean_tokens": float(gptq[:, 1].mean()),
        "delta_awq_minus_gptq": float(deltas[:, 1].mean()),
        "bootstrap_ci95": length_interval,
        "bootstrap_ci_excludes_zero": not (length_interval[0] <= 0 <= length_interval[1]),
        "bootstrap_direction": (
            _direction(length_interval[0], "awq_greater_than_gptq", "awq_less_than_gptq")
            if length_interval[0] > 0 or length_interval[1] < 0 else "undecided"
        ),
    }
    both = int(np.sum((awq[:, 0] == 1) & (gptq[:, 0] == 1)))
    awq_only = int(np.sum((awq[:, 0] == 1) & (gptq[:, 0] == 0)))
    gptq_only = int(np.sum((awq[:, 0] == 0) & (gptq[:, 0] == 1)))
    neither = int(np.sum((awq[:, 0] == 0) & (gptq[:, 0] == 0)))
    mcnemar = exact_mcnemar(awq_only, gptq_only)
    mcnemar.update({
        "both_delivered": both,
        "neither_delivered": neither,
        "awq_only_problem_ids": [
            row["problem_id"] for row in rows
            if row["awq_delivered"] and not row["gptq_delivered"]
        ],
        "gptq_only_problem_ids": [
            row["problem_id"] for row in rows
            if row["gptq_delivered"] and not row["awq_delivered"]
        ],
    })
    family_p_values = {"w4_awq_vs_gptq": mcnemar["p_two_sided_exact"],
                       "math_vs_wikitext": None}
    adjusted = holm_adjust(list(family_p_values.values()))
    mcnemar["holm"] = {
        "family_size": HOLM_FAMILY_SIZE,
        "family_p_values": family_p_values,
        "missing_pair_imputed_p": 1.0,
        "adjusted_p": adjusted[0],
        "family_alpha": FAMILY_ALPHA,
        "reject_at_family_alpha": adjusted[0] <= FAMILY_ALPHA,
    }
    if delivery["delta_awq_minus_gptq"] == 0:
        behavior_status = "undecided"
        behavior_direction = None
        behavior_reasons = ["delivery_rate_delta_zero"]
    elif adjusted[0] > FAMILY_ALPHA:
        behavior_status = "undecided"
        behavior_direction = None
        behavior_reasons = ["holm_adjusted_mcnemar_not_significant"]
    else:
        behavior_status = "decided"
        behavior_direction = _direction(
            delivery["delta_awq_minus_gptq"],
            "awq_greater_than_gptq", "awq_less_than_gptq",
        )
        behavior_reasons = []
    return {
        "n_questions": len(rows),
        "bootstrap": {
            "replicates": replicates,
            "seed": seed,
            "method": "paired problem-level bootstrap; same resampled indices for both recipes",
            "ci_method": "numpy.quantile linear, 2.5% and 97.5%",
        },
        "delivery_rate": delivery,
        "mean_length_tokens": length,
        "unclosed_truncation_rate": unclosed,
        "post_think_truncation_rate": post_think,
        "mcnemar": mcnemar,
        "direction_decision": {
            "status": behavior_status,
            "direction": behavior_direction,
            "point_direction": _direction(
                delivery["delta_awq_minus_gptq"],
                "awq_greater_than_gptq", "awq_less_than_gptq",
            ),
            "undecided_reasons": behavior_reasons,
            "decision_metric": "delivery_rate with two-sided exact McNemar and two-pair Holm",
            "efficiency_metrics_do_not_change_accuracy_decision": True,
        },
    }


def _classify_pair(kl, behavior):
    kl_sign = _sign(kl["delta_kl"])
    behavior_sign = _sign(behavior["delivery_rate"]["delta_awq_minus_gptq"])
    behavior_decision = behavior["direction_decision"]
    if kl_sign == 0 or behavior_sign == 0:
        point_relation = "tie"
    # A lower KL predicts a higher delivery rate. Both deltas use AWQ minus GPTQ.
    elif kl_sign != behavior_sign:
        point_relation = "consistent"
    else:
        point_relation = "reverse"
    decidable = kl["status"] == "decided" and behavior_decision["status"] == "decided"
    return {
        "pair": "w4_awq_vs_gptq",
        "decidable": decidable,
        "classification": point_relation if decidable else "undecided",
        "point_sign_relation": point_relation,
        "kl_direction": kl["direction"],
        "behavior_direction": behavior_decision["direction"],
        "undecided_reasons": {
            "kl": kl["undecided_reasons"],
            "behavior": behavior_decision["undecided_reasons"],
        },
    }


def compute_statistics(input_dir, replicates=BOOTSTRAP_REPLICATES,
                       kl_seed=KL_BOOTSTRAP_SEED,
                       behavior_seed=BEHAVIOR_BOOTSTRAP_SEED):
    replicates = _integer(replicates, "bootstrap replicates", minimum=1)
    reference, behavior_rows = load_inputs(input_dir)
    kl_point = weighted_kl(reference)
    kl_samples = stratified_kl_bootstrap(reference, replicates=replicates, seed=kl_seed)
    leave_one_out = []
    for index, row in enumerate(reference):
        value = weighted_kl(reference[:index] + reference[index + 1:])
        leave_one_out.append({
            "problem_id": row["problem_id"],
            "level": row["level"],
            "token_count": row["token_count"],
            "delta_kl": value["delta_kl"],
            "sign": _sign(value["delta_kl"]),
            "direction": _direction(
                value["delta_kl"], "awq_greater_than_gptq", "awq_less_than_gptq"
            ),
        })
    kl_decision = _kl_decision(kl_point["delta_kl"], _interval(kl_samples), leave_one_out)
    for value in leave_one_out:
        value["sign_changed_from_full"] = value["sign"] != _sign(kl_point["delta_kl"])
    level_counts = {
        str(level): sum(row["level"] == level for row in reference) for level in LEVELS
    }
    level_tokens = {
        str(level): sum(row["token_count"] for row in reference if row["level"] == level)
        for level in LEVELS
    }
    kl = {
        "definition": "token-weighted mean KL; delta = AWQ minus GPTQ",
        "n_questions": len(reference),
        "level_counts": level_counts,
        "level_token_counts": level_tokens,
        **kl_point,
        "equal_question_weighted_awq_kl": math.fsum(
            row["awq_mean_kl"] for row in reference
        ) / len(reference),
        "equal_question_weighted_gptq_kl": math.fsum(
            row["gptq_mean_kl"] for row in reference
        ) / len(reference),
        "equal_question_weighted_delta_kl": math.fsum(
            row["awq_mean_kl"] - row["gptq_mean_kl"] for row in reference
        ) / len(reference),
        "bootstrap": {
            "replicates": replicates,
            "seed": kl_seed,
            "method": "difficulty-stratified paired problem bootstrap; ratio of sums recomputed",
            "strata": list(LEVELS),
            "ci_method": "numpy.quantile linear, 2.5% and 97.5%",
        },
        "leave_one_out": leave_one_out,
        **kl_decision,
    }
    behavior = _behavior_statistics(behavior_rows, replicates, behavior_seed)
    comparison = _classify_pair(
        {**kl_point, **kl_decision}, behavior
    )
    return {
        "scope": {
            "comparison": "W4 AWQ (A) versus W4 GPTQ (B)",
            "delta_definitions": {"kl": "K(A) - K(B)", "behavior": "C(A) - C(B)"},
            "protocol": "docs/experiment-plans/12-M1-mean-KL.md §5",
            "prediction_files": PREDICTION_FILES,
            "kl_files": KL_FILES,
            "delivery_field": "correct_complete",
            "delivery_definition": "think closed, stop finish, and boxed answer correct",
            "length_field": "generated_tokens",
            "truncation_fields": ["unclosed_truncation", "post_think_truncation"],
            "independent_unit": "problem",
            "tokens_and_recipe_combinations_are_not_independent": True,
            "validation": {
                "prediction_rows_per_recipe": BEHAVIOR_COUNT,
                "reference_rows_per_recipe": REFERENCE_COUNT,
                "prediction_problem_ids_match": True,
                "reference_problem_ids_match": True,
                "reference_levels_match": True,
                "reference_tokens_match": True,
                "prediction_generated_tokens_match_token_ids": True,
            },
            "cross_recipe_summary": {
                "status": "not_computed",
                "reason": "Authorized inputs contain only the W4 AWQ/GPTQ pair, not the other five pairs.",
                "generalization_consistency_rate": None,
            },
            "limitations": [
                "Only the W4 AWQ/GPTQ pair is available; six-pair and W3-exclusion summaries are not computed.",
                "One bootstrap seed per analysis cannot assess cross-seed stability.",
                "Bootstrap inference treats problems, not tokens or recipe combinations, as independent units.",
            ],
        },
        "kl": kl,
        "behavior": behavior,
        "comparison": comparison,
        "reference_questions": reference,
        "behavior_questions": behavior_rows,
    }


def run(input_dir, out_json):
    statistics = compute_statistics(input_dir)
    out_json = Path(out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(statistics, allow_nan=False, indent=2) + "\n"
    with out_json.open("x", encoding="utf-8") as handle:
        handle.write(content)
    return statistics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("out_json", type=Path)
    args = parser.parse_args()
    try:
        statistics = run(args.input_dir, args.out_json)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(json.dumps({
        "out": str(args.out_json),
        "kl_delta": statistics["kl"]["delta_kl"],
        "kl_status": statistics["kl"]["status"],
        "delivery_delta": statistics["behavior"]["delivery_rate"]["delta_awq_minus_gptq"],
        "behavior_status": statistics["behavior"]["direction_decision"]["status"],
        "pair_classification": statistics["comparison"]["classification"],
    }, allow_nan=False))


if __name__ == "__main__":
    main()
