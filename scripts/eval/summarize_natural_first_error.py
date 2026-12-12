#!/usr/bin/env python3
"""Summarize blinded natural-trajectory first-error labels.

The input key and labels are JSONL files with one record per line. The output
directory must be new. All 256 problems, two models, and two seeds must be
present exactly once before any statistics are written.
"""

import argparse
from array import array
from collections import Counter
import json
import math
from pathlib import Path
import random


MODELS = ("bf16", "w3a16_gptq_cot")
SEEDS = (174438191, 135725581)
WINDOWS = (2048, 4096, 8192, "full")
PAIR_CATEGORIES = ("B-only", "W-only", "both", "neither")
ALL_PAIR_CATEGORIES = (*PAIR_CATEGORIES, "unknown")
STATUSES = ("early_error", "none_within_window", "uncertain")
EXPECTED_PROBLEMS = 256
EXPECTED_TRAJECTORIES = 1024
BOOTSTRAP_DRAWS = 20000
BOOTSTRAP_SEED = 174438191


def read_jsonl(path):
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {error.msg}") from error
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            rows.append(row)
    return rows


def require_integer(value, field, minimum=None):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an integer")
    if minimum is not None and value < minimum:
        raise ValueError(f"{field} must be at least {minimum}")
    return value


def optional_token(value, field):
    if value is None:
        return None
    return require_integer(value, field, minimum=1)


def validate_key(rows):
    if len(rows) != EXPECTED_TRAJECTORIES:
        raise ValueError(f"key must contain exactly {EXPECTED_TRAJECTORIES} rows; got {len(rows)}")

    by_blind_id = {}
    trials = {}
    problems = set()
    required = {"blind_id", "problem_id", "model", "seed", "n_tokens", "finish_reason"}
    for row_number, row in enumerate(rows, 1):
        missing = required - set(row)
        if missing:
            raise ValueError(f"key row {row_number} is missing fields: {sorted(missing)}")
        blind_id = row["blind_id"]
        problem_id = row["problem_id"]
        model = row["model"]
        if not isinstance(blind_id, str) or not blind_id:
            raise ValueError(f"key row {row_number}: blind_id must be a nonempty string")
        if not isinstance(problem_id, str) or not problem_id:
            raise ValueError(f"key row {row_number}: problem_id must be a nonempty string")
        if model not in MODELS:
            raise ValueError(f"key row {row_number}: unsupported model {model!r}; expected {MODELS}")
        seed = require_integer(row["seed"], f"key row {row_number} seed")
        if seed not in SEEDS:
            raise ValueError(f"key row {row_number}: unsupported seed {seed}; expected {SEEDS}")
        n_tokens = require_integer(row["n_tokens"], f"key row {row_number} n_tokens", minimum=1)
        if not isinstance(row["finish_reason"], str) or not row["finish_reason"]:
            raise ValueError(f"key row {row_number}: finish_reason must be a nonempty string")
        if blind_id in by_blind_id:
            raise ValueError(f"duplicate blind_id in key: {blind_id}")
        trial_key = (problem_id, model, seed)
        if trial_key in trials:
            raise ValueError(f"duplicate trial in key: {trial_key}")
        normalized = {
            "blind_id": blind_id,
            "problem_id": problem_id,
            "model": model,
            "seed": seed,
            "n_tokens": n_tokens,
            "finish_reason": row["finish_reason"],
        }
        by_blind_id[blind_id] = normalized
        trials[trial_key] = normalized
        problems.add(problem_id)

    if len(problems) != EXPECTED_PROBLEMS:
        raise ValueError(
            f"key must cover exactly {EXPECTED_PROBLEMS} problems; got {len(problems)}"
        )
    expected = {
        (problem_id, model, seed)
        for problem_id in problems
        for model in MODELS
        for seed in SEEDS
    }
    missing = expected - set(trials)
    unexpected = set(trials) - expected
    if missing or unexpected:
        raise ValueError(
            "incomplete or invalid trial grid; "
            f"missing={sorted(missing)[:8]}, unexpected={sorted(unexpected)[:8]}"
        )
    return sorted(problems), by_blind_id, trials


def validate_labels(rows, key_by_blind_id):
    required = {"blind_id", "status", "error_token", "recovery", "uncertain_token"}
    labels = {}
    for row_number, row in enumerate(rows, 1):
        missing = required - set(row)
        if missing:
            raise ValueError(f"label row {row_number} is missing fields: {sorted(missing)}")
        blind_id = row["blind_id"]
        if not isinstance(blind_id, str) or not blind_id:
            raise ValueError(f"label row {row_number}: blind_id must be a nonempty string")
        if blind_id in labels:
            raise ValueError(f"duplicate blind_id in labels: {blind_id}")
        if blind_id not in key_by_blind_id:
            raise ValueError(f"label has no key record: {blind_id}")

        status = row["status"]
        if status not in ("error", "none", "uncertain"):
            raise ValueError(f"label {blind_id}: invalid status {status!r}")
        error_token = optional_token(row["error_token"], f"label {blind_id} error_token")
        uncertain_token = optional_token(
            row["uncertain_token"], f"label {blind_id} uncertain_token"
        )
        recovery = row["recovery"]
        if recovery not in ("corrected", "unresolved", "uncertain", "na"):
            raise ValueError(f"label {blind_id}: invalid recovery {recovery!r}")

        n_tokens = key_by_blind_id[blind_id]["n_tokens"]
        if error_token is not None and error_token > n_tokens:
            raise ValueError(f"label {blind_id}: error_token exceeds n_tokens")
        if uncertain_token is not None and uncertain_token > n_tokens:
            raise ValueError(f"label {blind_id}: uncertain_token exceeds n_tokens")
        if status == "error":
            if error_token is None:
                raise ValueError(f"label {blind_id}: error status requires error_token")
            if recovery == "na":
                raise ValueError(f"label {blind_id}: error status requires a recovery state")
        else:
            if error_token is not None:
                raise ValueError(f"label {blind_id}: non-error status requires null error_token")
        if status == "uncertain":
            if uncertain_token is None:
                raise ValueError(f"label {blind_id}: uncertain status requires uncertain_token")
            if recovery not in ("na", "uncertain"):
                raise ValueError(f"label {blind_id}: uncertain status has invalid recovery")
        elif status == "none":
            if uncertain_token is not None:
                raise ValueError(f"label {blind_id}: none status requires null uncertain_token")
            if recovery != "na":
                raise ValueError(f"label {blind_id}: none status requires recovery=na")

        labels[blind_id] = {
            "blind_id": blind_id,
            "status": status,
            "error_token": error_token,
            "recovery": recovery,
            "uncertain_token": uncertain_token,
        }

    missing = set(key_by_blind_id) - set(labels)
    if missing:
        raise ValueError(f"labels are missing key records: {sorted(missing)[:8]}")
    if len(labels) != len(key_by_blind_id):
        raise ValueError("labels and key must cover exactly the same records")
    return labels


def load_inputs(key_path, labels_path):
    problems, key_by_blind_id, trials = validate_key(read_jsonl(key_path))
    labels = validate_labels(read_jsonl(labels_path), key_by_blind_id)
    records = {}
    for trial_key, key_record in trials.items():
        problem_id, model, seed = trial_key
        label = labels[key_record["blind_id"]]
        records[problem_id, seed, model] = {**key_record, **label}
    return problems, records


def window_limit(record, window):
    if window == "full":
        return record["n_tokens"]
    return min(window, record["n_tokens"])


def classify_window(record, window):
    limit = window_limit(record, window)
    if record["error_token"] is not None and record["error_token"] <= limit:
        return "early_error"
    if record["uncertain_token"] is not None and record["uncertain_token"] <= limit:
        return "uncertain"
    return "none_within_window"


def indicator_bounds(status):
    if status == "early_error":
        return 1, 1
    if status == "uncertain":
        return 0, 1
    return 0, 0


def classify_pair(bf16_status, w3_status):
    if "uncertain" in (bf16_status, w3_status):
        possible = []
        for bf16_error in indicator_bounds(bf16_status):
            for w3_error in indicator_bounds(w3_status):
                if bf16_error and w3_error:
                    category = "both"
                elif bf16_error:
                    category = "B-only"
                elif w3_error:
                    category = "W-only"
                else:
                    category = "neither"
                if category not in possible:
                    possible.append(category)
        possible.sort(key=ALL_PAIR_CATEGORIES.index)
        bf16_lower, bf16_upper = indicator_bounds(bf16_status)
        w3_lower, w3_upper = indicator_bounds(w3_status)
        rd_bounds = (w3_lower - bf16_upper, w3_upper - bf16_lower)
        return "unknown", possible, rd_bounds

    if bf16_status == "early_error" and w3_status == "early_error":
        category, rd = "both", 0
    elif bf16_status == "early_error":
        category, rd = "B-only", -1
    elif w3_status == "early_error":
        category, rd = "W-only", 1
    else:
        category, rd = "neither", 0
    return category, [category], (rd, rd)


def percentage(count, denominator):
    return round(100.0 * count / denominator, 3)


def vector_labels_for_window(window):
    labels = []
    for model in MODELS:
        labels.extend(
            [
                f"{window}/{model}/early_error/lower",
                f"{window}/{model}/early_error/upper",
            ]
        )
    for category in PAIR_CATEGORIES:
        labels.extend(
            [
                f"{window}/category/{category}/lower",
                f"{window}/category/{category}/upper",
            ]
        )
    labels.extend([f"{window}/paired_rd/lower", f"{window}/paired_rd/upper"])
    return labels


def build_bootstrap_vectors(problems, records):
    labels = [label for window in WINDOWS for label in vector_labels_for_window(window)]
    vectors = []
    for problem_id in problems:
        values = []
        for window in WINDOWS:
            model_lower = {model: 0 for model in MODELS}
            model_upper = {model: 0 for model in MODELS}
            category_lower = {category: 0 for category in PAIR_CATEGORIES}
            category_upper = {category: 0 for category in PAIR_CATEGORIES}
            rd_lower = 0
            rd_upper = 0
            for seed in SEEDS:
                statuses = {
                    model: classify_window(records[problem_id, seed, model], window)
                    for model in MODELS
                }
                for model in MODELS:
                    lower, upper = indicator_bounds(statuses[model])
                    model_lower[model] += lower
                    model_upper[model] += upper
                category, possible, rd_bounds = classify_pair(
                    statuses[MODELS[0]], statuses[MODELS[1]]
                )
                if category != "unknown":
                    category_lower[category] += 1
                for possible_category in possible:
                    category_upper[possible_category] += 1
                rd_lower += rd_bounds[0]
                rd_upper += rd_bounds[1]
            for model in MODELS:
                values.extend([model_lower[model], model_upper[model]])
            for category in PAIR_CATEGORIES:
                values.extend([category_lower[category], category_upper[category]])
            values.extend([rd_lower, rd_upper])
        vectors.append(tuple(values))
    return labels, vectors


def quantile(sorted_values, probability):
    position = (len(sorted_values) - 1) * probability
    lower_index = math.floor(position)
    upper_index = math.ceil(position)
    if lower_index == upper_index:
        return sorted_values[lower_index]
    fraction = position - lower_index
    return sorted_values[lower_index] * (1 - fraction) + sorted_values[upper_index] * fraction


def bootstrap_intervals(labels, vectors, draws=None, seed=BOOTSTRAP_SEED):
    if draws is None:
        draws = BOOTSTRAP_DRAWS
    draws = require_integer(draws, "bootstrap draws", minimum=1)
    if not vectors:
        raise ValueError("bootstrap requires at least one problem")
    samples = [array("h") for _ in labels]
    generator = random.Random(seed)
    problem_indices = range(len(vectors))
    for _ in range(draws):
        selected = [vectors[index] for index in generator.choices(problem_indices, k=len(vectors))]
        for sample, total in zip(samples, map(sum, zip(*selected))):
            sample.append(total)

    denominator = len(SEEDS) * len(vectors)
    intervals = {}
    for label, sample in zip(labels, samples):
        ordered = sorted(sample)
        lower = quantile(ordered, 0.025)
        upper = quantile(ordered, 0.975)
        intervals[label] = [percentage(lower, denominator), percentage(upper, denominator)]
    return intervals


def summarize_model_records(records, window, intervals=None):
    counts = Counter(classify_window(record, window) for record in records)
    denominator = len(records)
    confirmed = counts["early_error"]
    upper = confirmed + counts["uncertain"]
    corrected = sum(
        classify_window(record, window) == "early_error" and record["recovery"] == "corrected"
        for record in records
    )
    truncated = sum(
        record["finish_reason"] == "length"
        and record["n_tokens"] <= window_limit(record, window)
        for record in records
    )
    early_error = {
        "confirmed_count": confirmed,
        "upper_bound_count": upper,
        "lower_pp": percentage(confirmed, denominator),
        "upper_pp": percentage(upper, denominator),
    }
    if intervals is not None:
        model = records[0]["model"]
        early_error["CI95_conservative_bounds_pp"] = [
            intervals[f"{window}/{model}/early_error/lower"][0],
            intervals[f"{window}/{model}/early_error/upper"][1],
        ]
    return {
        "status_counts": {status: counts[status] for status in STATUSES},
        "status_proportions_pp": {
            status: percentage(counts[status], denominator) for status in STATUSES
        },
        "early_error": early_error,
        "later_corrected_errors": {
            "count": corrected,
            "percent_of_all_trajectories_pp": percentage(corrected, denominator),
            "percent_of_confirmed_early_errors_pp": (
                percentage(corrected, confirmed) if confirmed else None
            ),
        },
        "truncated_observed": {
            "count": truncated,
            "percent_of_all_trajectories_pp": percentage(truncated, denominator),
        },
    }


def summarize_pair_records(pairs, window, intervals=None):
    category_counts = Counter({category: 0 for category in ALL_PAIR_CATEGORIES})
    possible_counts = Counter({category: 0 for category in PAIR_CATEGORIES})
    rd_lower = 0
    rd_upper = 0
    for bf16_record, w3_record in pairs:
        category, possible, rd_bounds = classify_pair(
            classify_window(bf16_record, window), classify_window(w3_record, window)
        )
        category_counts[category] += 1
        for possible_category in possible:
            possible_counts[possible_category] += 1
        rd_lower += rd_bounds[0]
        rd_upper += rd_bounds[1]

    denominator = len(pairs)
    category_bounds = {}
    for category in PAIR_CATEGORIES:
        category_bounds[category] = {
            "confirmed_count": category_counts[category],
            "upper_bound_count": possible_counts[category],
            "lower_pp": percentage(category_counts[category], denominator),
            "upper_pp": percentage(possible_counts[category], denominator),
        }
        if intervals is not None:
            category_bounds[category]["CI95_conservative_bounds_pp"] = [
                intervals[f"{window}/category/{category}/lower"][0],
                intervals[f"{window}/category/{category}/upper"][1],
            ]
    paired_rd = {
        "definition": "W3 early-error indicator minus BF16 early-error indicator",
        "worst_pp": percentage(rd_lower, denominator),
        "best_pp": percentage(rd_upper, denominator),
    }
    if intervals is not None:
        paired_rd["CI95_conservative_bounds_pp"] = [
            intervals[f"{window}/paired_rd/lower"][0],
            intervals[f"{window}/paired_rd/upper"][1],
        ]
    return {
        "category_counts": {category: category_counts[category] for category in ALL_PAIR_CATEGORIES},
        "category_proportions_pp": {
            category: percentage(category_counts[category], denominator)
            for category in ALL_PAIR_CATEGORIES
        },
        "category_full_denominator_bounds": category_bounds,
        "unknown": {
            "count": category_counts["unknown"],
            "percent_pp": percentage(category_counts["unknown"], denominator),
        },
        "paired_rd": paired_rd,
    }


def summarize_window(problems, records, window, intervals):
    models = {}
    for model in MODELS:
        all_records = [records[problem_id, seed, model] for problem_id in problems for seed in SEEDS]
        models[model] = summarize_model_records(all_records, window, intervals)
        models[model]["per_seed"] = {
            str(seed): summarize_model_records(
                [records[problem_id, seed, model] for problem_id in problems], window
            )
            for seed in SEEDS
        }
    pairs = [
        (records[problem_id, seed, MODELS[0]], records[problem_id, seed, MODELS[1]])
        for problem_id in problems
        for seed in SEEDS
    ]
    paired = summarize_pair_records(pairs, window, intervals)
    paired["per_seed"] = {
        str(seed): summarize_pair_records(
            [
                (records[problem_id, seed, MODELS[0]], records[problem_id, seed, MODELS[1]])
                for problem_id in problems
            ],
            window,
        )
        for seed in SEEDS
    }
    return {"models": models, "paired": paired}


def observation_counts(problems, records):
    result = {}
    for model in MODELS:
        model_records = [records[problem_id, seed, model] for problem_id in problems for seed in SEEDS]
        finish_reasons = Counter(record["finish_reason"] for record in model_records)
        statuses = Counter(record["status"] for record in model_records)
        recoveries = Counter(record["recovery"] for record in model_records)
        result[model] = {
            "trajectories": len(model_records),
            "finish_reason_counts": dict(sorted(finish_reasons.items())),
            "truncated_total": finish_reasons["length"],
            "annotated_status_counts": {
                status: statuses[status] for status in ("error", "none", "uncertain")
            },
            "recovery_counts": {
                recovery: recoveries[recovery]
                for recovery in ("corrected", "unresolved", "uncertain", "na")
            },
            "errors_later_corrected_total": sum(
                record["status"] == "error" and record["recovery"] == "corrected"
                for record in model_records
            ),
        }
    return result


def summarize_records(problems, records, key_path=None, labels_path=None, draws=None):
    labels, vectors = build_bootstrap_vectors(problems, records)
    intervals = bootstrap_intervals(labels, vectors, draws=draws)
    actual_draws = BOOTSTRAP_DRAWS if draws is None else draws
    return {
        "schema_version": 1,
        "inputs": {"key": str(key_path) if key_path is not None else None,
                   "labels": str(labels_path) if labels_path is not None else None},
        "validation": {
            "key_rows": EXPECTED_TRAJECTORIES,
            "label_rows": EXPECTED_TRAJECTORIES,
            "problems": len(problems),
            "models": list(MODELS),
            "seeds": list(SEEDS),
            "trajectories_per_model": len(problems) * len(SEEDS),
            "complete_grid": True,
            "duplicate_records": 0,
            "missing_records": 0,
        },
        "definitions": {
            "window_roles": {"2048": "sensitivity", "4096": "main", "8192": "sensitivity",
                             "full": "sensitivity"},
            "early_error": "A confirmed error_token is at or before the observed window limit.",
            "uncertain": "No confirmed error is in the window and uncertain_token is within it.",
            "none_within_window": "Neither a confirmed error nor an unresolved start is in the window.",
            "error_precedence": "A confirmed error in the window takes precedence over uncertainty.",
            "full_denominator": "All 512 trajectories per model or all 512 same-seed model pairs.",
            "uncertainty_bounds": "Each uncertain trajectory may be an early error or not; pair bounds use the most adverse and most favorable feasible assignments.",
            "paired_rd": "W3 minus BF16 in percentage points; B-only contributes -1, W-only +1, both and neither 0 per seed pair.",
            "bootstrap": "Problems are resampled with replacement; the two seeds are summed within each sampled problem and divided by two. The interval envelope uses the 2.5th percentile of lower bounds and the 97.5th percentile of upper bounds.",
            "later_corrected": "Counts labels with recovery=corrected whose error_token is in the window; the correction time itself is not supplied.",
            "truncated_observed": "finish_reason=length and n_tokens at or before the window limit.",
        },
        "bootstrap": {
            "draws": actual_draws,
            "seed": BOOTSTRAP_SEED,
            "cluster_unit": "problem",
            "seeds_averaged_within_problem": True,
            "interval": "95% conservative percentile envelope",
        },
        "observation_counts": observation_counts(problems, records),
        "windows": {
            str(window): summarize_window(problems, records, window, intervals)
            for window in WINDOWS
        },
    }


def trajectory_window_output(record, window):
    return {
        "status": classify_window(record, window),
        "error_token": record["error_token"],
        "uncertain_token": record["uncertain_token"],
        "recovery": record["recovery"],
        "later_corrected_error": (
            classify_window(record, window) == "early_error"
            and record["recovery"] == "corrected"
        ),
        "truncated_observed": (
            record["finish_reason"] == "length"
            and record["n_tokens"] <= window_limit(record, window)
        ),
    }


def build_problem_rows(problems, records):
    rows = []
    for problem_id in problems:
        seed_pairs = []
        for seed in SEEDS:
            bf16_record = records[problem_id, seed, MODELS[0]]
            w3_record = records[problem_id, seed, MODELS[1]]
            pair_output = {"seed": seed}
            for model, record in zip(MODELS, (bf16_record, w3_record)):
                pair_output[model] = {
                    "blind_id": record["blind_id"],
                    "annotated_status": record["status"],
                    "n_tokens": record["n_tokens"],
                    "finish_reason": record["finish_reason"],
                    "windows": {
                        str(window): trajectory_window_output(record, window)
                        for window in WINDOWS
                    },
                }
            paired_windows = {}
            for window in WINDOWS:
                category, possible, rd_bounds = classify_pair(
                    classify_window(bf16_record, window), classify_window(w3_record, window)
                )
                paired_windows[str(window)] = {
                    "category": category,
                    "possible_categories": possible,
                    "W3_minus_BF16_early_error_indicator": (
                        rd_bounds[0] if rd_bounds[0] == rd_bounds[1] else None
                    ),
                    "W3_minus_BF16_early_error_indicator_bounds": list(rd_bounds),
                }
            pair_output["paired"] = paired_windows
            seed_pairs.append(pair_output)
        rows.append({"problem_id": problem_id, "seed_pairs": seed_pairs})
    return rows


def write_outputs(out_directory, summary, problem_rows):
    out_directory.mkdir(parents=True, exist_ok=False)
    summary_path = out_directory / "summary.json"
    rows_path = out_directory / "per_problem_seeds.jsonl"
    with summary_path.open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    with rows_path.open("x", encoding="utf-8") as handle:
        for row in problem_rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    return summary_path, rows_path


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key", type=Path, required=True, help="JSONL blinded trajectory key")
    parser.add_argument("--labels", type=Path, required=True, help="JSONL first-error labels")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.out.exists():
        raise ValueError(f"output directory must be new: {args.out}")
    problems, records = load_inputs(args.key, args.labels)
    summary = summarize_records(problems, records, args.key, args.labels)
    problem_rows = build_problem_rows(problems, records)
    summary_path, rows_path = write_outputs(args.out, summary, problem_rows)
    print(json.dumps({"summary": str(summary_path), "per_problem_seeds": str(rows_path)}))


if __name__ == "__main__":
    main()
