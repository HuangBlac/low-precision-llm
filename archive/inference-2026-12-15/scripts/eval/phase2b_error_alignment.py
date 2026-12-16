#!/usr/bin/env python3
"""Align Phase 2B first-step errors with static pivot-margin recovery."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUN_DIR = ROOT / "results/2026-12-11-v03-phase2b-minloop/full"
DEFAULT_OUTPUT = ROOT / "results/2026-12-11-v03-phase2b-diagnostics/alignment.json"
SEEDS = (174438191, 135725581)
ARMS = ("signed", "random_174438191")
STATUSES = ("C", "E", "N")
POSITION = "pivot"
FORWARD = "w3_to_bf16"
REVERSE = "bf16_to_w3"


def read_jsonl(path):
    path = Path(path)
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from error
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            rows.append(row)
    return rows


def file_sha256(path):
    digest = sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require_finite_margin(value, context):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{context}: margin must be numeric")
    margin = float(value)
    if not math.isfinite(margin):
        raise ValueError(f"{context}: margin must be finite")
    return margin


def load_grades(path):
    grades = {}
    for line_number, row in enumerate(read_jsonl(path), 1):
        try:
            problem_id = row["problem_id"]
            seed = row["seed"]
            arm = row["arm"]
            status = row["status"]
        except KeyError as error:
            raise ValueError(f"{path}: grade missing field {error.args[0]}") from error
        if not isinstance(problem_id, str) or not problem_id:
            raise ValueError(f"{path}: invalid problem_id at row {line_number}")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed not in SEEDS:
            raise ValueError(f"{path}: unexpected seed at row {line_number}: {seed!r}")
        if arm not in ARMS:
            raise ValueError(f"{path}: unexpected arm at row {line_number}: {arm!r}")
        if status not in STATUSES:
            raise ValueError(f"{path}: invalid status at row {line_number}: {status!r}")
        key = problem_id, seed, arm
        if key in grades:
            raise ValueError(f"Duplicate grade: {problem_id}/{seed}/{arm}")
        grades[key] = status

    questions_by_arm = {
        arm: {problem_id for problem_id, _, row_arm in grades if row_arm == arm}
        for arm in ARMS
    }
    if questions_by_arm[ARMS[0]] != questions_by_arm[ARMS[1]]:
        raise ValueError("Grade arms do not cover the same questions")
    questions = questions_by_arm[ARMS[0]]
    if not questions:
        raise ValueError("No graded questions")
    expected = {
        (problem_id, seed, arm)
        for problem_id in questions
        for seed in SEEDS
        for arm in ARMS
    }
    if set(grades) != expected:
        missing = sorted(expected - set(grades))
        extra = sorted(set(grades) - expected)
        raise ValueError(f"Grade coverage mismatch: missing={missing}, extra={extra}")
    return grades, questions


def load_static(path, questions):
    margins = {}
    seen = set()
    for line_number, row in enumerate(read_jsonl(path), 1):
        try:
            key = (
                row["problem_id"],
                row["position_type"],
                row["direction"],
                row["group"],
            )
        except KeyError as error:
            raise ValueError(f"{path}: static row missing field {error.args[0]}") from error
        if key in seen:
            raise ValueError(f"Duplicate static row: {key}")
        seen.add(key)
        problem_id, position, direction, group = key
        if position != POSITION or direction not in (FORWARD, REVERSE):
            continue
        if group not in ("baseline", *ARMS):
            continue
        if not isinstance(problem_id, str) or problem_id not in questions:
            raise ValueError(f"{path}: unexpected static question at row {line_number}")
        margins[key] = require_finite_margin(
            row.get("margin"), f"{path}:{line_number}"
        )

    expected = {
        (problem_id, POSITION, FORWARD, "baseline")
        for problem_id in questions
    } | {
        (problem_id, POSITION, REVERSE, "baseline")
        for problem_id in questions
    } | {
        (problem_id, POSITION, FORWARD, arm)
        for problem_id in questions
        for arm in ARMS
    }
    missing = sorted(expected - set(margins))
    if missing:
        raise ValueError(f"Static coverage mismatch: missing={missing}")
    return margins


def mean(values):
    return sum(values) / len(values) if values else None


def summarize_questions(records, grade_statuses):
    actual_deltas = [record["actual_delta"] for record in records]
    margins_over_bf16 = [record["margin_over_bf16"] for record in records]
    positive = sum(value > 0 for value in actual_deltas)
    zero = sum(value == 0 for value in actual_deltas)
    crossed = sum(value > 0 for value in margins_over_bf16)
    equal_bf16 = sum(value == 0 for value in margins_over_bf16)
    question_grade_rows = sum(len(record["seed_statuses"]) for record in records)
    grade_rows = sum(
        record["status_counts"][status]
        for record in records
        for status in grade_statuses
    )
    return {
        "grade_rows": grade_rows,
        "questions": len(records),
        "question_grade_rows": question_grade_rows,
        "deduplicated_away_grade_rows": grade_rows - len(records),
        "status_counts": {
            status: (
                sum(record["status_counts"][status] for record in records)
                if status in grade_statuses
                else 0
            )
            for status in STATUSES
        },
        "question_status_counts": {
            status: sum(record["status_counts"][status] for record in records)
            for status in STATUSES
        },
        "question_error_seed_count_distribution": {
            str(count): sum(record["error_seed_count"] == count for record in records)
            for count in range(len(SEEDS) + 1)
            if any(record["error_seed_count"] == count for record in records)
        },
        "correct_only_questions": sum(record["all_correct"] for record in records),
        "questions_with_not_evaluable": sum(
            record["has_not_evaluable"] for record in records
        ),
        "actual_delta_positive_count": positive,
        "actual_delta_positive_fraction": positive / len(records) if records else None,
        "actual_delta_zero_count": zero,
        "actual_delta_negative_count": len(records) - positive - zero,
        "recovery_over_bf16_count": crossed,
        "recovery_over_bf16_fraction": crossed / len(records) if records else None,
        "margin_over_bf16_zero_count": equal_bf16,
        "margin_over_bf16_negative_count": len(records) - crossed - equal_bf16,
        "mean_actual_delta": mean(actual_deltas),
        "mean_margin_over_bf16": mean(margins_over_bf16),
    }


def build_alignment(run_dir):
    run_dir = Path(run_dir)
    static_path = run_dir / "static.jsonl"
    grades_path = run_dir / "grades.jsonl"
    grades, questions = load_grades(grades_path)
    margins = load_static(static_path, questions)

    arms = {}
    for arm in ARMS:
        records = []
        for problem_id in sorted(questions):
            statuses = {str(seed): grades[problem_id, seed, arm] for seed in SEEDS}
            status_counts = Counter(statuses.values())
            error_seed_count = status_counts["E"]
            w3_baseline = margins[problem_id, POSITION, FORWARD, "baseline"]
            bf16_baseline = margins[problem_id, POSITION, REVERSE, "baseline"]
            patched_margin = margins[problem_id, POSITION, FORWARD, arm]
            actual_delta = patched_margin - w3_baseline
            margin_over_bf16 = patched_margin - bf16_baseline
            records.append(
                {
                    "problem_id": problem_id,
                    "behavior_group": "first_error" if error_seed_count else "not_error",
                    "seed_statuses": statuses,
                    "status_counts": {
                        status: status_counts[status] for status in STATUSES
                    },
                    "error_seed_count": error_seed_count,
                    "all_correct": status_counts["C"] == len(SEEDS),
                    "has_not_evaluable": status_counts["N"] > 0,
                    "w3_baseline_margin": w3_baseline,
                    "bf16_baseline_margin": bf16_baseline,
                    "patched_margin": patched_margin,
                    "actual_delta": actual_delta,
                    "margin_over_bf16": margin_over_bf16,
                    "actual_delta_positive": actual_delta > 0,
                    "recovery_over_bf16": margin_over_bf16 > 0,
                }
            )

        first_error = [
            record for record in records if record["behavior_group"] == "first_error"
        ]
        not_error = [
            record for record in records if record["behavior_group"] == "not_error"
        ]
        correct_only = [record for record in records if record["all_correct"]]
        arms[arm] = {
            "static_group": arm,
            "questions": len(records),
            "seeds": list(SEEDS),
            "groups": {
                "first_error": summarize_questions(first_error, ("E",)),
                "not_error": summarize_questions(not_error, ("C", "N")),
                "correct_only": summarize_questions(correct_only, ("C",)),
            },
            "per_question": records,
        }

    return {
        "schema": 1,
        "diagnostic": "phase2b_error_alignment",
        "primary_arm": "signed",
        "inputs": {
            "run_dir": str(run_dir.resolve()),
            "static_jsonl": {
                "path": str(static_path.resolve()),
                "sha256": file_sha256(static_path),
                "rows": len(read_jsonl(static_path)),
            },
            "grades_jsonl": {
                "path": str(grades_path.resolve()),
                "sha256": file_sha256(grades_path),
                "rows": len(read_jsonl(grades_path)),
            },
        },
        "definitions": {
            "statistical_unit": "problem_id; each question is counted once per arm",
            "first_error": "At least one of the two seed grades has status E.",
            "not_error": "Neither seed has status E; C and N are included, with a separate all-C summary.",
            "correct_only": "Both seed grades have status C; sensitivity summary excluding N.",
            "grade_rows": "Behavior rows defining each group: E for first_error, C/N for not_error, and C for correct_only.",
            "question_grade_rows": "All seed-grade rows attached to the questions in each group.",
            "static_position": POSITION,
            "margin": "Correct-candidate mean_logp minus wrong-candidate mean_logp; positive favors the correct candidate.",
            "actual_delta": "Patched forward margin minus unpatched W3 forward baseline margin; positive means static improvement.",
            "margin_over_bf16": "Patched forward margin minus the unpatched BF16 reverse baseline margin; strictly positive means recovery crosses BF16.",
            "seed_handling": "Static margins are not seed-specific; the two behavioral seed grades are joined to one question-level static record.",
        },
        "limitations": [
            "Descriptive counts only; no confidence intervals or significance tests are computed.",
            "The BF16 comparator is the static BF16 baseline, not a seed-specific behavioral baseline.",
            "N is neither an error nor proof of correctness; the not_error group includes N and correct_only is reported separately.",
            "Static margin recovery and first-step behavioral errors are aligned by question, not by individual decoded token.",
        ],
        "arms": arms,
    }


def write_alignment(path, payload):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(serialized, encoding="utf-8")
    temporary.replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    payload = build_alignment(args.run_dir)
    write_alignment(args.output, payload)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "primary_arm": payload["primary_arm"],
                "groups": payload["arms"][payload["primary_arm"]]["groups"],
            },
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
