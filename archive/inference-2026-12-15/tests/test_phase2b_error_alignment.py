"""CPU-only tests for Phase 2B static/behavior error alignment."""

import json
from pathlib import Path
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.eval import phase2b_error_alignment as alignment


def write_jsonl(path, rows):
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def make_fixture(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    signed_statuses = {
        "q0": ("E", "E"),
        "q1": ("E", "C"),
        "q2": ("C", "C"),
        "q3": ("N", "C"),
    }
    signed_margins = {"q0": 0.5, "q1": 1.0, "q2": 1.5, "q3": 0.0}
    random_margins = {"q0": 0.25, "q1": 0.75, "q2": 1.25, "q3": -0.25}
    grades = []
    static = []
    for problem_id in signed_statuses:
        for seed, status in zip(alignment.SEEDS, signed_statuses[problem_id]):
            grades.append(
                {
                    "problem_id": problem_id,
                    "seed": seed,
                    "arm": "signed",
                    "status": status,
                }
            )
        for seed in alignment.SEEDS:
            grades.append(
                {
                    "problem_id": problem_id,
                    "seed": seed,
                    "arm": "random_174438191",
                    "status": "C",
                }
            )
        static.extend(
            [
                {
                    "problem_id": problem_id,
                    "position_type": alignment.POSITION,
                    "direction": alignment.FORWARD,
                    "group": "baseline",
                    "margin": 0.0,
                },
                {
                    "problem_id": problem_id,
                    "position_type": alignment.POSITION,
                    "direction": alignment.REVERSE,
                    "group": "baseline",
                    "margin": 1.0,
                },
                {
                    "problem_id": problem_id,
                    "position_type": alignment.POSITION,
                    "direction": alignment.FORWARD,
                    "group": "signed",
                    "margin": signed_margins[problem_id],
                },
                {
                    "problem_id": problem_id,
                    "position_type": alignment.POSITION,
                    "direction": alignment.FORWARD,
                    "group": "random_174438191",
                    "margin": random_margins[problem_id],
                },
            ]
        )
    write_jsonl(directory / "grades.jsonl", grades)
    write_jsonl(directory / "static.jsonl", static)
    return directory


class ErrorAlignmentTest(unittest.TestCase):
    def test_question_deduplication_controls_and_strict_thresholds(self):
        with tempfile.TemporaryDirectory(dir="/private/tmp") as directory:
            payload = alignment.build_alignment(make_fixture(directory))
            signed = payload["arms"]["signed"]
            groups = signed["groups"]
            first_error = groups["first_error"]
            not_error = groups["not_error"]
            correct_only = groups["correct_only"]

            self.assertEqual(first_error["grade_rows"], 3)
            self.assertEqual(first_error["question_grade_rows"], 4)
            self.assertEqual(first_error["questions"], 2)
            self.assertEqual(first_error["deduplicated_away_grade_rows"], 1)
            self.assertEqual(first_error["status_counts"], {"C": 0, "E": 3, "N": 0})
            self.assertEqual(
                first_error["question_status_counts"], {"C": 1, "E": 3, "N": 0}
            )
            self.assertEqual(
                first_error["question_error_seed_count_distribution"],
                {"1": 1, "2": 1},
            )
            self.assertEqual(first_error["actual_delta_positive_count"], 2)
            self.assertEqual(first_error["actual_delta_zero_count"], 0)
            self.assertEqual(first_error["actual_delta_negative_count"], 0)
            self.assertEqual(first_error["recovery_over_bf16_count"], 0)
            self.assertEqual(first_error["margin_over_bf16_zero_count"], 1)
            self.assertEqual(first_error["margin_over_bf16_negative_count"], 1)

            self.assertEqual(not_error["grade_rows"], 4)
            self.assertEqual(not_error["question_grade_rows"], 4)
            self.assertEqual(not_error["questions"], 2)
            self.assertEqual(not_error["actual_delta_positive_count"], 1)
            self.assertEqual(not_error["actual_delta_zero_count"], 1)
            self.assertEqual(not_error["recovery_over_bf16_count"], 1)
            self.assertEqual(not_error["correct_only_questions"], 1)
            self.assertEqual(not_error["questions_with_not_evaluable"], 1)
            self.assertEqual(correct_only["questions"], 1)
            self.assertEqual(correct_only["grade_rows"], 2)
            self.assertEqual(correct_only["actual_delta_positive_count"], 1)

            random_groups = payload["arms"]["random_174438191"]["groups"]
            self.assertEqual(random_groups["first_error"]["questions"], 0)
            self.assertIsNone(random_groups["first_error"]["mean_actual_delta"])
            self.assertIsNone(
                random_groups["first_error"]["actual_delta_positive_fraction"]
            )

    def test_per_question_join_keeps_both_seeds_and_one_static_record(self):
        with tempfile.TemporaryDirectory(dir="/private/tmp") as directory:
            payload = alignment.build_alignment(make_fixture(directory))
            records = {
                record["problem_id"]: record
                for record in payload["arms"]["signed"]["per_question"]
            }
            self.assertEqual(len(records), 4)
            self.assertEqual(
                records["q0"]["seed_statuses"],
                {str(seed): "E" for seed in alignment.SEEDS},
            )
            self.assertEqual(records["q0"]["error_seed_count"], 2)
            self.assertEqual(records["q1"]["behavior_group"], "first_error")
            self.assertEqual(records["q3"]["behavior_group"], "not_error")
            self.assertFalse(records["q3"]["all_correct"])
            self.assertTrue(records["q3"]["has_not_evaluable"])
            self.assertEqual(records["q2"]["actual_delta"], 1.5)
            self.assertEqual(records["q2"]["margin_over_bf16"], 0.5)

    def test_rejects_duplicate_or_incomplete_grades(self):
        with tempfile.TemporaryDirectory(dir="/private/tmp") as directory:
            run_dir = make_fixture(directory)
            path = run_dir / "grades.jsonl"
            rows = alignment.read_jsonl(path)
            write_jsonl(path, rows + [rows[0]])
            with self.assertRaisesRegex(ValueError, "Duplicate grade"):
                alignment.build_alignment(run_dir)

            write_jsonl(path, rows[1:])
            with self.assertRaisesRegex(ValueError, "Grade coverage mismatch"):
                alignment.build_alignment(run_dir)

    def test_rejects_duplicate_missing_and_nonfinite_static_rows(self):
        with tempfile.TemporaryDirectory(dir="/private/tmp") as directory:
            run_dir = make_fixture(directory)
            path = run_dir / "static.jsonl"
            rows = alignment.read_jsonl(path)
            write_jsonl(path, rows + [rows[0]])
            with self.assertRaisesRegex(ValueError, "Duplicate static row"):
                alignment.build_alignment(run_dir)

            write_jsonl(path, rows[1:])
            with self.assertRaisesRegex(ValueError, "Static coverage mismatch"):
                alignment.build_alignment(run_dir)

            invalid = [dict(row) for row in rows]
            invalid[2]["margin"] = float("nan")
            write_jsonl(path, invalid)
            with self.assertRaisesRegex(ValueError, "margin must be finite"):
                alignment.build_alignment(run_dir)

    def test_output_is_refused_if_it_already_exists(self):
        with tempfile.TemporaryDirectory(dir="/private/tmp") as directory:
            run_dir = make_fixture(directory)
            payload = alignment.build_alignment(run_dir)
            output = Path(directory) / "diagnostics" / "alignment.json"
            alignment.write_alignment(output, payload)
            original = output.read_bytes()
            with self.assertRaises(FileExistsError):
                alignment.write_alignment(output, {"replacement": True})
            self.assertEqual(output.read_bytes(), original)
            self.assertEqual(json.loads(original)["diagnostic"], "phase2b_error_alignment")


if __name__ == "__main__":
    unittest.main()
