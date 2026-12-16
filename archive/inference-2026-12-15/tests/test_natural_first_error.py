"""CPU-only tests for blinded natural first-error summaries."""

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.eval import summarize_natural_first_error as natural


def write_jsonl(path, rows):
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )


def blind_id(problem_id, model, seed):
    return f"{problem_id}:{model}:{seed}"


def make_fixture(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    key_rows = []
    label_rows = []
    for problem_index in range(natural.EXPECTED_PROBLEMS):
        problem_id = f"problem-{problem_index:03d}"
        for model in natural.MODELS:
            for seed in natural.SEEDS:
                record_id = blind_id(problem_id, model, seed)
                key_rows.append(
                    {
                        "blind_id": record_id,
                        "problem_id": problem_id,
                        "model": model,
                        "seed": seed,
                        "n_tokens": 9000,
                        "finish_reason": "stop",
                    }
                )
                label_rows.append(
                    {
                        "blind_id": record_id,
                        "status": "none",
                        "error_token": None,
                        "recovery": "na",
                        "uncertain_token": None,
                    }
                )

    keys = {row["blind_id"]: row for row in key_rows}
    labels = {row["blind_id"]: row for row in label_rows}

    def set_label(problem_id, model, status, error_token=None, recovery="na", uncertain_token=None):
        for seed in natural.SEEDS:
            record_id = blind_id(problem_id, model, seed)
            labels[record_id].update(
                status=status,
                error_token=error_token,
                recovery=recovery,
                uncertain_token=uncertain_token,
            )

    set_label("problem-000", "bf16", "error", 2048, "corrected", 4096)
    set_label("problem-001", "bf16", "uncertain", uncertain_token=2049)
    set_label("problem-001", "w3a16_gptq_cot", "uncertain", uncertain_token=4096)
    set_label("problem-002", "bf16", "error", 4096, "unresolved", 2048)
    set_label("problem-002", "w3a16_gptq_cot", "error", 8192, "unresolved")
    set_label("problem-003", "w3a16_gptq_cot", "error", 8192, "corrected")
    set_label("problem-004", "bf16", "error", 9000, "unresolved")
    set_label("problem-004", "w3a16_gptq_cot", "uncertain", uncertain_token=9000)

    for seed in natural.SEEDS:
        keys[blind_id("problem-003", "w3a16_gptq_cot", seed)].update(
            n_tokens=8192, finish_reason="length"
        )
        for model in natural.MODELS:
            keys[blind_id("problem-004", model, seed)].update(
                n_tokens=9000, finish_reason="length"
            )

    key_path = directory / "key.jsonl"
    labels_path = directory / "labels.jsonl"
    write_jsonl(key_path, key_rows)
    write_jsonl(labels_path, label_rows)
    return key_path, labels_path, key_rows, label_rows


class ValidationTest(unittest.TestCase):
    def test_complete_grid_and_label_coverage(self):
        with tempfile.TemporaryDirectory(dir="/private/tmp") as temporary:
            key_path, labels_path, _, _ = make_fixture(temporary)
            problems, records = natural.load_inputs(key_path, labels_path)
            self.assertEqual(len(problems), 256)
            self.assertEqual(len(records), 1024)
            self.assertEqual(natural.MODELS, ("bf16", "w3a16_gptq_cot"))
            self.assertEqual(natural.SEEDS, (174438191, 135725581))

    def test_rejects_duplicate_missing_and_invalid_key_rows(self):
        with tempfile.TemporaryDirectory(dir="/private/tmp") as temporary:
            _, _, key_rows, _ = make_fixture(temporary)
            duplicate = [dict(row) for row in key_rows]
            duplicate[-1] = dict(duplicate[0])
            with self.assertRaisesRegex(ValueError, "duplicate blind_id"):
                natural.validate_key(duplicate)
            with self.assertRaisesRegex(ValueError, "exactly 1024"):
                natural.validate_key(key_rows[:-1])
            wrong_model = [dict(row) for row in key_rows]
            wrong_model[0]["model"] = "unknown-model"
            with self.assertRaisesRegex(ValueError, "unsupported model"):
                natural.validate_key(wrong_model)
            wrong_seed = [dict(row) for row in key_rows]
            wrong_seed[0]["seed"] = 1
            with self.assertRaisesRegex(ValueError, "unsupported seed"):
                natural.validate_key(wrong_seed)

    def test_rejects_duplicate_missing_extra_and_invalid_labels(self):
        with tempfile.TemporaryDirectory(dir="/private/tmp") as temporary:
            _, _, key_rows, label_rows = make_fixture(temporary)
            _, key_by_blind_id, _ = natural.validate_key(key_rows)
            duplicate = [dict(row) for row in label_rows]
            duplicate[-1] = dict(duplicate[0])
            with self.assertRaisesRegex(ValueError, "duplicate blind_id in labels"):
                natural.validate_labels(duplicate, key_by_blind_id)
            with self.assertRaisesRegex(ValueError, "labels are missing"):
                natural.validate_labels(label_rows[:-1], key_by_blind_id)
            extra = [dict(row) for row in label_rows]
            extra.append(
                {
                    "blind_id": "not-in-key",
                    "status": "none",
                    "error_token": None,
                    "recovery": "na",
                    "uncertain_token": None,
                }
            )
            with self.assertRaisesRegex(ValueError, "label has no key record"):
                natural.validate_labels(extra, key_by_blind_id)
            invalid = [dict(row) for row in label_rows]
            invalid[0].update(status="error", error_token=9001, recovery="unresolved")
            with self.assertRaisesRegex(ValueError, "exceeds n_tokens"):
                natural.validate_labels(invalid, key_by_blind_id)
            invalid = [dict(row) for row in label_rows]
            invalid[0].update(status="none", error_token=1, recovery="na", uncertain_token=None)
            with self.assertRaisesRegex(ValueError, "non-error status requires null error_token"):
                natural.validate_labels(invalid, key_by_blind_id)


class ClassificationTest(unittest.TestCase):
    def record(self, status, error_token=None, uncertain_token=None, n_tokens=9000):
        return {
            "status": status,
            "error_token": error_token,
            "uncertain_token": uncertain_token,
            "recovery": "na",
            "n_tokens": n_tokens,
            "finish_reason": "stop",
        }

    def test_window_boundaries_and_error_precedence(self):
        error_first = self.record("error", 2048, uncertain_token=4096)
        self.assertEqual(natural.classify_window(error_first, 2048), "early_error")
        self.assertEqual(natural.classify_window(error_first, 4096), "early_error")
        self.assertEqual(natural.classify_window(error_first, "full"), "early_error")

        later_uncertain = self.record("uncertain", uncertain_token=2049)
        self.assertEqual(natural.classify_window(later_uncertain, 2048), "none_within_window")
        self.assertEqual(natural.classify_window(later_uncertain, 4096), "uncertain")

        uncertainty_first = self.record("error", 4096, uncertain_token=2048)
        self.assertEqual(natural.classify_window(uncertainty_first, 2048), "uncertain")
        self.assertEqual(natural.classify_window(uncertainty_first, 4096), "early_error")

        short = self.record("error", 9000, n_tokens=9000)
        self.assertEqual(natural.classify_window(short, 8192), "none_within_window")
        self.assertEqual(natural.classify_window(short, "full"), "early_error")

    def test_pair_categories_and_w3_minus_bf16_bounds(self):
        cases = [
            ("early_error", "none_within_window", "B-only", ["B-only"], (-1, -1)),
            ("none_within_window", "early_error", "W-only", ["W-only"], (1, 1)),
            ("early_error", "early_error", "both", ["both"], (0, 0)),
            ("none_within_window", "none_within_window", "neither", ["neither"], (0, 0)),
            ("uncertain", "early_error", "unknown", ["W-only", "both"], (0, 1)),
            ("early_error", "uncertain", "unknown", ["B-only", "both"], (-1, 0)),
            ("uncertain", "none_within_window", "unknown", ["B-only", "neither"], (-1, 0)),
            ("none_within_window", "uncertain", "unknown", ["W-only", "neither"], (0, 1)),
            (
                "uncertain",
                "uncertain",
                "unknown",
                ["B-only", "W-only", "both", "neither"],
                (-1, 1),
            ),
        ]
        for bf16_status, w3_status, category, possible, rd_bounds in cases:
            with self.subTest(bf16=bf16_status, w3=w3_status):
                self.assertEqual(
                    natural.classify_pair(bf16_status, w3_status),
                    (category, possible, rd_bounds),
                )


class SummaryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(dir="/private/tmp")
        cls.key_path, cls.labels_path, _, _ = make_fixture(cls.temporary.name)
        cls.problems, cls.records = natural.load_inputs(cls.key_path, cls.labels_path)
        cls.summary = natural.summarize_records(
            cls.problems, cls.records, cls.key_path, cls.labels_path, draws=200
        )

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_full_denominator_status_and_model_bounds(self):
        expected = {
            "2048": {
                "bf16": (2, 508, 2, 4),
                "w3a16_gptq_cot": (0, 512, 0, 0),
            },
            "4096": {
                "bf16": (4, 506, 2, 6),
                "w3a16_gptq_cot": (0, 510, 2, 2),
            },
            "8192": {
                "bf16": (4, 506, 2, 6),
                "w3a16_gptq_cot": (4, 506, 2, 6),
            },
            "full": {
                "bf16": (6, 504, 2, 8),
                "w3a16_gptq_cot": (4, 504, 4, 8),
            },
        }
        for window, models in expected.items():
            for model, (errors, none, uncertain, upper) in models.items():
                with self.subTest(window=window, model=model):
                    metrics = self.summary["windows"][window]["models"][model]
                    self.assertEqual(
                        metrics["status_counts"],
                        {
                            "early_error": errors,
                            "none_within_window": none,
                            "uncertain": uncertain,
                        },
                    )
                    self.assertEqual(metrics["early_error"]["confirmed_count"], errors)
                    self.assertEqual(metrics["early_error"]["upper_bound_count"], upper)
                    self.assertEqual(
                        sum(metrics["status_counts"].values()),
                        512,
                    )

    def test_pair_categories_bounds_and_rd_worst_best(self):
        expected = {
            "2048": (
                {"B-only": 2, "W-only": 0, "both": 0, "neither": 508, "unknown": 2},
                -0.781,
                -0.391,
            ),
            "4096": (
                {"B-only": 4, "W-only": 0, "both": 0, "neither": 506, "unknown": 2},
                -1.172,
                -0.391,
            ),
            "8192": (
                {"B-only": 2, "W-only": 2, "both": 2, "neither": 504, "unknown": 2},
                -0.391,
                0.391,
            ),
            "full": (
                {"B-only": 2, "W-only": 2, "both": 2, "neither": 502, "unknown": 4},
                -0.781,
                0.391,
            ),
        }
        for window, (counts, worst, best) in expected.items():
            with self.subTest(window=window):
                paired = self.summary["windows"][window]["paired"]
                self.assertEqual(paired["category_counts"], counts)
                self.assertEqual(sum(paired["category_counts"].values()), 512)
                self.assertEqual(paired["paired_rd"]["worst_pp"], worst)
                self.assertEqual(paired["paired_rd"]["best_pp"], best)
                for category in natural.PAIR_CATEGORIES:
                    bounds = paired["category_full_denominator_bounds"][category]
                    self.assertLessEqual(bounds["lower_pp"], bounds["upper_pp"])
                    self.assertEqual(len(bounds["CI95_conservative_bounds_pp"]), 2)

    def test_category_upper_bounds_use_feasible_unknown_assignments(self):
        paired = self.summary["windows"]["2048"]["paired"]
        bounds = paired["category_full_denominator_bounds"]
        self.assertEqual(bounds["B-only"]["lower_pp"], 0.391)
        self.assertEqual(bounds["B-only"]["upper_pp"], 0.781)
        self.assertEqual(bounds["neither"]["lower_pp"], 99.219)
        self.assertEqual(bounds["neither"]["upper_pp"], 99.609)
        self.assertEqual(bounds["W-only"]["upper_pp"], 0.0)
        self.assertEqual(bounds["both"]["upper_pp"], 0.0)

    def test_corrected_truncated_and_per_seed_counts(self):
        windows = self.summary["windows"]
        self.assertEqual(windows["2048"]["models"]["bf16"]["later_corrected_errors"]["count"], 2)
        self.assertEqual(windows["8192"]["models"]["w3a16_gptq_cot"]["later_corrected_errors"]["count"], 2)
        self.assertEqual(windows["2048"]["models"]["w3a16_gptq_cot"]["truncated_observed"]["count"], 0)
        self.assertEqual(windows["8192"]["models"]["w3a16_gptq_cot"]["truncated_observed"]["count"], 2)
        self.assertEqual(windows["full"]["models"]["bf16"]["truncated_observed"]["count"], 2)
        self.assertEqual(windows["full"]["models"]["w3a16_gptq_cot"]["truncated_observed"]["count"], 4)
        self.assertEqual(
            windows["full"]["models"]["bf16"]["per_seed"]["174438191"]["status_counts"]["early_error"],
            3,
        )
        self.assertEqual(
            windows["full"]["paired"]["per_seed"]["135725581"]["category_counts"]["unknown"],
            2,
        )
        self.assertEqual(self.summary["bootstrap"]["draws"], 200)
        self.assertEqual(self.summary["bootstrap"]["seed"], 174438191)
        self.assertTrue(self.summary["bootstrap"]["seeds_averaged_within_problem"])

    def test_per_problem_export_has_256_side_by_side_seed_pairs(self):
        rows = natural.build_problem_rows(self.problems, self.records)
        self.assertEqual(len(rows), 256)
        self.assertEqual(len(rows[0]["seed_pairs"]), 2)
        first_pair = rows[0]["seed_pairs"][0]
        self.assertEqual(first_pair["bf16"]["windows"]["2048"]["status"], "early_error")
        self.assertEqual(first_pair["bf16"]["windows"]["2048"]["error_token"], 2048)
        self.assertEqual(first_pair["bf16"]["windows"]["2048"]["uncertain_token"], 4096)
        self.assertEqual(first_pair["paired"]["2048"]["category"], "B-only")
        self.assertEqual(
            first_pair["paired"]["2048"]["W3_minus_BF16_early_error_indicator"], -1
        )

        boundary_pair = rows[2]["seed_pairs"][0]
        self.assertEqual(boundary_pair["bf16"]["windows"]["2048"]["status"], "uncertain")
        self.assertEqual(
            boundary_pair["w3a16_gptq_cot"]["windows"]["2048"]["status"], "none_within_window"
        )
        self.assertEqual(boundary_pair["paired"]["2048"]["category"], "unknown")
        self.assertEqual(
            boundary_pair["paired"]["2048"]["W3_minus_BF16_early_error_indicator_bounds"],
            [-1, 0],
        )
        self.assertEqual(boundary_pair["paired"]["4096"]["category"], "B-only")

        truncated_pair = rows[3]["seed_pairs"][0]
        self.assertEqual(truncated_pair["paired"]["8192"]["category"], "W-only")
        self.assertTrue(
            truncated_pair["w3a16_gptq_cot"]["windows"]["8192"]["truncated_observed"]
        )

    def test_bootstrap_vectors_average_seeds_within_problem_and_are_reproducible(self):
        labels, vectors = natural.build_bootstrap_vectors(self.problems, self.records)
        self.assertEqual(len(labels), 56)
        self.assertEqual(len(vectors), 256)
        for vector in vectors:
            self.assertEqual(len(vector), len(labels))
            for label, value in zip(labels, vector):
                if "/paired_rd/" in label:
                    self.assertGreaterEqual(value, -2)
                    self.assertLessEqual(value, 2)
                else:
                    self.assertGreaterEqual(value, 0)
                    self.assertLessEqual(value, 2)
        first = natural.bootstrap_intervals(labels, vectors, draws=100)
        second = natural.bootstrap_intervals(labels, vectors, draws=100)
        self.assertEqual(first, second)
        self.assertEqual(natural.BOOTSTRAP_DRAWS, 20000)
        self.assertEqual(natural.BOOTSTRAP_SEED, 174438191)


class CliTest(unittest.TestCase):
    def test_cli_writes_two_artifacts_and_refuses_existing_directory(self):
        with tempfile.TemporaryDirectory(dir="/private/tmp") as temporary:
            key_path, labels_path, _, _ = make_fixture(temporary)
            out_directory = Path(temporary) / "out"
            argv = [
                "--key",
                str(key_path),
                "--labels",
                str(labels_path),
                "--out",
                str(out_directory),
            ]
            with mock.patch.object(natural, "BOOTSTRAP_DRAWS", 128), contextlib.redirect_stdout(
                io.StringIO()
            ):
                natural.main(argv)
            self.assertEqual(
                {path.name for path in out_directory.iterdir()},
                {"summary.json", "per_problem_seeds.jsonl"},
            )
            summary = json.loads((out_directory / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["bootstrap"]["draws"], 128)
            self.assertEqual(summary["validation"]["problems"], 256)
            rows = natural.read_jsonl(out_directory / "per_problem_seeds.jsonl")
            self.assertEqual(len(rows), 256)
            before = {
                path.name: path.read_bytes() for path in out_directory.iterdir()
            }
            with self.assertRaisesRegex(ValueError, "output directory must be new"):
                natural.main(argv)
            after = {path.name: path.read_bytes() for path in out_directory.iterdir()}
            self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
