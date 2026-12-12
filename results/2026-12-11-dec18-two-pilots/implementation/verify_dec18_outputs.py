#!/usr/bin/env python3
"""Verify Dec 18 A/B coverage and technical invariants without scoring outputs."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

try:
    from .dec18_common import (
        LAYER_INDEX,
        SEEDS,
        file_sha256,
        load_a_rows,
        load_b_rows,
        output_key,
        read_jsonl,
        verify_frozen_inputs,
        write_json_atomic,
    )
except ImportError:
    from dec18_common import (
        LAYER_INDEX,
        SEEDS,
        file_sha256,
        load_a_rows,
        load_b_rows,
        output_key,
        read_jsonl,
        verify_frozen_inputs,
        write_json_atomic,
    )


def check_records(records, expected, label):
    keys = [output_key(record) for record in records]
    if len(keys) != len(set(keys)):
        raise ValueError(f"{label} has duplicate id/condition/seed keys")
    if set(keys) != expected:
        missing = sorted(expected - set(keys))
        extra = sorted(set(keys) - expected)
        raise ValueError(f"{label} coverage differs: missing={len(missing)} extra={len(extra)}")
    for record in records:
        if record["generated_tokens"] != len(record["token_ids"]):
            raise ValueError(f"{label} token count mismatch: {output_key(record)}")
        if record["finish_reason"] not in ("stop", "length"):
            raise ValueError(f"{label} invalid finish reason: {output_key(record)}")


def verify_a(path, input_hash, identifiers):
    records = read_jsonl(path)
    expected = {
        (identifier, condition, seed)
        for identifier in identifiers
        for condition in ("original", "correct", "paraphrase")
        for seed in SEEDS
    }
    check_records(records, expected, "A")
    for record in records:
        if record["input_sha256"] != input_hash:
            raise ValueError("A input hash differs from frozen A.jsonl")
        if record["model"] != "w3a16_gptq_cot" or record["backend"] != "native-humming":
            raise ValueError("A contains a non-native-W3 record")
        if record["seed"] not in SEEDS or record["rng_seed"] != record["seed"]:
            raise ValueError("A seed fields differ from the frozen integer seeds")
        if record["max_tokens"] > 16384 or record["generated_tokens"] > record["max_tokens"]:
            raise ValueError("A generation budget is invalid")
        if record["prompt_tokens"] + record["generated_tokens"] > 32768:
            raise ValueError("A sequence exceeds the 32k context")
    return records


def verify_b(path, input_hash, identifiers):
    records = read_jsonl(path)
    conditions = ("w3", "w3_writeback", "bf16_residual")
    expected = {
        (identifier, condition, seed)
        for identifier in identifiers
        for condition in conditions
        for seed in SEEDS
    }
    check_records(records, expected, "B")
    lookup = {output_key(record): record for record in records}
    for record in records:
        if record["input_sha256"] != input_hash:
            raise ValueError("B input hash differs from frozen B.jsonl")
        if record["model"] != "w3a16_gptq_cot_dequantized" or record["backend"] != "hf-eager":
            raise ValueError("B contains a non-eager-W3 record")
        if record["seed"] not in SEEDS or record["rng_seed"] != record["seed"]:
            raise ValueError("B seed fields differ from the frozen integer seeds")
        if record["max_tokens"] != 256 or record["generated_tokens"] > 256:
            raise ValueError("B generation budget is invalid")
        if record["layer_index"] != LAYER_INDEX:
            raise ValueError("B layer index is not 16")
        if record["patch_scope"] != "prefill_real_prefix_positions_only":
            raise ValueError("B patch scope is invalid")
        expected_prefill_calls = 0 if record["condition"] == "w3" else 1
        if record["prefill_layer16_calls"] != expected_prefill_calls:
            raise ValueError("B prefill hook count is invalid")
        if not isinstance(record["decode_layer16_calls"], int) or not 0 <= record["decode_layer16_calls"] <= 256:
            raise ValueError("B batch decode hook count is invalid")
        if record["condition"] == "w3_writeback":
            if record["self_writeback_logits_equal"] is not True:
                raise ValueError("B self-writeback logits were not verified")
            if record["self_writeback_decode_matches_w3"] is not True:
                raise ValueError("B self-writeback decode was not verified")
            baseline = lookup[record["id"], "w3", record["seed"]]
            if record["token_ids"] != baseline["token_ids"]:
                raise ValueError("B self-writeback tokens differ from baseline")
            if record["finish_reason"] != baseline["finish_reason"]:
                raise ValueError("B self-writeback finish reason differs from baseline")
    return records


def summarize(records):
    return {
        "records": len(records),
        "by_condition": dict(sorted(Counter(record["condition"] for record in records).items())),
        "by_seed": dict(sorted(Counter(str(record["seed"]) for record in records).items())),
        "finish_reasons": dict(sorted(Counter(record["finish_reason"] for record in records).items())),
        "generated_tokens": {
            "total": sum(record["generated_tokens"] for record in records),
            "min": min(record["generated_tokens"] for record in records),
            "max": max(record["generated_tokens"] for record in records),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-dir", type=Path, default=Path("outputs/dec18-pilot"))
    parser.add_argument("--output-dir", type=Path, help="Directory containing generated JSONL files")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    hashes = verify_frozen_inputs(args.pilot_dir, ("A.jsonl", "B.jsonl"))
    output_dir = args.output_dir or args.pilot_dir
    a_path = output_dir / "A-outputs.jsonl"
    b_path = output_dir / "B-outputs.jsonl"
    a_records = verify_a(
        a_path, hashes["A.jsonl"], [row["id"] for row in load_a_rows(args.pilot_dir / "A.jsonl")]
    )
    b_records = verify_b(
        b_path, hashes["B.jsonl"], [row["id"] for row in load_b_rows(args.pilot_dir / "B.jsonl")]
    )
    report = {
        "status": "passed",
        "frozen_sha256": hashes,
        "A": {
            "file_sha256": file_sha256(a_path),
            **summarize(a_records),
        },
        "B": {
            "file_sha256": file_sha256(b_path),
            **summarize(b_records),
            "self_writeback_logits_equal": True,
            "self_writeback_decode_matches_w3": True,
        },
    }
    report_path = args.report or args.pilot_dir / "verification.json"
    write_json_atomic(report_path, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
