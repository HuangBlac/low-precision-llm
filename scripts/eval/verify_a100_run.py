#!/usr/bin/env python3
"""Check that paired inference finished and the saved summary matches its predictions."""
import argparse
import math
from pathlib import Path

from run_vllm_overthinking import GROUPS, completed_rows, fingerprint, read_json, read_rows, summarize


def verify(directory, count, groups):
    config = read_json(directory / "run_config.json")
    summary = read_json(directory / "summary.json")
    prompts = read_rows(directory / "prompts.jsonl")
    ids = [row["problem_id"] for row in prompts]
    run_id = fingerprint(config)
    spec = {**config["spec"], "model_revision": config["model_revision"]}
    if len(ids) != count or len(set(ids)) != count or spec["num_problems"] != count:
        raise ValueError(f"Expected {count} distinct evaluation prompts")
    if config["data_hash"] != fingerprint(prompts):
        raise ValueError("Saved prompt hash does not match")
    if summary["run_id"] != run_id or summary["config"] != spec or summary["errors"] != {}:
        raise ValueError(f"Run metadata mismatch or errors recorded: {summary['errors']}")

    for group in groups:
        rows = completed_rows(directory, {"run_id": run_id}, ids, group)
        if not rows or any(not row["completion"].strip() or
                           row["generated_tokens"] != len(row["token_ids"]) or
                           not row["token_ids"] for row in rows):
            raise ValueError(f"{group} has missing, invalid or empty predictions")
        metrics = summary["groups"][group]
        if any(metrics[key] != value or
               (isinstance(value, (int, float)) and not math.isfinite(value))
               for key, value in summarize(rows).items()):
            raise ValueError(f"{group} summary differs from its predictions")
        if metrics["wall_time_s"] <= 0:
            raise ValueError(f"{group} inference time must be positive")
        if group.startswith("w3a16") and metrics["quantization_backend"] != "humming":
            raise ValueError(f"{group} must report the Humming backend")
    print(f"Verified {count} paired prompts: {', '.join(groups)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("count", type=int)
    parser.add_argument("groups", nargs="+", choices=GROUPS)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("count must be positive")
    try:
        verify(args.directory, args.count, args.groups)
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
        parser.exit(1, f"Verification failed: {error}\n")


if __name__ == "__main__":
    main()
