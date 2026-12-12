#!/usr/bin/env python3
"""Run same-prefix natural/forced-close/neutral-boundary paired probes.

CPU preparation:
    python3 scripts/eval/run_paired_close_probe.py --prepare-only

GPU probe after preparation:
    python3 scripts/eval/run_paired_close_probe.py --output-dir RESULTS_DIR

The default input is the archived A100 full/ run. Preparation only uses the
standard library and the archived token ids; vLLM is imported by the GPU path.
"""

import argparse
from collections import Counter, defaultdict
import datetime
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys
import time


if __package__:
    from . import run_vllm_overthinking as baseline
else:
    import run_vllm_overthinking as baseline


DEFAULT_INPUT_DIR = Path(
    "results/2026-12-08-reasoning-quant-overthinking/a100-20261209/full"
)
DEFAULT_SOURCE_MODELS = ("bf16", "w3a16_gptq_cot")
DEFAULT_TARGET_MODELS = ("bf16", "w3a16_gptq_cot")
OPTIONAL_MODELS = ("bf16", "w3a16_gptq_cot", "w4a16_gptq", "w4a16_awq")
INTERVENTIONS = ("natural", "force_close", "neutral_boundary")
DEFAULT_PROGRESS = (0.25, 0.50, 0.75, 0.90)
PAIR_GROUPS = ("unclosed_or_lengthened", "normal_long", "other")
READY_TO_CLOSE = "Ready-to-Close"
NEED_MORE_THINKING = "Need-More-Thinking"
UNRESOLVED = "Unresolved"
FORCE_CLOSE_TEXT = "\n</think>\n"
POST_CLOSE_REASONING = re.compile(
    r"\b(?:wait|let me|we need|we can|alternatively|check|substitute|simplify|"
    r"calculate|expand|factor|solve|therefore|thus|hence|because|since)\b|"
    r"[=+\-*/^]|\\(?!boxed\b)[A-Za-z]+",
    re.IGNORECASE,
)


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_model_list(models, name, require_bf16=False):
    if not models or len(models) != len(set(models)):
        raise ValueError(f"{name} must be a nonempty list without duplicates")
    unknown = set(models) - set(OPTIONAL_MODELS)
    if unknown:
        raise ValueError(f"Unknown models in {name}: {sorted(unknown)}")
    if require_bf16 and "bf16" not in models:
        raise ValueError("bf16 is required in target models for state calibration")
    return ["bf16", *[model for model in models if model != "bf16"]]


def validate_progress(progress):
    if not progress or len(progress) != len(set(progress)):
        raise ValueError("--progress must be nonempty and contain unique values")
    if any(not 0 < value < 1 for value in progress):
        raise ValueError("every prefix progress must be strictly between 0 and 1")
    return sorted(progress)


def load_inputs(input_dir, source_models, target_models):
    input_dir = input_dir.expanduser().resolve()
    prompt_path = input_dir / "prompts.jsonl"
    problems = baseline.read_rows(prompt_path)
    if not problems:
        raise ValueError(f"No prompts in {prompt_path}")
    problem_ids = [row.get("problem_id") for row in problems]
    if any(not isinstance(problem_id, str) or not problem_id for problem_id in problem_ids):
        raise ValueError("Every prompt needs a nonempty string problem_id")
    if len(problem_ids) != len(set(problem_ids)):
        raise ValueError("Duplicate problem_id in prompts.jsonl")
    for problem in problems:
        for key in ("answer", "prompt_token_ids"):
            if key not in problem:
                raise ValueError(f"Prompt {problem['problem_id']} lacks {key}")
        if not problem["prompt_token_ids"]:
            raise ValueError(f"Prompt {problem['problem_id']} has no prompt_token_ids")

    required = list(dict.fromkeys([*source_models, *target_models]))
    predictions = {}
    paths = {"prompts": prompt_path}
    run_ids = set()
    for model in required:
        path = input_dir / f"predictions_{model}.jsonl"
        rows = baseline.read_rows(path)
        by_id = {}
        for row in rows:
            problem_id = row.get("problem_id")
            if problem_id in by_id:
                raise ValueError(f"Duplicate problem_id {problem_id} in {path.name}")
            by_id[problem_id] = row
        if set(by_id) != set(problem_ids):
            missing = sorted(set(problem_ids) - set(by_id))
            extra = sorted(set(by_id) - set(problem_ids))
            raise ValueError(f"{path.name} problem IDs differ: missing={missing}, extra={extra}")
        aligned = [by_id[problem_id] for problem_id in problem_ids]
        for problem_id, row in zip(problem_ids, aligned):
            if row.get("group") != model:
                raise ValueError(f"{path.name}:{problem_id} has the wrong group")
            if not isinstance(row.get("run_id"), str) or not row["run_id"]:
                raise ValueError(f"{path.name}:{problem_id} has no run_id")
            run_ids.add(row["run_id"])
            token_ids = row.get("token_ids")
            if not isinstance(token_ids, list) or not token_ids:
                raise ValueError(f"{path.name}:{problem_id} has no token_ids")
            if any(not isinstance(token_id, int) for token_id in token_ids):
                raise ValueError(f"{path.name}:{problem_id} has non-integer token ids")
            if row.get("generated_tokens") != len(token_ids):
                raise ValueError(f"{path.name}:{problem_id} generated_tokens mismatch")
            thinking_tokens = row.get("thinking_tokens")
            if not isinstance(thinking_tokens, int) or not 0 <= thinking_tokens <= len(token_ids):
                raise ValueError(f"{path.name}:{problem_id} has invalid thinking_tokens")
            if not isinstance(row.get("completion"), str):
                raise ValueError(f"{path.name}:{problem_id} has no completion text")
            if bool(row.get("think_closed")) != (baseline.THINK_END in row["completion"]):
                raise ValueError(f"{path.name}:{problem_id} think_closed disagrees with text")
        predictions[model] = aligned
        paths[model] = path
    if len(run_ids) != 1:
        raise ValueError(f"Predictions come from different source runs: {sorted(run_ids)}")

    config_path = input_dir / "run_config.json"
    source_config = baseline.read_json(config_path) if config_path.is_file() else {}
    paths["run_config"] = config_path
    return problems, predictions, paths, source_config, run_ids.pop()


def extract_thinking_token_ids(row):
    token_ids = row["token_ids"]
    completion = row["completion"]
    think_start = int(completion.startswith(baseline.THINK_START))
    think_stop = think_start + row["thinking_tokens"]
    if think_stop > len(token_ids):
        raise ValueError(f"{row['problem_id']} thinking slice exceeds token_ids")
    if row["think_closed"]:
        if baseline.THINK_END not in completion:
            raise ValueError(f"{row['problem_id']} is marked closed without a closing tag")
        if think_stop >= len(token_ids):
            raise ValueError(f"{row['problem_id']} closed thinking slice has no final tokens")
    else:
        if baseline.THINK_END in completion:
            raise ValueError(f"{row['problem_id']} is marked unclosed but contains a closing tag")
        if think_stop != len(token_ids):
            raise ValueError(f"{row['problem_id']} unclosed thinking slice does not reach the end")
    return token_ids[think_start:think_stop], think_start, think_stop


def prefix_token_count(total, progress):
    if not isinstance(total, int) or total < 1:
        raise ValueError("A prefix requires at least one thinking token")
    if not 0 < progress < 1:
        raise ValueError("Prefix progress must be strictly between 0 and 1")
    return max(1, math.floor(total * progress))


def classify_pair_group(bf16_row, comparison_row, lengthened_ratio=1.25):
    if bf16_row["correct_complete"] and (
        comparison_row["unclosed_truncation"]
        or comparison_row["generated_tokens"] > bf16_row["generated_tokens"] * lengthened_ratio
    ):
        return "unclosed_or_lengthened"
    if (
        bf16_row["correct_complete"]
        and comparison_row["correct_complete"]
        and bf16_row["thinking_tokens"] > 4096
        and comparison_row["thinking_tokens"] > 4096
    ):
        return "normal_long"
    return "other"


def comparison_model(target_models):
    if "w3a16_gptq_cot" in target_models:
        return "w3a16_gptq_cot"
    return next((model for model in target_models if model != "bf16"), None)


def select_smoke_problem_ids(
    problems, predictions, target_models, limit, lengthened_ratio, allowed_pair_groups
):
    compared = comparison_model(target_models)
    if compared is None:
        raise ValueError("Smoke selection needs a non-BF16 comparison model")
    bf16 = {row["problem_id"]: row for row in predictions["bf16"]}
    quantized = {row["problem_id"]: row for row in predictions[compared]}
    buckets = defaultdict(list)
    for problem in problems:
        problem_id = problem["problem_id"]
        group = classify_pair_group(bf16[problem_id], quantized[problem_id], lengthened_ratio)
        if group in allowed_pair_groups:
            buckets[group].append(problem_id)
    for values in buckets.values():
        values.sort()
    selected = []
    while len(selected) < limit:
        added = False
        for group in PAIR_GROUPS:
            if buckets[group] and len(selected) < limit:
                selected.append(buckets[group].pop(0))
                added = True
        if not added:
            break
    return selected


def build_prefix_manifest(args, problems, predictions, prediction_paths):
    selected_ids = [problem["problem_id"] for problem in problems]
    if args.smoke:
        selected_ids = select_smoke_problem_ids(
            problems, predictions, args.target_models, args.smoke_problems,
            args.lengthened_ratio, args.pair_groups,
        )
    compared = comparison_model(args.target_models)
    bf16 = {row["problem_id"]: row for row in predictions["bf16"]}
    quantized = {row["problem_id"]: row for row in predictions[compared]} if compared else {}
    pair_groups = {
        problem["problem_id"]: (
            classify_pair_group(
                bf16[problem["problem_id"]], quantized[problem["problem_id"]], args.lengthened_ratio
            )
            if compared else "other"
        )
        for problem in problems
    }
    selected_ids = [problem_id for problem_id in selected_ids if pair_groups[problem_id] in args.pair_groups]
    if not selected_ids:
        raise ValueError("No problems remain after applying --pair-groups")
    problem_by_id = {problem["problem_id"]: problem for problem in problems}
    problem_index = {problem["problem_id"]: index for index, problem in enumerate(problems)}
    manifest = []
    skipped = []
    for source_model in args.source_models:
        source_rows = {row["problem_id"]: row for row in predictions[source_model]}
        for problem_id in selected_ids:
            source = source_rows[problem_id]
            try:
                thinking, think_start, _ = extract_thinking_token_ids(source)
            except ValueError as error:
                skipped.append({
                    "problem_id": problem_id, "source_model": source_model, "reason": str(error)
                })
                continue
            if not thinking:
                skipped.append({
                    "problem_id": problem_id, "source_model": source_model,
                    "reason": "empty thinking trajectory",
                })
                continue
            lengths = [prefix_token_count(len(thinking), progress) for progress in args.progress]
            if len(lengths) != len(set(lengths)):
                raise ValueError(
                    f"{source_model}/{problem_id} is too short for unique prefixes at {args.progress}"
                )
            for progress, length in zip(args.progress, lengths):
                prefix = thinking[:length]
                problem = problem_by_id[problem_id]
                manifest.append({
                    "schema": 1,
                    "prefix_id": f"{problem_id}::{source_model}::{progress:.2f}",
                    "problem_id": problem_id,
                    "answer": problem["answer"],
                    "pair_group": pair_groups[problem_id],
                    "prefix_source_model": source_model,
                    "source_run_id": source["run_id"],
                    "source_prediction_file": prediction_paths[source_model].name,
                    "source_row_index": problem_index[problem_id],
                    "source_generated_tokens": source["generated_tokens"],
                    "source_thinking_tokens": source["thinking_tokens"],
                    "source_think_closed": source["think_closed"],
                    "source_correct_complete": source["correct_complete"],
                    "source_unclosed_truncation": source["unclosed_truncation"],
                    "source_token_ids_sha256": baseline.fingerprint(source["token_ids"]),
                    "source_completion_sha256": baseline.fingerprint(source["completion"]),
                    "source_slice_start": think_start,
                    "source_slice_end": think_start + length,
                    "source_full_token_count": len(source["token_ids"]),
                    "thinking_token_ids_sha256": baseline.fingerprint(thinking),
                    "progress": progress,
                    "prefix_token_count": length,
                    "prefix_token_ids": prefix,
                    "prefix_token_ids_sha256": baseline.fingerprint(prefix),
                    "prompt_token_ids": problem["prompt_token_ids"],
                    "think_open_token_ids": source["token_ids"][:think_start],
                })
    if not manifest:
        raise ValueError("No nonempty continuous thinking prefixes were produced")
    return manifest, selected_ids, skipped, pair_groups


def validate_manifest(manifest, problems, predictions):
    problem_by_id = {problem["problem_id"]: problem for problem in problems}
    prediction_by_model = {
        model: {row["problem_id"]: row for row in rows} for model, rows in predictions.items()
    }
    seen = set()
    for row in manifest:
        prefix_id = row["prefix_id"]
        if prefix_id in seen:
            raise ValueError(f"Duplicate prefix_id {prefix_id}")
        seen.add(prefix_id)
        source = prediction_by_model[row["prefix_source_model"]][row["problem_id"]]
        thinking, think_start, _ = extract_thinking_token_ids(source)
        length = row["prefix_token_count"]
        if not 0 < length <= len(thinking):
            raise ValueError(f"{prefix_id} prefix length is out of bounds")
        expected_length = prefix_token_count(len(thinking), row["progress"])
        if length != expected_length:
            raise ValueError(f"{prefix_id} prefix length does not match its progress")
        if row["source_slice_start"] != think_start or row["source_slice_end"] != think_start + length:
            raise ValueError(f"{prefix_id} source slice boundaries do not match")
        expected = thinking[:length]
        if row["prefix_token_ids"] != expected:
            raise ValueError(f"{prefix_id} is not the contiguous source thinking slice")
        if row["prefix_token_ids_sha256"] != baseline.fingerprint(expected):
            raise ValueError(f"{prefix_id} prefix hash does not match")
        if row["thinking_token_ids_sha256"] != baseline.fingerprint(thinking):
            raise ValueError(f"{prefix_id} full-thinking hash does not match")
        if row["source_token_ids_sha256"] != baseline.fingerprint(source["token_ids"]):
            raise ValueError(f"{prefix_id} source token hash does not match")
        if row["prompt_token_ids"] != problem_by_id[row["problem_id"]]["prompt_token_ids"]:
            raise ValueError(f"{prefix_id} prompt tokens do not match prompts.jsonl")
        if row["think_open_token_ids"] != source["token_ids"][:think_start]:
            raise ValueError(f"{prefix_id} opening think tokens do not match the source")
    return True


def parse_checkpoint_overrides(values):
    overrides = {}
    for value in values:
        if "=" not in value:
            raise ValueError("--checkpoint must have the form GROUP=PATH")
        group, path = value.split("=", 1)
        if group not in OPTIONAL_MODELS or not path:
            raise ValueError(f"Invalid --checkpoint override: {value}")
        if group in overrides:
            raise ValueError(f"Duplicate --checkpoint override for {group}")
        overrides[group] = path
    return overrides


def resolve_checkpoints(args, source_config, predictions):
    overrides = parse_checkpoint_overrides(args.checkpoint)
    unknown = set(overrides) - set(args.target_models)
    if unknown:
        raise ValueError(f"Checkpoint overrides for non-target models: {sorted(unknown)}")
    source_spec = source_config.get("spec", {})
    base_model = args.model or source_spec.get("model", "Qwen/Qwen3-4B")
    if Path(base_model).expanduser().is_dir():
        base_model = str(Path(base_model).expanduser().resolve())
    checkpoints = {}
    for model in args.target_models:
        if model in overrides:
            checkpoints[model] = overrides[model]
        elif model == "bf16":
            checkpoints[model] = base_model
        else:
            checkpoint = next(
                (row["group_run"]["checkpoint"] for row in predictions[model]
                 if row.get("group_run", {}).get("checkpoint")),
                None,
            )
            if not checkpoint:
                raise ValueError(f"No checkpoint recorded for {model}; use --checkpoint")
            checkpoints[model] = checkpoint
    return checkpoints, base_model


def make_prepare_summary(job):
    manifest = job["manifest"]
    predictions = job["predictions"]
    spec = job["config"]["spec"]
    by_source = Counter(row["prefix_source_model"] for row in manifest)
    by_progress = Counter(f"{row['progress']:.2f}" for row in manifest)
    by_pair_group = Counter(row["pair_group"] for row in manifest)
    selected_by_pair_group = Counter(job["pair_groups"].values())
    thinking_stats = {}
    for source_model in spec["source_models"]:
        lengths = []
        for row in predictions[source_model]:
            if row["problem_id"] in job["selected_ids"]:
                thinking, _, _ = extract_thinking_token_ids(row)
                lengths.append(len(thinking))
        thinking_stats[source_model] = {
            "num_trajectories": len(lengths),
            "min_tokens": min(lengths) if lengths else None,
            "mean_tokens": statistics.mean(lengths) if lengths else None,
            "max_tokens": max(lengths) if lengths else None,
        }
    prefix_lengths = [row["prefix_token_count"] for row in manifest]
    return {
        "schema": 1,
        "mode": "prepare-only",
        "input_dir": spec["input_dir"],
        "source_run_id": job["source_run_id"],
        "num_prompts": len(job["problems"]),
        "num_selected_problems": len(job["selected_ids"]),
        "num_prefixes": len(manifest),
        "prefixes_by_source_model": dict(sorted(by_source.items())),
        "prefixes_by_progress": dict(sorted(by_progress.items())),
        "prefixes_by_pair_group": dict(sorted(by_pair_group.items())),
        "selected_problems_by_pair_group": dict(sorted(selected_by_pair_group.items())),
        "source_thinking_token_count": thinking_stats,
        "prefix_token_count": {
            "min": min(prefix_lengths),
            "mean": statistics.mean(prefix_lengths),
            "max": max(prefix_lengths),
        },
        "continuity_checks": {
            "all_prefixes_are_contiguous_source_slices": True,
            "all_prefix_hashes_match": True,
            "all_prompt_token_ids_match": True,
        },
        "skipped_trajectories": job["skipped"],
        "planned_generations": len(manifest) * len(spec["target_models"]) * len(INTERVENTIONS),
        "calibration_status": "pending GPU force_close and natural BF16 runs",
        "notes": [
            "All pair groups are included by default; use --pair-groups to restrict a later run.",
            "The lengthened arm uses the operational threshold in run_config.json.",
            "No vLLM, torch, transformers, or tokenizer is imported during preparation.",
        ],
    }


def prepare_run(args, out):
    problems, predictions, paths, source_config, source_run_id = load_inputs(
        args.input_dir, args.source_models, args.target_models
    )
    manifest, selected_ids, skipped, pair_groups = build_prefix_manifest(
        args, problems, predictions, paths
    )
    validate_manifest(manifest, problems, predictions)
    checkpoints, base_model = resolve_checkpoints(args, source_config, predictions)
    source_spec = source_config.get("spec", {})
    seed = args.seed if args.seed is not None else source_spec.get("seed", baseline.DEFAULT_SEED)
    max_tokens = args.max_tokens
    if max_tokens is None:
        max_tokens = 2048 if args.smoke else source_spec.get("max_tokens", 16384)
    spec = {
        "schema": 1,
        "input_dir": str(args.input_dir.expanduser().resolve()),
        "source_models": args.source_models,
        "target_models": args.target_models,
        "progress": args.progress,
        "pair_groups": args.pair_groups,
        "lengthened_ratio": args.lengthened_ratio,
        "normal_long_thinking_tokens": 4096,
        "smoke": args.smoke,
        "smoke_problems": args.smoke_problems if args.smoke else None,
        "seed": seed,
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "max_tokens": max_tokens,
        "force_close_max_tokens": 512,
        "max_model_len": source_spec.get("max_model_len", baseline.MAX_MODEL_LEN),
        "max_num_seqs": (
            args.max_num_seqs if args.max_num_seqs is not None
            else source_spec.get("max_num_seqs", 32)
        ),
        "enforce_eager": (
            args.enforce_eager if args.enforce_eager else source_spec.get("enforce_eager", False)
        ),
        "model": base_model,
        "model_revision": (
            args.model_revision or source_spec.get("model_revision")
            or source_spec.get("requested_model_revision")
        ),
        "checkpoints": checkpoints,
        "calibration_model": "bf16",
        "calibration_rule": (
            "Ready-to-Close if BF16 force_close is correct_complete; "
            "Need-More-Thinking if BF16 force_close is not correct_complete and BF16 natural "
            "is correct_complete; otherwise Unresolved."
        ),
        "calibration_replicate_count": 1,
        "neutral_boundary_rule": (
            "Repeat the single newline token until it has exactly the same token count as "
            "the encoded \\n</think>\\n suffix; decoded text contains only newlines."
        ),
        "post_close_reasoning_rule": (
            "Before the first boxed answer, detect reasoning words, arithmetic operators, "
            "or non-boxed LaTeX commands after </think>."
        ),
    }
    input_files = {
        name: {"path": str(path.resolve()), "sha256": file_sha256(path)}
        for name, path in paths.items() if path.is_file()
    }
    config = {
        "schema": 1,
        "spec": spec,
        "source_run_id": source_run_id,
        "input_files": input_files,
        "manifest_sha256": baseline.fingerprint(manifest),
    }
    config["run_id"] = baseline.fingerprint(config)
    job = {
        "config": config,
        "problems": problems,
        "predictions": predictions,
        "paths": paths,
        "manifest": manifest,
        "selected_ids": selected_ids,
        "skipped": skipped,
        "pair_groups": {problem_id: pair_groups[problem_id] for problem_id in selected_ids},
        "source_run_id": source_run_id,
    }
    job["prepare_summary"] = make_prepare_summary(job)

    out = out.expanduser().resolve()
    config_path = out / "run_config.json"
    manifest_path = out / "prefix_manifest.jsonl"
    prepare_path = out / "prepare_summary.json"
    if out.exists():
        unknown = [
            path.name for path in out.iterdir()
            if path.name not in {
                "run_config.json", "prefix_manifest.jsonl", "prepare_summary.json",
                "paired_probe_results.jsonl", "summary.json",
            }
        ]
        if unknown:
            raise ValueError(f"Output directory contains unrelated files: {sorted(unknown)}")
        if any(path.exists() for path in (
            config_path, manifest_path, prepare_path,
            out / "paired_probe_results.jsonl", out / "summary.json",
        )):
            if not config_path.is_file() or not manifest_path.is_file():
                raise ValueError("Existing output must contain both run_config and prefix_manifest")
            if baseline.read_json(config_path) != config:
                raise ValueError("Run settings differ from the existing output; choose a new --output-dir")
            if baseline.read_rows(manifest_path) != manifest:
                raise ValueError("Stored prefix manifest differs; choose a new --output-dir")
        else:
            out.mkdir(parents=True, exist_ok=True)
            baseline.write_rows(manifest_path, manifest)
            baseline.write_json(config_path, config)
        if prepare_path.exists() and baseline.read_json(prepare_path) != job["prepare_summary"]:
            raise ValueError("Stored preparation summary differs; choose a new --output-dir")
        if not prepare_path.exists():
            baseline.write_json(prepare_path, job["prepare_summary"])
    else:
        out.mkdir(parents=True, exist_ok=False)
        baseline.write_rows(manifest_path, manifest)
        baseline.write_json(config_path, config)
        baseline.write_json(prepare_path, job["prepare_summary"])
    job["output_dir"] = out
    return job


def build_intervention_requests(manifest, intervention, tokenizer, spec):
    if intervention not in INTERVENTIONS:
        raise ValueError(f"Unknown intervention: {intervention}")
    vocab = tokenizer.get_vocab()
    open_id = vocab.get(baseline.THINK_START)
    close_id = vocab.get(baseline.THINK_END)
    if open_id is None or close_id is None:
        raise ValueError("Tokenizer lacks the Qwen think open/close tokens")
    close_ids = tokenizer.encode(FORCE_CLOSE_TEXT, add_special_tokens=False)
    if not close_ids or close_id not in close_ids:
        raise ValueError("The encoded force-close suffix does not contain </think>")
    newline_ids = tokenizer.encode("\n", add_special_tokens=False)
    if len(newline_ids) != 1:
        raise ValueError("The neutral boundary requires a single newline token")
    neutral_ids = [newline_ids[0]] * len(close_ids)
    neutral_text = ("\n\n" * math.ceil(len(close_ids) / 2))[:len(close_ids)]
    if tokenizer.decode(
        neutral_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
    ) != neutral_text:
        raise ValueError("Neutral boundary token ids do not decode to equivalent newlines")

    requests = []
    for row in manifest:
        if row["think_open_token_ids"] != [open_id]:
            raise ValueError(f"{row['prefix_id']} opening think token differs from the tokenizer")
        base_ids = [*row["prompt_token_ids"], *row["think_open_token_ids"], *row["prefix_token_ids"]]
        if intervention == "natural":
            suffix_ids, suffix_text = [], ""
        elif intervention == "force_close":
            suffix_ids, suffix_text = close_ids, FORCE_CLOSE_TEXT
        else:
            suffix_ids, suffix_text = neutral_ids, neutral_text
        input_ids = [*base_ids, *suffix_ids]
        remaining = spec["max_model_len"] - len(base_ids) - len(close_ids)
        requested = (
            spec["force_close_max_tokens"] if intervention == "force_close" else spec["max_tokens"]
        )
        if remaining < 1:
            raise ValueError(f"{row['prefix_id']} leaves no context for continuation")
        if intervention == "force_close" and remaining < requested:
            raise ValueError(f"{row['prefix_id']} leaves fewer than {requested} force-close tokens")
        max_tokens = min(requested, remaining)
        requests.append({
            "prefix_id": row["prefix_id"],
            "problem_id": row["problem_id"],
            "answer": row["answer"],
            "pair_group": row["pair_group"],
            "prefix_source_model": row["prefix_source_model"],
            "source_run_id": row["source_run_id"],
            "progress": row["progress"],
            "prefix_token_count": row["prefix_token_count"],
            "prefix_token_ids_sha256": row["prefix_token_ids_sha256"],
            "intervention": intervention,
            "input_token_ids": input_ids,
            "input_token_count": len(input_ids),
            "injection_token_ids": suffix_ids,
            "injection_text": suffix_text,
            "requested_max_tokens": requested,
            "max_tokens": max_tokens,
            "context_limited": max_tokens < requested,
        })
    return requests


def make_sampling_params(stop_ids, max_tokens, seed):
    from vllm import SamplingParams

    return SamplingParams(
        temperature=0.6, top_p=0.95, top_k=20,
        max_tokens=max_tokens, seed=seed,
        skip_special_tokens=False, stop_token_ids=stop_ids,
    )


def generate_requests(engine, requests, stop_ids, spec):
    generated = []
    total_elapsed = 0.0
    batch_size = spec["max_num_seqs"]
    for start in range(0, len(requests), batch_size):
        batch = requests[start:start + batch_size]
        params = [make_sampling_params(stop_ids, row["max_tokens"], spec["seed"]) for row in batch]
        prompts = [{"prompt_token_ids": row["input_token_ids"]} for row in batch]
        started = time.perf_counter()
        outputs = engine.generate(prompts, sampling_params=params)
        elapsed = time.perf_counter() - started
        total_elapsed += elapsed
        if len(outputs) != len(batch):
            raise RuntimeError("vLLM returned the wrong number of paired-probe outputs")
        for request, output in zip(batch, outputs):
            if output.prompt_token_ids != request["input_token_ids"] or not output.finished:
                raise RuntimeError(f"Incomplete or mismatched output for {request['prefix_id']}")
            if len(output.outputs) != 1:
                raise RuntimeError(f"Expected one completion for {request['prefix_id']}")
            generated.append((request, output.outputs[0], elapsed))
    return generated, total_elapsed


def continued_reasoning_after_close(text):
    box = baseline.BOX.search(text)
    before_box = text[:box.start()] if box else text
    return bool(POST_CLOSE_REASONING.search(before_box))


def diagnose_generation(request, output, target_model, checkpoint, quantization_backend):
    token_ids = list(output.token_ids)
    text = output.text
    injected = request["intervention"] == "force_close"
    think_closed = injected or baseline.THINK_END in text
    if injected:
        post_close_text = text.partition(baseline.THINK_END)[2] if baseline.THINK_END in text else text
    else:
        post_close_text = text.partition(baseline.THINK_END)[2] if think_closed else ""
    boxed = baseline.last_boxed(post_close_text) if think_closed else None
    correct = bool(
        think_closed and output.finish_reason == "stop"
        and baseline.answers_equal(request["answer"], boxed)
    )
    return {
        "schema": 1,
        "run_id": request["source_run_id"],
        "prefix_id": request["prefix_id"],
        "problem_id": request["problem_id"],
        "pair_group": request["pair_group"],
        "prefix_source_model": request["prefix_source_model"],
        "target_model": target_model,
        "intervention": request["intervention"],
        "progress": request["progress"],
        "prefix_token_count": request["prefix_token_count"],
        "prefix_token_ids_sha256": request["prefix_token_ids_sha256"],
        "answer": request["answer"],
        "checkpoint": checkpoint,
        "quantization_backend": quantization_backend,
        "input_token_count": request["input_token_count"],
        "injection_token_ids": request["injection_token_ids"],
        "injection_text": request["injection_text"],
        "requested_max_tokens": request["requested_max_tokens"],
        "max_tokens": request["max_tokens"],
        "context_limited": request["context_limited"],
        "completion": text,
        "token_ids": token_ids,
        "generated_tokens": len(token_ids),
        "finish_reason": output.finish_reason,
        "stop_reason": output.stop_reason,
        "think_closed": think_closed,
        "boxed_answer": boxed,
        "correct_complete": correct,
        "unclosed_truncation": output.finish_reason == "length" and not think_closed,
        "post_think_truncation": output.finish_reason == "length" and think_closed,
        "post_close_reasoning": think_closed and continued_reasoning_after_close(post_close_text),
        "post_close_text": post_close_text,
    }


def calibrate_prefix_states(bf16_rows):
    by_prefix = defaultdict(dict)
    for row in bf16_rows:
        if row["target_model"] != "bf16":
            raise ValueError("Calibration rows must come from BF16")
        intervention = row["intervention"]
        if intervention in by_prefix[row["prefix_id"]]:
            raise ValueError(f"Duplicate BF16 calibration row for {row['prefix_id']}")
        by_prefix[row["prefix_id"]][intervention] = row
    calibration = {}
    for prefix_id, rows in by_prefix.items():
        if "force_close" not in rows or "natural" not in rows:
            raise ValueError(f"{prefix_id} lacks BF16 force_close or natural calibration")
        forced = rows["force_close"]
        natural = rows["natural"]
        if forced["correct_complete"]:
            state = READY_TO_CLOSE
        elif natural["correct_complete"]:
            state = NEED_MORE_THINKING
        else:
            state = UNRESOLVED
        calibration[prefix_id] = {
            "state_label": state,
            "evidence": {
                "bf16_force_close_correct_complete": forced["correct_complete"],
                "bf16_natural_correct_complete": natural["correct_complete"],
                "bf16_force_close_post_close_reasoning": forced["post_close_reasoning"],
                "bf16_natural_think_closed": natural["think_closed"],
                "replicate_count": 1,
            },
        }
    return calibration


def attach_state_labels(rows, calibration):
    for row in rows:
        if row["prefix_id"] not in calibration:
            raise ValueError(f"No calibration state for {row['prefix_id']}")
        row["state_label"] = calibration[row["prefix_id"]]["state_label"]
        row["calibration_evidence"] = calibration[row["prefix_id"]]["evidence"]
    return rows


def mean_or_none(values):
    return statistics.mean(values) if values else None


def summarize_results(rows, target_models):
    by_pair_group = defaultdict(list)
    for row in rows:
        by_pair_group[row["pair_group"]].append(row)
    return {
        **summarize_strata(rows, target_models),
        "by_pair_group": {
            group: summarize_strata(group_rows, target_models)
            for group, group_rows in sorted(by_pair_group.items())
        },
    }


def summarize_strata(rows, target_models):
    grouped = defaultdict(list)
    for row in rows:
        key = (
            row["prefix_source_model"], row["intervention"],
            row["state_label"], row["target_model"],
        )
        grouped[key].append(row)
    strata = []
    for key, values in sorted(grouped.items()):
        source_model, intervention, state_label, target_model = key
        premature = (
            mean_or_none([not row["correct_complete"] for row in values])
            if intervention == "force_close" and state_label == NEED_MORE_THINKING else None
        )
        recovery = (
            mean_or_none([row["correct_complete"] for row in values])
            if intervention == "force_close" and state_label == READY_TO_CLOSE else None
        )
        strata.append({
            "prefix_source_model": source_model,
            "intervention": intervention,
            "state_label": state_label,
            "target_model": target_model,
            "num_prefixes": len({row["prefix_id"] for row in values}),
            "closure_rate": mean_or_none([row["think_closed"] for row in values]),
            "natural_closure_rate": (
                mean_or_none([row["think_closed"] for row in values])
                if intervention == "natural" else None
            ),
            "correct_complete_rate": mean_or_none([row["correct_complete"] for row in values]),
            "mean_continuation_tokens": mean_or_none([row["generated_tokens"] for row in values]),
            "post_close_reasoning_rate": mean_or_none([row["post_close_reasoning"] for row in values]),
            "unclosed_truncation_rate": mean_or_none([row["unclosed_truncation"] for row in values]),
            "premature_close_error_rate": premature,
            "forced_close_recovery_rate": recovery,
        })

    indexed = {
        (row["prefix_source_model"], row["intervention"], row["state_label"],
         row["target_model"], row["prefix_id"]): row
        for row in rows
    }
    paired_deltas = []
    for target_model in target_models:
        if target_model == "bf16":
            continue
        keys = sorted({
            (row["prefix_source_model"], row["intervention"], row["state_label"])
            for row in rows if row["target_model"] == target_model
        })
        for source_model, intervention, state_label in keys:
            reference = {
                key[4]: value for key, value in indexed.items()
                if key[:4] == (source_model, intervention, state_label, "bf16")
            }
            target = {
                key[4]: value for key, value in indexed.items()
                if key[:4] == (source_model, intervention, state_label, target_model)
            }
            common = sorted(set(reference) & set(target))
            if not common:
                continue
            differences = {
                field: mean_or_none([target[prefix_id][field] - reference[prefix_id][field]
                                     for prefix_id in common])
                for field in ("think_closed", "correct_complete", "generated_tokens",
                              "post_close_reasoning")
            }
            premature_differences = None
            if intervention == "force_close" and state_label == NEED_MORE_THINKING:
                premature_differences = mean_or_none([
                    int(not target[prefix_id]["correct_complete"])
                    - int(not reference[prefix_id]["correct_complete"])
                    for prefix_id in common
                ])
            paired_deltas.append({
                "prefix_source_model": source_model,
                "intervention": intervention,
                "state_label": state_label,
                "target_model": target_model,
                "reference_model": "bf16",
                "num_paired_prefixes": len(common),
                "num_unpaired_prefixes": len(set(reference) ^ set(target)),
                "delta_natural_closure_rate": (
                    differences["think_closed"] if intervention == "natural" else None
                ),
                "delta_correct_complete_rate": differences["correct_complete"],
                "delta_mean_continuation_tokens": differences["generated_tokens"],
                "delta_post_close_reasoning_rate": differences["post_close_reasoning"],
                "delta_premature_close_error_rate": premature_differences,
            })

    state_by_prefix = {row["prefix_id"]: row["state_label"] for row in rows}
    return {
        "totals": {
            "num_prefixes": len(state_by_prefix),
            "num_results": len(rows),
            "num_problems": len({row["problem_id"] for row in rows}),
            "calibration_counts": dict(sorted(Counter(state_by_prefix.values()).items())),
        },
        "rate_denominator": (
            "All prefix-intervention-target rows in each stratum. natural_closure_rate is "
            "defined only for natural; premature_close_error_rate is defined only for "
            "Need-More-Thinking force_close. Paired deltas are target minus BF16 on common prefix IDs."
        ),
        "strata": strata,
        "paired_deltas": paired_deltas,
    }


def run_paired_probe(job):
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    import torch
    from transformers import AutoTokenizer, GenerationConfig

    spec = job["config"]["spec"]
    tokenizer = AutoTokenizer.from_pretrained(spec["model"], revision=spec["model_revision"])
    try:
        eos = GenerationConfig.from_pretrained(
            spec["model"], revision=spec["model_revision"]
        ).eos_token_id
    except OSError:
        eos = tokenizer.eos_token_id
    stop_ids = eos if isinstance(eos, list) else ([] if eos is None else [eos])
    requests_by_mode = {
        intervention: build_intervention_requests(job["manifest"], intervention, tokenizer, spec)
        for intervention in INTERVENTIONS
    }
    all_rows = []
    calibration = None
    target_runs = {}
    for target_model in spec["target_models"]:
        checkpoint = spec["checkpoints"][target_model]
        print(f"=== {target_model}: {checkpoint} ===", flush=True)
        engine_job = {"revision": spec["model_revision"], **spec}
        engine = baseline.make_engine(engine_job, target_model, checkpoint)
        target_rows = []
        mode_wall_times = {}
        try:
            for intervention in INTERVENTIONS:
                print(
                    f"{target_model}/{intervention}: {len(requests_by_mode[intervention])} prefixes",
                    flush=True,
                )
                generated, elapsed = generate_requests(
                    engine, requests_by_mode[intervention], stop_ids, spec
                )
                mode_wall_times[intervention] = elapsed
                target_rows.extend(
                    diagnose_generation(
                        request, output, target_model, checkpoint,
                        engine.model_config.quantization,
                    )
                    for request, output, _ in generated
                )
            if target_model == "bf16":
                calibration = calibrate_prefix_states(target_rows)
            if calibration is None:
                raise RuntimeError("BF16 calibration must finish before other target models")
            attach_state_labels(target_rows, calibration)
            all_rows.extend(target_rows)
            target_runs[target_model] = {
                "checkpoint": checkpoint,
                "quantization_backend": engine.model_config.quantization,
                "generate_wall_time_s_by_intervention": mode_wall_times,
            }
        finally:
            del engine
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    summary = {
        "schema": 1,
        "run_id": job["config"]["run_id"],
        "source_run_id": job["source_run_id"],
        "config": spec,
        "calibration": {
            "model": "bf16",
            "rule": spec["calibration_rule"],
            "replicate_count": 1,
            "seed": spec["seed"],
            "counts": summary_counts(all_rows),
            "status": "provisional single-sample labels; not a stability estimate",
        },
        "target_runs": target_runs,
        **summarize_results(all_rows, spec["target_models"]),
        "limitations": [
            "Prefixes come from the existing source run; totals.num_problems counts the evaluated subset. "
            "This probe uses one seed and no holdout expansion.",
            "Each state label uses one BF16 force_close and one BF16 natural sample, so Ready-to-Close is provisional.",
            "Use by_pair_group for the evaluated groups before applying the stage-1 gate.",
            "Natural and neutral continuations are capped by the remaining max_model_len context.",
            "Post-close reasoning is a simple text heuristic, not a semantic proof of continued derivation.",
            "No significance test or multi-seed probability estimate is produced by this run.",
        ],
    }
    out = job["output_dir"]
    baseline.write_rows(out / "paired_probe_results.jsonl", all_rows)
    baseline.write_json(out / "summary.json", summary)
    print(f"Results saved in {out}", flush=True)
    return summary


def summary_counts(rows):
    states = {row["prefix_id"]: row["state_label"] for row in rows}
    return dict(sorted(Counter(states.values()).items()))


def build_parser():
    today = datetime.datetime.now().astimezone().date().isoformat()
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path,
                        default=Path("results") / f"{today}-paired-close-probe")
    parser.add_argument("--source-models", nargs="+", choices=OPTIONAL_MODELS,
                        default=list(DEFAULT_SOURCE_MODELS))
    parser.add_argument("--target-models", nargs="+", choices=OPTIONAL_MODELS,
                        default=list(DEFAULT_TARGET_MODELS))
    parser.add_argument("--progress", nargs="+", type=float, default=list(DEFAULT_PROGRESS))
    parser.add_argument("--pair-groups", nargs="+", choices=PAIR_GROUPS, default=list(PAIR_GROUPS))
    parser.add_argument("--lengthened-ratio", type=float, default=1.25,
                        help="Operational Group A threshold relative to BF16 generated tokens")
    parser.add_argument("--smoke", action="store_true",
                        help="Select a few representative problems instead of all full/ problems")
    parser.add_argument("--smoke-problems", type=int, default=2)
    parser.add_argument("--prepare-only", action="store_true",
                        help="Validate inputs and write the CPU prefix manifest without importing vLLM")
    parser.add_argument("--max-tokens", type=int,
                        help="Natural/neutral continuation cap; defaults to the archived run value")
    parser.add_argument("--seed", type=int, default=None,
                        help="Defaults to the archived run seed (174438191)")
    parser.add_argument("--model", help="Override the BF16 base model path or Hub ID")
    parser.add_argument("--model-revision", help="Override the BF16 model revision")
    parser.add_argument("--checkpoint", action="append", default=[], metavar="GROUP=PATH",
                        help="Override a quantized target checkpoint recorded in full/")
    parser.add_argument("--max-num-seqs", type=int)
    parser.add_argument("--enforce-eager", action="store_true")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.source_models = validate_model_list(args.source_models, "source models")
        args.target_models = validate_model_list(
            args.target_models, "target models", require_bf16=True
        )
        args.progress = validate_progress(args.progress)
        if len(args.pair_groups) != len(set(args.pair_groups)):
            raise ValueError("--pair-groups must not contain duplicates")
        if args.lengthened_ratio <= 1:
            raise ValueError("--lengthened-ratio must be greater than 1")
        if args.smoke_problems < 1:
            raise ValueError("--smoke-problems must be positive")
        if args.max_tokens is not None and args.max_tokens < 1:
            raise ValueError("--max-tokens must be positive")
        if args.max_num_seqs is not None and args.max_num_seqs < 1:
            raise ValueError("--max-num-seqs must be positive")
        seed = args.seed if args.seed is not None else baseline.DEFAULT_SEED
        if not 0 <= seed < 2**32:
            raise ValueError("--seed must be in [0, 2**32)")
        job = prepare_run(args, args.output_dir)
        if args.prepare_only:
            print(json.dumps(job["prepare_summary"], ensure_ascii=False, indent=2))
            return 0
        if (job["output_dir"] / "paired_probe_results.jsonl").exists():
            raise ValueError(
                "Paired results already exist; choose a new --output-dir for a rerun"
            )
        run_paired_probe(job)
        return 0
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as error:
        parser.exit(1, f"Paired close probe failed: {error}\n")


if __name__ == "__main__":
    sys.exit(main())
