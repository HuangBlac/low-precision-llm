#!/usr/bin/env python3
"""Frozen-manifest clean/wrong/located paired continuations on dev problems.

The manifest is JSONL with one problem per line and the fields problem_id,
question, correct_prefix, wrong_prefix, cue, and rule (a JSON object). Optional
prompts_sha256 and predictions_sha256 fields pin the dev source files. Hashes
can also be supplied explicitly or through adjacent .sha256 sidecar files.

CPU-only frozen-manifest check:
    python3 scripts/eval/run_controlled_correction.py --preflight-only ...

Generation reuses run_v3_phase1_behavior.build_engine. Results are appended to
JSONL in flushed batches and resume by model key, seed, condition, and input id.
"""

import argparse
from collections import Counter
import datetime
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile


if __package__:
    _eval_directory = str(Path(__file__).resolve().parent)
    _added_eval_directory = _eval_directory not in sys.path
    if _added_eval_directory:
        sys.path.insert(0, _eval_directory)
    try:
        from run_v3_phase1_behavior import build_engine
    finally:
        if _added_eval_directory:
            sys.path.remove(_eval_directory)
else:
    from run_v3_phase1_behavior import build_engine


CONDITIONS = ("clean", "wrong", "located")
MODEL_NAMES = ("bf16", "w3a16_gptq_cot")
DEFAULT_SEEDS = (174438191, 135725581)
MAX_NEW_TOKENS = 1024
THINK_OPEN_TOKEN_ID = 151667
THINK_START = "<think>"
THINK_END = "</think>"
SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20}
FIRST_PERSON_RE = re.compile(
    r"\b(?:I|I'm|I've|I'd|I'll|me|my|mine|myself)\b", re.IGNORECASE
)
CJK_RE = re.compile(r"[\u3400-\u9fff]")
SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def canonical_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def canonical_hash(value):
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def text_sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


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
                raise ValueError(f"{path}:{line_number}: invalid JSON: {error.msg}") from error
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            rows.append(row)
    return rows


def write_json_atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def write_jsonl_atomic(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def jsonl_sha256(rows):
    text = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_sha256(value, label):
    if not isinstance(value, str) or not SHA256_RE.fullmatch(value):
        raise ValueError(f"{label} must be a 64-character hexadecimal sha256")
    return value.lower()


def sidecar_sha256(path):
    sidecar = Path(str(path) + ".sha256")
    if not sidecar.exists():
        return None
    text = sidecar.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Empty sha256 sidecar: {sidecar}")
    return normalize_sha256(text.split()[0], str(sidecar))


def resolve_file_hash(path, explicit, row_values, label):
    expected = {normalize_sha256(value, label) for value in row_values if value is not None}
    if explicit is not None:
        expected.add(normalize_sha256(explicit, label))
    sidecar = sidecar_sha256(path)
    if sidecar is not None:
        expected.add(sidecar)
    if len(expected) > 1:
        raise ValueError(f"Conflicting expected sha256 values for {label}: {sorted(expected)}")
    actual = file_sha256(path)
    if expected and actual not in expected:
        raise ValueError(f"{label} sha256 mismatch: expected {next(iter(expected))}, got {actual}")
    return actual


def validate_manifest(rows):
    if not rows:
        raise ValueError("Manifest contains no problems")
    required = ("problem_id", "question", "correct_prefix", "wrong_prefix", "cue", "rule")
    seen = set()
    for index, row in enumerate(rows, 1):
        label = f"manifest row {index}"
        for field in required:
            if field not in row:
                raise ValueError(f"{label} lacks {field}")
        for field in ("problem_id", "question", "correct_prefix", "wrong_prefix", "cue"):
            if not isinstance(row[field], str) or not row[field].strip():
                raise ValueError(f"{label} needs a nonempty string {field}")
        if row["problem_id"] in seen:
            raise ValueError(f"Duplicate problem_id in manifest: {row['problem_id']}")
        seen.add(row["problem_id"])
        if not isinstance(row["rule"], dict):
            raise ValueError(f"{label} rule must be a JSON object")
        if row["correct_prefix"].strip() == row["wrong_prefix"].strip():
            raise ValueError(f"{label} correct_prefix and wrong_prefix must differ")
        if not FIRST_PERSON_RE.search(row["cue"]):
            raise ValueError(f"{label} cue must be an English first-person self-check statement")
        if CJK_RE.search(row["cue"]):
            raise ValueError(f"{label} cue must be English, not Chinese")
        for field in ("correct_prefix", "wrong_prefix", "cue"):
            if THINK_START in row[field] or THINK_END in row[field]:
                raise ValueError(f"{label} {field} must not contain think special tokens")
    return rows


def load_manifest(path):
    return validate_manifest(read_jsonl(path))


def load_dev_sources(prompts_path, predictions_path, manifest_rows, baseline_model=None):
    prompts = read_jsonl(prompts_path)
    if not prompts:
        raise ValueError(f"No prompts in {prompts_path}")
    prompt_by_id = {}
    for row in prompts:
        problem_id = row.get("problem_id")
        if not isinstance(problem_id, str) or not problem_id:
            raise ValueError(f"{prompts_path} contains an invalid problem_id")
        if problem_id in prompt_by_id:
            raise ValueError(f"Duplicate problem_id in {prompts_path}: {problem_id}")
        if not isinstance(row.get("problem"), str):
            raise ValueError(f"{prompts_path}:{problem_id} lacks question text in problem")
        token_ids = row.get("prompt_token_ids")
        if not isinstance(token_ids, list) or not token_ids or any(
            isinstance(token_id, bool) or not isinstance(token_id, int) for token_id in token_ids
        ):
            raise ValueError(f"{prompts_path}:{problem_id} has invalid prompt_token_ids")
        prompt_by_id[problem_id] = row

    predictions = read_jsonl(predictions_path)
    prediction_by_id = {}
    for row in predictions:
        problem_id = row.get("problem_id")
        if not isinstance(problem_id, str) or not problem_id:
            raise ValueError(f"{predictions_path} contains an invalid problem_id")
        if problem_id in prediction_by_id:
            raise ValueError(f"Duplicate problem_id in {predictions_path}: {problem_id}")
        prediction_by_id[problem_id] = row

    open_token_ids = set()
    for manifest_row in manifest_rows:
        problem_id = manifest_row["problem_id"]
        if problem_id not in prompt_by_id:
            raise ValueError(f"Manifest problem_id is absent from dev prompts: {problem_id}")
        prompt = prompt_by_id[problem_id]
        if manifest_row["question"] != prompt["problem"]:
            raise ValueError(f"Manifest question does not exactly match dev prompt for {problem_id}")
        if problem_id not in prediction_by_id:
            raise ValueError(f"Manifest problem_id is absent from baseline predictions: {problem_id}")
        prediction = prediction_by_id[problem_id]
        if baseline_model is not None and prediction.get("group") not in (None, baseline_model):
            raise ValueError(f"{predictions_path}:{problem_id} has the wrong baseline group")
        token_ids = prediction.get("token_ids")
        if not isinstance(token_ids, list) or not token_ids or any(
            isinstance(token_id, bool) or not isinstance(token_id, int) for token_id in token_ids
        ):
            raise ValueError(f"{predictions_path}:{problem_id} has invalid generated token_ids")
        open_token_ids.add(token_ids[0])
    if open_token_ids != {THINK_OPEN_TOKEN_ID}:
        raise ValueError(
            f"Baseline first generated token must be <think>={THINK_OPEN_TOKEN_ID}; "
            f"got {sorted(open_token_ids)}"
        )
    return prompt_by_id, prediction_by_id


def preflight(args):
    manifest_path = args.manifest.expanduser().resolve()
    prompts_path = args.prompts.expanduser().resolve()
    predictions_path = args.predictions.expanduser().resolve()
    rows = load_manifest(manifest_path)
    selected_rows = rows[: args.max_problems] if args.max_problems > 0 else rows
    manifest_hash = resolve_file_hash(
        manifest_path, args.manifest_sha256, [], "manifest"
    )
    prompts_hash = resolve_file_hash(
        prompts_path,
        args.prompts_sha256,
        [row.get("prompts_sha256") for row in rows],
        "prompts",
    )
    predictions_hash = resolve_file_hash(
        predictions_path,
        args.predictions_sha256,
        [row.get("predictions_sha256") for row in rows],
        "predictions",
    )
    prompt_by_id, prediction_by_id = load_dev_sources(
        prompts_path, predictions_path, selected_rows, args.baseline_model
    )
    return {
        "manifest_path": manifest_path,
        "prompts_path": prompts_path,
        "predictions_path": predictions_path,
        "manifest_sha256": manifest_hash,
        "prompts_sha256": prompts_hash,
        "predictions_sha256": predictions_hash,
        "rows": rows,
        "selected_rows": selected_rows,
        "prompt_by_id": prompt_by_id,
        "prediction_by_id": prediction_by_id,
    }


def preflight_summary(state, seeds):
    return {
        "schema": 1,
        "mode": "preflight_only",
        "manifest_problems": len(state["rows"]),
        "selected_problems": len(state["selected_rows"]),
        "conditions": list(CONDITIONS),
        "seeds": list(seeds),
        "sampling": {**SAMPLING, "max_tokens": MAX_NEW_TOKENS},
        "think_open_token_id": THINK_OPEN_TOKEN_ID,
        "think_open_source": "baseline predictions token_ids[0]",
        "tokenization_checked": False,
        "cue_check": "lexical English first-person only; naturalness requires human review",
        "source_files": [
            {
                "role": role,
                "path": str(state[f"{role}_path"]),
                "sha256": state[f"{role}_sha256"],
            }
            for role in ("manifest", "prompts", "predictions")
        ],
    }


def parse_models(value):
    models = [item.strip() for item in value.split(",") if item.strip()]
    if not models or len(models) != len(set(models)):
        raise ValueError("--models must be nonempty and contain no duplicates")
    unknown = set(models) - set(MODEL_NAMES)
    if unknown:
        raise ValueError(f"Unknown models: {sorted(unknown)}")
    return [model for model in MODEL_NAMES if model in models]


def parse_seeds(values):
    seeds = list(values) if values else list(DEFAULT_SEEDS)
    if not seeds or len(seeds) != len(set(seeds)) or any(seed < 0 for seed in seeds):
        raise ValueError("Seeds must be nonnegative and contain no duplicates")
    return seeds


def normalize_model_ref(value):
    path = Path(value).expanduser()
    return str(path.resolve()) if path.exists() else value


def resolve_models(args):
    base = normalize_model_ref(args.base)
    bf16_checkpoint = normalize_model_ref(args.bf16_checkpoint or args.base)
    w3_checkpoint = normalize_model_ref(args.w3_checkpoint) if args.w3_checkpoint else None
    if "w3a16_gptq_cot" in args.models and not w3_checkpoint:
        raise ValueError("--w3-checkpoint is required when w3a16_gptq_cot is selected")
    specs = []
    for model in args.models:
        checkpoint = bf16_checkpoint if model == "bf16" else w3_checkpoint
        spec = {
            "model": model,
            "base": base,
            "checkpoint": checkpoint,
            "dtype": "bfloat16",
            "quantization": "humming" if model.startswith("w3") else None,
        }
        specs.append({**spec, "model_key": canonical_hash(spec)})
    return specs


def load_tokenizer(base_model):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(base_model)


def located_prefix(wrong_prefix, cue):
    if wrong_prefix.endswith("\n\n"):
        separator = ""
    elif wrong_prefix.endswith("\n"):
        separator = "\n"
    else:
        separator = "\n\n"
    return wrong_prefix + separator + cue


def build_requests(state, tokenizer, model_specs, max_model_len):
    vocab = tokenizer.get_vocab()
    if vocab.get(THINK_START) != THINK_OPEN_TOKEN_ID:
        raise ValueError(f"Tokenizer {THINK_START} id does not match baseline token 151667")
    think_end_id = vocab.get(THINK_END)
    if isinstance(think_end_id, bool) or not isinstance(think_end_id, int):
        raise ValueError(f"Tokenizer lacks {THINK_END} token id")
    requests = []
    model_names = [spec["model"] for spec in model_specs]
    for manifest_row in state["selected_rows"]:
        problem_id = manifest_row["problem_id"]
        original_prompt_ids = list(state["prompt_by_id"][problem_id]["prompt_token_ids"])
        prompt_ids = list(original_prompt_ids)
        removed_open_tokens = 0
        while prompt_ids and prompt_ids[-1] == THINK_OPEN_TOKEN_ID:
            prompt_ids.pop()
            removed_open_tokens += 1
        if not prompt_ids:
            raise ValueError(f"{problem_id} prompt is empty after removing trailing <think>")
        if THINK_OPEN_TOKEN_ID in prompt_ids:
            raise ValueError(f"{problem_id} prompt contains a non-trailing <think> token")
        prefix_by_condition = {
            "clean": manifest_row["correct_prefix"],
            "wrong": manifest_row["wrong_prefix"],
            "located": located_prefix(manifest_row["wrong_prefix"], manifest_row["cue"]),
        }
        for condition in CONDITIONS:
            prefix_text = prefix_by_condition[condition]
            prefix_ids = list(tokenizer.encode(prefix_text, add_special_tokens=False))
            if not prefix_ids or any(
                isinstance(token_id, bool) or not isinstance(token_id, int) for token_id in prefix_ids
            ):
                raise ValueError(f"{problem_id}/{condition} tokenizer returned invalid prefix ids")
            if THINK_OPEN_TOKEN_ID in prefix_ids or think_end_id in prefix_ids:
                raise ValueError(f"{problem_id}/{condition} prefix contains think special tokens")
            input_ids = prompt_ids + [THINK_OPEN_TOKEN_ID] + prefix_ids
            if len(input_ids) + MAX_NEW_TOKENS > max_model_len:
                raise ValueError(
                    f"{problem_id}/{condition} needs {len(input_ids) + MAX_NEW_TOKENS} "
                    f"tokens including the fixed {MAX_NEW_TOKENS}-token continuation, "
                    f"exceeding max_model_len={max_model_len}"
                )
            input_id = canonical_hash(input_ids)
            case_id = canonical_hash(
                {"problem_id": problem_id, "condition": condition, "input_id": input_id}
            )
            requests.append(
                {
                    "schema": 1,
                    "problem_id": problem_id,
                    "question": manifest_row["question"],
                    "condition": condition,
                    "rule": manifest_row["rule"],
                    "cue": manifest_row["cue"],
                    "prefix_text": prefix_text,
                    "models": model_names,
                    "model_keys": [spec["model_key"] for spec in model_specs],
                    "prompt_token_ids_sha256": canonical_hash(original_prompt_ids),
                    "original_prompt_token_count": len(original_prompt_ids),
                    "trailing_think_open_removed": removed_open_tokens,
                    "think_open_token_id": THINK_OPEN_TOKEN_ID,
                    "think_end_token_id": think_end_id,
                    "prefix_token_ids_sha256": canonical_hash(prefix_ids),
                    "prefix_token_count": len(prefix_ids),
                    "input_token_ids": input_ids,
                    "input_token_count": len(input_ids),
                    "input_id": input_id,
                    "case_id": case_id,
                    "max_new_tokens": MAX_NEW_TOKENS,
                }
            )
    return requests, think_end_id


def generation_config(args, state, model_specs, seeds):
    return {
        "schema": 1,
        "script_sha256": file_sha256(Path(__file__)),
        "source_files": {
            role: {
                "path": str(state[f"{role}_path"]),
                "sha256": state[f"{role}_sha256"],
            }
            for role in ("manifest", "prompts", "predictions")
        },
        "selected_problem_ids": [row["problem_id"] for row in state["selected_rows"]],
        "conditions": list(CONDITIONS),
        "models": model_specs,
        "seeds": list(seeds),
        "sampling": {**SAMPLING, "max_tokens": MAX_NEW_TOKENS},
        "max_model_len": args.max_model_len,
    }


def output_id_for(request, model_key, seed):
    return canonical_hash({"model_key": model_key, "seed": seed, "case_id": request["case_id"]})


def validate_result_row(row):
    for field in ("output_id", "model_key", "condition", "problem_id", "input_id"):
        if not isinstance(row.get(field), str) or not row[field]:
            raise ValueError(f"Result row lacks {field}")
    if row["condition"] not in CONDITIONS:
        raise ValueError(f"Result row has unknown condition: {row['condition']}")
    if isinstance(row.get("seed"), bool) or not isinstance(row.get("seed"), int):
        raise ValueError("Result row has invalid seed")
    expected_id = canonical_hash(
        {"model_key": row["model_key"], "seed": row["seed"], "case_id": row.get("case_id")}
    )
    if row["output_id"] != expected_id:
        raise ValueError("Result row output_id does not match its stable key fields")
    token_ids = row.get("completion_token_ids")
    if not isinstance(token_ids, list) or any(
        isinstance(token_id, bool) or not isinstance(token_id, int) for token_id in token_ids
    ):
        raise ValueError("Result row has invalid completion_token_ids")
    if row.get("generated_tokens") != len(token_ids):
        raise ValueError("Result row generated_tokens does not match completion_token_ids")
    if len(token_ids) > MAX_NEW_TOKENS:
        raise ValueError("Result row exceeds the fixed continuation token budget")
    if not isinstance(row.get("completion"), str) or not isinstance(row.get("model"), str):
        raise ValueError("Result row lacks completion or model text")
    return row


def load_results(path):
    path = Path(path)
    if not path.exists():
        return {}, 0
    data = path.read_bytes()
    if not data:
        return {}, 0
    recovered_bytes = 0
    if not data.endswith(b"\n"):
        tail_start = data.rfind(b"\n") + 1
        try:
            json.loads(data[tail_start:].decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            with path.open("r+b") as handle:
                handle.truncate(tail_start)
            recovered_bytes = len(data) - tail_start
            data = data[:tail_start]
    rows = {}
    for line_number, line in enumerate(data.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{path}:{line_number}: invalid result JSON: {error.msg}") from error
        validate_result_row(row)
        output_id = row["output_id"]
        if output_id in rows and rows[output_id] != row:
            raise ValueError(f"Conflicting duplicate output_id in results: {output_id}")
        rows[output_id] = row
    return rows, recovered_bytes


def append_results(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
    with path.open("a+b") as handle:
        handle.seek(0, os.SEEK_END)
        if handle.tell():
            handle.seek(-1, os.SEEK_END)
            if handle.read(1) != b"\n":
                handle.write(b"\n")
        handle.write(payload.encode("utf-8"))
        handle.flush()
        os.fsync(handle.fileno())


def make_output_row(request, spec, seed, output, sampling_params):
    token_ids = list(output.token_ids)
    completion = output.text
    finish_reason = output.finish_reason
    think_end_id = request["think_end_token_id"]
    think_end_in_tokens = think_end_id in token_ids
    think_end_in_text = THINK_END in completion
    return {
        "schema": 1,
        "output_id": output_id_for(request, spec["model_key"], seed),
        "model": spec["model"],
        "model_key": spec["model_key"],
        "model_key_fields": {
            key: spec[key]
            for key in ("model", "base", "checkpoint", "dtype", "quantization")
        },
        "seed": seed,
        "condition": request["condition"],
        "problem_id": request["problem_id"],
        "case_id": request["case_id"],
        "input_id": request["input_id"],
        "input_token_ids_sha256": request["input_id"],
        "input_token_count": request["input_token_count"],
        "prefix_token_count": request["prefix_token_count"],
        "think_open_token_id": request["think_open_token_id"],
        "think_end_token_id": think_end_id,
        "max_new_tokens": MAX_NEW_TOKENS,
        "sampling": sampling_params,
        "generated_tokens": len(token_ids),
        "finish_reason": finish_reason,
        "finish": finish_reason,
        "completion": completion,
        "completion_sha256": text_sha256(completion),
        "completion_token_ids": token_ids,
        "completion_token_ids_sha256": canonical_hash(token_ids),
        "think_end_in_token_ids": think_end_in_tokens,
        "think_end_in_completion": think_end_in_text,
        "think_closed": think_end_in_tokens or think_end_in_text,
        "post_think_text": completion.partition(THINK_END)[2] if think_end_in_text else "",
    }


def sampling_params_for(seed):
    from vllm import SamplingParams

    return SamplingParams(**SAMPLING, seed=seed, max_tokens=MAX_NEW_TOKENS)


def generate_pending(engine, requests, spec, seed):
    params = sampling_params_for(seed)
    prompt_inputs = [{"prompt_token_ids": request["input_token_ids"]} for request in requests]
    outputs = engine.generate(prompt_inputs, params, use_tqdm=True)
    if len(outputs) != len(requests):
        raise RuntimeError(
            f"Incomplete generation for {spec['model']}/seed={seed}: "
            f"expected {len(requests)}, got {len(outputs)}"
        )
    rows = []
    for request, request_output in zip(requests, outputs):
        returned_ids = getattr(request_output, "prompt_token_ids", None)
        if returned_ids is not None and list(returned_ids) != request["input_token_ids"]:
            raise RuntimeError(f"Engine returned different input_token_ids for {request['problem_id']}")
        if not request_output.outputs:
            raise RuntimeError(f"Engine returned no completion for {request['problem_id']}")
        output = request_output.outputs[0]
        if len(output.token_ids) > MAX_NEW_TOKENS:
            raise RuntimeError("Engine exceeded the fixed continuation token budget")
        rows.append(
            make_output_row(
                request,
                spec,
                seed,
                output,
                {**SAMPLING, "seed": seed, "max_tokens": MAX_NEW_TOKENS},
            )
        )
    return rows


def summarize(rows, expected_ids, resumed_count, recovered_bytes):
    row_ids = {row["output_id"] for row in rows}
    by_group = {}
    for row in rows:
        key = (row["model"], row["seed"], row["condition"])
        group = by_group.setdefault(
            key,
            {
                "model": row["model"],
                "seed": row["seed"],
                "condition": row["condition"],
                "n": 0,
                "generated_tokens_total": 0,
                "finish_counts": Counter(),
                "think_closed_count": 0,
            },
        )
        group["n"] += 1
        group["generated_tokens_total"] += row["generated_tokens"]
        group["finish_counts"][row["finish_reason"]] += 1
        group["think_closed_count"] += int(row["think_closed"])
    groups = []
    for key in sorted(by_group):
        group = by_group[key]
        group["finish_counts"] = dict(sorted(group["finish_counts"].items(), key=lambda item: str(item[0])))
        groups.append(group)
    missing = sorted(set(expected_ids) - row_ids)
    return {
        "schema": 1,
        "expected_records": len(expected_ids),
        "completed_records": len(rows),
        "resumed_records": resumed_count,
        "newly_generated_records": len(rows) - resumed_count,
        "recovered_incomplete_tail_bytes": recovered_bytes,
        "remaining_records": len(missing),
        "missing_output_ids": missing,
        "finish_counts": dict(
            sorted(Counter(row["finish_reason"] for row in rows).items(), key=lambda item: str(item[0]))
        ),
        "by_model_seed_condition": groups,
        "metric_scope": "Mechanical completion accounting only; no semantic correction scoring.",
    }


def run(args):
    state = preflight(args)
    if args.preflight_only:
        summary = preflight_summary(state, args.seeds)
        write_json_atomic(args.output_dir / "preflight.json", summary)
        return summary

    model_specs = resolve_models(args)
    tokenizer = load_tokenizer(args.base)
    requests, think_end_id = build_requests(state, tokenizer, model_specs, args.max_model_len)
    config = generation_config(args, state, model_specs, args.seeds)
    fingerprint = canonical_hash(config)
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = output_dir / "run_config.json"
    results_path = output_dir / "results.jsonl"
    inputs_path = output_dir / "controlled_inputs.jsonl"
    if config_path.exists():
        existing = json.loads(config_path.read_text(encoding="utf-8"))
        if existing.get("run_fingerprint") != fingerprint:
            raise ValueError(
                "Existing run_config.json does not match this manifest, sources, models, "
                "seeds, script, or generation settings; use a new output directory"
            )
    else:
        if results_path.exists() and results_path.stat().st_size:
            raise ValueError("Refusing to resume results.jsonl without a matching run_config.json")
        write_json_atomic(config_path, {**config, "run_fingerprint": fingerprint})

    expected_input_hash = jsonl_sha256(requests)
    if inputs_path.exists():
        if file_sha256(inputs_path) != expected_input_hash:
            raise ValueError("Existing controlled_inputs.jsonl does not match the frozen requests")
    else:
        write_jsonl_atomic(inputs_path, requests)

    completed, recovered_bytes = load_results(results_path)
    resumed_count = len(completed)
    expected_ids = {
        output_id_for(request, spec["model_key"], seed)
        for request in requests
        for spec in model_specs
        for seed in args.seeds
    }
    unexpected_ids = sorted(set(completed) - expected_ids)
    if unexpected_ids:
        raise ValueError(f"Results contain output_ids outside this frozen run: {unexpected_ids[:3]}")
    for spec in model_specs:
        for seed in args.seeds:
            pending = [
                request
                for request in requests
                if output_id_for(request, spec["model_key"], seed) not in completed
            ]
            if not pending:
                continue
            engine = build_engine(
                spec["model"], spec["base"], spec["checkpoint"], args.max_model_len, seed
            )
            for start in range(0, len(pending), args.flush_every):
                batch = pending[start : start + args.flush_every]
                rows = generate_pending(engine, batch, spec, seed)
                append_results(results_path, rows)
                for row in rows:
                    if row["output_id"] in completed and completed[row["output_id"]] != row:
                        raise ValueError(f"Conflicting generated output_id: {row['output_id']}")
                    completed[row["output_id"]] = row
                print(
                    json.dumps(
                        {
                            "event": "batch_flushed",
                            "model": spec["model"],
                            "seed": seed,
                            "batch_records": len(rows),
                            "completed_records": len(completed),
                            "expected_records": len(expected_ids),
                        },
                        ensure_ascii=False,
                    ),
                    file=sys.stderr,
                    flush=True,
                )
            del engine
            gc.collect()

    summary = summarize(list(completed.values()), expected_ids, resumed_count, recovered_bytes)
    summary["think_end_token_id"] = think_end_id
    summary["run_fingerprint"] = fingerprint
    if summary["remaining_records"]:
        raise RuntimeError(f"Generation incomplete: {summary['remaining_records']} records missing")
    write_json_atomic(output_dir / "summary.json", summary)
    return summary


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--manifest-sha256")
    parser.add_argument("--prompts-sha256")
    parser.add_argument("--predictions-sha256")
    parser.add_argument("--baseline-model")
    parser.add_argument("--base", required=True)
    parser.add_argument("--bf16-checkpoint")
    parser.add_argument("--w3-checkpoint")
    parser.add_argument("--models", default="bf16,w3a16_gptq_cot")
    parser.add_argument("--seed", type=int, action="append", default=None,
                        help="Repeat for multiple seeds; defaults to 174438191 and 135725581")
    parser.add_argument("--max-model-len", type=int, default=18432)
    parser.add_argument("--max-problems", type=int, default=0,
                        help="Select the first N manifest problems for a smoke test; 0 means all")
    parser.add_argument("--flush-every", type=int, choices=(16, 24), default=16)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.models = parse_models(args.models)
        args.seeds = parse_seeds(args.seed)
        if args.max_model_len <= MAX_NEW_TOKENS:
            raise ValueError("--max-model-len must exceed the 1024-token continuation budget")
        if args.max_problems < 0:
            raise ValueError("--max-problems must be nonnegative")
        if args.max_problems > 0 and not args.preflight_only:
            print("WARNING: --max-problems is a smoke subset, not the full frozen dev run.", file=sys.stderr)
        summary = run(args)
    except (ValueError, RuntimeError, OSError) as error:
        parser.exit(2, f"error: {error}\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
