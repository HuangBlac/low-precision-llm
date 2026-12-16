#!/usr/bin/env python3
"""Run one model/seed condition on a frozen shared-prefix JSONL manifest."""

import argparse
from collections import Counter
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import sys


_EVAL_DIRECTORY = str(Path(__file__).resolve().parent)
_ADDED_EVAL_DIRECTORY = _EVAL_DIRECTORY not in sys.path
if _ADDED_EVAL_DIRECTORY:
    sys.path.insert(0, _EVAL_DIRECTORY)
try:
    from run_v3_phase1_behavior import build_engine
    from run_vllm_overthinking import fingerprint, read_json, render_problem, write_json
finally:
    if _ADDED_EVAL_DIRECTORY:
        sys.path.remove(_EVAL_DIRECTORY)


MODEL_NAMES = ("bf16", "w3a16_gptq_cot")
THINK_OPEN_TOKEN_ID = 151667
THINK_START = "<think>"
THINK_END = "</think>"
SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20}
SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
SPECIAL_TEXT_RE = re.compile(r"<\|[^<>\r\n]*\|>")


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_ids(token_ids):
    return hashlib.sha256(json.dumps(token_ids).encode("utf-8")).hexdigest()


def normalize_sha256(value):
    if not isinstance(value, str) or not SHA256_RE.fullmatch(value):
        raise ValueError("--sha256 must be a 64-character hexadecimal sha256")
    return value.lower()


def load_manifest(path, expected_sha256):
    path = Path(path)
    data = path.read_bytes()
    actual_sha256 = hashlib.sha256(data).hexdigest()
    expected_sha256 = normalize_sha256(expected_sha256)
    if actual_sha256 != expected_sha256:
        raise ValueError(
            f"Manifest sha256 mismatch: expected {expected_sha256}, got {actual_sha256}"
        )
    try:
        lines = data.decode("utf-8").splitlines()
    except UnicodeDecodeError as error:
        raise ValueError(f"Manifest is not valid UTF-8: {path}") from error
    rows = []
    seen = set()
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{path}:{line_number}: invalid JSON: {error.msg}") from error
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_number}: expected a JSON object")
        for field in ("problem_id", "question", "prefix"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f"{path}:{line_number}: needs a nonempty string {field}")
        if row["problem_id"] in seen:
            raise ValueError(f"Duplicate problem_id in manifest: {row['problem_id']}")
        seen.add(row["problem_id"])
        rows.append(row)
    if not rows:
        raise ValueError("Manifest contains no problems")
    return rows, actual_sha256


def load_tokenizer(base_model):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(base_model)


def valid_token_ids(values):
    return isinstance(values, list) and all(
        isinstance(value, int) and not isinstance(value, bool) for value in values
    )


def special_token_ids(tokenizer, vocab):
    special_ids = {THINK_OPEN_TOKEN_ID}
    for value in getattr(tokenizer, "all_special_ids", []) or []:
        if isinstance(value, int) and not isinstance(value, bool):
            special_ids.add(value)
    close_id = vocab.get(THINK_END)
    if isinstance(close_id, int) and not isinstance(close_id, bool):
        special_ids.add(close_id)
    return special_ids


def contains_special_text(text, tokenizer):
    if THINK_START in text or THINK_END in text or SPECIAL_TEXT_RE.search(text):
        return True
    return any(
        isinstance(token, str) and token and token in text
        for token in (getattr(tokenizer, "all_special_tokens", []) or [])
    )


def build_requests(rows, tokenizer, max_tokens, max_model_len):
    vocab = tokenizer.get_vocab()
    if vocab.get(THINK_START) != THINK_OPEN_TOKEN_ID:
        raise ValueError(f"Tokenizer {THINK_START} id does not match baseline token 151667")
    newline_ids = list(tokenizer.encode("\n", add_special_tokens=False))
    if not valid_token_ids(newline_ids) or not newline_ids:
        raise ValueError("Tokenizer returned invalid newline token ids")
    forbidden_ids = special_token_ids(tokenizer, vocab)
    if forbidden_ids.intersection(newline_ids):
        raise ValueError("Tokenizer newline encoding contains a special token")
    requests = []
    for row in rows:
        rendered = render_problem(
            {
                "unique_id": row["problem_id"],
                "problem": row["question"],
                "level": 0,
                "subject": "",
                "answer": "",
            },
            tokenizer,
        )
        prompt_text = rendered.get("prompt")
        prompt_ids = rendered.get("prompt_token_ids")
        if not isinstance(prompt_text, str) or not valid_token_ids(prompt_ids):
            raise ValueError(f"{row['problem_id']}: render_problem returned an invalid prompt")
        auto_think = re.search(re.escape(THINK_START) + r"\n*$", prompt_text)
        if auto_think:
            prompt_text = prompt_text[: auto_think.start()]
            prompt_ids = list(tokenizer.encode(prompt_text, add_special_tokens=False))
        if not prompt_ids or THINK_OPEN_TOKEN_ID in prompt_ids:
            raise ValueError(f"{row['problem_id']}: prompt is empty or contains an extra <think>")
        prefix_ids = list(tokenizer.encode(row["prefix"], add_special_tokens=False))
        if not valid_token_ids(prefix_ids) or not prefix_ids:
            raise ValueError(f"{row['problem_id']}: tokenizer returned invalid prefix ids")
        if contains_special_text(row["prefix"], tokenizer) or forbidden_ids.intersection(prefix_ids):
            raise ValueError(f"{row['problem_id']}: prefix must not contain special tokens")
        input_ids = [*prompt_ids, THINK_OPEN_TOKEN_ID, *newline_ids, *prefix_ids]
        if len(input_ids) + max_tokens > max_model_len:
            raise ValueError(
                f"{row['problem_id']} needs {len(input_ids) + max_tokens} tokens including "
                f"the fixed {max_tokens}-token generation, exceeding max_model_len={max_model_len}"
            )
        requests.append(
            {
                "problem_id": row["problem_id"],
                "input_token_ids": input_ids,
                "input_sha256": sha256_ids(input_ids),
                "prompt_tokens": len(input_ids),
            }
        )
    return requests


def requests_sha256(requests):
    return fingerprint(
        [
            {
                "problem_id": request["problem_id"],
                "input_sha256": request["input_sha256"],
                "prompt_tokens": request["prompt_tokens"],
            }
            for request in requests
        ]
    )


def normalize_model_ref(value):
    path = Path(value).expanduser()
    return str(path.resolve()) if path.exists() else value


def generation_config(args, manifest_path, manifest_sha256, requests):
    return {
        "schema": 1,
        "script_sha256": file_sha256(Path(__file__)),
        "manifest": {"path": str(manifest_path), "sha256": manifest_sha256},
        "base": normalize_model_ref(args.base),
        "checkpoint": normalize_model_ref(args.checkpoint),
        "model": args.model,
        "dtype": "bfloat16",
        "quantization": "humming" if args.model.startswith("w3") else None,
        "seed": args.seed,
        "max_tokens": args.max_tokens,
        "max_model_len": args.max_model_len,
        "batch_size": args.batch_size,
        "sampling": {
            **SAMPLING,
            "seed": args.seed,
            "max_tokens": args.max_tokens,
            "skip_special_tokens": False,
        },
        "think_open_token_id": THINK_OPEN_TOKEN_ID,
        "requests_sha256": requests_sha256(requests),
        "field_definitions": {
            "prompt_tokens": "complete vLLM input token count, including prefix",
            "input_sha256": "sha256 of json.dumps(input_token_ids).encode('utf-8')",
            "output": "completion text with special tokens retained",
            "token_ids": "generated token ids",
        },
    }


@contextmanager
def output_lock(output_dir):
    with (output_dir / ".run.lock").open("a", encoding="utf-8") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def ensure_run_config(output_dir, config, predictions_path):
    config_path = output_dir / "run_config.json"
    expected = {**config, "run_fingerprint": fingerprint(config)}
    if config_path.exists():
        if read_json(config_path) != expected:
            raise ValueError(
                "Existing run_config.json does not match this manifest, tokenizer inputs, "
                "model, seed, script, or generation settings; use a new --out directory"
            )
    else:
        if predictions_path.exists() and predictions_path.stat().st_size:
            raise ValueError("Refusing to resume predictions.jsonl without run_config.json")
        write_json(config_path, expected)
    return expected["run_fingerprint"]


def validate_prediction(row, expected, args):
    if not isinstance(row, dict):
        raise ValueError("Prediction row must be a JSON object")
    problem_id = row.get("problem_id")
    if problem_id not in expected:
        raise ValueError(f"Prediction problem_id is outside this run: {problem_id}")
    request = expected[problem_id]
    if row.get("model") != args.model or row.get("seed") != args.seed:
        raise ValueError(f"Prediction model/seed mismatch for {problem_id}")
    if row.get("prompt_tokens") != request["prompt_tokens"]:
        raise ValueError(f"Prediction prompt_tokens mismatch for {problem_id}")
    if row.get("input_sha256") != request["input_sha256"]:
        raise ValueError(f"Prediction input_sha256 mismatch for {problem_id}")
    if not isinstance(row.get("output"), str) or not isinstance(row.get("finish_reason"), str):
        raise ValueError(f"Prediction lacks output or finish_reason for {problem_id}")
    token_ids = row.get("token_ids")
    if not valid_token_ids(token_ids):
        raise ValueError(f"Prediction has invalid token_ids for {problem_id}")
    if row.get("generated_tokens") != len(token_ids):
        raise ValueError(f"Prediction generated_tokens mismatch for {problem_id}")
    if len(token_ids) > args.max_tokens:
        raise ValueError(f"Prediction exceeds max_tokens for {problem_id}")


def load_predictions(path, requests, args):
    path = Path(path)
    if not path.exists():
        return {}, 0
    data = path.read_bytes()
    if not data:
        return {}, 0
    expected = {request["problem_id"]: request for request in requests}
    recovered_bytes = 0
    if not data.endswith(b"\n"):
        tail_start = data.rfind(b"\n") + 1
        try:
            json.loads(data[tail_start:].decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            with path.open("r+b") as handle:
                handle.truncate(tail_start)
                handle.flush()
                os.fsync(handle.fileno())
            recovered_bytes = len(data) - tail_start
            data = data[:tail_start]
    completed = {}
    for line_number, line in enumerate(data.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{path}:{line_number}: invalid prediction JSON: {error.msg}") from error
        validate_prediction(row, expected, args)
        problem_id = row["problem_id"]
        if problem_id in completed:
            raise ValueError(f"Duplicate prediction for problem_id: {problem_id}")
        completed[problem_id] = row
    return completed, recovered_bytes


def append_predictions(path, rows):
    if not rows:
        return
    payload = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
    ).encode("utf-8")
    with Path(path).open("a+b") as handle:
        handle.seek(0, os.SEEK_END)
        if handle.tell():
            handle.seek(-1, os.SEEK_END)
            if handle.read(1) != b"\n":
                handle.write(b"\n")
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def make_predictions(engine, batch, args):
    from vllm import SamplingParams

    params = SamplingParams(
        **SAMPLING,
        seed=args.seed,
        max_tokens=args.max_tokens,
        skip_special_tokens=False,
    )
    prompt_inputs = [{"prompt_token_ids": request["input_token_ids"]} for request in batch]
    outputs = engine.generate(prompt_inputs, params, use_tqdm=True)
    if len(outputs) != len(batch):
        raise RuntimeError(f"Incomplete generation: expected {len(batch)}, got {len(outputs)}")
    rows = []
    for request, request_output in zip(batch, outputs):
        returned_ids = getattr(request_output, "prompt_token_ids", None)
        if returned_ids is not None and list(returned_ids) != request["input_token_ids"]:
            raise RuntimeError(f"Engine returned different input tokens for {request['problem_id']}")
        if len(request_output.outputs) != 1:
            raise RuntimeError(f"Engine returned no unique completion for {request['problem_id']}")
        output = request_output.outputs[0]
        token_ids = list(output.token_ids)
        if not valid_token_ids(token_ids) or len(token_ids) > args.max_tokens:
            raise RuntimeError(f"Engine returned invalid token_ids for {request['problem_id']}")
        if not isinstance(output.text, str) or not isinstance(output.finish_reason, str):
            raise RuntimeError(f"Engine returned invalid output text for {request['problem_id']}")
        rows.append(
            {
                "problem_id": request["problem_id"],
                "model": args.model,
                "seed": args.seed,
                "prompt_tokens": request["prompt_tokens"],
                "input_sha256": request["input_sha256"],
                "output": output.text,
                "generated_tokens": len(token_ids),
                "finish_reason": output.finish_reason,
                "token_ids": token_ids,
            }
        )
    return rows


def summarize(completed, requests, args, manifest_sha256, run_fingerprint,
              resumed_predictions, recovered_bytes, predictions_path):
    lengths = [row["generated_tokens"] for row in completed.values()]
    prompt_lengths = [row["prompt_tokens"] for row in completed.values()]
    return {
        "schema": 1,
        "status": "complete",
        "model": args.model,
        "seed": args.seed,
        "manifest_sha256": manifest_sha256,
        "num_problems": len(requests),
        "num_predictions": len(completed),
        "prompt_tokens": {
            "min": min(prompt_lengths),
            "mean": statistics.mean(prompt_lengths),
            "max": max(prompt_lengths),
        },
        "generated_tokens": {
            "total": sum(lengths),
            "mean": statistics.mean(lengths),
            "min": min(lengths),
            "max": max(lengths),
        },
        "finish_reason_counts": dict(sorted(Counter(
            row["finish_reason"] for row in completed.values()
        ).items())),
        "resumed_predictions": resumed_predictions,
        "recovered_partial_bytes": recovered_bytes,
        "predictions_sha256": file_sha256(predictions_path),
        "run_fingerprint": run_fingerprint,
    }


def run(args):
    manifest_path = args.manifest.expanduser().resolve()
    rows, manifest_sha256 = load_manifest(manifest_path, args.sha256)
    output_dir = args.out.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "predictions.jsonl"
    with output_lock(output_dir):
        tokenizer = load_tokenizer(args.base)
        requests = build_requests(rows, tokenizer, args.max_tokens, args.max_model_len)
        config = generation_config(args, manifest_path, manifest_sha256, requests)
        run_fingerprint = ensure_run_config(output_dir, config, predictions_path)
        completed, recovered_bytes = load_predictions(predictions_path, requests, args)
        resumed_predictions = len(completed)
        pending = [request for request in requests if request["problem_id"] not in completed]
        if pending:
            engine = build_engine(
                args.model, args.base, args.checkpoint, args.max_model_len, args.seed
            )
            for start in range(0, len(pending), args.batch_size):
                batch = pending[start : start + args.batch_size]
                new_rows = make_predictions(engine, batch, args)
                append_predictions(predictions_path, new_rows)
                for row in new_rows:
                    completed[row["problem_id"]] = row
                print(
                    json.dumps(
                        {
                            "event": "batch_flushed",
                            "model": args.model,
                            "seed": args.seed,
                            "batch_records": len(new_rows),
                            "completed_records": len(completed),
                            "expected_records": len(requests),
                        }
                    ),
                    file=sys.stderr,
                    flush=True,
                )
        if len(completed) != len(requests):
            raise RuntimeError(f"Generation incomplete: {len(requests) - len(completed)} rows missing")
        summary = summarize(
            completed, requests, args, manifest_sha256, run_fingerprint,
            resumed_predictions, recovered_bytes, predictions_path,
        )
        write_json(output_dir / "summary.json", summary)
        return summary


def positive_int(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def seed_int(value):
    value = int(value)
    if not 0 <= value < 2**32:
        raise argparse.ArgumentTypeError("must be in [0, 2**32)")
    return value


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--base", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model", choices=MODEL_NAMES, required=True)
    parser.add_argument("--seed", type=seed_int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-tokens", type=positive_int, default=256)
    parser.add_argument("--max-model-len", type=positive_int, default=18432)
    parser.add_argument("--batch-size", type=positive_int, default=32)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    run(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
