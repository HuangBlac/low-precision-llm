#!/usr/bin/env python3
"""Compare BF16, GPTQ and AWQ reasoning on a fixed MATH-500 subset.

Colab: bash setup_colab.sh
        /content/.overthinking-venvs/infer/bin/python run_vllm_overthinking.py --smoke

Use --output-dir on persistent storage to resume after a Colab reset. The
smoke and full runs default to different directories. Wall time and throughput
measure LLM.generate, including prefill and detokenization, after engine startup.
"""
import argparse
from collections import defaultdict
import fcntl
import gc
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import subprocess
import sys
import tempfile
import time


GROUPS = ("bf16", "w4a16_gptq", "w4a16_awq", "w3a16_gptq", "w3a16_gptq_cot")
COT_GROUP = GROUPS[-1]
MATH_DATASET = "HuggingFaceH4/MATH-500"
COT_DATASET = "SevenAIGmbH/MATH-lighteval"
COT_REVISION = "a0a04f94eeec05101d92e7c621af0561e3e6e476"
WIKI_DATASET = "Salesforce/wikitext"
WIKI_CONFIG = "wikitext-2-raw-v1"
DEFAULT_SEED = 174438191
MAX_MODEL_LEN = 18432
CALIB_LEN = 2048
THINK_END = "</think>"
THINK_START = "<think>"
INSTRUCTION = r"Solve the problem and put your final answer in \boxed{...}."
HEDGE = re.compile(
    r"\b(?:wait\s+a\s+second|let\s+me\s+double-check|hold\s+on|alternatively|wait)\b",
    re.IGNORECASE,
)
BOX = re.compile(r"\\boxed\s*\{")
BRACES = re.compile(r"\\[{}]|[{}]")
RATE_FIELDS = {
    "correct_complete_rate": "correct_complete",
    "unclosed_truncation_rate": "unclosed_truncation",
    "post_think_truncation_rate": "post_think_truncation",
    "repetition_loop_rate": "repetition_loop",
    "intermediate_correct_but_failed_rate": "intermediate_correct_but_failed",
}


def json_text(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def fingerprint(value):
    return hashlib.sha256(json_text(value).encode("utf-8")).hexdigest()


def atomic_write(path, text):
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    atomic_write(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def read_rows(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_rows(path, rows):
    atomic_write(path, "".join(json_text(row) + "\n" for row in rows))


def last_boxed(text):
    start = None
    for match in BOX.finditer(text):
        start = match.end()
    if start is None:
        return None
    depth = 1
    for match in BRACES.finditer(text, start):
        brace = match.group()
        depth += (brace == "{") - (brace == "}")
        if depth == 0:
            return text[start:match.start()].strip() or None
    return None


def answers_equal(gold, prediction):
    if not prediction:
        return False
    gold, prediction = (s.strip().strip("$").strip() for s in (gold, prediction))
    if gold == prediction:
        return True
    from math_verify import LatexExtractionConfig, parse, verify

    config = (LatexExtractionConfig(),)
    references = parse(r"\[" + gold + r"\]", extraction_config=config,
                       fallback_mode="no_fallback", extraction_mode="first_match")
    predicted = parse(r"\[" + prediction + r"\]", extraction_config=config,
                      fallback_mode="no_fallback", extraction_mode="first_match")
    return bool(references and predicted and verify(references, predicted))


def repetition_start(token_ids):
    """Return the first window's starting index for a pair of triggering windows."""
    previous = None
    for start in range(0, len(token_ids) - 127, 64):
        repeats = defaultdict(list)
        triggered = False
        for offset in range(start, start + 121):
            gram = tuple(token_ids[offset:offset + 8])
            starts = repeats[gram]
            if not starts or offset - starts[-1] >= 8:
                starts.append(offset)
                if len(starts) == 3:
                    triggered = True
                    break
        if triggered and previous == start - 64:
            return previous
        previous = start if triggered else None
    return None


def think_token_count(tokenizer, ids, marker, prefix, closed):
    if not closed:
        return len(ids)
    if marker in ids:
        return ids.index(marker)
    # Some compatible templates emit the closing tag as several tokens, or
    # share a token between the tag and adjacent text.
    low, high = 0, len(ids)
    while low < high:
        mid = (low + high + 1) // 2
        decoded = tokenizer.decode(ids[:mid], skip_special_tokens=False,
                                   clean_up_tokenization_spaces=False)
        if len(decoded) <= len(prefix):
            low = mid
        else:
            high = mid - 1
    return low


def diagnose(problem, completion, tokenizer, open_id, close_id):
    ids = list(completion.token_ids)
    thinking, closing, final = completion.text.partition(THINK_END)
    think_count = think_token_count(tokenizer, ids, close_id, thinking, bool(closing))
    thinking = thinking.removeprefix(THINK_START)
    think_start = int(bool(ids) and ids[0] == open_id)
    loop = repetition_start(ids[think_start:think_count])
    finish = completion.finish_reason
    boxed = last_boxed(final)
    correct = bool(closing and finish == "stop" and answers_equal(problem["answer"], boxed))
    gold = problem["answer"].strip()
    left_boundary = r"(?<![\w.])" if gold and gold[0].isalnum() else ""
    right_boundary = r"(?!\w|\.\d)" if gold and gold[-1].isalnum() else ""
    hit = re.search(left_boundary + re.escape(gold) + right_boundary, thinking) if gold else None
    return {
        "problem_id": problem["problem_id"],
        "completion": completion.text,
        "token_ids": ids,
        "finish_reason": finish,
        "stop_reason": completion.stop_reason,
        "generated_tokens": len(ids),
        "thinking_tokens": think_count - think_start,
        "boxed_answer": boxed,
        "think_closed": bool(closing),
        "correct_complete": correct,
        "unclosed_truncation": finish == "length" and not closing,
        "post_think_truncation": finish == "length" and bool(closing),
        "repetition_loop": loop is not None,
        "loop_start_thinking_token": loop,
        "hedge_count": len(HEDGE.findall(thinking)),
        "first_gold_match_char": hit.start() if hit else None,
        "intermediate_correct_but_failed": hit is not None and not correct,
    }


def percentile(sorted_values, p):
    position = (len(sorted_values) - 1) * p
    lower, upper = math.floor(position), math.ceil(position)
    return sorted_values[lower] + (position - lower) * (
        sorted_values[upper] - sorted_values[lower]
    )


def summarize(rows):
    lengths = sorted(row["generated_tokens"] for row in rows)
    metadata = rows[0]["group_run"]
    wall_time = metadata["wall_time_s"]
    return {
        "num_problems": len(rows),
        **{name: statistics.mean(row[field] for row in rows)
           for name, field in RATE_FIELDS.items()},
        "hedge_count_mean": statistics.mean(row["hedge_count"] for row in rows),
        "mean_tokens": statistics.mean(lengths),
        "p50_tokens": percentile(lengths, 0.50),
        "p95_tokens": percentile(lengths, 0.95),
        "wall_time_s": wall_time,
        "throughput_tok_s": sum(lengths) / wall_time,
        "gpu": metadata["gpu"],
        "cuda": metadata["cuda"],
        "quantization_backend": metadata["quantization_backend"],
        "checkpoint": metadata["checkpoint"],
    }


def render_problem(row, tokenizer):
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": row["problem"] + "\n\n" + INSTRUCTION}],
        tokenize=False, add_generation_prompt=True, enable_thinking=True,
    )
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    return {
        "problem_id": row["unique_id"],
        "level": int(row["level"]),
        "subject": row["subject"],
        "problem": row["problem"],
        "answer": row["answer"],
        "prompt": prompt,
        "prompt_token_ids": ids,
    }


def select_eval(rows, count, seed):
    rng = random.Random(seed)
    selected = []
    for levels in ((4, 5), (3,), (2,), (1,)):
        pool = sorted((row for row in rows if int(row["level"]) in levels),
                      key=lambda row: row["unique_id"])
        rng.shuffle(pool)
        selected.extend(pool)
    if len(selected) < count:
        raise RuntimeError(f"MATH-500 only supplied {len(selected)} eligible problems")
    return selected[:count]


def check_prompt_lengths(prompts, max_tokens):
    for problem in prompts:
        if len(problem["prompt_token_ids"]) + max_tokens > MAX_MODEL_LEN:
            raise RuntimeError(
                f"{problem['problem_id']} exceeds max_model_len={MAX_MODEL_LEN} "
                f"with a full {max_tokens}-token generation budget"
            )


def general_calibration(job):
    from datasets import load_dataset
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(job["model"], revision=job["revision"])
    if job.get("calibration_file"):
        source = load_dataset("parquet", data_files=job["calibration_file"],
                              split="train", streaming=True)
    else:
        options = {}
        if job["spec"].get("calibration_revision") is not None:
            options["revision"] = job["spec"]["calibration_revision"]
        source = load_dataset(WIKI_DATASET, WIKI_CONFIG, split="train", streaming=True, **options)
    write_general_blocks(job, tokenizer, source)


def write_general_blocks(job, tokenizer, source):
    # Keep the source prose in order within each block. Select disjoint blocks
    # with the experiment seed and use the same tokens in all general-text groups.
    count = job["calib_samples"]
    blocks, pending = [], []
    for row in source:
        if not row["text"].strip():
            continue
        pending.extend(tokenizer.encode(row["text"] + "\n", add_special_tokens=False))
        while len(pending) >= CALIB_LEN:
            blocks.append(pending[:CALIB_LEN])
            del pending[:CALIB_LEN]
        if len(blocks) >= 2 * count:
            break
    if len(blocks) < 2 * count:
        raise RuntimeError("WikiText did not yield enough 2048-token calibration blocks")
    chosen = random.Random(job["seed"]).sample(range(len(blocks)), count)
    write_rows(Path(job["general_calibration"]), (
        {"source": WIKI_DATASET, "block": index, "input_ids": blocks[index]}
        for index in chosen
    ))


def calibration_blocks(trajectories, eos_id, count):
    """Pack generated BF16 reasoning into disjoint 2048-token blocks."""
    packed = []
    for trajectory in trajectories:
        packed.extend(trajectory["thinking_token_ids"])
        if eos_id is not None:
            packed.append(eos_id)
    return [packed[start:start + CALIB_LEN]
            for start in range(0, min(len(packed) // CALIB_LEN, count) * CALIB_LEN, CALIB_LEN)]


def make_engine(job, group, model):
    from vllm import LLM

    options = {}
    if group.startswith("w3"):
        if any(os.environ.get(key) for key in (
            "VLLM_HUMMING_ONLINE_QUANT_CONFIG", "VLLM_HUMMING_INPUT_QUANT_CONFIG",
        )):
            raise RuntimeError("Unset Humming quantization overrides for W3A16")
        options["quantization"] = "humming"
    elif group != "bf16":
        options["quantization"] = "compressed-tensors"
    if group == "bf16":
        options["revision"] = job["revision"]
    return LLM(
        model=model,
        tokenizer=job["model"],
        tokenizer_revision=job["revision"],
        dtype="bfloat16",
        max_model_len=MAX_MODEL_LEN,
        gpu_memory_utilization=0.90,
        kv_cache_dtype="auto",  # model dtype (BF16)
        enforce_eager=job["enforce_eager"],
        max_num_seqs=job["max_num_seqs"],
        enable_prefix_caching=False,
        generation_config="vllm",
        seed=job["seed"],
        **options,
    )


def generate(engine, problems, params):
    prompts = [{"prompt_token_ids": item["prompt_token_ids"]} for item in problems]
    started = time.perf_counter()
    outputs = engine.generate(prompts, sampling_params=params)
    elapsed = time.perf_counter() - started
    if len(outputs) != len(problems):
        raise RuntimeError(f"vLLM returned {len(outputs)} completions for {len(problems)} prompts")
    for problem, output in zip(problems, outputs, strict=True):
        if output.prompt_token_ids != problem["prompt_token_ids"] or not output.finished:
            raise RuntimeError(f"Incomplete or mismatched output for {problem['problem_id']}")
    return [output.outputs[0] for output in outputs], elapsed


def cot_candidates(job, tokenizer):
    from datasets import load_dataset

    if job.get("cot_dataset_file"):
        data = load_dataset("parquet", data_files=job["cot_dataset_file"], split="train")
    else:
        data = load_dataset(COT_DATASET, split="train", revision=COT_REVISION)
    return select_cot_candidates(job, tokenizer, data)


def select_cot_candidates(job, tokenizer, data):
    def problem_key(text):
        return "".join(text.split())

    seen = {problem_key(item["problem"]) for item in read_rows(Path(job["prompts"]))}
    indexes = list(range(len(data)))
    random.Random(job["seed"]).shuffle(indexes)
    candidates = []
    for index in indexes:
        row = data[index]
        key = problem_key(row["problem"])
        level = re.fullmatch(r"Level ([1-5])", row["level"] or "")
        answer = last_boxed(row["solution"])
        if key in seen or level is None or answer is None:
            continue
        prompt = render_problem({
            "unique_id": f"math_train/{index}", "problem": row["problem"],
            "subject": row["type"], "level": level[1], "answer": answer,
        }, tokenizer)
        if len(prompt["prompt_token_ids"]) + job["max_tokens"] > MAX_MODEL_LEN:
            continue
        seen.add(key)
        candidates.append(prompt)
        if len(candidates) == job["spec"]["cot_max_problems"]:
            break
    return candidates


def generate_cot(job, engine, tokenizer, params, open_id, close_id):
    candidates = cot_candidates(job, tokenizer)
    count = job["calib_samples"]
    file = Path(job["cot_calibration"])
    trajectories = []
    batch_size = job["max_num_seqs"]
    for start in range(0, len(candidates), batch_size):
        prompts = candidates[start:start + batch_size]
        completions, _ = generate(engine, prompts, params)
        for prompt, completion in zip(prompts, completions, strict=True):
            row = diagnose(prompt, completion, tokenizer, open_id, close_id)
            if row["correct_complete"] and row["thinking_tokens"] > 0:
                stop = think_token_count(tokenizer, row["token_ids"], close_id,
                                         completion.text.partition(THINK_END)[0], True)
                start_token = int(row["token_ids"][0] == open_id)
                trajectories.append({
                    "problem_id": row["problem_id"],
                    "level": prompt["level"],
                    "problem": prompt["problem"],
                    "answer": prompt["answer"],
                    "completion": row["completion"],
                    "thinking_token_ids": row["token_ids"][start_token:stop],
                    "run_id": job["run_id"],
                })
        blocks = calibration_blocks(trajectories, tokenizer.eos_token_id, count)
        print(f"CoT calibration: {len(trajectories)} complete correct trajectories, "
              f"{len(blocks)}/{count} blocks after {start + len(prompts)} problems", flush=True)
        if len(blocks) == count:
            write_rows(file, trajectories)
            return
    # Keep the verified trajectories for inspection even when the pool is exhausted.
    write_rows(file, trajectories)
    raise RuntimeError(f"Only {len(blocks) if candidates else 0}/{count} CoT calibration "
                       f"blocks available after {len(candidates)} MATH training problems")


def inference_worker(job, group, model, cot=False):
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    import torch
    from transformers import AutoTokenizer, GenerationConfig
    from vllm import SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(job["model"], revision=job["revision"])
    open_id = tokenizer.get_vocab().get(THINK_START)
    close_id = tokenizer.get_vocab().get(THINK_END)
    try:
        eos = GenerationConfig.from_pretrained(job["model"], revision=job["revision"]).eos_token_id
    except OSError:
        eos = tokenizer.eos_token_id
    stop_ids = eos if isinstance(eos, list) else ([] if eos is None else [eos])
    params = SamplingParams(
        temperature=0.6, top_p=0.95, top_k=20,
        max_tokens=job["max_tokens"], seed=job["seed"],
        skip_special_tokens=False, stop_token_ids=stop_ids,
    )
    engine = make_engine(job, group, model)
    if cot:
        generate_cot(job, engine, tokenizer, params, open_id, close_id)
        return

    prompts = read_rows(Path(job["prompts"]))
    completions, wall_time = generate(engine, prompts, params)
    rows = [dict(diagnose(problem, output, tokenizer, open_id, close_id),
                 run_id=job["run_id"], group=group)
            for problem, output in zip(prompts, completions, strict=True)]
    rows[0]["group_run"] = {
        "wall_time_s": wall_time,
        "gpu": torch.cuda.get_device_name(0),
        "cuda": torch.version.cuda,
        "quantization_backend": engine.model_config.quantization,
        "checkpoint": model,
    }
    # A complete group, with its timing, is published in one atomic update.
    write_rows(Path(job["output_dir"]) / f"predictions_{group}.jsonl", rows)


def validate_checkpoint(path, bits):
    from safetensors import safe_open

    config = read_json(path / "config.json")["quantization_config"]
    schemes = list(config["config_groups"].values())
    if config["quant_method"] != "compressed-tensors" or config["format"] != "pack-quantized":
        raise RuntimeError(f"{path} is not a packed compressed-tensors checkpoint")
    if len(schemes) != 1:
        raise RuntimeError(f"Unexpected number of quantization schemes in {path}")
    scheme = schemes[0]
    weights = scheme["weights"]
    if (weights["num_bits"], weights["group_size"], weights["type"],
        weights["symmetric"]) != (bits, 128, "int", True) or scheme.get("input_activations"):
        raise RuntimeError(f"Unexpected quantization scheme in {path}")
    index = path / "model.safetensors.index.json"
    shards = (sorted(set(read_json(index)["weight_map"].values())) if index.exists()
              else ["model.safetensors"])
    shapes = {}
    for shard in shards:
        with safe_open(path / shard, framework="pt", device="cpu") as handle:
            for name in handle.keys():
                if name.endswith((".weight_packed", ".weight_scale")):
                    shapes[name] = handle.get_slice(name).get_shape()
    packed = {key.removesuffix(".weight_packed"): shape for key, shape in shapes.items()
              if key.endswith(".weight_packed")}
    if not packed:
        raise RuntimeError(f"No packed tensors in {path}")
    for name, shape in packed.items():
        rows, groups = shapes[f"{name}.weight_scale"]
        if shape != [rows, groups * 128 * bits // 32]:
            raise RuntimeError(f"Unexpected packed weight shape {shape} for {name}")


def quantize_worker(job, group, destination, recipe_id):
    import torch
    from datasets import Dataset
    from llmcompressor import oneshot
    from llmcompressor.modifiers.gptq import GPTQModifier
    from llmcompressor.modifiers.quantization import QuantizationModifier
    from llmcompressor.modifiers.transform.awq import AWQModifier
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    set_seed(job["spec"].get("quant_seed", job["seed"]))
    count = job["calib_samples"]
    tokenizer = AutoTokenizer.from_pretrained(job["model"], revision=job["revision"])
    if group == COT_GROUP:
        rows = read_rows(Path(job["cot_calibration"]))
        blocks = calibration_blocks(rows, tokenizer.eos_token_id, count)
    else:
        rows = read_rows(Path(job["general_calibration"]))
        blocks = [row["input_ids"] for row in rows]
    if len(blocks) != count or any(len(block) != CALIB_LEN for block in blocks):
        raise RuntimeError(f"{group} requires exactly {count} calibration blocks of {CALIB_LEN} tokens")
    dataset = Dataset.from_dict({
        "input_ids": blocks,
        "attention_mask": [[1] * CALIB_LEN for _ in blocks],
    })
    bits = 3 if group.startswith("w3") else 4
    scheme = {"targets": ["Linear"], "weights": {
        "num_bits": bits, "type": "int", "strategy": "group", "group_size": 128,
        "symmetric": True,
    }}
    config = {"config_groups": {"group_0": scheme}, "ignore": ["lm_head"]}
    if group == "w4a16_awq":
        recipe = [AWQModifier(), QuantizationModifier(**config)]
    else:
        # Both GPTQ bitwidths use the same ordering. Humming reads dense packed INT3.
        recipe = GPTQModifier(actorder=None, **config)
    model = AutoModelForCausalLM.from_pretrained(
        job["model"], revision=job["revision"], dtype=torch.bfloat16,
    )
    if getattr(model.config, "quantization_config", None) is not None:
        raise RuntimeError("--model must point to an unquantized base checkpoint")
    print(f"Quantizing {group} with {count} x {CALIB_LEN} tokens", flush=True)
    oneshot(
        model=model, processor=tokenizer, recipe=recipe, dataset=dataset,
        max_seq_length=CALIB_LEN, num_calibration_samples=count,
        shuffle_calibration_samples=False, pipeline="sequential",
        sequential_offload_device="cpu",
    )
    destination = Path(destination)
    model.save_pretrained(destination, save_compressed=True)
    tokenizer.save_pretrained(destination)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    validate_checkpoint(destination, bits)
    write_json(destination / "overthinking_export.json", {
        "recipe_id": recipe_id, "group": group, "bits": bits, "group_size": 128,
        "calib_samples": count, "calib_seq_len": CALIB_LEN,
        "llmcompressor": version("llmcompressor"),
        "compressed_tensors": version("compressed-tensors"),
        "torch": version("torch"),
    })


def worker(python, task, job, lock, *extra):
    subprocess.run(
        [str(python), str(Path(__file__).resolve()), "--worker", task, json_text(job), *extra],
        check=True, pass_fds=(lock.fileno(),),
    )


def completed_rows(out, job, expected_ids, group):
    path = out / f"predictions_{group}.jsonl"
    if not path.is_file():
        return None
    try:
        rows = read_rows(path)
        if [row["problem_id"] for row in rows] != expected_ids:
            raise ValueError("missing, extra, or reordered problems")
        if any(row["run_id"] != job["run_id"] or row["group"] != group or
               row["finish_reason"] not in ("stop", "length") for row in rows):
            raise ValueError("run, group, or finish reason does not match")
        summarize(rows)
        return rows
    except (KeyError, IndexError, TypeError, ValueError, ZeroDivisionError) as error:
        print(f"{path.name} needs a rerun ({error})", file=sys.stderr)
        return None


def excerpt(text, limit=1400):
    if len(text) > limit:
        text = text[:limit // 2] + "\n\n[... omitted ...]\n\n" + text[-limit // 2:]
    return "\n".join("    " + line for line in text.splitlines())


def paired_failures(problems, available):
    lines = ["# Paired failures", ""]
    baseline = {row["problem_id"]: row for row in available.get("bf16", [])}
    if not baseline:
        return "\n".join(lines + ["A complete BF16 group is required for pairing.", ""])
    by_id = {row["problem_id"]: row for row in problems}
    for group in GROUPS[1:]:
        if group not in available:
            continue
        cases = [row for row in available[group]
                 if baseline[row["problem_id"]]["correct_complete"]
                 and (row["unclosed_truncation"] or row["repetition_loop"])]
        cases.sort(key=lambda row: (row["unclosed_truncation"], row["repetition_loop"],
                                    row["generated_tokens"] -
                                    baseline[row["problem_id"]]["generated_tokens"]),
                   reverse=True)
        lines.extend([f"## {group}", "", f"{len(cases)} qualifying cases. Showing up to five.", ""])
        for row in cases[:5]:
            problem_id = row["problem_id"]
            problem = by_id[problem_id]
            lines.extend([f"### {problem_id} (Level {problem['level']})", "",
                          excerpt(problem["problem"]), "", "Reference answer", "",
                          excerpt(problem["answer"]), "",
                          "| Group | Tokens | Thinking tokens | Finish | Closed | Correct and complete "
                          "| Loop start (token) | Hedges | Gold match (char) |",
                          "|---|---:|---:|---|---|---|---:|---:|---:|"])
            for name, item in (("bf16", baseline[problem_id]), (group, row)):
                fields = (name, item["generated_tokens"], item["thinking_tokens"],
                          item["finish_reason"], item["think_closed"], item["correct_complete"],
                          item["loop_start_thinking_token"], item["hedge_count"],
                          item["first_gold_match_char"])
                lines.append("| " + " | ".join("—" if value is None else str(value)
                                               for value in fields) + " |")
            lines.extend(["", "**BF16 excerpt**", "", excerpt(baseline[problem_id]["completion"]),
                          "", f"**{group} excerpt**", "", excerpt(row["completion"]), ""])
    if len(lines) == 2:
        lines.extend(["Run a quantized group to compare its completions with BF16.", ""])
    return "\n".join(lines)


def save_report(out, job, problems, available, errors):
    metrics = {group: summarize(rows) for group, rows in available.items()}
    baseline = metrics.get("bf16", {}).get("mean_tokens")
    if baseline:
        for row in metrics.values():
            row["mean_token_inflation_vs_bf16"] = row["mean_tokens"] / baseline - 1
    write_json(out / "summary.json", {
        "run_id": job["run_id"],
        "config": job["spec"],
        "groups": metrics,
        "errors": errors,
        "rate_denominator": "all evaluated problems in the group",
        "wall_time_scope": "vLLM generate including prefill and detokenization",
    })
    atomic_write(out / "paired_failures.md", paired_failures(problems, available))


def auto_max_num_seqs():
    """Choose vLLM concurrent sequence limit from visible GPU VRAM when --max-num-seqs is 0 (auto)."""
    env_hint = os.environ.get("GPU_MAX_SEQS")
    if env_hint and env_hint.isdigit() and int(env_hint) > 0:
        return int(env_hint)
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.DEVNULL,
        )
        vram_mib = int(out.splitlines()[0].strip())
        if vram_mib >= 38000:
            return 32
        if vram_mib >= 20000:
            return 16
        if vram_mib >= 14000:
            return 8
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        pass
    return 4


def prepare_run(args, out):
    from datasets import load_dataset
    from transformers import AutoConfig, AutoTokenizer

    model_path = Path(args.model).expanduser()
    model = str(model_path.resolve()) if model_path.is_dir() else args.model
    spec = {
        "schema": 1,
        "model": model,
        "requested_model_revision": args.model_revision,
        "dataset": MATH_DATASET,
        "dataset_split": "test",
        "num_problems": 4 if args.smoke else args.num_problems,
        "seed": args.seed,
        "max_model_len": MAX_MODEL_LEN,
        "dtype": "bfloat16",
        "gpu_memory_utilization": 0.90,
        "max_num_seqs": args.max_num_seqs,
        "enforce_eager": args.enforce_eager,
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "max_tokens": 2048 if args.smoke else 16384,
        "calib_samples": 16 if args.smoke else 128,
        "calib_seq_len": CALIB_LEN,
        "general_calibration_dataset": f"{WIKI_DATASET}/{WIKI_CONFIG}/train",
        "cot_calibration_dataset": f"{COT_DATASET}/train@{COT_REVISION}",
        "cot_max_problems": 128 if args.smoke else 512,
        "software": {name: version(name) for name in (
            "vllm", "humming-kernels", "torch", "transformers", "math-verify",
        )},
    }
    if args.dataset_revision is not None:
        spec["dataset_revision"] = args.dataset_revision
    if args.calibration_revision is not None:
        spec["calibration_revision"] = args.calibration_revision
    if args.quant_seed is not None:
        spec["quant_seed"] = args.quant_seed
    for key in ("dataset_file", "calibration_file", "cot_dataset_file", "cot_calibration_file"):
        asset = getattr(args, key)
        if asset is not None:
            spec[f"{key}_sha256"] = hashlib.sha256(asset.read_bytes()).hexdigest()
    if args.cot_checkpoint:
        metadata = read_json(args.cot_checkpoint / "overthinking_export.json")
        if metadata["group"] != COT_GROUP or metadata["calib_samples"] != spec["calib_samples"]:
            raise ValueError("Existing CoT export does not match this run")
        validate_checkpoint(args.cot_checkpoint, 3)
        spec["cot_checkpoint_recipe_id"] = metadata["recipe_id"]
    config_path = out / "run_config.json"
    prompt_path = out / "prompts.jsonl"
    if config_path.exists():
        saved = read_json(config_path)
        if saved["spec"] != spec:
            raise RuntimeError(f"Run settings differ from {config_path}. Choose another --output-dir.")
        prompts = read_rows(prompt_path)
        if saved["data_hash"] != fingerprint(prompts):
            raise RuntimeError(f"Stored prompts differ from {config_path}")
    else:
        config = AutoConfig.from_pretrained(model, revision=args.model_revision)
        if getattr(config, "quantization_config", None) is not None:
            raise RuntimeError("--model must point to an unquantized base checkpoint")
        revision = getattr(config, "_commit_hash", None) or args.model_revision
        tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
        if args.dataset_file:
            source = read_rows(args.dataset_file)
        else:
            options = {}
            if args.dataset_revision is not None:
                options["revision"] = args.dataset_revision
            source = load_dataset(MATH_DATASET, split="test", **options)
        rows = [{key: row[key] for key in ("unique_id", "level", "subject", "problem", "answer")}
                for row in source]
        chosen = select_eval(rows, spec["num_problems"], args.seed)
        prompts = [render_problem(row, tokenizer) for row in chosen]
        check_prompt_lengths(prompts, spec["max_tokens"])
        saved = {
            "spec": spec, "model_revision": revision,
            "data_hash": fingerprint(prompts),
            "eos_token_id": tokenizer.eos_token_id,
        }
        write_rows(prompt_path, prompts)
        write_json(config_path, saved)
    job = {
        "spec": {**spec, "model_revision": saved["model_revision"]},
        "run_id": fingerprint(saved),
        "model": model,
        "revision": saved["model_revision"],
        "eos_token_id": saved["eos_token_id"],
        "seed": args.seed,
        "max_tokens": spec["max_tokens"],
        "calib_samples": spec["calib_samples"],
        "enforce_eager": args.enforce_eager,
        "max_num_seqs": args.max_num_seqs,
        "output_dir": str(out),
        "prompts": str(prompt_path),
        "general_calibration": str(out / ".wikitext_calib.jsonl"),
        "cot_dataset_file": str(args.cot_dataset_file.resolve()) if args.cot_dataset_file else None,
        "calibration_file": str(args.calibration_file.resolve()) if args.calibration_file else None,
        "cot_calibration": str(args.cot_calibration_file.resolve() if args.cot_calibration_file
                               else out / "bf16_cot_calib.jsonl"),
    }
    return job, prompts


def ensure_cot(job, lock):
    path = Path(job["cot_calibration"])
    if "cot_calibration_file_sha256" in job["spec"]:
        rows = read_rows(path)
        eval_problems = {"".join(row["problem"].split()).casefold()
                         for row in read_rows(Path(job["prompts"]))}
        if any("".join(row["problem"].split()).casefold() in eval_problems for row in rows):
            raise ValueError("Archived CoT calibration overlaps with the evaluation questions")
        if len(calibration_blocks(rows, job["eos_token_id"], job["calib_samples"])) != job["calib_samples"]:
            raise ValueError("Archived CoT calibration does not supply enough complete blocks")
        return
    if path.exists():
        rows = read_rows(path)
        if (all(row["run_id"] == job["run_id"] for row in rows)
            and len(calibration_blocks(rows, job["eos_token_id"], job["calib_samples"]))
                == job["calib_samples"]):
            return
    worker(sys.executable, "cot", job, lock)


def quantized_model(args, job, group, lock):
    if group == COT_GROUP and args.cot_checkpoint:
        return str(args.cot_checkpoint.resolve())
    source = Path(job["cot_calibration"] if group == COT_GROUP else job["general_calibration"])
    if group != COT_GROUP and not source.exists():
        worker(sys.executable, "wikitext", job, lock)
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    recipe_id = fingerprint({
        "run_id": job["run_id"], "group": group, "calibration_sha256": source_hash,
    })
    root = Path(job["output_dir"]) / "checkpoints"
    root.mkdir(exist_ok=True)
    path = root / f"{group}-{recipe_id[:16]}"
    bits = 3 if group.startswith("w3") else 4
    if path.exists():
        metadata = read_json(path / "overthinking_export.json")
        if metadata["recipe_id"] != recipe_id:
            raise RuntimeError(f"Unexpected checkpoint metadata in {path}")
        validate_checkpoint(path, bits)
        return str(path)
    sibling = Path(sys.prefix).parent / "quant" / "bin" / "python"
    python = args.quant_python or os.environ.get("OVERTHINKING_QUANT_PYTHON")
    if not python:
        python = str(sibling) if sibling.is_file() else sys.executable
    with tempfile.TemporaryDirectory(prefix=f".{group}.", dir=root) as staging:
        worker(python, "quantize", job, lock, group, staging, recipe_id)
        validate_checkpoint(Path(staging), bits)
        Path(staging).rename(path)
    return str(path)


def benchmark(args, groups, out, lock):
    job, problems = prepare_run(args, out)
    expected_ids = [row["problem_id"] for row in problems]
    available = {}
    for group in GROUPS:
        rows = completed_rows(out, job, expected_ids, group)
        if rows:
            available[group] = rows
    errors = {}
    save_report(out, job, problems, available, errors)
    attempted_cot = False
    for group in groups:
        print(f"\n=== {group} ===", flush=True)
        try:
            if group in available and not args.force:
                print("Complete results already saved. Skipping generation.", flush=True)
            else:
                if group == COT_GROUP:
                    attempted_cot = True
                    if not args.cot_checkpoint:
                        ensure_cot(job, lock)
                model = job["model"] if group == "bf16" else quantized_model(args, job, group, lock)
                worker(sys.executable, "infer", job, lock, group, model)
                rows = completed_rows(out, job, expected_ids, group)
                if not rows:
                    raise RuntimeError("Inference did not publish a complete group")
                available[group] = rows
        except subprocess.CalledProcessError as error:
            stage = error.cmd[error.cmd.index("--worker") + 1]
            errors[f"{group}/{stage}"] = f"Worker exited with code {error.returncode}. See its traceback."
        except (OSError, RuntimeError, KeyError, ValueError) as error:
            errors[group] = str(error)
        save_report(out, job, problems, available, errors)
    if ("bf16" in groups and "bf16" in available and not attempted_cot
            and not args.skip_cot_calibration):
        try:
            ensure_cot(job, lock)
        except subprocess.CalledProcessError as error:
            errors["bf16/cot"] = f"Worker exited with code {error.returncode}. See its traceback."
        except (OSError, RuntimeError, KeyError, ValueError) as error:
            errors["bf16/cot"] = str(error)
        save_report(out, job, problems, available, errors)
    print(f"Results saved in {out}", flush=True)
    for group, error in errors.items():
        print(f"{group}: {error}", file=sys.stderr)
    return int(bool(errors))


def main():
    if sys.argv[1:2] == ["--worker"]:
        task, payload, *extra = sys.argv[2:]
        job = json.loads(payload)
        if task == "infer":
            inference_worker(job, *extra)
        elif task == "cot":
            inference_worker(job, "bf16", job["model"], cot=True)
        elif task == "wikitext":
            general_calibration(job)
        elif task == "quantize":
            quantize_worker(job, *extra)
        else:
            raise ValueError(f"Unknown worker task {task}")
        return 0

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument("--model-revision", help="Optional Hugging Face commit or tag")
    parser.add_argument("--dataset-revision",
                        help="Optional Hugging Face revision for the MATH-500 evaluation dataset")
    parser.add_argument("--calibration-revision",
                        help="Optional Hugging Face revision for the WikiText calibration dataset")
    parser.add_argument("--dataset-file", type=Path, help="Offline MATH-500 test.jsonl")
    parser.add_argument("--cot-dataset-file", type=Path, help="Offline MATH-lighteval training parquet")
    parser.add_argument("--cot-checkpoint", type=Path, help="Reuse an existing packed CoT-calibrated W3 checkpoint")
    parser.add_argument("--cot-calibration-file", type=Path,
                        help="Reuse archived BF16 CoT trajectories instead of generating new calibration")
    parser.add_argument("--calibration-file", type=Path, help="Offline WikiText-2 Raw training parquet")
    parser.add_argument("--groups", default=",".join(GROUPS),
                        help="Comma-separated group names. Default: %(default)s")
    parser.add_argument("--num-problems", type=int, default=64)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--quant-seed", type=int,
                        help="Keep the quantization seed fixed when changing the generation seed")
    parser.add_argument("--max-num-seqs", type=int, default=0,
                        help="Maximum concurrent sequences in vLLM (0 = auto-tune by GPU VRAM: 32 on >=38GB, 16 on >=20GB, else 4)")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--quant-python", help="Python executable for llmcompressor")
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--force", action="store_true",
                        help="Rerun selected groups with the saved configuration")
    parser.add_argument("--smoke", action="store_true",
                        help="Four evaluation problems, 2048 new tokens, 16 calibration blocks")
    parser.add_argument("--skip-cot-calibration", action="store_true",
                        help="Skip extra CoT calibration after BF16; an explicit CoT group still runs it")
    parser.add_argument("--prepare-only", action="store_true",
                        help="Prepare prompts and WikiText calibration blocks without a GPU")
    args = parser.parse_args()
    if args.max_num_seqs == 0:
        out_hint = (args.output_dir or Path("overthinking_smoke" if args.smoke else "overthinking_results")).expanduser().resolve()
        cfg_hint = out_hint / "run_config.json"
        if cfg_hint.is_file():
            try:
                args.max_num_seqs = int(read_json(cfg_hint)["spec"]["max_num_seqs"])
            except (OSError, ValueError, KeyError, TypeError):
                args.max_num_seqs = auto_max_num_seqs()
        else:
            args.max_num_seqs = auto_max_num_seqs()
    requested = {name.strip() for name in args.groups.split(",") if name.strip()}
    if not requested or not requested <= set(GROUPS):
        parser.error("--groups must select from " + ", ".join(GROUPS))
    if not 1 <= args.num_problems <= 500 or args.max_num_seqs < 1:
        parser.error("--num-problems must be in [1, 500] and --max-num-seqs must be positive")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be in [0, 2**32)")
    if args.quant_seed is not None and not 0 <= args.quant_seed < 2**32:
        parser.error("--quant-seed must be in [0, 2**32)")
    # Run the baseline first regardless of the requested group order.
    groups = [name for name in GROUPS if name in requested]
    default_dir = "overthinking_smoke" if args.smoke else "overthinking_results"
    out = (args.output_dir or Path(default_dir)).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".run.lock").open("a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, f"Another process is using {out}\n")
        if args.prepare_only:
            job, _ = prepare_run(args, out)
            if args.cot_calibration_file:
                ensure_cot(job, lock)
            needs_wikitext = not args.cot_calibration_file or any(
                group not in ("bf16", COT_GROUP) for group in groups
            )
            if needs_wikitext and not Path(job["general_calibration"]).is_file():
                general_calibration(job)
            print(f"Prompts and calibration inputs saved in {out}", flush=True)
            return 0
        return benchmark(args, groups, out, lock)


if __name__ == "__main__":
    sys.exit(main())
