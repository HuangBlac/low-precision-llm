"""Run one stage at a time for the four-recipe M1 protocol (one A100)."""
import argparse
import hashlib
import json
import math
import os
import shutil
import time
from importlib.metadata import version
from pathlib import Path

import run_vllm_overthinking as old

REF_SEED = 20261213
SEED = 174438191
VOCAB = 151936
GROUPS = {"awq": "w4a16_awq", "gptq": "w4a16_gptq",
          "cot": "w3a16_gptq_cot", "wiki": "w3a16_gptq"}
FIELDS = ("kl", "full_kl", "bf16_tail", "w4_tail", "bf16_logp", "w4_logp",
          "bf16_top1", "w4_top1")


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def inputs(root):
    src = root / "input"
    spec = old.read_json(src / "run_config.json")
    meta = old.read_json(src / "inputs.json")
    prompts = old.read_rows(src / "prompts.jsonl")
    refs = old.read_rows(src / "references.jsonl")
    cal = src / "wikitext_calib.jsonl"
    check(meta["reference_seed"] == REF_SEED and meta["calibration_seed"] == SEED, "seed")
    check(spec["model_revision"] == meta["model_revision"], "revision")
    check(meta["references_sha256"] == sha(src / "references.jsonl"), "references")
    check(sha(cal) == meta["wiki_sha256"], "WikiText")
    check(len(prompts) == 64 and spec["data_hash"] == old.fingerprint(prompts), "prompts")
    check([r["problem_id"] for r in refs] == meta["ids"] and len(set(meta["ids"])) == 16, "ids")
    check([r["level"] for r in refs].count(4) == 7 and [r["level"] for r in refs].count(5) == 9, "levels")
    job = dict(spec=spec["spec"], run_id=old.fingerprint(
                   dict(original=old.fingerprint(spec), experiment="w4-20261215", inputs=meta)),
               model=str(root / "Qwen3-4B"), revision=meta["model_revision"],
               seed=SEED, max_tokens=16384, calib_samples=128, enforce_eager=False, max_num_seqs=32,
               output_dir=str(root / "results"), prompts=str(src / "prompts.jsonl"),
               general_calibration=str(cal), eos_token_id=spec["eos_token_id"])
    return job, refs


def validate_weights(folder):
    old.validate_checkpoint(folder, 3 if folder.name.startswith(("cot", "wiki")) else 4)
    expected = (folder / "SHA256SUMS").read_text().splitlines()
    for line in expected:
        digest, name = line.split("  ", 1)
        check(sha(folder / name) == digest, name)
    return sha(folder / "SHA256SUMS")


def build(root, arm, job):
    group = GROUPS[arm]
    folder = root / arm
    if arm == "cot":
        check(sha(folder / "SHA256SUMS") == sha(root / "extension/cot.sha256"), "CoT manifest")
        return validate_weights(folder)
    if folder.exists():
        return validate_weights(folder)
    identifier = old.fingerprint(dict(run_id=job["run_id"], group=group,
                                      calibration_sha256=sha(Path(job["general_calibration"]))))
    temp = root / (arm + ".building-" + str(time.time_ns()))
    temp.mkdir()
    old.quantize_worker(job, group, str(temp), identifier)
    old.write_json(temp / "provenance.json", dict(run_id=job["run_id"], seed=SEED,
        base_revision=job["revision"], wiki_sha256=sha(Path(job["general_calibration"])),
        script_sha256=sha(Path(old.__file__)), recipe_id=identifier))
    files = [p for p in sorted(temp.rglob("*")) if p.is_file()]
    old.atomic_write(temp / "SHA256SUMS", "".join(f"{sha(p)}  {p.relative_to(temp)}\n" for p in files))
    digest = validate_weights(temp)
    temp.rename(folder)
    return digest


def engine_for(job, arm, model):
    from vllm import LLM
    opts = {"revision": job["revision"]} if arm == "bf16" else {"quantization": "compressed-tensors"}
    if arm in ("cot", "wiki"):
        opts["quantization"] = "humming"
    return LLM(model=model, tokenizer=job["model"], tokenizer_revision=job["revision"],
               max_model_len=18432, gpu_memory_utilization=.90, dtype="bfloat16",
               kv_cache_dtype="auto", enforce_eager=False, max_num_seqs=32,
               enable_prefix_caching=False, generation_config="vllm",
               worker_extension_cls="m1_w4_replay.W4Capture",
               seed=REF_SEED if arm == "bf16" else SEED, **opts)


def generate_refs(engine, job, refs, dest):
    from vllm import SamplingParams
    from transformers import GenerationConfig
    stops = GenerationConfig.from_pretrained(job["model"]).eos_token_id
    params = SamplingParams(temperature=.6, top_p=.95, top_k=20, max_tokens=16384,
                            seed=REF_SEED, skip_special_tokens=False,
                            stop_token_ids=stops if isinstance(stops, list) else [stops])
    outputs, seconds = old.generate(engine, refs, params)
    rows = []
    for ref, item in zip(refs, outputs, strict=True):
        ids = list(item.token_ids)
        check(0 < len(ids) <= 16384 and item.finish_reason in ("stop", "length"), "finish")
        check(item.finish_reason != "length" or len(ids) == 16384, "unexpected short reference")
        rows.append(dict(problem_id=ref["problem_id"], level=ref["level"], tokens=ids,
                         prompt_token_ids=ref["prompt_token_ids"], n=len(ids), text=item.text,
                         seed=REF_SEED, stop_reason=item.stop_reason, finish_reason=item.finish_reason))
    old.write_rows(dest, rows)
    old.write_json(dest.with_suffix(".time.json"), dict(seconds=seconds, n=sum(r["n"] for r in rows)))
    print("reference generation", seconds, [r["n"] for r in rows], flush=True)


def observe(engine, path, mode, row):
    from vllm import SamplingParams
    prompt, tokens = row["prompt_token_ids"], row["tokens"]
    n = len(prompt)
    ids = prompt + tokens
    check(len(ids) < 18432, "replay context")
    engine.collective_rpc("m1_begin", args=(str(path), mode, n, tokens))
    params = SamplingParams(max_tokens=1, temperature=0., prompt_logprobs=1, detokenize=False)
    result = engine.generate([dict(prompt_token_ids=ids)], sampling_params=params, use_tqdm=False)[0]
    obs, = engine.collective_rpc("m1_end")
    values = obs["values"]
    check(result.finished and result.prompt_token_ids == ids, "prompt content")
    check(len(values) == len(tokens) and len(result.prompt_logprobs) == len(ids), "length")
    column = 1 if mode == "write" else 5
    # Independent vLLM prompt logprobs include a None at input token zero.
    diffs = [abs(result.prompt_logprobs[n+j][tok].logprob - values[j][column])
             for j, tok in enumerate(tokens)]
    check(max(diffs) < 0.001, ("vLLM logprob alignment", max(diffs)))
    return values, max(diffs), obs["peak_bytes"]


def verify_prefix(engine, row, scores):
    from vllm import SamplingParams
    log = []
    for j in range(3):
        ids = row["prompt_token_ids"] + row["tokens"][:j]
        params = SamplingParams(max_tokens=1, temperature=0., logprobs=5, detokenize=False)
        out = engine.generate([{"prompt_token_ids": ids}], sampling_params=params, use_tqdm=False)[0]
        token = out.outputs[0].token_ids[0]
        probs = {i: x.logprob for i, x in out.outputs[0].logprobs[0].items()}
        best = int(scores[j][0])
        log.append(dict(step=j+1, replay=best, greedy=token, independent=probs,
                        replay_max_logp=scores[j][2], match=best == token))
    return log


def replay(root, job, arm, refs, out, model, weight_hash):
    cache = root / "cache"
    cache.mkdir(exist_ok=True)
    engine = engine_for(job, arm, model)
    metadata, = engine.collective_rpc("m1_inspect")
    metadata.update(backend=engine.model_config.quantization, weight_manifest=weight_hash)
    print("runtime", metadata, flush=True)
    old.write_json(out / f"runtime_{arm}.json", metadata)
    ref_path = out / "generated.jsonl"
    if arm == "bf16" and not ref_path.exists():
        generate_refs(engine, job, refs, ref_path)
    rows = old.read_rows(ref_path)
    for ref, row in zip(refs, rows, strict=True):
        for key in ("problem_id","level","prompt_token_ids"):
            check(row[key] == ref[key], key)
        check(len(row["tokens"]) == row["n"] and row["seed"] == REF_SEED, "trajectory")
    ref_hash = sha(ref_path)
    if arm != "bf16":
        check(old.read_json(out / "bf16_ready.json")["sha256"] == ref_hash, "reference not validated")
    checks, scores = [], []
    start = time.monotonic()
    for i, row in enumerate(rows):
        path = cache / f"{ref_hash[:12]}-{i:02d}.bf16"
        n = row["n"]
        begin = time.monotonic()
        if arm == "bf16":
            temp = path.with_suffix(".new-" + str(time.time_ns()))
            check(shutil.disk_usage(cache).free > n*VOCAB*2 + 2**30, "space")
            vals, err, peak = observe(engine, temp, "write", row)
            temp.replace(path)
            log = dict(problem_id=row["problem_id"], n=n, peak_bytes=peak, logp_error=err)
            if i < 2:
                repeated, err2, _ = observe(engine, path, "self", row)
                probes = verify_prefix(engine, row, vals)
                log.update(self_abs_full=math.fsum(abs(x[1]) for x in repeated)/n,
                           self_abs_top128=math.fsum(abs(x[0]) for x in repeated)/n,
                           top1=probes, repeat_logp_error=err2)
                old.write_json(out / f"pilot_{i}.json", log)
                check(max(log["self_abs_full"], log["self_abs_top128"]) <= 1e-6, "BF16 self")
                check(all(p["match"] for p in probes), ("inspect top1", probes))
        else:
            vals, err, peak = observe(engine, path, "score", row)
            fields = {key:list(values) for key, values in zip(FIELDS, zip(*vals), strict=True)}
            for key in ("bf16_top1","w4_top1"):
                fields[key] = list(map(int, fields[key]))
            log = dict(problem_id=row["problem_id"], n=n, peak_bytes=peak, logp_error=err,
                       sum_kl=math.fsum(fields["kl"]), sum_full=math.fsum(fields["full_kl"]))
            item = dict(**log, **fields, tokens=row["tokens"], level=row["level"],
                        reference_sha256=ref_hash, weight_manifest=weight_hash)
            scores.append(item)
            old.write_rows(out / f"kl_{arm}.partial", scores)
        log["seconds"] = time.monotonic()-begin
        checks.append(log)
        print(arm, i+1, "of", len(rows), n, "tokens", round(log["seconds"], 3), flush=True)
    old.write_json(out / f"replay_{arm}.json", dict(records=checks, seconds=time.monotonic()-start))
    if arm == "bf16":
        old.write_json(out / "bf16_ready.json", dict(sha256=ref_hash, n=sum(r["n"] for r in rows)))
    else:
        (out / f"kl_{arm}.partial").rename(out / f"kl_{arm}.jsonl")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["build","replay","solve"])
    parser.add_argument("arm", choices=["bf16", *GROUPS])
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root, stage, arm = args.root.resolve(), args.stage, args.arm
    job, refs = inputs(root)
    out = root / "results"
    out.mkdir(exist_ok=True)
    marker = out / f"{stage}_{arm}.done.json"
    if marker.exists():
        raise FileExistsError(marker)
    start = time.monotonic()
    if stage == "build":
        check(arm != "bf16", "build")
        weight_hash = build(root, arm, job)
    else:
        for package, expected in job["spec"]["software"].items():
            check(version(package).split("+")[0] == expected, (package, version(package), expected))
        model = job["model"] if arm == "bf16" else str(root / arm)
        weight_hash = sha(root / "input/model.sha256") if arm == "bf16" else validate_weights(Path(model))
        if stage == "solve":
            check(arm != "bf16", "solve")
            group = GROUPS[arm]
            path = out / f"predictions_{group}.jsonl"
            check(not path.exists(), path)
            old.inference_worker(job, group, model)
            solved = old.read_rows(path)
            check([r["problem_id"] for r in solved] == [r["problem_id"] for r in old.read_rows(Path(job["prompts"]))], "order")
            old.write_json(out / f"summary_{arm}.json", old.summarize(solved))
        else:
            replay(root, job, arm, refs, out, model, weight_hash)
        if arm != "bf16":
            check(weight_hash == validate_weights(Path(model)), "changed checkpoint")
    old.write_json(marker, dict(stage=stage, arm=arm, run_id=job["run_id"], weight_manifest=weight_hash,
                   seconds=time.monotonic()-start, seed=REF_SEED if arm=="bf16" else SEED,
                   script_sha256=sha(Path(__file__))))
    print(marker.name, flush=True)


if __name__ == "__main__":
    main()
