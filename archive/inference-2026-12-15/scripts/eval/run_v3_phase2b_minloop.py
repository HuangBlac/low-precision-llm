#!/usr/bin/env python3
"""Phase 2B K=25 attribution, bidirectional patching, and free continuation."""

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import sys
from time import perf_counter


ROOT = Path(__file__).resolve().parents[2]
SEED = 174438191
SEEDS = (174438191, 135725581)
RANDOM_SEEDS = (174438191, 135725581, 192268709)
K = 25
BOOTSTRAP_SAMPLES = 20000
POSITIONS = ("pivot", "normal")
LABELS = ("correct", "wrong")
GROUPS = (
    "signed",
    "reconstruction",
    "ce",
    "random_174438191",
    "random_135725581",
    "random_192268709",
)
ARMS = ("signed", "random_174438191")
SAMPLE = {"temperature": 0.6, "top_p": 0.95, "top_k": 20}
PROJECTION_SUFFIXES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
DEFAULT_PHASE2A = ROOT / "results/2026-12-11-v03-phase2a-independent"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def append_jsonl(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        handle.flush()


def file_sha256(path):
    digest = sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def token_sha256(token_ids):
    return sha256(json.dumps(token_ids).encode("utf-8")).hexdigest()


def load_phase2a(directory):
    directory = Path(directory)
    frozen_path = directory / "tokenized.jsonl"
    expected = read_json(directory / "freeze-metadata.json")["manifest_sha256"]
    actual = file_sha256(frozen_path)
    if actual != expected:
        raise ValueError(f"Phase 2A manifest sha256 mismatch: {actual}")
    rows = read_jsonl(frozen_path)
    keys = {(row["problem_id"], row["position_type"]) for row in rows}
    if len(rows) != 512 or len(keys) != 512:
        raise ValueError("Phase 2B requires the frozen 256 questions at two positions")
    for row in rows:
        if (
            row["position_type"] not in POSITIONS
            or token_sha256(row["input_token_ids"]) != row["input_sha256"]
        ):
            raise ValueError(
                f"Invalid frozen row: {row['problem_id']}/{row['position_type']}"
            )
        if set(row["candidate_token_ids"]) != set(LABELS):
            raise ValueError("Each position needs correct and wrong candidates")
    by_id = defaultdict(dict)
    for row in rows:
        by_id[row["problem_id"]][row["position_type"]] = row
    if any(set(value) != set(POSITIONS) for value in by_id.values()):
        raise ValueError("Every question needs pivot and normal rows")
    scores = {}
    for backend in ("native-bf16", "native-w3", "eager-bf16", "eager-w3"):
        payload = read_json(directory / f"{backend}.json")
        if payload["manifest_sha256"] != actual:
            raise ValueError(f"{backend} was not scored on the frozen manifest")
        for record in payload["records"]:
            row = by_id[record["problem_id"]][record["position_type"]]
            candidates = row["candidate_token_ids"][record["label"]]
            tokens = candidates[record["index"]]
            if [step["token_id"] for step in record["tokens"]] != tokens:
                raise ValueError("Candidate token audit failed")
            scores[
                record["problem_id"], record["position_type"], record["label"], backend
            ] = record["mean_logp"]
    grades = {}
    for record in read_jsonl(directory / "blind-scored.jsonl"):
        key = record["problem_id"], record["seed"], record["backend"]
        if key in grades:
            raise ValueError(f"Duplicate blind grade: {key}")
        grades[key] = record
    return (
        rows,
        by_id,
        scores,
        grades,
        {
            "tokenized.jsonl": actual,
            "blind-scored.jsonl": file_sha256(directory / "blind-scored.jsonl"),
            "eager-bf16.json": file_sha256(directory / "eager-bf16.json"),
            "eager-w3.json": file_sha256(directory / "eager-w3.json"),
        },
    )


def phase2a_strata(by_id, grades, scores):
    strata = {}
    for problem_id in sorted(by_id):
        error = any(
            grades.get((problem_id, seed, "native-bf16"), {}).get("status") == "C"
            and grades.get((problem_id, seed, "native-w3"), {}).get("status") == "E"
            for seed in SEEDS
        )
        margin = lambda backend: (
            scores[problem_id, "pivot", "correct", backend]
            - scores[problem_id, "pivot", "wrong", backend]
        )
        flip = margin("native-bf16") > 0 and margin("native-w3") < 0
        strata[problem_id] = f"error_{int(error)}_flip_{int(flip)}"
    counts = Counter(strata.values())
    if sum(counts[f"error_1_flip_{flip}"] for flip in (0, 1)) != 40:
        raise ValueError(f"Expected 40 BF16-correct/W3-error questions, got {counts}")
    if sum(counts[f"error_{error}_flip_1"] for error in (0, 1)) != 23:
        raise ValueError(f"Expected 23 frozen rank flips, got {counts}")
    return strata, dict(sorted(counts.items()))


def split_question_ids(by_id, grades, scores, seed=SEED):
    strata, counts = phase2a_strata(by_id, grades, scores)
    grouped = defaultdict(list)
    for problem_id, label in strata.items():
        grouped[label].append(problem_id)
    attribution, validation = [], []
    audit = {}
    cuts = {}
    for label in sorted(grouped):
        values = sorted(grouped[label])
        random.Random(f"{seed}:{label}").shuffle(values)
        cut = len(values) // 2
        cuts[label] = cut
    difference = len(by_id) // 2 - sum(cuts.values())
    odd_labels = sorted(
        (label for label in grouped if len(grouped[label]) % 2),
        key=lambda label: (-len(grouped[label]), label),
    )
    if abs(difference) > len(odd_labels):
        raise ValueError("Cannot balance the stratified split")
    for label in odd_labels[:difference]:
        cuts[label] += 1
    for label in sorted(grouped):
        values = sorted(grouped[label])
        random.Random(f"{seed}:{label}").shuffle(values)
        cut = cuts[label]
        attribution.extend(values[:cut])
        validation.extend(values[cut:])
        audit[label] = {
            "total": len(values),
            "attribution": cut,
            "validation": len(values) - cut,
        }
    attribution, validation = sorted(attribution), sorted(validation)
    if (
        len(attribution) != 128
        or len(validation) != 128
        or set(attribution) & set(validation)
    ):
        raise ValueError("Stratified split is not a disjoint 128/128 partition")
    return attribution, validation, {"seed": seed, "strata": audit, "counts": counts}


def prepare(args):
    rows, by_id, scores, grades, hashes = load_phase2a(args.phase2a_dir)
    attribution, validation, audit = split_question_ids(by_id, grades, scores)
    strata, _ = phase2a_strata(by_id, grades, scores)
    output = Path(args.out)
    if (output / "run_config.json").exists():
        raise ValueError("prepare refuses to overwrite an existing run")
    if output.exists() and any(output.iterdir()):
        raise ValueError("prepare requires a new or empty --out directory")
    config = {
        "schema": 1,
        "protocol": "v3-phase2b-minloop-k25-20261211",
        "phase2a_dir": str(Path(args.phase2a_dir).resolve()),
        "phase2a_sha256": hashes,
        "k": K,
        "bootstrap_samples": BOOTSTRAP_SAMPLES,
        "bootstrap_seed": SEED,
        "random_seeds": list(RANDOM_SEEDS),
        "sample": SAMPLE,
        "free_seeds": list(SEEDS),
        "max_tokens": args.max_tokens,
        "smoke_questions": args.smoke_questions,
        "split": audit,
    }
    write_json(output / "run_config.json", config)
    selected = {}
    full_attribution = set(attribution)
    if args.smoke_questions:
        attribution = attribution[: args.smoke_questions]
        validation = validation[: args.smoke_questions]
        selected = {"attribution": attribution, "validation": validation}
        write_json(output / "smoke-subset.json", selected)
    with (output / "split.jsonl").open("x", encoding="utf-8") as handle:
        for problem_id in sorted(by_id):
            row = {
                "problem_id": problem_id,
                "split": "attribution" if problem_id in full_attribution else "validation",
                "stratum": strata[problem_id],
                "included_in_smoke": problem_id in selected.get("attribution", [])
                or problem_id in selected.get("validation", []),
            }
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_json(
        output / "split.json",
        {
            "attribution": attribution,
            "validation": validation,
            "audit": audit,
            "smoke": selected,
        },
    )
    print(
        json.dumps(
            {
                "out": str(output),
                "attribution": len(attribution),
                "validation": len(validation),
                "strata": audit["counts"],
            },
            indent=2,
        )
    )


def linear_modules(model, expected_count=252):
    import torch.nn as nn

    modules = {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear)
        and name.rsplit(".", 1)[-1] in PROJECTION_SUFFIXES
    }
    if (
        len(modules) != expected_count
        or len({id(module) for module in modules.values()}) != expected_count
    ):
        raise ValueError(
            f"Expected {expected_count} distinct linear projections, got {len(modules)}"
        )
    return modules


def load_models(args):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    config = AutoConfig.from_pretrained(args.w3)
    config.quantization_config = {**config.quantization_config, "dequantize": True}
    bf16 = AutoModelForCausalLM.from_pretrained(
        args.base,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        device_map={"": "cuda"},
    ).eval()
    w3 = AutoModelForCausalLM.from_pretrained(
        args.w3,
        config=config,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        device_map={"": "cuda"},
    ).eval()
    for parameter in (*bf16.parameters(), *w3.parameters()):
        parameter.requires_grad_(False)
    bf_modules, w3_modules = linear_modules(bf16), linear_modules(w3)
    if list(bf_modules) != list(w3_modules):
        raise ValueError("BF16/W3 projection names differ")
    for name in bf_modules:
        if bf_modules[name].weight.shape != w3_modules[name].weight.shape:
            raise ValueError(f"Projection shape differs: {name}")
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    return bf16, w3, tokenizer


def ensure_model_config(args):
    path = Path(args.out) / "model-config.json"
    config = {
        "base": str(Path(args.base).resolve()),
        "w3": str(Path(args.w3).resolve()),
        "script_sha256": file_sha256(Path(__file__)),
        "backend": "dequantized HF eager",
        "dtype": "bfloat16",
    }
    if path.exists() and read_json(path) != config:
        raise ValueError(
            "Model paths or script changed; resume with identical inputs or use a new --out directory"
        )
    if not path.exists():
        write_json(path, config)
    return config


def candidate_mean(model, prefix, candidate):
    import torch

    device = next(model.parameters()).device
    inputs = torch.tensor([prefix + candidate[:-1]], device=device)
    logits = model(inputs, use_cache=False).logits[0, len(prefix) - 1 :]
    if logits.dtype in (torch.bfloat16, torch.float16):
        logits = logits.float()
    targets = torch.tensor(candidate, device=device)
    return logits.log_softmax(-1).gather(1, targets[:, None]).mean()


def candidate_logps(model, input_ids, candidates):
    import torch

    with torch.no_grad():
        means = [
            float(candidate_mean(model, input_ids, candidate))
            for candidate in candidates
        ]
    return [
        dict(mean_logp=m, total_logp=m * len(c), positions=len(c))
        for m, c in zip(means, candidates)
    ]


def margin_from_logps(values):
    return values[0]["mean_logp"] - values[1]["mean_logp"]


def compute_sensitivities(
    model, w3_model, input_ids, correct, wrong, projection_count=252
):
    import torch
    from torch.nn.functional import linear

    modules = linear_modules(model, projection_count)
    quant = linear_modules(w3_model, projection_count)
    directional, norms, means = [], [], []
    for candidate in (correct, wrong):
        captures = {}
        handles = []

        def make_hook(name):
            def hook(module, args, out):
                captures[name] = (args[0].detach(), out)

            return hook

        for name, module in modules.items():
            handles.append(module.register_forward_hook(make_hook(name)))
        # Keep parameters frozen while preserving gradients through the input.
        handles.append(
            model.get_input_embeddings().register_forward_hook(
                lambda module, args, out: out.detach().requires_grad_(True)
            )
        )
        try:
            mean = candidate_mean(model, input_ids, candidate)
            means.append(float(mean.detach()))
            gradients = torch.autograd.grad(
                mean, [captures[name][1] for name in modules]
            )
            scores, sizes = {}, {}
            with torch.no_grad():
                for (name, module), grad in zip(modules.items(), gradients):
                    dtype = (
                        torch.float64 if grad.dtype == torch.float64 else torch.float32
                    )
                    inputs = captures[name][0].to(dtype)
                    delta = linear(
                        inputs, quant[name].weight.to(dtype) - module.weight.to(dtype)
                    )
                    scores[name] = (grad.to(dtype) * delta).sum()
                    sizes[name] = delta.square().sum(-1).mean()
                directional.append(
                    dict(zip(modules, torch.stack(list(scores.values())).tolist()))
                )
                norms.append(
                    dict(zip(modules, torch.stack(list(sizes.values())).tolist()))
                )
        finally:
            for h in handles:
                h.remove()
    return dict(
        margin=means[0] - means[1],
        correct_mean_logp=means[0],
        wrong_mean_logp=means[1],
        signed={n: directional[0][n] - directional[1][n] for n in modules},
        ce_sensitivity={n: -directional[0][n] for n in modules},
        reconstruction={
            n: {"mean_norm_squared": (norms[0][n] + norms[1][n]) / 2} for n in modules
        },
    )


def run_attribution(args):
    config = read_json(Path(args.out) / "run_config.json")
    rows, by_id, _, _, _ = load_phase2a(
        config["phase2a_dir"]
        if Path(config["phase2a_dir"]).exists()
        else DEFAULT_PHASE2A
    )
    split = read_json(Path(args.out) / "split.json")
    attribution_ids = split["attribution"]
    path = Path(args.out) / "attribution.jsonl"
    records = read_jsonl(path)
    done = {record["problem_id"] for record in records}
    if len(done) != len(records):
        raise ValueError("Duplicate attribution checkpoint records")
    if not done.issubset(set(attribution_ids)):
        raise ValueError("Attribution checkpoint contains questions outside the split")
    if len(done) == len(attribution_ids):
        print("attribution already complete", len(done), flush=True)
        return
    ensure_model_config(args)
    bf16, w3, _ = load_models(args)
    started = perf_counter()
    for index, problem_id in enumerate(attribution_ids):
        if problem_id in done:
            continue
        positions = {}
        for position in ("pivot",):
            row = by_id[problem_id][position]
            positions[position] = compute_sensitivities(
                bf16,
                w3,
                row["input_token_ids"],
                row["candidate_token_ids"]["correct"][0],
                row["candidate_token_ids"]["wrong"][0],
            )
        append_jsonl(
            path,
            {
                "problem_id": problem_id,
                "input_sha256": {
                    position: by_id[problem_id][position]["input_sha256"]
                    for position in POSITIONS
                },
                "positions": positions,
            },
        )
        print(
            f"attribution {index + 1}/{len(attribution_ids)} {problem_id} elapsed={perf_counter() - started:.1f}s",
            flush=True,
        )
    del bf16, w3


def build_selection(records):
    names = sorted(records[0]["positions"]["pivot"]["signed"])
    if any(
        sorted(record["positions"]["pivot"]["signed"]) != names for record in records
    ):
        raise ValueError("Projection set changed during attribution")
    rankings = {}
    for field in ("signed", "ce_sensitivity", "reconstruction"):
        values = {}
        for name in names:
            if field == "reconstruction":
                values[name] = sum(
                    record["positions"]["pivot"]["reconstruction"][name][
                        "mean_norm_squared"
                    ]
                    for record in records
                ) / len(records)
            else:
                values[name] = sum(
                    record["positions"]["pivot"][field][name] for record in records
                ) / len(records)
        rankings[field] = sorted(
            names, key=lambda name: (values[name], name), reverse=field != "signed"
        )
    selections = {
        "signed": rankings["signed"][:K],
        "reconstruction": rankings["reconstruction"][:K],
        "ce": rankings["ce_sensitivity"][:K],
    }
    for seed in RANDOM_SEEDS:
        selections[f"random_{seed}"] = sorted(random.Random(seed).sample(names, K))
    means = {
        field: {
            name: sum(record["positions"]["pivot"][field][name] for record in records)
            / len(records)
            for name in names
        }
        for field in ("signed", "ce_sensitivity")
    }
    means["reconstruction"] = {
        name: sum(
            record["positions"]["pivot"]["reconstruction"][name]["mean_norm_squared"]
            for record in records
        )
        / len(records)
        for name in names
    }
    return {
        "k": K,
        "total_projections": len(names),
        "rankings": rankings,
        "selections": selections,
        "means": means,
    }


def save_selection(args):
    records = read_jsonl(Path(args.out) / "attribution.jsonl")
    expected = read_json(Path(args.out) / "split.json")["attribution"]
    if {record["problem_id"] for record in records} != set(expected):
        raise ValueError("Attribution is incomplete")
    write_json(Path(args.out) / "selection.json", build_selection(records))
    print("selection saved", flush=True)


@contextmanager
def weight_swap(host, source, names, projection_count=252):
    import torch

    host_modules, source_modules = (
        linear_modules(host, projection_count),
        linear_modules(source, projection_count),
    )
    original = {name: host_modules[name].weight.detach().clone() for name in names}
    try:
        with torch.no_grad():
            for name in names:
                host_modules[name].weight.copy_(source_modules[name].weight)
        yield
    finally:
        with torch.no_grad():
            for name in names:
                host_modules[name].weight.copy_(original[name])
            for name in names:
                if not torch.equal(host_modules[name].weight, original[name]):
                    raise RuntimeError(f"Weight restoration failed: {name}")


def static_key(record):
    return (
        record["problem_id"],
        record["position_type"],
        record["direction"],
        record["group"],
    )


def run_static(args):
    from contextlib import nullcontext

    output = Path(args.out)
    ensure_model_config(args)
    cfg = read_json(output / "run_config.json")
    _, by_id, scores, _, _ = load_phase2a(cfg["phase2a_dir"])
    ids = read_json(output / "split.json")["validation"]
    selected = read_json(output / "selection.json")["selections"]
    bf, w3, _ = load_models(args)
    path = output / "static.jsonl"
    done = {static_key(r) for r in read_jsonl(path)}
    modules = linear_modules(bf)
    all_params = sum(p.numel() for p in bf.parameters())
    count = sum(m.weight.numel() for m in modules.values())
    shares = {}
    for group, names in selected.items():
        n = sum(modules[name].weight.numel() for name in names)
        shares[group] = dict(
            weights=n,
            all_projection_weights=count,
            all_model_parameters=all_params,
            fraction_of_projections=n / count,
            fraction_of_model=n / all_params,
        )
    write_json(output / "parameter-counts.json", shares)
    for direction, host, donor in [("bf16_to_w3", bf, w3), ("w3_to_bf16", w3, bf)]:
        for group in ("baseline", *GROUPS):
            if all(
                (i, pos, direction, group) in done for i in ids for pos in POSITIONS
            ):
                continue
            names = selected.get(group, [])
            with weight_swap(host, donor, names) if names else nullcontext():
                for i in ids:
                    for pos in POSITIONS:
                        if (i, pos, direction, group) in done:
                            continue
                        row = by_id[i][pos]
                        candidates = [
                            row["candidate_token_ids"][label][0] for label in LABELS
                        ]
                        vals = candidate_logps(host, row["input_token_ids"], candidates)
                        backend = (
                            "eager-bf16" if direction == "bf16_to_w3" else "eager-w3"
                        )
                        if not names:
                            for label, v in zip(LABELS, vals):
                                if (
                                    abs(v["mean_logp"] - scores[i, pos, label, backend])
                                    > 0.002
                                ):
                                    raise ValueError(
                                        f"2A baseline parity failed {backend} {i} {pos} {label}"
                                    )
                        append_jsonl(
                            path,
                            dict(
                                problem_id=i,
                                position_type=pos,
                                direction=direction,
                                group=group,
                                candidates=vals,
                                margin=margin_from_logps(vals),
                                input_sha256=row["input_sha256"],
                            ),
                        )
            print(direction, group, "scored", len(ids), flush=True)


def static_summary(output, grades_path=None):
    import numpy as np

    output = Path(output)
    ids = read_json(output / "split.json")["validation"]
    rows = read_jsonl(output / "static.jsonl")
    lookup = {static_key(r): r["margin"] for r in rows}
    assert len(rows) == len(lookup) == len(ids) * len(POSITIONS) * 2 * (len(GROUPS) + 1)
    indices = bootstrap_indices(len(ids))
    results = {}
    for pos in POSITIONS:

        def margins(direction, group):
            return np.asarray([lookup[i, pos, direction, group] for i in ids])

        gap = margins("bf16_to_w3", "baseline") - margins("w3_to_bf16", "baseline")
        results[pos] = {"quantization_gap": paired_stats(gap, indices)}
        for direction in ("w3_to_bf16", "bf16_to_w3"):
            base = margins(direction, "baseline")
            delta = {group: margins(direction, group) - base for group in GROUPS}
            stats = {}
            for group, x in delta.items():
                stats[group] = {
                    "change": paired_stats(x, indices),
                    "fraction_of_gap": float(x.mean() / gap.mean())
                    if gap.mean() > 0
                    else None,
                }
            randoms = np.mean([delta[f"random_{s}"] for s in RANDOM_SEEDS], axis=0)
            stats["signed_minus_mean_random"] = paired_stats(
                delta["signed"] - randoms, indices
            )
            for other in GROUPS[1:]:
                stats["signed_minus_" + other] = paired_stats(
                    delta["signed"] - delta[other], indices
                )
            results[pos][direction] = stats
    fwd = results["pivot"]["w3_to_bf16"]
    rev = results["pivot"]["bf16_to_w3"]
    dec = dict(
        forward_vs_random_pass=fwd["signed_minus_mean_random"]["ci95"][0] > 0,
        forward_recovery_fraction=fwd["signed"]["fraction_of_gap"],
        reverse_displacement_negative=rev["signed"]["change"]["ci95"][1] < 0,
        reverse_vs_random=rev["signed_minus_mean_random"]["mean"],
        normal_change=results["normal"]["w3_to_bf16"]["signed"]["change"],
    )
    payload = dict(
        questions=len(ids),
        positions=results,
        decision=dec,
        parameter_counts=read_json(output / "parameter-counts.json"),
    )
    write_json(output / "static-summary.json", payload)
    return payload


def run_free(args):
    config = read_json(Path(args.out) / "run_config.json")
    _, by_id, _, _, _ = load_phase2a(
        config["phase2a_dir"]
        if Path(config["phase2a_dir"]).exists()
        else DEFAULT_PHASE2A
    )
    split = read_json(Path(args.out) / "split.json")
    selection = read_json(Path(args.out) / "selection.json")
    validation_ids = split["validation"]
    path = Path(args.out) / "free.jsonl"
    records = read_jsonl(path)
    done = {(record["problem_id"], record["seed"], record["arm"]) for record in records}
    if len(done) != len(records):
        raise ValueError("Duplicate free checkpoint records")
    for record in records:
        if record["selected_projections"] != selection["selections"][record["arm"]]:
            raise ValueError("Free checkpoint selection differs")
    if len(done) == len(validation_ids) * len(SEEDS) * len(ARMS):
        print("free already complete", len(done), flush=True)
        return
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from run_v3_phase2a_independent import eager_free

    ensure_model_config(args)
    bf16, w3, tokenizer = load_models(args)
    rows = [by_id[problem_id]["pivot"] for problem_id in validation_ids]
    started = perf_counter()
    for arm in ARMS:
        for seed in SEEDS:
            if all((problem_id, seed, arm) in done for problem_id in validation_ids):
                continue
            with weight_swap(w3, bf16, selection["selections"][arm]):
                values = eager_free(
                    w3, tokenizer, rows, args.batch, seed, config["max_tokens"]
                )
                for row, tokens, text, finish in values:
                    key = row["problem_id"], seed, arm
                    if key in done:
                        continue
                    append_jsonl(
                        path,
                        {
                            "problem_id": row["problem_id"],
                            "input_sha256": row["input_sha256"],
                            "position_type": "pivot",
                            "seed": seed,
                            "arm": arm,
                            "token_ids": tokens,
                            "output": text,
                            "finish_reason": finish,
                            "selected_projections": selection["selections"][arm],
                            "sampling": {
                                **SAMPLE,
                                "seed": seed,
                                "max_tokens": config["max_tokens"],
                                "skip_special_tokens": False,
                            },
                        },
                    )
                    done.add(key)
            print(
                f"free {arm} seed={seed} records={len(done)} elapsed={perf_counter() - started:.1f}s",
                flush=True,
            )


def bootstrap_indices(n, samples=BOOTSTRAP_SAMPLES, seed=SEED):
    import numpy as np

    if n <= 0:
        raise ValueError("Bootstrap needs at least one question")
    return np.random.default_rng(seed).integers(0, n, size=(samples, n))


def paired_stats(values, indices=None):
    import numpy as np

    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Paired statistics require finite one-dimensional values")
    if indices is None:
        indices = bootstrap_indices(len(values))
    means = values[indices].mean(axis=1)
    return {
        "n": len(values),
        "mean": float(values.mean()),
        "ci95": np.quantile(means, [0.025, 0.975]).tolist(),
        "bootstrap_samples": len(indices),
        "bootstrap_seed": SEED,
    }


def np_array(values):
    import numpy as np

    return np.asarray(values, dtype=float)


def free_summary(output, grades_path=None):
    import numpy as np

    output = Path(output)
    config = read_json(output / "run_config.json")
    _, _, _, baseline_grades, _ = load_phase2a(
        config["phase2a_dir"]
        if Path(config["phase2a_dir"]).exists()
        else DEFAULT_PHASE2A
    )
    validation_ids = read_json(output / "split.json")["validation"]
    records = read_jsonl(output / "free.jsonl")
    expected = {
        (problem_id, seed, arm)
        for problem_id in validation_ids
        for seed in SEEDS
        for arm in ARMS
    }
    if {
        (row["problem_id"], row["seed"], row["arm"]) for row in records
    } != expected or len(records) != len(expected):
        raise ValueError(f"Free records incomplete: {len(records)}/{len(expected)}")
    payload = {
        "questions": len(validation_ids),
        "seeds": list(SEEDS),
        "arms": list(ARMS),
        "sampling": {
            **SAMPLE,
            "max_tokens": config["max_tokens"],
            "skip_special_tokens": False,
        },
        "grading": "pending",
        "metrics": None,
        "instruction": "Blind-grade the new free.jsonl outputs with the Phase 2A first-verifiable-step rubric, then pass --grades JSONL with problem_id, seed, arm, status (C/E/N/U).",
    }
    if grades_path is not None:
        grades = {}
        for row in read_jsonl(grades_path):
            key = row["problem_id"], row["seed"], row["arm"]
            if key in grades or row.get("status") not in ("C", "E", "N", "U"):
                raise ValueError(f"Invalid or duplicate grade: {key}")
            grades[key] = row
        if set(grades) != expected:
            raise ValueError("Free grades do not exactly cover the checkpoint")
        indices = bootstrap_indices(len(validation_ids))
        values, evaluable_values = {}, {}
        for arm in (*ARMS, "eager-w3", "native-bf16"):
            matrix, valid_matrix = [], []
            for problem_id in validation_ids:
                statuses = [
                    grades[problem_id, seed, arm]["status"]
                    if arm in ARMS
                    else baseline_grades[problem_id, seed, arm]["status"]
                    for seed in SEEDS
                ]
                matrix.append(sum(status == "E" for status in statuses) / len(SEEDS))
                valid = [status in ("C", "E") for status in statuses]
                valid_matrix.append(
                    sum(
                        status == "E" and ok
                        for status, ok in zip(statuses, valid, strict=True)
                    )
                    / sum(valid)
                    if any(valid)
                    else math.nan
                )
            values[arm] = np_array(matrix)
            evaluable_values[arm] = np_array(valid_matrix)
        payload["grading"] = "complete"
        payload["counts"] = {
            arm: dict(
                Counter(
                    grades[problem_id, seed, arm]["status"]
                    for problem_id in validation_ids
                    for seed in SEEDS
                )
            )
            for arm in ARMS
        }
        payload["metrics"] = {}
        for arm in ARMS:
            for baseline in ("eager-w3", "native-bf16"):
                delta = values[arm] - values[baseline]
                valid = np.isfinite(evaluable_values[arm]) & np.isfinite(
                    evaluable_values[baseline]
                )
                payload["metrics"][f"{arm}_minus_{baseline}"] = {
                    "all_trials": paired_stats(delta, indices),
                    "evaluable_only": paired_stats(
                        (evaluable_values[arm]-evaluable_values[baseline])[valid], bootstrap_indices(int(valid.sum()))
                    )
                    if valid.any()
                    else None,
                    "interpretation": "negative means fewer first-step errors in the patched arm",
                }
        payload["metrics"]["signed_minus_random"] = {
            "all_trials": paired_stats(
                values["signed"] - values["random_174438191"], indices
            ),
            "interpretation": "negative favors signed Top-25 over random-25",
        }
        payload["per_question"] = [
            {
                "problem_id": problem_id,
                **{
                    arm: {
                        "statuses": [
                            grades[problem_id, seed, arm]["status"]
                            if arm in ARMS
                            else baseline_grades[problem_id, seed, arm]["status"]
                            for seed in SEEDS
                        ]
                    }
                    for arm in (*ARMS, "eager-w3", "native-bf16")
                },
            }
            for problem_id in validation_ids
        ]
    write_json(output / ("free-graded-summary.json" if grades_path is not None else "free-summary.json"), payload)
    return payload


def require_config(output):
    path = Path(output) / "run_config.json"
    if not path.exists():
        raise ValueError(f"Missing {path}; run prepare first")
    return read_json(path)


def add_common(parser):
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base")
    parser.add_argument("--w3")
    parser.add_argument("--batch", type=int, default=16)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare_parser = subparsers.add_parser("prepare")
    prepare_parser.add_argument("--phase2a-dir", type=Path, default=DEFAULT_PHASE2A)
    prepare_parser.add_argument("--out", type=Path, required=True)
    prepare_parser.add_argument("--max-tokens", type=int, default=256)
    prepare_parser.add_argument("--smoke-questions", type=int)
    prepare_parser.set_defaults(function=prepare)
    for command in ("attribute", "static", "free", "all", "summarize"):
        command_parser = subparsers.add_parser(command)
        add_common(command_parser)
        if command == "summarize":
            command_parser.add_argument("--grades", type=Path)
        command_parser.set_defaults(function=None)
    selftest_parser = subparsers.add_parser("selftest")
    selftest_parser.set_defaults(function=lambda args: run_selftests())
    args = parser.parse_args(argv)
    if args.command == "selftest":
        return args.function(args)
    if args.command == "prepare":
        if args.smoke_questions is not None and args.smoke_questions < 1:
            parser.error("--smoke-questions must be positive")
        return args.function(args)
    config = require_config(args.out)
    if args.command in ("attribute", "static", "free", "all"):
        if not args.base or not args.w3:
            parser.error("--base and --w3 are required for model stages")
        if not Path(args.base).exists() or not Path(args.w3).exists():
            parser.error(
                "--base and --w3 must be existing local paths; offline mode only"
            )
    if args.command == "attribute":
        run_attribution(args)
        save_selection(args)
    elif args.command == "static":
        run_static(args)
        payload = static_summary(args.out)
        print(json.dumps(payload["decision"], indent=2), flush=True)
    elif args.command == "free":
        run_free(args)
        free_summary(args.out)
    elif args.command == "summarize":
        static_summary(args.out)
        payload = free_summary(args.out, args.grades)
        print(json.dumps(payload["grading"], indent=2), flush=True)
    elif args.command == "all":
        run_attribution(args)
        save_selection(args)
        run_static(args)
        payload = static_summary(args.out)
        print(json.dumps(payload["decision"], indent=2), flush=True)
        run_free(args)
        free_summary(args.out)
    return 0


def run_selftests():
    import unittest

    suite = unittest.defaultTestLoader.discover(
        str(ROOT / "tests"), pattern="test_v3_phase2b_minloop.py"
    )
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
