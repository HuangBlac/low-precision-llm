"""Aggregate blinded semantic grades for paired, two-seed dev continuations."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.stats import beta
from tokenizers import Tokenizer

from run_vllm_overthinking import answers_equal, last_boxed


MODELS = ("bf16", "w3a16_gptq_cot")
SEEDS = (174438191, 135725581)
CONDITIONS = ("clean", "wrong", "located")
METRICS = ("use", "relation", "detected", "final", "trunc")


def read_rows(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_once(path, text):
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise ValueError(f"Existing artifact differs: {path}")
        return
    with path.open("x", encoding="utf-8") as handle:
        handle.write(text)


def join_trials(directory, tokenizer):
    cases = {r["problem_id"]: r for r in read_rows(directory / "manifest.jsonl")}
    raw = {}
    for path in sorted(directory.glob("*-*/results.jsonl")):
        for row in read_rows(path):
            if row["output_id"] in raw:
                raise ValueError("Duplicate output ID")
            raw[row["output_id"]] = row
    key = json.loads((directory / "blind-key.json").read_text())
    grade_rows = read_rows(directory / "blind-grades.jsonl")
    if set(key.values()) != set(raw) or len(grade_rows) != len(key):
        raise ValueError("Blinding key, grades and raw runs must cover the same records")
    trials = {}
    hashes = defaultdict(set)
    for grade in grade_rows:
        row = raw[key[grade["blind_id"]]]
        pid = row["problem_id"]
        model, seed, condition = row["model"], row["seed"], row["condition"]
        trial_key = pid, model, condition, seed
        if trial_key in trials or any(grade[k] not in (0, 1) for k in METRICS[:3]):
            raise ValueError(f"Duplicate or invalid trial {trial_key}")
        if grade["use"] > grade["relation"]:
            raise ValueError("Use of the correct relation requires the relation to be present")
        hashes[pid, condition].add(row["input_token_ids_sha256"])
        ids = row["completion_token_ids"]
        end = row["think_end_token_id"]
        answer = None
        if end in ids:
            answer = last_boxed(tokenizer.decode(ids[ids.index(end) + 1:], skip_special_tokens=True))
        gold = cases[pid]["rule"]["final_reference"]
        trials[trial_key] = dict(grade, model=model, seed=seed, condition=condition,
                                 problem_id=pid, boxed=answer,
                                 final=int(row["finish_reason"] == "stop" and answers_equal(gold, answer)),
                                 trunc=int(row["finish_reason"] == "length"))
    expected = {(p, m, c, s) for p in cases for m in MODELS for c in CONDITIONS for s in SEEDS}
    if set(trials) != expected or any(len(h) != 1 for h in hashes.values()):
        raise ValueError("Incomplete trial grid or non-identical paired input tokens")
    return cases, trials


def interval(percentages, indices):
    estimates = percentages[indices].mean(axis=1)
    return np.quantile(estimates, [0.025, 0.975]).round(3).tolist()


def summarize_stratum(trials, problems):
    n = len(problems)
    sample = np.random.default_rng(SEEDS[0]).integers(n, size=(20000, n))
    tab, main_differences = {}, {}
    for condition in CONDITIONS:
        for metric in METRICS:
            values = np.array([[[trials[p, m, condition, s][metric] for s in SEEDS]
                                for m in MODELS] for p in problems])
            pair_diff = values[:, 1] - values[:, 0]
            pp = 100 * pair_diff.mean(axis=1)
            discordant = int((pair_diff != 0).any(axis=1).sum())
            upper = beta.ppf(.95, discordant + 1, n - discordant) if discordant < n else 1.
            tab[f"{condition}/{metric}"] = dict(
                n_questions=n, n_draws_per_model=n * len(SEEDS), counts=values.sum(axis=(0, 2)).tolist(),
                per_seed_counts=values.sum(axis=0).tolist(), RD_pp=round(float(pp.mean()), 3),
                CI95_pp=interval(pp, sample), any_discordant_questions=discordant,
                one_sided_discordance_upper95_pp=round(100 * float(upper), 3),
                discordance_by_seed=[dict(bf_only=int((col < 0).sum()), w3_only=int((col > 0).sum()))
                                     for col in pair_diff.T])
            if metric == "use":
                main_differences[condition] = pp
    effect = main_differences["located"] - main_differences["wrong"]
    tab["cue_interaction_pp"] = dict(RD=round(float(effect.mean()), 3), CI95=interval(effect, sample))
    return tab


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--tokenizer", type=Path, required=True)
    args = parser.parse_args()
    cases, trials = join_trials(args.directory, Tokenizer.from_file(str(args.tokenizer)))
    strata = {"all": list(cases), "controlled": [], "natural_W3": []}
    for p, r in cases.items():
        label = "natural_W3" if r["source"].startswith("archived W3") else "controlled"
        strata[label].append(p)
    outcome = dict(models=MODELS, seeds=SEEDS, bootstrap_draws=20000,
                   delta="W3 minus BF16 in percentage points; seeds averaged within problem",
                   strata={k: summarize_stratum(trials, v) for k, v in strata.items()})
    write_once(args.directory / "behavior_metrics.json", json.dumps(outcome, indent=2) + "\n")
    scored = sorted(trials.values(), key=lambda x: x["blind_id"])
    write_once(args.directory / "scored_trials.jsonl",
               "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in scored))


if __name__ == "__main__":
    main()
