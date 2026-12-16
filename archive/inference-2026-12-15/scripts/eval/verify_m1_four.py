"""Verify paired runs and checkpoint archives, and compute both KL summaries."""
import argparse
import hashlib
import math
import zipfile
from pathlib import Path

from m1_w4_run import GROUPS, FIELDS, check, inputs, old, sha
from m1_w4_stats import stratified_kl_bootstrap, exact_mcnemar, holm_adjust
import numpy as np
from itertools import combinations

LABELS = {"awq":"W4A16-AWQ","gptq":"W4A16-GPTQ","cot":"W3A16-GPTQ-MATH","wiki":"W3A16-GPTQ-WIKI"}
PAIRS = [("awq","gptq"),("cot","wiki")]



def weights(archive, arm, digest):
    with zipfile.ZipFile(archive) as zipped:
        manifest = zipped.read(f"{arm}/SHA256SUMS")
        check(hashlib.sha256(manifest).hexdigest() == digest, "weight identity")
        items = set()
        for row in manifest.decode().splitlines():
            expected, name = row.split("  ", 1)
            items.add(name)
            with zipped.open(f"{arm}/{name}") as src:
                check(hashlib.file_digest(src, "sha256").hexdigest() == expected, name)
        check({"tokenizer.json", "config.json", "overthinking_export.json"} <= items
              and any(s.endswith(".safetensors") for s in items), "checkpoint contents")


def validate(root, source, archives):
    job, refs = inputs(root)
    path = source / "generated.jsonl"
    generated = old.read_rows(path)
    ref_sha = sha(path)
    ready = old.read_json(source / "bf16_ready.json")
    check(ready["sha256"] == ref_sha and ready["n"] == sum(len(x["tokens"]) for x in generated), "reference identity")
    for ref, row in zip(refs, generated, strict=True):
        for key in ("problem_id", "level", "prompt_token_ids"):
            check(row[key] == ref[key], key)
        check(0 < row["n"] == len(row["tokens"]) <= 16384 and row["finish_reason"] in ("stop", "length"), "reference length")
        check(row["finish_reason"] != "length" or row["n"] == 16384, "truncated before limit")
    for i in range(2):
        pilot = old.read_json(source / f"pilot_{i}.json")
        check(pilot["problem_id"] == refs[i]["problem_id"] and
              max(pilot["self_abs_full"], pilot["self_abs_top128"]) <= 1e-6 and
              len(pilot["top1"]) == 3 and all(x["match"] for x in pilot["top1"]), "pilot")
    ids = [p["problem_id"] for p in old.read_rows(root / "input/prompts.jsonl")]
    manifests = {}
    shared = []
    for arm in GROUPS:
        markers = [old.read_json(source / f"{stage}_{arm}.done.json") for stage in ("build", "replay", "solve")]
        check(all(m["run_id"] == job["run_id"] and m["seed"] == job["seed"] for m in markers), "run ID")
        digest = markers[0]["weight_manifest"]
        check(all(m["weight_manifest"] == digest for m in markers), "weight mismatch")
        weights(archives / f"Qwen3-4B-{LABELS[arm]}-20261215.zip", arm, digest)
        manifests[arm] = digest
        preds = old.read_rows(source / f"predictions_{GROUPS[arm]}.jsonl")
        check([p["problem_id"] for p in preds] == ids, "prediction order")
        for p in preds:
            check(p["run_id"] == job["run_id"] and p["group"] == GROUPS[arm], "prediction identity")
            check(p["completion"].strip() and 0 < p["generated_tokens"] == len(p["token_ids"]) <= 16384,
                  "empty or invalid completion")
            check(p["finish_reason"] in ("length", "stop") and (p["finish_reason"] == "stop" or
                  p["generated_tokens"] == 16384), "incomplete generation")
            check(not p["correct_complete"] or (p["finish_reason"]=="stop" and p["think_closed"]), "delivery")
        check(old.summarize(preds) == old.read_json(source / f"summary_{arm}.json"), "behavior summary")
        rows = old.read_rows(source / f"kl_{arm}.jsonl")
        for i, (ref, row) in enumerate(zip(generated, rows, strict=True)):
            check(row["weight_manifest"] == digest and row["reference_sha256"] == ref_sha, "KL identity")
            for key in ("problem_id", "tokens", "level", "n"):
                check(row[key] == ref[key], key)
            for key in FIELDS:
                check(len(row[key]) == row["n"] and all(map(math.isfinite, row[key])), key)
            check(row["logp_error"] < .001, "token logprob alignment")
            for k, f in zip(row["kl"], row["full_kl"], strict=True):
                check(min(k, f) >= -1e-8 and k <= f + 1e-5, "KL range")
            check(math.fsum(row["kl"]) == row["sum_kl"] and math.fsum(row["full_kl"]) == row["sum_full"], "sums")
            bf = [row[k] for k in ("bf16_logp", "bf16_tail", "bf16_top1")]
            if arm == "awq":
                shared.append(bf)
            else:
                check(shared[i] == bf, "BF16 probabilities differ")
    check(len(set(manifests.values())) == 4, "duplicate weights")
    return dict(manifests=manifests, reference_sha256=ref_sha, positions=ready["n"],
                reference_lengths=[x["n"] for x in generated],
                reference_hit_limit=sum(r["finish_reason"]=="length" for r in generated))


def pair_stats(left, right, data):
    diff = np.array(data[left]["behavior"], dtype=float) - np.array(data[right]["behavior"], dtype=float)
    check(diff.shape == (64,4), "behavior shape")
    rng = np.random.default_rng(20261215)
    resampled = diff[rng.integers(0,64,size=(20000,64))].mean(1)
    ci = np.quantile(resampled,[.025,.975],axis=0)
    names = ["delivery", "length", "unclosed", "after_close"]
    stats = {k:dict(delta=float(diff[:,i].mean()),ci95=ci[:,i].tolist()) for i,k in enumerate(names)}
    a, b = (int((diff[:,0]==s).sum()) for s in (1,-1))
    test = exact_mcnemar(a,b)
    point = stats["delivery"]["delta"]
    out = dict(a=left,b=right,behavior=stats,mcnemar=dict(a_only=a, b_only=b, p=test["p_two_sided_exact"]))
    for key in ("kl", "full_kl"):
        questions = []
        for x,y in zip(data[left]["scores"],data[right]["scores"],strict=True):
            check(x["problem_id"] == y["problem_id"] and x["n"] == y["n"], "unpaired")
            questions.append(dict(level=x["level"],token_count=x["n"],problem_id=x["problem_id"],
                                  delta_kl_sum=math.fsum(x[key])-math.fsum(y[key])))
        samples = stratified_kl_bootstrap(questions)
        low, high = np.quantile(samples,[.025,.975]).tolist()
        count = sum(q["token_count"] for q in questions)
        delta_sum = math.fsum(q["delta_kl_sum"] for q in questions)
        delta = delta_sum / count
        removed = {q["problem_id"]:(delta_sum-q["delta_kl_sum"])/(count-q["token_count"]) for q in questions}
        stable = all(value*delta>0 for value in removed.values())
        out[key] = dict(delta=delta,ci95=[low,high],leave_one_out=removed,
                        point_relation=relation(delta,point),decided=stable and low*high>0)
    return out


def relation(kl_delta,delivery_delta):
    product=kl_delta*delivery_delta
    return "consistent" if product<0 else ("reverse" if product>0 else "tie")


def summarize(source, audit):
    data = {}
    summary = {}
    for arm, group in GROUPS.items():
        rows = old.read_rows(source / f"kl_{arm}.jsonl")
        pred = old.read_rows(source / f"predictions_{group}.jsonl")
        data[arm] = dict(scores=rows, behavior=[
            [p["correct_complete"],p["generated_tokens"],p["unclosed_truncation"],p["post_think_truncation"]]
            for p in pred])
        metrics = {}
        for key in ("kl","full_kl"):
            sums = [math.fsum(row[key]) for row in rows]
            metrics[key] = math.fsum(sums) / audit["positions"]
            metrics["equal_question_"+key] = math.fsum(s/r["n"] for s,r in zip(sums,rows))/len(sums)
        metrics["retained"] = metrics["kl"]/metrics["full_kl"]
        for field in ("correct_complete","generated_tokens","unclosed_truncation","post_think_truncation"):
            metrics[field] = sum(p[field] for p in pred)
        metrics["mean_length"] = metrics["generated_tokens"]/len(pred)
        metrics["delivery"] = metrics["correct_complete"]/len(pred)
        metrics["seconds"] = {k:old.read_json(source / f"{k}_{arm}.done.json")["seconds"]
                              for k in ("build","solve","replay")}
        metrics["vllm_generate_seconds"]=pred[0]["group_run"]["wall_time_s"]
        metrics["replay_seconds"]=old.read_json(source / f"replay_{arm}.json")["seconds"]
        metrics["peak_bytes"]=max(r["peak_bytes"] for r in rows)
        summary[arm] = metrics
    paired = [pair_stats(a,b,data) for a,b in PAIRS]
    adjusted = holm_adjust([r["mcnemar"]["p"] for r in paired])
    for item,p in zip(paired,adjusted,strict=True):
        item["mcnemar"]["holm_p"] = p
        for name in ("kl","full_kl"):
            score = item[name]
            score["classification"] = score["point_relation"] if score["decided"] and p<=.05 else "undecided"
    all_pairs = []
    for a,b in combinations(GROUPS,2):
        x,y=summary[a],summary[b]
        delta=x["delivery"]-y["delivery"]
        all_pairs.append(dict(a=a,b=b,delta_delivery=delta,
                         **{k:relation(x[k]-y[k],delta) for k in ("kl","full_kl")}))
    return dict(audit=audit,scope=dict(arms=GROUPS,reference_count=16,behavior_per_arm=64,
                metric="kl is top128 plus tail, full_kl uses all logits, nats/token",
                sign="A minus B; opposite signs are consistent",bootstrap=20000,kl_seed=20261214,
                behavior_seed=20261215,reference_seed=20261213,quant_and_decode_seed=174438191),
                groups=summary,pairs=paired,all_pairs=all_pairs,
                excluding_wiki=[p for p in all_pairs if "wiki" not in (p["a"],p["b"])],
                reference_gen=old.read_json(source / "generated.time.json"))


def main():
    parser=argparse.ArgumentParser()
    for field in ("root","source","archives","metrics"):
        parser.add_argument(field,type=Path)
    args=parser.parse_args()
    check(not args.metrics.exists(),"output exists")
    audit=validate(args.root,args.source,args.archives)
    report=summarize(args.source,audit)
    old.write_json(args.metrics,report)
    print(report["groups"])


if __name__=="__main__":
    main()
