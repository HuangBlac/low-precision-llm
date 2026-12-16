"""Readable, one-based indices for side-by-side inspection of all four recipes."""
import gzip
import csv
import json
from pathlib import Path

arms = {"awq":"w4a16_awq","gptq":"w4a16_gptq","cot":"w3a16_gptq_cot","wiki":"w3a16_gptq"}


def read(name):
    return [json.loads(s) for s in (Path("results")/name).read_text().splitlines()]


def main():
    refs=read("generated.jsonl")
    scores={k:read(f"kl_{k}.jsonl") for k in arms}
    with gzip.open("positions.csv.gz","xt",encoding="utf-8",newline="") as file:
        w=csv.writer(file,lineterminator="\n")
        w.writerow(["problem_id","level","generated_step","token_id"]+
                   [f"{k}_{field}" for k in arms for field in ("kl128","kl_full")])
        for i,ref in enumerate(refs):
            assert all(a[i]["tokens"]==ref["tokens"] and a[i]["problem_id"]==ref["problem_id"]
                       for a in scores.values())
            for j,token in enumerate(ref["tokens"]):
                w.writerow([ref["problem_id"],ref["level"],j+1,token]+
                           [a[i][field][j] for a in scores.values() for field in ("kl","full_kl")])
    preds=[read(f"predictions_{group}.jsonl") for group in arms.values()]
    fields=["correct_complete","generated_tokens","unclosed_truncation","post_think_truncation"]
    with open("behavior.csv","x",newline="",encoding="utf-8") as file:
        w=csv.writer(file,lineterminator="\n")
        w.writerow(["problem_id"]+[f"{arm}_{field}" for arm in arms for field in fields])
        for items in zip(*preds,strict=True):
            assert len({x["problem_id"] for x in items})==1
            w.writerow([items[0]["problem_id"]]+[int(r[k]) for r in items for k in fields])


if __name__=="__main__":
    main()
