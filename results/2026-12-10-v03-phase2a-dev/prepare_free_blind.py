"""Join unchanged native W3 samples and eager W3 replays under blind labels."""
import argparse
import json
from pathlib import Path
import random

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("run", type=Path)
parser.add_argument("source", type=Path)
args = parser.parse_args()
read = lambda path: [json.loads(line) for line in path.read_text().splitlines()]
rows = {r["problem_id"]:r for r in read(args.run / "tokenized.jsonl") if r["position_type"] == "pivot"}
eager = read(args.run / "eager-free.jsonl")
native = [r for seed in (174438191, 135725581)
          for r in read(args.source / f"w3a16_gptq_cot-{seed}/predictions.jsonl")
          if r["problem_id"] in rows]
for runs in (eager, native):
    assert {(r["problem_id"], int(r["seed"])) for r in runs} == {
      (key, seed) for key in rows for seed in (174438191,135725581)}
    assert all(r["input_sha256"] == rows[r["problem_id"]]["source_input_sha256"] for r in runs)
pairs = [(k, r) for k, rs in (("eager-W3", eager), ("native-W3-phase15", native)) for r in rs]
random.Random(174438191).shuffle(pairs)
with (args.run/"free-blind.jsonl").open("x") as blind, (args.run/"free-blind-key.jsonl").open("x") as key:
    for idx,(backend,r) in enumerate(pairs,1):
        pid = r["problem_id"]
        label = f"A{idx:02d}"
        blind.write(json.dumps({"id":label,"problem_id":pid,"question":rows[pid]["question"],
                                "prefix":rows[pid]["prefix"],"continuation":r["output"]},
                               ensure_ascii=False) + "\n")
        key.write(json.dumps({"id":label,"backend":backend,"seed":r["seed"],"problem_id":pid}) + "\n")
