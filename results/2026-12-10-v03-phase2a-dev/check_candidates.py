"""Check frozen Phase 2A candidate text against the exact Phase 1.5 tokenizer."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path.cwd() / "scripts/eval"))
from run_shared_first_step import build_requests, load_tokenizer

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("manifest", type=Path)
parser.add_argument("base")
parser.add_argument("output", type=Path)
args = parser.parse_args()
tokenizer = load_tokenizer(args.base)
rows = [json.loads(line) for line in args.manifest.read_text().splitlines()]
requests = build_requests(rows, tokenizer, 256, 18432)
results = []
for row, request in zip(rows, requests, strict=True):
    prefix_ids = request["input_token_ids"]
    expected = row.get("source_input_sha256")
    if expected is not None and request["input_sha256"] != expected:
        raise ValueError(f"{row['problem_id']}: prior input does not match")
    prefix = tokenizer.decode(prefix_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    item = {**request, **row, "candidate_token_ids": {}}
    for group in ("correct", "wrong"):
        candidate_ids = []
        for candidate in row[group]:
            full_ids = tokenizer.encode(prefix + candidate, add_special_tokens=False)
            if full_ids[:len(prefix_ids)] != prefix_ids or len(full_ids) <= len(prefix_ids):
                raise ValueError(f"{row['problem_id']}: retokenized prefix or empty candidate")
            candidate_ids.append(full_ids[len(prefix_ids):])
        item["candidate_token_ids"][group] = candidate_ids
    results.append(item)

assert Counter(r["position_type"] for r in results) == {"normal": 12, "pivot": 12}
with args.output.open("x") as f:
    for row in results:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
print("Validated", sum(bool(r.get("source_input_sha256")) for r in results),
      "original input hashes and", sum(len(r["correct"]) + len(r["wrong"]) for r in results),
      "full-context candidate tokenizations.")
