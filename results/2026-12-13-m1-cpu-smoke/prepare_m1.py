"""Build M1 inputs offline. Only the problem column feeds the evaluation blacklist."""
import argparse
import hashlib
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.json as arrow_json
import pyarrow.parquet as pq
from transformers import AutoTokenizer

import run_vllm_overthinking as base

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / "results/2026-12-08-reasoning-quant-overthinking/a100-20261209"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def key(text):
    return digest("".join(text.split()).encode())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def prepare(assets, out):
    out.mkdir(parents=True, exist_ok=False)
    config = json.loads((OLD / "full/run_config.json").read_text())
    spec = config["spec"]
    data = assets / "data"
    model = assets / "Qwen3-4B"
    train = data / "math-lighteval-train.parquet"
    wiki = data / "wikitext.parquet"
    evaluation = data / "math500.jsonl"
    expected = {train: "eca6e667f4305dd5e5ba09b4fd55e7f3174a0fbe361cdfd4c44758b593a76933",
                wiki: spec["calibration_file_sha256"], evaluation: spec["dataset_file_sha256"],
                model / "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
                model / "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101"}
    for path, sha in expected.items():
        require(digest(path.read_bytes()) == sha, str(path))
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    blocks = out / "wikitext_calib.jsonl"
    job = dict(spec=spec, model=str(model), revision=None, seed=spec["seed"],
               calibration_file=str(wiki), general_calibration=str(blocks),
               calib_samples=spec["calib_samples"], cot_dataset_file=str(train),
               prompts=str(OLD / "full/prompts.jsonl"), max_tokens=spec["max_tokens"])
    base.write_general_blocks(job, tok, pq.read_table(wiki, columns=["text"]).to_pylist())
    wiki_sha = digest(blocks.read_bytes())
    require(f"{wiki_sha}  full/.wikitext_calib.jsonl" in
            (OLD / "staging/prepared.sha256").read_text().splitlines(), "WikiText mismatch")
    rows = pq.read_table(train).to_pylist()
    candidates = base.select_cot_candidates(job, tok, rows)
    used = base.read_rows(OLD / "full/bf16_cot_calib.jsonl")
    excluded = {key(row["problem"]) for row in candidates}
    require(len(excluded) == 512 and len(used) == 91 and
            all(key(r["problem"]) in excluded for r in used), "calibration mismatch")
    schema = pa.schema([("problem", pa.string())])
    opts = arrow_json.ParseOptions(explicit_schema=schema, unexpected_field_behavior="ignore")
    table = arrow_json.read_json(evaluation, parse_options=opts)
    blacklist = {key(text) for text in table.column(0).to_pylist()}
    require(len(blacklist) == 500, "invalid MATH-500")
    excluded.update(blacklist)
    text = "".join("".join(tok.decode(r["input_ids"]).split()) for r in base.read_rows(blocks))
    order = sorted(range(len(rows)), key=lambda i: digest(f"M1-v1|math_train/{i}".encode()))
    quota = {"Level 4": 7, "Level 5": 9}
    selected = []
    for i in order:
        r = rows[i]
        level = r["level"]
        h = key(r["problem"])
        if not quota.get(level) or h in excluded or "".join(r["problem"].split()) in text:
            continue
        row = base.render_problem(dict(problem=r["problem"], unique_id=f"math_train/{i}",
                                       level=level[-1], subject=r["type"], answer=None), tok)
        if len(row["prompt_token_ids"]) + spec["max_tokens"] > base.MAX_MODEL_LEN:
            continue
        del row["answer"]
        row["problem_sha256"] = h
        selected.append(row)
        excluded.add(h)
        quota[level] -= 1
        if not any(quota.values()):
            break
    require(len(selected) == 16, "incomplete reference set")
    refs = out / "references.jsonl"
    base.write_rows(refs, selected)
    manifest = dict(version="M1-v1", reference_seed=20261213, calibration_seed=spec["seed"],
                    model_revision=config["model_revision"], train_revision=base.COT_REVISION,
                    wiki_sha256=wiki_sha, references_sha256=digest(refs.read_bytes()),
                    candidates_sha256=base.fingerprint([r["problem_id"] for r in candidates]),
                    blacklist_sha256=base.fingerprint(sorted(blacklist)),
                    ids=[r["problem_id"] for r in selected])
    base.write_json(out / "inputs.json", manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--assets", type=Path, default=Path.home() /
                        ".local/share/low-precision-llm/releases/reasoning-a100-20261209/assets")
    args = parser.parse_args()
    prepare(args.assets, args.out)
