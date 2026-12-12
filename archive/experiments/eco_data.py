"""Prepare fixed English C4 token streams for the ECO experiment."""

import argparse
import gzip
import hashlib
import json
import os
import sys
import tempfile
import time
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np


C4_REVISION = "607bd4c8450a42878aa9ddc051a65a055450ef87"
T5_REVISION = "df1b051c49625cf57a3d0d8d3863ed4d13564fe4"
C4_BASE = f"https://huggingface.co/datasets/allenai/c4/resolve/{C4_REVISION}/en"
T5_MODEL = f"https://huggingface.co/google-t5/t5-small/resolve/{T5_REVISION}/spiece.model"
T5_MODEL_SHA256 = "d60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86"
SPLITS = {"train": (1024, 640 * 4096 + 1), "validation": (8, 256 * 512 + 1)}
DEFAULT_SEED = 174438191


def read_with_retries(url, read, attempts, timeout):
    for attempt in range(attempts):
        # A fresh resolver URL also refreshes any expired signed CDN redirect.
        request_url = url if attempt == 0 else f"{url}?retry={time.time_ns()}"
        request = Request(request_url, headers={"User-Agent": "eco-c4-data/1"})
        try:
            with urlopen(request, timeout=timeout) as response:
                return read(response)
        except (OSError, HTTPException, EOFError) as exc:
            if isinstance(exc, HTTPError) and exc.code < 500 and exc.code not in (403, 408, 429):
                raise
            if attempt + 1 == attempts:
                raise RuntimeError(f"Could not read {url} after {attempts} attempts") from exc
            delay = min(2**attempt, 30)
            print(f"Retrying {url} in {delay}s after {exc}", file=sys.stderr, flush=True)
            time.sleep(delay)


def read_tokenizer_model(response):
    model = response.read()
    if hashlib.sha256(model).hexdigest() != T5_MODEL_SHA256:
        raise OSError("T5 SentencePiece model SHA-256 mismatch")
    return model


def shard_order(split, count, seed):
    names = [f"c4-{split}.{index:05d}-of-{count:05d}.json.gz" for index in range(count)]
    return sorted(names, key=lambda name: hashlib.sha256(f"{seed}:{name}".encode()).digest())


def tokenize_shard(response, tokenizer, output, seen):
    selected = set()
    used = 0
    rows = 0
    duplicates = 0
    raw_hash = hashlib.sha256()
    text_hash = hashlib.sha256()
    with gzip.GzipFile(fileobj=response) as data:
        for row in data:
            rows += 1
            raw_hash.update(row)
            document = json.loads(row)["text"]
            fingerprint = hashlib.sha256(document.encode("utf-8")).digest()
            if fingerprint in seen or fingerprint in selected:
                duplicates += 1
                continue
            ids = tokenizer.encode(document, out_type=int, add_eos=True)
            length = min(len(ids), len(output) - used)
            output[used : used + length] = ids[:length]
            used += length
            selected.add(fingerprint)
            text_hash.update(fingerprint)
            if used == len(output):
                break
    return selected, {
        "source_rows_read": rows,
        "source_jsonl_prefix_sha256": raw_hash.hexdigest(),
        "selected_documents": len(selected),
        "selected_document_hashes_sha256": text_hash.hexdigest(),
        "duplicate_documents_skipped": duplicates,
        "tokens": used,
    }


def prepare_split(split, count, token_count, seed, tokenizer, seen, directory, attempts, timeout):
    path = directory / f"{split}.npy"
    tokens = np.lib.format.open_memmap(path, mode="w+", dtype="<u2", shape=(token_count,))
    shards = []
    used = 0
    for name in shard_order(split, count, seed):
        url = f"{C4_BASE}/{name}"
        print(f"Reading {split} from {name}", flush=True)
        selected, record = read_with_retries(
            url, lambda response: tokenize_shard(response, tokenizer, tokens[used:], seen), attempts, timeout
        )
        shards.append({"file": name, "url": url, **record})
        seen.update(selected)
        used += record["tokens"]
        if used == token_count:
            break
    if used != token_count:
        raise RuntimeError(f"C4 {split} yielded {used:,} tokens, expected {token_count:,}")
    tokens.flush()
    del tokens
    return {"file": path.name, "tokens": used, "sha256": file_sha256(path), "shards": shards}


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare(output, seed, attempts, timeout):
    try:
        import sentencepiece
    except ImportError as exc:
        raise RuntimeError("Install numpy and sentencepiece before preparing C4") from exc

    output = output.resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Use a new or empty output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".eco-data-", dir=output.parent) as temporary:
        stage = Path(temporary) / "output"
        stage.mkdir()
        model = read_with_retries(T5_MODEL, read_tokenizer_model, attempts, timeout)
        tokenizer = sentencepiece.SentencePieceProcessor(model_proto=model)
        if tokenizer.eos_id() < 0 or tokenizer.get_piece_size() > 65536:
            raise ValueError("The tokenizer requires a valid EOS and IDs that fit in uint16")
        manifest = {
            "dataset": "allenai/c4",
            "subset": "en",
            "dataset_revision": C4_REVISION,
            "seed": seed,
            "shard_order": "ascending SHA256 of UTF-8 seed:filename",
            "document_order": "original JSONL order within each shard",
            "deduplication": "SHA256 of exact UTF-8 text across both splits, with train first",
            "tokenizer": {
                "id": "google-t5/t5-small",
                "revision": T5_REVISION,
                "url": T5_MODEL,
                "sha256": T5_MODEL_SHA256,
                "implementation": f"sentencepiece {sentencepiece.__version__}",
                "vocab_size": tokenizer.get_piece_size(),
                "eos_id": tokenizer.eos_id(),
                "encoding": "deterministic SentencePiece with one EOS per document and no BOS",
            },
            "dtype": "<u2",
            "splits": {},
        }
        seen = set()
        for split, (shard_count, token_count) in SPLITS.items():
            manifest["splits"][split] = prepare_split(
                split, shard_count, token_count, seed, tokenizer, seen, stage, attempts, timeout
            )
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        os.rename(stage, output)
    print(f"Prepared C4 data in {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="new or empty directory for the token streams")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--attempts", type=int, default=5, help="maximum attempts for each download")
    parser.add_argument("--timeout", type=float, default=60, help="network socket timeout in seconds")
    args = parser.parse_args()
    if args.attempts < 1 or args.timeout <= 0:
        parser.error("--attempts and --timeout must be positive")
    prepare(args.output_dir, args.seed, args.attempts, args.timeout)


if __name__ == "__main__":
    main()
