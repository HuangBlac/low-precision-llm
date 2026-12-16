"""Shared frozen-input, prompt, resume, and sampling helpers for the Dec 18 pilot."""

from __future__ import annotations

from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
from typing import Iterable


SEEDS = (174438191, 135725581)
SAMPLE = {"temperature": 0.6, "top_p": 0.95, "top_k": 20}
INSTRUCTION = r"Solve the problem and put your final answer in \boxed{...}."
LAYER_INDEX = 16


def file_sha256(path: Path) -> str:
    digest = sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def text_sha256(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


def token_ids_sha256(token_ids: Iterable[int]) -> str:
    return sha256(json.dumps(list(token_ids), separators=(",", ":")).encode()).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    records = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object")
            records.append(value)
    return records


def write_json_atomic(path: Path, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def append_jsonl(path: Path, record: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())


def verify_frozen_inputs(pilot_dir: Path, required: Iterable[str]) -> dict[str, str]:
    pilot_dir = Path(pilot_dir)
    manifest = pilot_dir / "FROZEN.sha256"
    if not manifest.is_file():
        raise ValueError(f"Missing freeze signal: {manifest}")
    verified = {}
    for line_number, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.strip().split(None, 1)
        if len(parts) != 2 or len(parts[0]) != 64:
            raise ValueError(f"Invalid freeze manifest line {line_number}")
        expected = parts[0].lower()
        try:
            int(expected, 16)
        except ValueError as error:
            raise ValueError(f"Invalid freeze hash on line {line_number}") from error
        name = parts[1].lstrip("*")
        candidate = pilot_dir / name
        target = candidate
        if not target.is_file():
            for parent in pilot_dir.parents:
                option = parent / name
                if option.is_file():
                    target = option
                    break
        if not target.is_file():
            raise ValueError(f"Freeze manifest file is missing: {name}")
        actual = file_sha256(target)
        if actual != expected:
            raise ValueError(f"Frozen hash mismatch for {name}: {actual} != {expected}")
        verified[target.name] = actual
    missing = sorted(set(required) - set(verified))
    if missing:
        raise ValueError(f"Freeze manifest does not cover: {', '.join(missing)}")
    if not verified:
        raise ValueError("Freeze manifest is empty")
    return verified


def validate_unique_rows(rows: list[dict], expected_count: int, label: str) -> None:
    if len(rows) != expected_count:
        raise ValueError(f"{label} requires {expected_count} rows, found {len(rows)}")
    identifiers = [row.get("id") for row in rows]
    if any(not isinstance(identifier, str) or not identifier for identifier in identifiers):
        raise ValueError(f"{label} has an invalid id")
    if len(set(identifiers)) != len(identifiers):
        raise ValueError(f"{label} has duplicate ids")


def load_a_rows(path: Path) -> list[dict]:
    rows = read_jsonl(path)
    validate_unique_rows(rows, 12, "A.jsonl")
    for row in rows:
        for field in ("question", "answer", "original", "correct", "paraphrase"):
            if not isinstance(row.get(field), str) or not row[field]:
                raise ValueError(f"A.jsonl row {row['id']} has invalid {field}")
    return rows


def load_b_rows(path: Path) -> list[dict]:
    rows = read_jsonl(path)
    validate_unique_rows(rows, 24, "B.jsonl")
    for row in rows:
        for field in ("question", "prefix", "reference"):
            if not isinstance(row.get(field), str) or not row[field]:
                raise ValueError(f"B.jsonl row {row['id']} has invalid {field}")
    return rows


def build_prompt(tokenizer, question: str, prefix: str) -> str:
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": question + "\n\n" + INSTRUCTION}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    return prompt + "<think>\n" + prefix


def derive_request_seed(identifier: str, seed: int) -> int:
    payload = f"dec18-pilot/{identifier}/{seed}".encode("utf-8")
    return int.from_bytes(sha256(payload).digest()[:8], "big") & ((1 << 63) - 1)


def output_key(record: dict) -> tuple[str, str, int]:
    return record["id"], record["condition"], int(record["seed"])


def load_completed(
    path: Path, input_sha256: str, protocol: str | None = None
) -> set[tuple[str, str, int]]:
    path = Path(path)
    if not path.exists():
        return set()
    completed = set()
    for record in read_jsonl(path):
        if record.get("input_sha256") != input_sha256:
            raise ValueError(f"{path} contains records from a different frozen input")
        if protocol is not None and record.get("protocol") != protocol:
            raise ValueError(f"{path} contains records from a different protocol")
        key = output_key(record)
        if key in completed:
            raise ValueError(f"{path} contains duplicate output key: {key}")
        completed.add(key)
    return completed


def sample_from_logits(logits, generators, sample: dict | None = None):
    import torch

    sample = SAMPLE if sample is None else sample
    if logits.ndim != 2 or len(generators) != logits.shape[0]:
        raise ValueError("Expected one logits row and generator per sequence")
    scaled = logits.float() / float(sample["temperature"])
    top_k = min(int(sample["top_k"]), scaled.shape[-1])
    top_k_threshold = torch.topk(scaled, top_k, dim=-1).values[..., -1, None]
    scaled = scaled.masked_fill(scaled < top_k_threshold, float("-inf"))
    sorted_logits, sorted_indices = torch.sort(scaled, descending=False)
    cumulative = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
    remove = cumulative <= 1.0 - float(sample["top_p"])
    remove[..., -1:] = False
    remove = remove.scatter(1, sorted_indices, remove)
    scaled = scaled.masked_fill(remove, float("-inf"))
    probabilities = torch.softmax(scaled, dim=-1)
    tokens = []
    for row_index, generator in enumerate(generators):
        draw = torch.multinomial(probabilities[row_index], 1, generator=generator)
        tokens.append(draw)
    return torch.cat(tokens)


def _layer_output(output):
    if isinstance(output, tuple):
        return output[0], output[1:]
    return output, ()


@contextmanager
def patch_layer16_output(model, donor=None, attention_mask=None):
    import torch

    stats = {"calls": 0, "max_abs_diff": 0.0}

    def hook(_module, _inputs, output):
        stats["calls"] += 1
        hidden, remainder = _layer_output(output)
        if donor is None:
            return output
        if donor.shape != hidden.shape or donor.dtype != hidden.dtype or donor.device != hidden.device:
            raise ValueError("Layer 16 donor shape, dtype, or device differs from W3 output")
        if attention_mask is None:
            replacement = donor
        else:
            mask = attention_mask.to(device=hidden.device, dtype=torch.bool).unsqueeze(-1)
            if mask.shape[:2] != hidden.shape[:2]:
                raise ValueError("Layer 16 attention mask shape differs from hidden states")
            replacement = torch.where(mask, donor, hidden)
        stats["max_abs_diff"] = max(
            stats["max_abs_diff"], float((replacement.float() - hidden.float()).abs().max().item())
        )
        return (replacement, *remainder) if remainder else replacement

    handle = model.model.layers[LAYER_INDEX].register_forward_hook(hook)
    try:
        yield stats
    finally:
        handle.remove()


@contextmanager
def capture_layer16_output(model):
    captured = []

    def hook(_module, _inputs, output):
        hidden, _remainder = _layer_output(output)
        captured.append(hidden.detach())

    handle = model.model.layers[LAYER_INDEX].register_forward_hook(hook)
    try:
        yield captured
    finally:
        handle.remove()
