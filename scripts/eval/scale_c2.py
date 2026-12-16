"""Bounded length-matched unpaired scale training (Protocol 14 v2, Arm C2)."""
import argparse
import json
import math
import random
import re
from numbers import Real
from pathlib import Path

import torch
import run_aime_baseline as aime
from scale_objectives import token_loss

DEFAULT_BETA = 50.0
DEFAULT_NEG_WEIGHT = 0.3
DEFAULT_LR = 2e-4
DEFAULT_GRAD_CLIP = 0.5
DEFAULT_MAX_REL = 0.01
DEFAULT_SEED = 174438191


def _load_vocab(tokenizer_json: Path) -> dict[int, str]:
    with tokenizer_json.open("r", encoding="utf-8") as f:
        data = json.load(f)
    vocab = {int(v): k for k, v in data["model"]["vocab"].items()}
    for item in data.get("added_tokens", []):
        vocab[int(item["id"])] = item["content"]
    return vocab


def _decode_tokens(token_ids, vocab: dict[int, str]) -> str:
    return "".join(vocab.get(int(i), "") for i in token_ids).replace("Ġ", " ").replace("Ċ", "\n")


def choice_value(problem: str, box: str | None) -> str | None:
    """Resolve a letter only when the question gives a unique integer choice."""
    if not box or not re.fullmatch(r"[A-E]", box):
        return box
    matches = re.findall(
        r"\(" + box + r"\)\s*\}\s*\\?\s*([+-]?[0-9]+)(?=\s*(?:\\q+uad|\$|$))",
        problem,
    )
    if len(matches) != 1:
        raise ValueError(f"Ambiguous or missing numeric option {box}, review before training")
    return matches[0]


def classify_trajectory(row: dict, vocab: dict[int, str] | None = None, *,
                        problem: str = "") -> tuple[str, str | None]:
    """Classify a trajectory using the last \\boxed{...} after </think>.

    Returns (status, parsed_box) where status is one of:
      - 'correct': last boxed integer or mapped choice equals gold after natural closure
      - 'natural_wrong': natural stop, closed </think>, non-matching or non-integer/missing boxed answer
      - 'truncated': did not naturally stop or </think> unclosed
    """
    if row["finish_reason"] != "stop" or not row["think_closed"]:
        return "truncated", None
    if row.get("correct_complete"):
        return "correct", str(row["boxed_answer"])
    box = row.get("boxed_answer")
    if box is not None:
        cleaned = choice_value(problem, str(box).strip()).replace(",", "")
        if re.fullmatch(r"[+-]?[0-9]+", cleaned) and int(cleaned) == int(row["answer"]):
            return "correct", str(box).strip()
        return "natural_wrong", str(box)
    if vocab is None:
        raise ValueError("tokenizer vocab required to relabel rows with boxed_answer=None")
    text = _decode_tokens(row["token_ids"], vocab)
    _, closed, final = text.partition("</think>")
    if not closed:
        return "truncated", None
    last = aime.last_boxed(final)
    if last is None:
        return "natural_wrong", None
    cleaned = choice_value(problem, last.strip()).replace(",", "")
    if re.fullmatch(r"[+-]?[0-9]+", cleaned) and int(cleaned) == int(row["answer"]):
        return "correct", last.strip()
    return "natural_wrong", last


def load_relabeled_pool(input_dir: Path, tokenizer_json: Path) -> dict:
    """Load the existing two W3 draws and separate into positives, natural negatives, and truncated."""
    prompts = aime.read_rows(input_dir / "prompts.jsonl")
    vocab = _load_vocab(tokenizer_json)
    positives, negatives, truncated = [], [], []
    for seed in aime.DEFAULT_SEEDS[:2]:
        draws = aime.read_rows(input_dir / f"draw_{seed}.jsonl")
        for prompt_row, draw_row in zip(prompts, draws, strict=True):
            if draw_row["seed"] != seed or draw_row["problem_id"] != prompt_row["problem_id"]:
                raise ValueError(f"mismatched row {draw_row['problem_id']}@{seed}")
            if len(draw_row["token_ids"]) != draw_row["generated_tokens"]:
                raise ValueError(f"inconsistent token count {draw_row['problem_id']}@{seed}")
            if str(draw_row["answer"]) != str(prompt_row["answer"]):
                raise ValueError(f"gold mismatch for {draw_row['problem_id']}@{seed}")
            status, parsed = classify_trajectory(draw_row, vocab, problem=prompt_row["problem"])
            record = {
                "id": f"{prompt_row['problem_id']}@{seed}",
                "problem_id": prompt_row["problem_id"],
                "seed": seed,
                "prompt": prompt_row["prompt_token_ids"],
                "tokens": draw_row["token_ids"],
                "length": int(draw_row["generated_tokens"]),
                "is_positive": status == "correct",
                "status": status,
                "parsed_box": parsed,
                "resolved_answer": choice_value(prompt_row["problem"], parsed),
            }
            if status == "correct":
                positives.append(record)
            elif status == "natural_wrong":
                negatives.append(record)
            else:
                truncated.append(record)
    return {"positives": positives, "negatives": negatives, "truncated": truncated}


def build_c2_batches(
    positives: list[dict],
    negatives: list[dict],
    seed: int = DEFAULT_SEED,
    epochs: int = 2,
    negs_per_batch: int = 2,
) -> list[dict]:
    """Construct length-matched balanced batches over `epochs` passes of the negative pool."""
    if not positives or not negatives:
        raise ValueError("both positives and negatives must be nonempty")
    if epochs <= 0 or negs_per_batch <= 0:
        raise ValueError("epochs and negs_per_batch must be positive")
    rng = random.Random(seed)
    batches = []
    for epoch in range(epochs):
        neg_order = list(negatives)
        rng.shuffle(neg_order)
        available_pos = list(positives)
        paired_items = []
        for neg in neg_order:
            if not available_pos:
                available_pos = list(positives)
            best_idx = min(
                range(len(available_pos)),
                key=lambda idx: (
                    abs(available_pos[idx]["length"] - neg["length"]),
                    available_pos[idx]["id"],
                ),
            )
            pos = available_pos.pop(best_idx)
            paired_items.append((pos, neg))
        for offset in range(0, len(paired_items), negs_per_batch):
            chunk = paired_items[offset : offset + negs_per_batch]
            batches.append(
                {
                    "epoch": epoch,
                    "offset": offset,
                    "positives": [p for p, _ in chunk],
                    "negatives": [n for _, n in chunk],
                }
            )
    return batches


def c2_weight(delta: float, is_positive: bool, beta: float = DEFAULT_BETA, neg_weight: float = DEFAULT_NEG_WEIGHT) -> float:
    """Return detached NLL multiplier dL/d(NLL_s) for bounded softplus objective.

    With r = NLL_0 - NLL_s = mean_t [log p_s - log p_0]:
      - Positive: L+ = (1/beta) * softplus(-beta * r) => dL+/d(NLL_s) = +sigmoid(-beta * r)
      - Negative: L- = (neg_weight/beta) * softplus(+beta * r) => dL-/d(NLL_s) = -neg_weight * sigmoid(+beta * r)
    """
    for label, val in (("delta", delta), ("beta", beta), ("neg_weight", neg_weight)):
        if isinstance(val, bool) or not isinstance(val, Real) or not math.isfinite(val):
            raise ValueError(f"{label} must be a finite float")
    if beta <= 0:
        raise ValueError("beta must be positive")
    if neg_weight < 0:
        raise ValueError("neg_weight must be nonnegative")
    if not isinstance(is_positive, bool):
        raise ValueError("is_positive must be a bool")

    z = (-beta * float(delta)) if is_positive else (beta * float(delta))
    if z >= 0:
        sig = 1.0 / (1.0 + math.exp(-z))
    else:
        ez = math.exp(z)
        sig = ez / (1.0 + ez)
    return sig if is_positive else (-neg_weight * sig)


def _sequence_nll(model, item: dict) -> torch.Tensor:
    prompt = item["prompt"]
    start = len(prompt)
    ids = torch.tensor(prompt + item["tokens"], device=model.device, dtype=torch.long)
    if not 0 < start < ids.numel():
        raise ValueError("empty completion")
    hidden = model.model(input_ids=ids[None, :-1], use_cache=False).last_hidden_state[0, start - 1 :]
    targets = ids[start:]
    return token_loss(hidden, model.lm_head, targets)


def train_c2(
    model,
    groups: dict,
    batches: list[dict],
    log,
    lr: float = DEFAULT_LR,
    grad_clip: float = DEFAULT_GRAD_CLIP,
    beta: float = DEFAULT_BETA,
    neg_weight: float = DEFAULT_NEG_WEIGHT,
    max_rel: float = DEFAULT_MAX_REL,
) -> dict:
    """Run bounded unpaired C2 scale optimization with frozen initial W3 reference."""
    if not batches:
        raise ValueError("batches must be nonempty")
    params = [m.u for m in groups.values()]
    if {id(p) for p in params} != {id(p) for p in model.parameters() if p.requires_grad}:
        raise ValueError("trainable parameters must be exactly the scales")

    low, high = math.log(1.0 - max_rel), math.log(1.0 + max_rel)
    opt = torch.optim.Adam(params, lr=lr)

    # Precompute initial W3 reference NLLs once per unique sequence.
    ref_nll: dict[str, float] = {}
    with torch.no_grad():
        for batch in batches:
            for item in batch["positives"] + batch["negatives"]:
                if item["id"] not in ref_nll:
                    ref_nll[item["id"]] = float(_sequence_nll(model, item))

    scored_tokens = 0
    for step_idx, batch in enumerate(batches):
        opt.zero_grad(set_to_none=True)
        pos_items = batch["positives"]
        neg_items = batch["negatives"]
        if not pos_items or not neg_items:
            raise ValueError("each C2 batch must include both positives and negatives")

        metrics = []
        for side_items, is_pos in ((pos_items, True), (neg_items, False)):
            denom = float(len(side_items))
            for item in side_items:
                with torch.no_grad():
                    cur_nll = float(_sequence_nll(model, item))
                delta = ref_nll[item["id"]] - cur_nll
                weight = c2_weight(delta, is_pos, beta=beta, neg_weight=neg_weight)
                loss = _sequence_nll(model, item)
                if weight != 0.0:
                    (loss * (weight / denom)).backward()
                scored_tokens += len(item["tokens"])
                metrics.append(
                    {
                        "id": item["id"],
                        "is_positive": is_pos,
                        "length": len(item["tokens"]),
                        "ref_nll": ref_nll[item["id"]],
                        "nll": float(loss.detach()),
                        "delta": delta,
                        "weight": weight,
                    }
                )

        norm = torch.nn.utils.clip_grad_norm_(params, grad_clip, error_if_nonfinite=True)
        if not norm or any(p.grad is None for p in params):
            raise RuntimeError("missing scale gradient")
        opt.step()
        with torch.no_grad():
            for p in params:
                p.clamp_(low, high)
        log(
            {
                "step": step_idx,
                "epoch": batch["epoch"],
                "offset": batch["offset"],
                "norm": float(norm),
                "pos_delta_mean": sum(m["delta"] for m in metrics if m["is_positive"]) / len(pos_items),
                "neg_delta_mean": sum(m["delta"] for m in metrics if not m["is_positive"]) / len(neg_items),
                "batch": metrics,
            }
        )
    return {"scored_tokens": scored_tokens, "updates": len(batches), "unique_sequences": len(ref_nll)}


def main():
    ap = argparse.ArgumentParser(description="Build C2 length-matched unpaired batches from existing draws.")
    ap.add_argument("input_dir", type=Path)
    ap.add_argument("tokenizer_json", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--negs-per-batch", type=int, default=2)
    args = ap.parse_args()

    pool = load_relabeled_pool(args.input_dir, args.tokenizer_json)
    batches = build_c2_batches(
        pool["positives"],
        pool["negatives"],
        seed=args.seed,
        epochs=args.epochs,
        negs_per_batch=args.negs_per_batch,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    aime.write_rows(args.out_dir / "c2_batches.jsonl", batches)

    pos_lens = [p["length"] for b in batches for p in b["positives"]]
    neg_lens = [n["length"] for b in batches for n in b["negatives"]]
    abs_diffs = [abs(p - n) for p, n in zip(pos_lens, neg_lens, strict=True)]
    summary = {
        "positives_total": len(pool["positives"]),
        "negatives_total": len(pool["negatives"]),
        "truncated_excluded": len(pool["truncated"]),
        "batches": len(batches),
        "epochs": args.epochs,
        "negs_per_batch": args.negs_per_batch,
        "scored_tokens": sum(pos_lens) + sum(neg_lens),
        "matched_pos_mean_len": sum(pos_lens) / len(pos_lens),
        "matched_neg_mean_len": sum(neg_lens) / len(neg_lens),
        "mean_abs_len_diff": sum(abs_diffs) / len(abs_diffs),
        "max_abs_len_diff": max(abs_diffs),
    }
    aime.write_json(args.out_dir / "c2_summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
