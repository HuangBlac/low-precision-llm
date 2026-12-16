"""Pure PyTorch objectives and pair selection for W3 scale preference training."""

import math
from collections import OrderedDict
from fractions import Fraction
from numbers import Integral, Real

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def pair_weights(pos_delta, neg_delta, beta=100.0):
    """Return detached preference and NLL multipliers from initial-relative log scores."""
    for label, value in (("pos_delta", pos_delta), ("neg_delta", neg_delta), ("beta", beta)):
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError(f"{label} must be a finite float")
        if not math.isfinite(value):
            raise ValueError(f"{label} must be a finite float")
    if beta <= 0:
        raise ValueError("beta must be positive")
    delta = float(pos_delta) - float(neg_delta)
    preference_logit = -beta * delta
    if preference_logit >= 0:
        sigmoid_negative = 1.0 / (1.0 + math.exp(-preference_logit))
    else:
        exponential = math.exp(preference_logit)
        sigmoid_negative = exponential / (1.0 + exponential)
    preference_weight = 2.0 * sigmoid_negative
    return preference_weight + 0.5, -preference_weight


def _chunk_loss(hidden, weight, labels, teacher_hidden, teacher_weight):
    logits = F.linear(hidden, weight)
    log_probs = F.log_softmax(logits, dim=-1)
    if teacher_hidden is None:
        return -log_probs.gather(1, labels[:, None]).sum()
    with torch.no_grad():
        teacher_log_probs = F.log_softmax(F.linear(teacher_hidden.float(), teacher_weight), dim=-1)
        teacher_probs = teacher_log_probs.exp()
    return (teacher_probs * (teacher_log_probs - log_probs)).sum()


def token_loss(hidden, head, labels, teacher_hidden=None, teacher_head=None, chunk=128):
    """Return mean token NLL, or mean full-vocabulary KL(teacher || student)."""
    if not isinstance(head, nn.Linear) or head.bias is not None:
        raise ValueError("head must be an nn.Linear without bias")
    if not isinstance(hidden, torch.Tensor) or hidden.ndim != 2:
        raise ValueError("hidden must have shape [tokens, hidden_dim]")
    if not isinstance(labels, torch.Tensor) or labels.ndim != 1:
        raise ValueError("labels must have shape [tokens]")
    tokens, hidden_dim = hidden.shape
    if labels.shape[0] != tokens or tokens == 0:
        raise ValueError("labels must match a nonempty hidden sequence")
    if hidden_dim != head.in_features or head.out_features == 0:
        raise ValueError("hidden and head dimensions do not match")
    if not hidden.is_floating_point():
        raise ValueError("hidden must be floating point")
    if labels.device != hidden.device or head.weight.device != hidden.device:
        raise ValueError("hidden, labels, and head must be on the same device")
    if labels.dtype not in (torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8):
        raise ValueError("labels must have an integer dtype")
    if torch.any(labels < 0) or torch.any(labels >= head.out_features):
        raise ValueError("labels are outside the vocabulary")
    if isinstance(chunk, bool) or not isinstance(chunk, Integral) or chunk <= 0:
        raise ValueError("chunk must be a positive integer")
    chunk = int(chunk)
    labels = labels.to(dtype=torch.long)
    if (teacher_hidden is None) != (teacher_head is None):
        raise ValueError("teacher_hidden and teacher_head must be supplied together")
    if teacher_hidden is not None:
        if not isinstance(teacher_head, nn.Linear) or teacher_head.bias is not None:
            raise ValueError("teacher_head must be an nn.Linear without bias")
        if teacher_head.in_features != head.in_features or teacher_head.out_features != head.out_features:
            raise ValueError("teacher and student dimensions do not match")
        if not isinstance(teacher_hidden, torch.Tensor) or teacher_hidden.shape != hidden.shape:
            raise ValueError("teacher_hidden must have the same shape as hidden")
        if not teacher_hidden.is_floating_point():
            raise ValueError("teacher_hidden must be floating point")
        if teacher_hidden.device != hidden.device or teacher_head.weight.device != hidden.device:
            raise ValueError("teacher and student must be on the same device")

    weight = head.weight.to(dtype=torch.float32)
    training = torch.is_grad_enabled() and (hidden.requires_grad or head.weight.requires_grad)
    teacher_weight = teacher_head.weight.detach().float() if teacher_head is not None else None
    losses = []
    for start in range(0, tokens, chunk):
        chunk_hidden = hidden[start:start + chunk].float()
        chunk_labels = labels[start:start + chunk]
        chunk_teacher = None if teacher_hidden is None else teacher_hidden[start:start + chunk].detach()
        if training:
            loss = checkpoint(
                _chunk_loss, chunk_hidden, weight, chunk_labels, chunk_teacher, teacher_weight,
                use_reentrant=False, preserve_rng_state=False,
            )
        else:
            loss = _chunk_loss(chunk_hidden, weight, chunk_labels, chunk_teacher, teacher_weight)
        losses.append(loss)
    return torch.stack(losses).sum() / tokens


def _integer(value, label):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{label} must be an integer")
    return int(value)


def _integer_answer(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, str):
        text = value.strip()
        digits = text[1:] if text.startswith(("+", "-")) else text
        if digits and digits.isascii() and digits.isdigit():
            return int(text)
    return None


def _common_prefix_length(positive, negative):
    length = 0
    for positive_token, negative_token in zip(positive, negative):
        if positive_token != negative_token:
            break
        length += 1
    return length


def select_pairs(rows):
    """Select one nearest-length pair per eligible problem, in first-seen problem order."""
    grouped = OrderedDict()
    seen_seeds = {}
    for row_index, row in enumerate(rows):
        label = f"row {row_index}"
        if not isinstance(row, dict):
            raise ValueError(f"{label} must be a dictionary")
        problem_id = row.get("problem_id")
        if not isinstance(problem_id, str) or not problem_id:
            raise ValueError(f"{label} problem_id must be a nonempty string")
        seed = _integer(row.get("seed"), f"{label} seed")
        seed_key = (problem_id, seed)
        if seed_key in seen_seeds:
            raise ValueError(f"duplicate problem_id/seed: {seed_key!r}")
        seen_seeds[seed_key] = row_index
        if not isinstance(row.get("correct_complete"), bool):
            raise ValueError(f"{label} correct_complete must be a boolean")
        if not isinstance(row.get("think_closed"), bool):
            raise ValueError(f"{label} think_closed must be a boolean")
        tokens = _integer(row.get("generated_tokens"), f"{label} generated_tokens")
        if tokens <= 0:
            raise ValueError(f"{label} generated_tokens must be positive")
        token_ids = row.get("token_ids")
        if not isinstance(token_ids, (list, tuple)):
            raise ValueError(f"{label} token_ids must be a list or tuple")
        parsed_tokens = [_integer(token, f"{label} token_ids") for token in token_ids]
        if any(token < 0 for token in parsed_tokens):
            raise ValueError(f"{label} token_ids must be nonnegative")
        if len(parsed_tokens) != tokens:
            raise ValueError("inconsistent generated token count")
        if problem_id not in grouped:
            grouped[problem_id] = {"rows": [], "seeds": {}}
        grouped[problem_id]["rows"].append(row)
        grouped[problem_id]["seeds"][seed] = len(grouped[problem_id]["rows"]) - 1

    pairs = []
    for problem_id, group in grouped.items():
        positives = []
        negatives = []
        for row in group["rows"]:
            if row["finish_reason"] != "stop" or not row["think_closed"]:
                continue
            answer = _integer_answer(row.get("boxed_answer"))
            if answer is None:
                continue
            if row["correct_complete"]:
                positives.append(row)
            else:
                negatives.append(row)
        if not positives or not negatives:
            continue
        best = None
        for positive in positives:
            for negative in negatives:
                distance = abs(Fraction(positive["generated_tokens"], negative["generated_tokens"]) - 1)
                positive_seed = group["seeds"][positive["seed"]]
                negative_seed = group["seeds"][negative["seed"]]
                key = (distance, min(positive_seed, negative_seed), max(positive_seed, negative_seed))
                if best is None or key < best[0]:
                    best = (key, positive, negative)
        _, positive, negative = best
        prefix_length = _common_prefix_length(positive["token_ids"], negative["token_ids"])
        pairs.append((positive, negative, prefix_length))
    return pairs
