"""Select ONPTQ candidate pairs and summarize paired branch outcomes."""

import math
from collections import defaultdict
from numbers import Integral, Real

import numpy as np


BOOTSTRAP_REPLICATES = 20_000
BOOTSTRAP_SEED = 174438191
MAX_POSITION_DISTANCE = 128
EXPECTED_ROWS = {
    ("high", "R"),
    ("high", "C"),
    ("low", "R"),
    ("low", "C"),
}


def _nonnegative_number(value, label):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{label} must be a finite nonnegative number")
    try:
        number = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a finite nonnegative number") from exc
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{label} must be a finite nonnegative number")
    return number


def _position(value, label):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{label} must be a nonnegative integer")
    return int(value)


def _boolean(value, label):
    if not isinstance(value, bool):
        raise ValueError(f"{label} must be a boolean")
    return value


def _candidate(row, label):
    if not isinstance(row, dict):
        raise ValueError(f"{label} must be a dictionary")
    position = _position(row.get("pos"), f"{label} pos")
    mismatch = _boolean(row.get("mismatch"), f"{label} mismatch")
    error = _nonnegative_number(row.get("e"), f"{label} e")
    js = _nonnegative_number(row.get("js"), f"{label} js")
    kl = _nonnegative_number(row.get("kl"), f"{label} kl")
    score = _nonnegative_number(row.get("a"), f"{label} a")
    local = error + js
    if not math.isfinite(local):
        raise ValueError(f"{label} local risk must be finite")
    return {
        "original": row,
        "pos": position,
        "mismatch": mismatch,
        "e": error,
        "js": js,
        "kl": kl,
        "a": score,
        "local": local,
    }


def _legal_pair(left, right):
    if left["mismatch"] != right["mismatch"]:
        return False
    if abs(left["pos"] - right["pos"]) > MAX_POSITION_DISTANCE:
        return False
    largest = max(left["local"], right["local"])
    smallest = min(left["local"], right["local"])
    return largest > 0 and smallest >= 0.5 * largest


def pick(candidates):
    """Return the highest-a-gap legal pair, with deterministic tie-breaking."""
    try:
        rows = list(candidates)
    except TypeError as exc:
        raise ValueError("candidates must be an iterable of dictionaries") from exc
    validated = []
    positions = set()
    for index, row in enumerate(rows, 1):
        candidate = _candidate(row, f"candidate {index}")
        if candidate["pos"] in positions:
            raise ValueError(f"duplicate pos {candidate['pos']}")
        positions.add(candidate["pos"])
        validated.append(candidate)

    best_key = None
    best_pair = None
    for left_index, left in enumerate(validated):
        for right in validated[left_index + 1:]:
            if not _legal_pair(left, right):
                continue
            if left["a"] == right["a"]:
                continue
            high, low = (left, right) if left["a"] > right["a"] else (right, left)
            key = (
                -(high["a"] - low["a"]),
                abs(high["kl"] - low["kl"]),
                abs(high["pos"] - low["pos"]),
                high["pos"],
                low["pos"],
            )
            if best_key is None or key < best_key:
                best_key = key
                best_pair = (high, low)
    if best_pair is None:
        return None
    return best_pair[0]["original"], best_pair[1]["original"]


def _problem_id(value, label):
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} problem_id must be a nonempty string")
    return value


def _group_rows(rows):
    try:
        materialized = list(rows)
    except TypeError as exc:
        raise ValueError("rows must be an iterable of dictionaries") from exc
    if not materialized:
        raise ValueError("rows must contain at least one problem")
    grouped = defaultdict(dict)
    for index, row in enumerate(materialized, 1):
        label = f"row {index}"
        if not isinstance(row, dict):
            raise ValueError(f"{label} must be a dictionary")
        problem_id = _problem_id(row.get("problem_id"), label)
        band = row.get("band")
        branch = row.get("branch")
        if band not in ("high", "low"):
            raise ValueError(f"{label} band must be 'high' or 'low'")
        if branch not in ("R", "C"):
            raise ValueError(f"{label} branch must be 'R' or 'C'")
        key = (band, branch)
        if key in grouped[problem_id]:
            raise ValueError(f"duplicate row for problem_id {problem_id!r}, band {band}, branch {branch}")
        candidate = _candidate(row, label)
        correct_complete = _boolean(row.get("correct_complete"), f"{label} correct_complete")
        generated_tokens = row.get("generated_tokens")
        if (
            isinstance(generated_tokens, bool)
            or not isinstance(generated_tokens, Integral)
            or generated_tokens < 0
        ):
            raise ValueError(f"{label} generated_tokens must be a nonnegative integer")
        candidate.update({
            "correct_complete": correct_complete,
            "generated_tokens": int(generated_tokens),
            "unclosed_truncation": _boolean(
                row.get("unclosed_truncation"), f"{label} unclosed_truncation"
            ),
            "post_think_truncation": _boolean(
                row.get("post_think_truncation"), f"{label} post_think_truncation"
            ),
        })
        grouped[problem_id][key] = candidate
    for problem_id, problem_rows in grouped.items():
        if set(problem_rows) != EXPECTED_ROWS:
            missing = sorted(EXPECTED_ROWS - set(problem_rows))
            raise ValueError(f"problem_id {problem_id!r} is missing rows: {missing}")
    return grouped


def _validate_problem(problem_id, problem_rows):
    for band in ("high", "low"):
        reference = problem_rows[band, "R"]
        control = problem_rows[band, "C"]
        for field in ("pos", "mismatch", "e", "js", "kl", "a"):
            if reference[field] != control[field]:
                raise ValueError(
                    f"problem_id {problem_id!r} band {band} has inconsistent {field} across branches"
                )
    high = problem_rows["high", "R"]
    low = problem_rows["low", "R"]
    selected = pick([high, low])
    if selected is None or selected[0] is not high or selected[1] is not low:
        raise ValueError(f"problem_id {problem_id!r} has an illegal high/low pair")


def _mean(values):
    return math.fsum(values) / len(values)


def _exact_mcnemar(high_only, low_only):
    discordant = high_only + low_only
    if discordant == 0:
        return 1.0
    tail = sum(
        math.comb(discordant, count)
        for count in range(min(high_only, low_only) + 1)
    )
    return min(1.0, 2.0 * tail / (2 ** discordant))


def _bootstrap_interval(high_values, low_values):
    problem_count = len(high_values)
    high = np.asarray(high_values, dtype=np.int8)
    low = np.asarray(low_values, dtype=np.int8)
    differences = high - low
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    sampled = rng.integers(
        0, problem_count, size=(BOOTSTRAP_REPLICATES, problem_count)
    )
    estimates = differences[sampled].mean(axis=1)
    lower, upper = np.quantile(estimates, [0.025, 0.975])
    return [float(lower), float(upper)]


def _band_summary(problem_rows, band):
    references = [rows[band, "R"] for rows in problem_rows]
    controls = [rows[band, "C"] for rows in problem_rows]
    branches = references + controls
    r_only = sum(
        reference["correct_complete"] and not control["correct_complete"]
        for reference, control in zip(references, controls)
    )
    c_only = sum(
        not reference["correct_complete"] and control["correct_complete"]
        for reference, control in zip(references, controls)
    )
    both_correct = sum(
        reference["correct_complete"] and control["correct_complete"]
        for reference, control in zip(references, controls)
    )
    both_failed = sum(
        not reference["correct_complete"] and not control["correct_complete"]
        for reference, control in zip(references, controls)
    )
    return {
        "flips": int(r_only + c_only),
        "r_only": int(r_only),
        "c_only": int(c_only),
        "both_correct": int(both_correct),
        "both_failed": int(both_failed),
        "mean_a": _mean([row["a"] for row in references]),
        "mean_kl": _mean([row["kl"] for row in references]),
        "mean_local": _mean([row["local"] for row in references]),
        "mean_pos": _mean([row["pos"] for row in references]),
        "mean_tokens": _mean([row["generated_tokens"] for row in branches]),
        "unclosed": int(sum(row["unclosed_truncation"] for row in branches)),
        "post_close": int(sum(row["post_think_truncation"] for row in branches)),
    }


def summarize(rows):
    """Summarize high-minus-low paired R/C flips for selected candidate pairs."""
    grouped = _group_rows(rows)
    problem_ids = sorted(grouped)
    ordered_rows = [grouped[problem_id] for problem_id in problem_ids]
    for problem_id, problem_rows in zip(problem_ids, ordered_rows):
        _validate_problem(problem_id, problem_rows)

    high_values = []
    low_values = []
    for problem_rows in ordered_rows:
        high_values.append(int(
            problem_rows["high", "R"]["correct_complete"]
            != problem_rows["high", "C"]["correct_complete"]
        ))
        low_values.append(int(
            problem_rows["low", "R"]["correct_complete"]
            != problem_rows["low", "C"]["correct_complete"]
        ))
    high_only = sum(
        high == 1 and low == 0 for high, low in zip(high_values, low_values)
    )
    low_only = sum(
        high == 0 and low == 1 for high, low in zip(high_values, low_values)
    )
    delta = _mean(high_values) - _mean(low_values)
    return {
        "n": len(problem_ids),
        "delta": float(delta),
        "ci95": _bootstrap_interval(high_values, low_values),
        "p": float(_exact_mcnemar(high_only, low_only)),
        "high_only": int(high_only),
        "low_only": int(low_only),
        "high": _band_summary(ordered_rows, "high"),
        "low": _band_summary(ordered_rows, "low"),
    }
