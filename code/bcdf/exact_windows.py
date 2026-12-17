"""Log-domain candidate-pool laws, including reward-score ties."""

from __future__ import annotations

from functools import lru_cache
from itertools import combinations
import math

import numpy as np


def normalized(log_weights: np.ndarray) -> np.ndarray:
    centered = log_weights - np.max(log_weights)
    return centered - np.logaddexp.reduce(centered)


@lru_cache(maxsize=16)
def compositions(total: int, categories: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reuse the count grid at all banks with the same library and pool size."""
    if not 2 <= total <= 64 or categories < 2 or math.comb(total + categories - 1, categories - 1) > 250_000:
        raise ValueError("Unsupported exact composition grid")
    rows = np.fromiter((k for cuts in combinations(range(total + categories - 1), categories - 1)
                        for k in cuts), dtype=np.int16).reshape(-1, categories - 1)
    left = np.full((len(rows), 1), -1, dtype=np.int16)
    right = np.full_like(left, total + categories - 1)
    counts = np.diff(np.concatenate((left, rows, right), axis=1), axis=1) - 1
    log_factorial = np.array([math.lgamma(i + 1) for i in range(total + 1)])
    coefficient = log_factorial[total] - log_factorial[counts].sum(axis=1)
    with np.errstate(divide="ignore"):
        log_counts = np.log(counts.astype(np.float64))
    return counts, coefficient, log_counts


def target_path(logits, scores, pool_size: int, margins, log_selection_weights=None):
    """Nominal selection probabilities for a finite bank and relative score margins.

    Scores fix window membership; log selection weights default to the scores.
    Tied scores stay tied in the window. The caller owns any single-head index.
    """
    z, s = (np.asarray(x, dtype=np.float64) for x in (logits, scores))
    w = s if log_selection_weights is None else np.asarray(log_selection_weights, dtype=np.float64)
    if z.ndim != 1 or s.shape != z.shape or w.shape != z.shape or np.any(~np.isfinite(np.r_[z, s, w])):
        raise ValueError("Expected aligned finite complete-response scores and logits")
    counts, coefficient, log_counts = compositions(pool_size, len(s))
    log_pool = coefficient + counts @ normalized(z)
    highest = np.max(np.where(counts > 0, s[None, :], -np.inf), axis=1)
    log_reweighted_counts = log_counts + (w - w.max())
    for margin in margins:
        if not math.isfinite(margin) or margin < 0:
            raise ValueError("Relative score margin must be finite and nonnegative")
        chosen = np.where(highest[:, None] <= s[None, :] + margin, log_reweighted_counts, -np.inf)
        conditional = chosen - np.logaddexp.reduce(chosen, axis=1)[:, None]
        yield margin, normalized(np.logaddexp.reduce(log_pool[:, None] + conditional, axis=0))


def uniform_window(logits, scores, pool_size: int, margin: float):
    """Exact law for uniform choice among eligible *slots*, for arbitrary score ties.

    Condition on the highest score h and the number k of admitted slots.
    For a lower-scoring admitted label, subtract the case with no h-slot.
    """
    raw, s = (np.asarray(x, dtype=np.float64) for x in (logits, scores))
    if (raw.ndim != 1 or s.shape != raw.shape or not np.isfinite(np.r_[raw, s]).all()
            or pool_size < 2 or not math.isfinite(margin) or margin < 0):
        raise ValueError("Invalid window or finite-bank scores")
    p = normalized(raw)
    result = np.full(p.shape, -np.inf)
    k = np.arange(1, pool_size + 1)
    log_binomial = np.asarray([math.log(math.comb(pool_size, int(j))) for j in k])
    for score in np.unique(s):
        highest = s == score
        admitted = (s <= score) & (score <= s + margin)
        lower_admitted = admitted & ~highest
        rejected = (s < score) & ~admitted
        log_a = np.logaddexp.reduce(p[admitted])
        log_l = np.logaddexp.reduce(p[rejected], initial=-np.inf)
        bottom = np.zeros(len(k))
        bottom[:-1] = (pool_size - k[:-1]) * log_l
        coefficient = log_binomial + (k - 1) * log_a + bottom
        result[highest] = np.logaddexp(result[highest], p[highest] + np.logaddexp.reduce(coefficient))
        if lower_admitted.any():
            log_h = np.logaddexp.reduce(p[highest])
            log_b = np.logaddexp.reduce(p[lower_admitted])
            log_ratio = log_h - log_b
            if log_ratio < -36:
                log_positive_difference = np.log((k - 1)[1:]) + log_ratio
            else:
                log_positive_difference = np.log(-np.expm1(-(k - 1)[1:] * np.logaddexp(0, log_ratio)))
            log_sum = np.logaddexp.reduce(coefficient[1:] + log_positive_difference)
            result[lower_admitted] = np.logaddexp(result[lower_admitted], p[lower_admitted] + log_sum)
    return normalized(result)


def matched_tilt(logits, scores, head: int, selected):
    """Positive-temperature exponential target with the selected head mass.

    When probability ties at the maximum score preclude the required mass,
    return an explicit unmatched result rather than adding score jitter.
    """
    p = normalized(np.asarray(logits, dtype=np.float64))
    q = normalized(np.asarray(selected, dtype=np.float64))
    s = np.asarray(scores, dtype=np.float64)
    if p.ndim != 1 or q.shape != p.shape or s.shape != p.shape or not 0 <= head < len(p) or s[head] < s.max():
        raise ValueError("Invalid matched-tail bank or distinguished head")
    if not (np.isfinite(p).all() and np.isfinite(q).all() and np.isfinite(s).all()):
        raise ValueError("Expected positive base and window probabilities and finite reward scores")
    tail = np.arange(len(p)) != head
    log_odds = np.logaddexp.reduce(q[tail]) - q[head]
    starting = np.logaddexp.reduce(p[tail]) - p[head]
    if abs(log_odds - starting) <= 1e-12:
        return {"status": "matched", "inverse_temperature": 0.0, "log_target": p}
    if log_odds > starting:
        return {"status": "outside_positive_tilt_range"}
    gaps = s[head] - s[tail]
    relative = p[tail] - p[head]
    remaining = np.logaddexp.reduce(relative[gaps == 0], initial=-np.inf)
    if log_odds < remaining - 1e-12 or not (gaps > 0).any():
        return {"status": "outside_positive_tilt_range"}
    if abs(log_odds - remaining) <= 1e-12:
        limit = normalized(np.where(s == s[head], p, -np.inf))
        return {"status": "matched_tied_head_limit", "inverse_temperature": None, "log_target": limit}
    low, high = 0.0, max(1.0, (starting - log_odds) / np.min(gaps[gaps > 0]))
    for _ in range(48):
        if np.logaddexp.reduce(relative - high * gaps) <= log_odds:
            break
        high *= 2
    else:
        raise ValueError("Could not bracket the positive finite temperature")
    for _ in range(64):
        beta = (low + high) / 2
        if np.logaddexp.reduce(relative - beta * gaps) > log_odds:
            low = beta
        else:
            high = beta
    beta = (low + high) / 2
    result = normalized(p - beta * (s[head] - s))
    if abs(np.logaddexp.reduce(result[tail]) - result[head] - log_odds) > 1e-9:
        raise ValueError("Equal-tail control did not reach numerical tolerance")
    return {"status": "matched", "inverse_temperature": beta, "log_target": result}
