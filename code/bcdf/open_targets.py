"""Candidate-pool targets for the planned mathematical self-training comparison."""

from dataclasses import dataclass
import math

import numpy as np

from .budget import certify_mixed_pool, min_tail_for_fitting, tail_seen_floor
from .exact_windows import normalized


@dataclass(frozen=True)
class PoolTarget:
    probabilities: np.ndarray
    status: str
    tail_label_probability: float | None
    estimated_source_tail: float | None
    certified_coin_interval: tuple[float, float] | None


def standard_reward(reward):
    spread = np.std(reward)
    return (reward - np.mean(reward)) / spread if spread > 0 else np.zeros_like(reward)


def strictly_best(scores):
    best = scores == scores.max()
    return best.astype(np.float64) / best.sum()


def rest_threshold(scores, threshold):
    surviving = scores > threshold
    if not surviving.any():
        return None
    return surviving.astype(np.float64) / surviving.sum()


def rest_interpolated(scores, gamma):
    """One fixed Improve threshold using ReST's mean-to-maximum rule."""
    if not 0 <= gamma < 1:
        raise ValueError("ReST interpolation must lie in [0, 1)")
    threshold = gamma * scores.max() + (1 - gamma) * scores.mean()
    return rest_threshold(scores, threshold)


def predefined_window(scores, gamma):
    surviving = scores >= scores.max() - gamma
    return surviving.astype(np.float64) / surviving.sum()


def two_mass_distribution(log_weights, tail, tail_mass):
    if (log_weights.shape != tail.shape or tail.dtype.kind != "b" or not np.isfinite(log_weights).all()
            or not math.isfinite(tail_mass) or not 0 <= tail_mass <= 1):
        raise ValueError("Invalid inputs for a two-stratum target")
    q = np.zeros(len(log_weights))
    if np.any(tail) and tail_mass > 0:
        q[tail] = tail_mass * np.exp(normalized(log_weights[tail]))
    if np.any(~tail) and tail_mass < 1:
        q[~tail] = (1 - tail_mass) * np.exp(normalized(log_weights[~tail]))
    if abs(q.sum() - 1) > 1e-12:
        raise ValueError("Requested mass outside available support")
    return q


def fixed_mass_tpo(logits, scores, tail, target_tail, temperature=1.0):
    """TPO score tilt with an explicit tail-mass equality constraint."""
    if temperature <= 0 or not math.isfinite(temperature):
        raise ValueError("Expected a finite positive temperature")
    z = np.asarray(logits, dtype=np.float64)
    r = np.asarray(scores, dtype=np.float64)
    groups = np.asarray(tail, dtype=bool)
    adjusted = z + standard_reward(r) / temperature
    return two_mass_distribution(adjusted, groups, target_tail)


def choose_pool_target(scores, logits, tail_cutoff, source_tail_interval, steps, categorical_lr,
                       retention, fit_rule, label_budget, miss_probability, tail_temperature, fallback_gamma):
    """Use a constant mixed-pool coin when the categorical design permits it.

    The input interval must come from a pre-update proxy or independent samples.
    When both strata occur, this is the marginal label distribution conditional on
    the realized pool. A categorical certificate does not certify neural fitting.
    """
    scores, z = (np.asarray(x, dtype=np.float64) for x in (scores, logits))
    if (scores.ndim != 1 or len(scores) < 2 or scores.shape != z.shape
            or not np.isfinite(np.r_[scores, z]).all()
            or not math.isfinite(tail_temperature) or tail_temperature <= 0 or fallback_gamma < 0
            or not math.isfinite(tail_cutoff)):
        raise ValueError("Expected one finite group with valid cutoff and temperatures")
    tail = scores < tail_cutoff
    lp = normalized(z)
    estimate = float(np.exp(lp[tail]).sum())
    if not tail.any() or tail.all():
        fallback = predefined_window(scores, fallback_gamma)
        return PoolTarget(fallback, "only_one_stratum", float(fallback[tail].sum()), estimate, None)
    lower, upper = source_tail_interval
    q_floor = tail_seen_floor(label_budget, miss_probability)
    certificate = certify_mixed_pool(lower, upper, len(scores), steps, categorical_lr, retention,
                                     update=fit_rule, minimum_exposure_mass=q_floor)
    interval = (certificate.minimum_coin, certificate.maximum_coin)
    if not certificate.feasible:
        fallback = predefined_window(scores, fallback_gamma)
        return PoolTarget(fallback, "uncertified_fallback", float(fallback[tail].sum()), estimate, interval)
    coin = (certificate.minimum_coin + certificate.maximum_coin) / 2
    # Control the within-tail tilt with its own temperature.
    shape = lp + standard_reward(scores)
    shape[tail] = lp[tail] + standard_reward(scores)[tail] / tail_temperature
    q = two_mass_distribution(shape, tail, coin)
    return PoolTarget(q, "categorical_certificate", coin, estimate, interval)


def empirical_pool_target(rewards, relative_window, score_floor, steps, rate, retention, fit_rule,
                          label_budget, miss_probability, tail_temperature, head_temperature):
    """Compute a budget-constrained target on a realized IID slate with equal slot mass."""
    scores = np.asarray(rewards, dtype=np.float64)
    if (scores.ndim != 1 or len(scores) < 2 or not np.isfinite(scores).all()
            or not 0 <= relative_window < 1 or score_floor <= 0 or not 0 < retention <= 1
            or tail_temperature <= 0 or head_temperature <= 0):
        raise ValueError("Use a finite slate and an interior relative reward window")
    span = float(np.ptp(scores))
    gamma = relative_window * span
    window = predefined_window(scores, gamma)
    tail = window == 0
    initial = float(tail.mean())
    fallback = PoolTarget(window, "empirical_uncertified", 0., initial, None)
    if span < score_floor or not tail.any() or tail.all():
        return fallback, window, tail
    q_min = max(min_tail_for_fitting(initial, steps, rate, fit_rule),
                tail_seen_floor(label_budget, miss_probability))
    q_max = retention * initial
    if q_min > q_max:
        return fallback, window, tail
    q = .5 * (q_min + q_max)
    standardized = standard_reward(scores)
    match = standardized / head_temperature
    shape = match.copy()
    shape[tail] = standardized[tail] / tail_temperature
    main = two_mass_distribution(shape, tail, q)
    tpo = two_mass_distribution(match, tail, q)
    return PoolTarget(main, "empirical_categorical_certificate", q, initial, (q_min, q_max)), tpo, tail
