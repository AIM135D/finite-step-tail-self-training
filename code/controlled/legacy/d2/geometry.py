"""Float64 target laws shared by the fixed-library fitting arms."""

import numpy as np

from check_update_dynamics import log_kernel, normalized, target


def log_tail(log_probability):
    return float(np.logaddexp.reduce(log_probability[:-1]))


def validate_library(log_probability, scores, weights):
    if not (len(log_probability) == len(scores) == len(weights) and len(scores) >= 2):
        raise ValueError("Each response requires an initial log mass, score and selection weight.")
    if not np.all(np.isfinite(log_probability)):
        raise ValueError("The library proposal must have full support.")
    if not np.all(np.isfinite(scores)) or not np.all(np.diff(scores) > 0):
        raise ValueError("The responses must be sorted by strictly increasing numerical scores.")
    if not np.all(np.isfinite(weights)) or not np.all(weights > 0):
        raise ValueError("Selection weights must be finite and positive.")
    if not np.isclose(np.logaddexp.reduce(log_probability), 0.0, rtol=0, atol=1e-12):
        raise ValueError("The library proposal log probabilities must be normalized.")


def window_target(log_probability, scores, weights, pool_size, margin):
    validate_library(log_probability, scores, weights)
    if not isinstance(pool_size, int) or pool_size < 2 or margin < 0 or not np.isfinite(margin):
        raise ValueError("Provide an integer pool size and finite nonnegative relative window.")
    return target(log_probability, log_kernel(scores, weights, margin, pool_size))


def standardized_scores(scores):
    deviation = float(np.std(scores))
    if deviation == 0:
        return np.zeros_like(scores)
    return (scores - np.mean(scores)) / deviation


def tpo_target(log_probability, scores, temperature):
    if not temperature > 0 or not np.isfinite(temperature):
        raise ValueError("The TPO temperature must be finite and positive.")
    return normalized(log_probability + standardized_scores(scores) / temperature)


def matched_tpo_target(log_probability, scores, reference):
    """Choose the positive inverse temperature that exactly matches a target's tail."""
    validate_library(log_probability, scores, np.ones_like(scores))
    if len(reference) != len(scores) or not np.all(np.isfinite(reference)):
        raise ValueError("The reference target must be full-support on the same library.")
    expected_log_odds = log_tail(reference) - float(reference[-1])
    initial_log_odds = log_tail(log_probability) - float(log_probability[-1])
    if expected_log_odds >= initial_log_odds:
        if np.isclose(expected_log_odds, initial_log_odds, rtol=0, atol=1e-12):
            return log_probability.copy(), None
        raise ValueError("Positive-temperature tilting cannot increase the raw proposal tail.")

    standardized = standardized_scores(scores)
    gaps = standardized[-1] - standardized[:-1]
    tail_relative = log_probability[:-1] - log_probability[-1]
    low = 0.0
    high = (initial_log_odds - expected_log_odds) / float(np.min(gaps)) + 1.0
    for _ in range(64):
        beta = (low + high) / 2
        odds = np.logaddexp.reduce(tail_relative - beta * gaps)
        if odds > expected_log_odds:
            low = beta
        else:
            high = beta
    temperature = 1.0 / ((low + high) / 2)
    matched = tpo_target(log_probability, scores, temperature)
    if not np.isclose(log_tail(matched), log_tail(reference), rtol=0, atol=5e-12):
        raise ValueError("Numerical equal-tail verification failed.")
    return matched, temperature


def smallest_budget_window(log_probability, scores, weights, pool_size, margins,
                           total_steps, step_size, maximum_retention):
    """Test the analytic sufficient budget condition on the agreed window grid."""
    if total_steps < 1 or step_size <= 0 or not 0 < maximum_retention < 0.25:
        raise ValueError("Select a positive budget and a nontrivial tail-change condition.")
    validate_library(log_probability, scores, weights)
    start_log_tail = log_tail(log_probability)
    top = float(np.exp(log_probability[-1]))
    budget = (total_steps - 1) * step_size
    # Algebraically log(1 / [4 * (1/S0 + budget*(1-S0)/2)]).
    extra = np.log(budget / 2) + log_probability[-1] if budget else -np.inf
    lower = -np.log(4) - np.logaddexp(-start_log_tail, extra)
    upper = start_log_tail + np.log(maximum_retention)
    for margin in sorted(set(margins)):
        distribution = window_target(log_probability, scores, weights, pool_size, margin)
        mass = log_tail(distribution)
        if lower <= mass <= upper:
            return {
                "status": "certified_within_category_model",
                "margin": margin, "target_log_probabilities": distribution,
                "target_log_tail": mass, "log_budget_floor": float(lower),
                "log_retention_ceiling": float(upper), "initial_top": top,
            }
    return {
        "status": "no_certified_margin_at_this_budget",
        "log_budget_floor": float(lower), "log_retention_ceiling": float(upper), "initial_top": top,
    }
