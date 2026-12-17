"""Exploratory numerical checks of finite categorical recursions."""

from argparse import ArgumentParser
from math import exp, factorial, lgamma, log
from pathlib import Path
from time import perf_counter
import json

import numpy as np


def compositions(total, dimensions):
    if dimensions == 1:
        yield (total,)
        return
    for count in range(total + 1):
        for remainder in compositions(total - count, dimensions - 1):
            yield (count, *remainder)


def log_kernel(scores, weights, margin, pool_size):
    counts = np.array(list(compositions(pool_size, len(scores))))
    multiplicity = [
        log(factorial(pool_size)) - sum(log(factorial(int(n))) for n in row)
        for row in counts
    ]
    top = np.max(np.where(counts > 0, scores, -np.inf), axis=1)
    within_margin = top[:, None] - scores <= margin
    survivor_mass = counts * weights * within_margin
    probability = survivor_mass / survivor_mass.sum(axis=1, keepdims=True)
    log_probability = np.full(probability.shape, -np.inf)
    np.log(probability, out=log_probability, where=probability > 0.0)
    return counts, np.array(multiplicity)[:, None] + log_probability


def normalized(log_values):
    return log_values - np.logaddexp.reduce(log_values)


def target(log_policy, kernel):
    counts, log_outcomes = kernel
    log_pools = counts @ log_policy
    return normalized(np.logaddexp.reduce(log_pools[:, None] + log_outcomes, axis=0))


def fit_logits(log_policy, log_target, step_sizes):
    """Take full CE logit-gradient steps against one fixed round target."""
    target_probability = np.exp(log_target)
    logit = log_policy.copy()
    for step in step_sizes:
        logit += step * (target_probability - np.exp(normalized(logit)))
    return normalized(logit)


def compare_updates(scores, weights, margin, pool_size, initial):
    kernel = log_kernel(scores, weights, margin, pool_size)
    non_top = len(initial) - 1
    can_cooccur = scores[-1] - scores[:-1] <= margin
    first_order = can_cooccur * pool_size * weights[:-1] / (
        weights[:-1] + (pool_size - 1) * weights[-1]
    )
    c = 1 - first_order
    policy = np.log(initial)
    local_checks = []
    for tail in (1e-2, 1e-4, 1e-6):
        near_vertex = np.r_[initial[:-1] / sum(initial[:-1]) * tail, 1 - tail]
        empirical = np.exp(target(np.log(near_vertex), kernel)[:-1]) / near_vertex[:-1]
        local_checks.append({
            "tail": tail,
            "empirical_target_to_input": empirical.tolist(),
            "max_abs_error": float(np.max(np.abs(empirical - first_order))),
        })

    eta = 0.4
    checkpoint = (0, 1, 2, 4, 8, 12, 16)
    paths = {}
    for mode in ("exact", "arithmetic_0.4", "geometric_0.4", "four_ce_steps"):
        p = policy.copy()
        paths[mode] = {}
        for t in range(checkpoint[-1] + 1):
            if t in checkpoint:
                paths[mode][t] = (-p[:-1]).tolist()
            q = target(p, kernel)
            if mode == "exact":
                p = q
            elif mode == "arithmetic_0.4":
                p = normalized(np.logaddexp(log(1 - eta) + p, log(eta) + q))
            elif mode == "geometric_0.4":
                p = normalized((1 - eta) * p + eta * q)
            else:
                p = fit_logits(p, q, (0.25,) * 4)

    inverse_time = {}
    for step_sizes in ((1.0,), (0.25,) * 4):
        p = policy.copy()
        traces = {}
        long_checkpoints = (100, 1000, 10000, 100000)
        for t in range(1, long_checkpoints[-1] + 1):
            p = fit_logits(p, target(p, kernel), step_sizes)
            if t in long_checkpoints:
                observed = t * np.exp(p[:-1])
                expected = 1 / (sum(step_sizes) * (non_top + 1) * c)
                traces[t] = {
                    "t_times_each_tail_probability": observed.tolist(),
                    "limit_prediction": expected.tolist(),
                    "max_relative_error": float(np.max(np.abs(observed / expected - 1))),
                }
        inverse_time[f"{len(step_sizes)}_steps"] = traces
    return {
        "scores": scores.tolist(),
        "first_order_target_coefficient": first_order.tolist(),
        "local_checks": local_checks,
        "minus_log_probability": paths,
        "finite_steps": inverse_time,
    }


def binomial_transition(size, pool_size):
    """Finite state matrix, evaluated as normalized float64 probabilities."""
    states = np.arange(size + 1)
    q = (states[1:-1] / size) ** pool_size
    log_choose = np.array(
        [lgamma(size + 1) - lgamma(y + 1) - lgamma(size - y + 1) for y in states]
    )
    transition = np.zeros((size + 1, size + 1))
    transition[0, 0] = transition[size, size] = 1.0
    transition[1:-1] = np.exp(
        log_choose + np.log(q[:, None]) * states
        + np.log1p(-q[:, None]) * (size - states)
    )
    transition /= transition.sum(axis=1, keepdims=True)
    return transition


def extinction_upper_bound(size, pool_size, initial, steps, eps=0.25):
    """Upper bound on the chance that the population is nonzero after steps."""
    a = 1 + eps
    first = initial / size
    if steps < 2 or a * first ** (pool_size - 1) >= 1:
        return 1.0
    log_scaled = log(a) / (pool_size - 1)
    envelope = exp(pool_size ** (steps - 1) * (log(first) + log_scaled) - log_scaled)
    best = 1.0
    for threshold_count in (2, 4, 8, 16, 32, 64, 128, 256, 512, 1024):
        floor = a * threshold_count / size
        if floor > 1 or a * floor ** (pool_size - 1) > 1:
            continue
        one_step_error = exp(-(a * log(a) - eps) * threshold_count)
        last_nonzero = size * max(floor, envelope) ** pool_size
        best = min(best, (steps - 1) * one_step_error + last_nonzero)
    return best


def check_extinction():
    traces = []
    for size in (64, 256, 1024):
        for pool_size in (2, 4):
            tr = binomial_transition(size, pool_size)
            for numerator in (1, 3):
                initial = numerator * size // 4
                distribution = np.zeros(size + 1)
                distribution[initial] = 1.0
                by_round = []
                for step in range(1, 13):
                    distribution = distribution @ tr
                    nonzero = float(np.sum(distribution[1:]))
                    bound = extinction_upper_bound(size, pool_size, initial, step)
                    assert nonzero <= bound + 1e-12
                    by_round.append({
                        "round": step,
                        "prob_extinct": float(distribution[0]),
                        "prob_fixed_low": float(distribution[-1]),
                        "nonextinction_bound": bound,
                    })
                log_fixation_in_one_round = size * pool_size * log(initial / size)
                traces.append({
                    "M": size,
                    "N": pool_size,
                    "initial_fraction": initial / size,
                    "log_single_round_fixation_probability": log_fixation_in_one_round,
                    "rounds": by_round,
                })

    stochastic = []
    rng = np.random.default_rng(20261205)
    for size in (64, 4096, 10**6, 10**9, 10**12):
        for pool_size in (2, 4):
            live = np.full(20000, int(size // 2))
            hits = np.full(live.shape, -1)
            for t in range(1, 17):
                live = rng.binomial(size, (live / size) ** pool_size)
                hits[(hits < 0) & (live == 0)] = t
            observed = hits[hits > 0]
            stochastic.append({
                "M": size,
                "N": pool_size,
                "trial_count": len(hits),
                "nonextinct_after_16": int(np.count_nonzero(hits < 0)),
                "first_hit_q05_median_q95": np.quantile(observed, (0.05, 0.5, 0.95)).tolist(),
                "log_n_log_m": log(log(size), pool_size),
            })
    critical_window = []
    for critical_round in (3, 4, 5):
        for critical_mean in (0.5, 1.0, 2.0):
            size = round(critical_mean * 2 ** (2 ** critical_round))
            live = np.full(100000, size // 2)
            earlier = 0
            for t in range(1, critical_round + 2):
                live = rng.binomial(size, (live / size) ** 2)
                if t == critical_round - 1:
                    earlier = int(np.count_nonzero(live == 0))
                if t == critical_round:
                    by_critical = int(np.count_nonzero(live == 0))
            later = int(np.count_nonzero(live > 0))
            critical_window.append({
                "N": 2, "M": size, "critical_round": critical_round,
                "critical_mean": critical_mean, "trials": len(live),
                "before_critical": earlier,
                "first_at_critical": by_critical - earlier,
                "first_after_critical": len(live) - by_critical - later,
                "still_nonzero_after_next_round": later,
                "poisson_prediction_first_at_critical": exp(-critical_mean),
            })
    return {
        "finite_transition": traces,
        "monte_carlo": stochastic,
        "critical_window": critical_window,
    }


def check_direction_metric():
    """A one-parameter response library with opposing first-order projections."""
    probability = np.array([0.5, 0.25, 0.25])
    z = np.log(probability)
    direction = np.array([1.0, 0.0, 8.0])
    weights = np.array([1.0, 2.0, 3.0])
    scores = [np.array([0.0, 0.3, 1.0]), np.array([0.0, 0.5, 1.0])]
    q = [np.exp(target(z, log_kernel(s, weights, 0.4, 2))) for s in scores]
    difference = q[0] - q[1]
    np.testing.assert_allclose(difference, np.array([1, -1, 0]) / 12, atol=1e-14)

    euclidean = -1 / 1152
    fisher = 1 / 144
    results = []
    for rate in (1e-2, 1e-3, 1e-4, 1e-5):
        theta = [rate * (direction @ (arm - probability)) for arm in q]
        output = [np.exp(normalized(z + step * direction)) for step in theta]
        change = output[0] - output[1]
        results.append({
            "rate": rate,
            "euclidean_projected_change_per_rate": float(difference @ change / rate),
            "fisher_projected_change_per_rate": float((difference / probability) @ change / rate),
        })
    return {
        "initial": probability.tolist(), "logit_parameter_direction": direction.tolist(),
        "targets": [arm.tolist() for arm in q],
        "predicted_euclidean_limit": euclidean, "predicted_fisher_limit": fisher,
        "finite_steps": results,
    }


def check_fixed_target_fitting_budget():
    """Fit a single exact hard-gap target until the aggregate tail is close."""
    rows = []
    scores = np.array([0, 0.35, 1.4])
    weights = np.array([1, 2, 4])
    step = 0.5
    for pool_size in (2, 3, 4):
        kernel = log_kernel(scores, weights, 0.5, pool_size)
        for initial_tail in (0.2, 0.1, 0.05):
            p = np.array([initial_tail / 3, initial_tail * 2 / 3, 1 - initial_tail])
            log_p = np.log(p)
            log_q = target(log_p, kernel)
            q_tail = float(np.exp(log_q[:-1]).sum())
            np.testing.assert_allclose(q_tail, initial_tail**pool_size, atol=1e-14)
            target_tail = 4 * q_tail
            reciprocal_gap = 1 / target_tail - 1 / initial_tail
            lower = reciprocal_gap / (2 * exp(2 * step * initial_tail))
            upper = 2 * reciprocal_gap / (1 - initial_tail) + step
            steps = 0
            final_tail = initial_tail
            while final_tail > target_tail:
                log_p = fit_logits(log_p, log_q, (step,))
                final_tail = float(np.exp(log_p[:-1]).sum())
                steps += 1
                assert step * steps <= upper + 1e-12
            total_step = step * steps
            assert lower <= total_step <= upper
            rows.append({
                "candidate_pool_size": pool_size, "initial_tail": initial_tail,
                "exact_target_tail": q_tail, "arrival_tail": final_tail,
                "frozen_target_steps": steps, "step_size": step, "step_sum": total_step,
                "bound_lower": lower, "bound_upper": upper, "step_sum_times_target_tail": total_step * q_tail,
            })
    return rows


def check_tail_matched_tilt():
    """Check whether equal total mass makes the two targets identical."""
    scores = np.array([0.0, 0.35, 0.70, 1.35])
    weights = np.array([1.0, 2.0, 4.0, 8.0])
    initial = np.array([0.007, 0.013, 0.030, 0.950])
    log_p = np.log(initial)
    rows = []
    initial_tail = sum(initial[:-1])
    top_gap = scores[-1] - scores[-2]
    for n in (2, 3, 4, 8, 16, 32):
        window = target(log_p, log_kernel(scores, weights, 0.45, n))
        log_tail = np.logaddexp.reduce(window[:-1])
        tail = float(np.exp(log_tail))
        log_tail_odds = log_tail - np.log1p(-tail)
        initial_log_odds = log(initial_tail / (1 - initial_tail))
        left, right = 0.0, (initial_log_odds - log_tail_odds) / top_gap + 1.0
        for _ in range(64):
            beta = (left + right) / 2
            tilt = normalized(log_p + beta * (scores - scores[-1]))
            if np.logaddexp.reduce(tilt[:-1]) > log_tail:
                left = beta
            else:
                right = beta
        tilt_tail = np.logaddexp.reduce(tilt[:-1])
        np.testing.assert_allclose(tilt_tail, log_tail, atol=1e-13)
        normalized_window_tail = np.exp(window[:-1] - log_tail)
        normalized_tilt_tail = np.exp(tilt[:-1] - tilt_tail)
        distinct = np.abs(normalized_window_tail - normalized_tilt_tail).sum() / 2
        assert distinct > 0.1
        rows.append({
            "pool_size": n, "common_tail_probability": tail,
            "inverse_temperature_on_raw_scores": beta,
            "within_tail_window": normalized_window_tail.tolist(),
            "within_tail_exponential_tilt": normalized_tilt_tail.tolist(),
            "within_tail_total_variation": float(distinct),
            "overall_total_variation": float(tail * distinct),
        })
    return rows


def main(output):
    t0 = perf_counter()
    initial = np.array([0.009, 0.018, 0.063, 0.91])
    weights = np.array([1.0, 2.0, 4.0, 8.0])
    pool_size, margin = 3, 0.5
    connected = np.array([0.0, 0.35, 0.7, 1.05])
    separated = np.array([0.0, 0.35, 1.0, 1.35])
    cut = np.exp(target(np.log(initial), log_kernel(separated, weights, margin, pool_size)))[:2]
    np.testing.assert_allclose(sum(cut), sum(initial[:2]) ** pool_size, rtol=1e-13)
    result = {
        "status": "exploratory CPU numerical check, novelty unverified",
        "settings": {
            "initial": initial.tolist(), "weights": weights.tolist(),
            "pool_size": pool_size, "margin": margin, "numpy": np.__version__,
        },
        "connected": compare_updates(connected, weights, margin, pool_size, initial),
        "separated": compare_updates(separated, weights, margin, pool_size, initial),
        "extinction": check_extinction(),
        "direction_metric": check_direction_metric(),
        "fixed_target_fitting_budget": check_fixed_target_fitting_budget(),
        "tail_matched_tilt": check_tail_matched_tilt(),
    }
    result["elapsed_seconds"] = perf_counter() - t0
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(output, round(result["elapsed_seconds"], 2), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
