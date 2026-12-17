"""CPU-only numerical checks for candidate finite positive-tail hitting bounds."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path


def log_odds(s: float) -> float:
    return math.log(s) - math.log1p(-s)


def logistic(x: float) -> float:
    if x <= 0:
        ratio = math.exp(x)
        return ratio / (1 + ratio)
    return 1 / (1 + math.exp(-x))


def sign(v: float) -> int:
    return int(v > 0) - int(v < 0)


def binary_first_passage(
    s0: float,
    q: float,
    eta: float,
    method: str,
    *,
    epsilon: float = 0.0,
    beta1: float = 0.0,
    beta2: float = 0.0,
    decay: float = 0.0,
    tail_classes: int = 1,
    max_updates: int = 800_000,
) -> int | None:
    x = log_odds(s0)
    boundary = log_odds(4 * q)
    m = v = 0.0
    for step in range(1, max_updates + 1):
        gradient = logistic(x) - q
        if method == "SGD":
            update = gradient
        elif method == "SignGD":
            update = sign(gradient)
        elif method == "Adam":
            m = beta1 * m + (1 - beta1) * gradient
            v = beta2 * v + (1 - beta2) * gradient * gradient
            corrected_m = m / (1 - beta1**step)
            corrected_v = v / (1 - beta2**step)
            root = math.sqrt(corrected_v)
            update = (corrected_m / (root + epsilon) + corrected_m / (root + tail_classes * epsilon)) / 2
        else:
            raise ValueError(method)
        x = (1 - eta * decay) * x - 2 * eta * update
        if x <= boundary:
            return step
    return None


def expected_bounds(s0: float, q: float, eta: float, epsilon: float) -> dict:
    log_change = log_odds(s0) - log_odds(4 * q)
    inverse_change = 1 / (4 * q) - 1 / s0
    potential = (1 + epsilon) * log_change + epsilon * inverse_change
    kappa = -math.log1p(0.75 * math.expm1(-2 * eta))
    return {
        "SGD": [inverse_change / (2 * eta * math.exp(2 * eta * s0)),
                2 * inverse_change / (eta * (1 - s0)) + 1],
        "SignGD": [log_change / (2 * eta), math.ceil(log_change / kappa)],
        "regularized_normalization": [potential / (2 * eta * math.exp(2 * eta)),
                                      potential / (9 / 16 * eta * math.exp(-eta)) + 1],
    }


def partition(total: float, n: int, seed: random.Random) -> list[float]:
    proposals = [seed.expovariate(1) for _ in range(n)]
    return [total * v / sum(proposals) for v in proposals]


def check_multiclass_one_step() -> dict:
    rng = random.Random(919)
    largest_bound_violation = 0.0
    count = 0
    for classes in (2, 3, 5, 10, 32):
        for _ in range(500):
            s = rng.uniform(0.0001, 0.98)
            q = rng.uniform(0.001, 0.249) * s
            eta = 10**rng.uniform(-4, 0.3)
            p_tail = partition(s, classes - 1, rng)
            q_tail = partition(q, classes - 1, rng)
            gradients = [p - q_i for p, q_i in zip(p_tail, q_tail)]
            eps = 10**rng.uniform(-9, 0)
            ratios = [p / (1 - s) for p in p_tail]
            start = sum(ratios)
            sign_ratio = math.fsum(
                r * math.exp(-eta * (1 + sign(g))) for r, g in zip(ratios, gradients)
            )
            assert math.exp(-2 * eta) * start - 1e-12 <= sign_ratio
            assert sign_ratio <= ((1 + 3 * math.exp(-2 * eta)) / 4) * start + 1e-12
            head = (s - q) / (s - q + eps)
            normalized_ratio = math.fsum(
                r * math.exp(-eta * (head + g / (abs(g) + eps)))
                for r, g in zip(ratios, gradients)
            )
            s_after = normalized_ratio / (1 + normalized_ratio)
            drop = (1 + eps) * math.log(start / normalized_ratio) + eps * (1 / s_after - 1 / s)
            lower = 9 / 16 * math.exp(-eta) * eta
            upper = 2 * eta * math.exp(2 * eta)
            largest_bound_violation = max(largest_bound_violation, lower - drop, drop - upper)
            assert lower - 1e-10 <= drop <= upper + 1e-10
            count += 1
    return {"states": count, "largest_bound_violation": largest_bound_violation}


def run() -> dict:
    eta, s0, eps = 0.5, 0.2, 0.01
    rows = []
    for n in range(2, 9):
        q = s0**n
        bounds = expected_bounds(s0, q, eta, eps)
        actual = {
            "SGD": binary_first_passage(s0, q, eta, "SGD"),
            "SignGD": binary_first_passage(s0, q, eta, "SignGD"),
            "regularized_normalization": binary_first_passage(s0, q, eta, "Adam", epsilon=eps),
        }
        assert all(steps is not None and bounds[name][0] <= steps <= bounds[name][1]
                   for name, steps in actual.items())
        rows.append({"N": n, "S0": s0, "Q": q, "learning_rate": eta, "epsilon": eps,
                     "first_passage_steps": actual, "step_bounds": bounds})

    adam_rows = []
    beta1, beta2, rate = 0.5, 0.9, 0.004
    bound_c = 1 / math.sqrt((1 - beta2) * (1 - beta1**2 / beta2))
    r = beta2 * math.exp(4 * rate * bound_c)
    assert r < 1
    for q in (1e-3, 1e-4, 1e-6, 1e-8):
        epsilon = q / 20
        steps = binary_first_passage(s0, q, rate, "Adam", epsilon=epsilon, beta1=beta1, beta2=beta2)
        min_update = 1 / (4 / (3 * math.sqrt(1 - r)) + epsilon / (3 * q))
        log_change = log_odds(s0) - log_odds(4 * q)
        brackets = [log_change / (2 * rate * bound_c), math.ceil(log_change / (2 * rate * min_update))]
        assert steps is not None and brackets[0] <= steps <= brackets[1]
        adam_rows.append({"Q": q, "epsilon": epsilon, "steps": steps, "step_bounds": brackets})

    fixed_momentum = []
    r1 = beta1 * math.exp(2 * rate * bound_c)
    cap = 8 / (3 * (1 - r1)) * math.exp(2 * rate * bound_c)
    for d in (1, 3, 15):
        floor = 9 / 16 * math.sqrt(1 - r) * (2 if d == 1 else 1)
        for q in (1e-3, 1e-5, 1e-7):
            for e in (q / 20, .0003):
                gap = (1 + e) * (log_odds(s0) - log_odds(4 * q)) + e * (1 / (4 * q) - 1 / s0)
                expected = [gap / (rate * cap), gap / (rate * floor) + 1]
                actual = binary_first_passage(s0, q, rate, "Adam", epsilon=e, beta1=beta1,
                                              beta2=beta2, tail_classes=d)
                assert actual is not None and expected[0] <= actual <= expected[1]
                fixed_momentum.append({"tail_classes": d, "Q": q, "epsilon": e, "first_passage_steps": actual,
                                       "bound_steps": expected})

    # With β₁=β₂=0 the normalized increment is capped by one. This heavy decay
    # makes the finite-odds obstruction numerically visible without underflow.
    q, decay = 1e-5, 0.5
    lower_tail = logistic(min(log_odds(s0), -2 / decay))
    assert lower_tail > 4 * q
    assert binary_first_passage(s0, q, eta, "Adam", epsilon=0.0, decay=decay, max_updates=2000) is None
    return {"status": "exploratory_cpu_checks", "binary_frozen_target": rows,
            "multiclass_first_step_bounds": check_multiclass_one_step(),
            "binary_momentum_adam": {"beta1": beta1, "beta2": beta2, "eta": rate, "rows": adam_rows},
            "symmetric_tail_adam_two_regimes": {"beta1": beta1, "beta2": beta2, "eta": rate, "rows": fixed_momentum},
            "binary_adamw_decay_floor": {"Q": q, "decay": decay, "proven_tail_floor": lower_tail,
                                        "updates_checked_without_hit": 2000}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), indent=2, allow_nan=False) + "\n", encoding="utf-8")
