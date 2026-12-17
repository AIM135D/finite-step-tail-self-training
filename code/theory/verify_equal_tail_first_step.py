"""Numerically check the first-step identity and replay four actual PRM slates."""

from hashlib import sha256
import json
from math import fsum
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bcdf.open_targets import empirical_pool_target


def softmax(x):
    ex = np.exp(x - np.max(x))
    return ex / ex.sum()


def odds_logit(z, tail):
    return np.logaddexp.reduce(z[tail]) - np.logaddexp.reduce(z[~tail])


def remainder(first, second, rate, mass):
    return rate**2 * (np.dot(second, second) - np.dot(first, first)) / (2 * len(first)), (rate * mass)**3 / 3


def check_random():
    rng = np.random.default_rng(20261205)
    checks = 2500
    worst = 0.
    for _ in range(checks):
        m = int(rng.integers(2, 17))
        mass = float(rng.uniform(.0001, .65))
        rate = float(rng.uniform(.001, 4))
        score = rng.normal(size=m)
        first = mass * softmax(score / 2)
        second = mass * softmax(score)
        actual = np.logaddexp.reduce(rate * second) - np.logaddexp.reduce(rate * first)
        quad, bound = remainder(first, second, rate, mass)
        worst = max(worst, abs(actual - quad) / bound)
        if actual < -1e-14 or abs(actual - quad) > bound + 1e-14:
            raise AssertionError("Uniform-tail direction or second-order remainder failed")
    return {"trials": checks, "maximum_error_to_analytic_remainder_ratio": worst}


def replay_real_scores():
    source = ROOT / "formal/open_reward/development-proof-audit.json"
    cfg_path = ROOT / "formal/open_fit_calibration/inputs/open-fp32-adamw-r32-dev.json"
    audited = json.loads(source.read_bytes())
    settings = json.loads(cfg_path.read_bytes())["target_settings"]
    rate = settings["categorical_rate"]
    fields = ("relative_window", "minimum_reward_span", "step_budget", "categorical_rate", "tail_retention",
              "categorical_fit_update", "label_budget", "miss_probability", "tail_temperature", "tpo_temperature")
    readout = {}
    for qid, row in audited["questions"].items():
        scores = np.array([r["prm_reward"] for r in row["validation"]])
        choice, tpo, tail = empirical_pool_target(scores, *(settings[key] for key in fields))
        bcdf = choice.probabilities
        if choice.status != "empirical_categorical_certificate" or not np.array_equal(tail, [r["in_relative_window_tail"] for r in row["validation"]]):
            raise ValueError("Different candidate slate or unsupported counterfactual")
        mass = choice.tail_label_probability
        if max(abs(fsum(q[tail]) - mass) for q in (bcdf, tpo)) > 1e-14 or not np.allclose(bcdf[~tail], tpo[~tail], atol=1e-14, rtol=0.):
            raise AssertionError("Targets need identical head probabilities and equal tail mass")
        updated_bcdf = rate * (bcdf - 1 / len(scores))
        updated_tpo = rate * (tpo - 1 / len(scores))
        observed = float(odds_logit(updated_tpo, tail) - odds_logit(updated_bcdf, tail))
        exact_tail_ratio = np.logaddexp.reduce(rate * tpo[tail]) - np.logaddexp.reduce(rate * bcdf[tail])
        quad, bound = remainder(bcdf[tail], tpo[tail], rate, mass)
        if not np.isclose(observed, exact_tail_ratio, atol=1e-14, rtol=0.) or observed < 0 or abs(observed - quad) > bound:
            raise AssertionError("The exact discrete step did not match the probability calculation")
        readout[qid] = {"initial_tail_mass": float(tail.mean()), "target_tail_mass": mass, "tail_categories": int(tail.sum()),
                         "bcdf_after_step": float(softmax(updated_bcdf)[tail].sum()),
                         "tpo_after_step": float(softmax(updated_tpo)[tail].sum()),
                         "tpo_minus_bcdf_log_odds": observed, "quadratic_term": quad, "bound_on_remainder": bound}
    return {"source_sha256": sha256(source.read_bytes()).hexdigest(),
            "target_settings_sha256": sha256(cfg_path.read_bytes()).hexdigest(),
            "step_rate": rate, "real_score_slates": readout}


def shared_counterexample():
    eps, delta = 1e-4, .08
    base = np.log([.5, .25, .25])
    direction = np.array([0., delta, 0.])
    tail = np.array([False, True, True])
    difference = float((softmax(base + eps * direction)[tail].sum() - softmax(base - eps * direction)[tail].sum()) / (2 * eps))
    if abs(difference - delta / 8) > 1e-10:
        raise AssertionError("The shared-parameter counterexample has the wrong derivative")
    return {"central_difference": difference, "exact_first_order_coefficient": delta / 8, "verification_step": eps}


if __name__ == "__main__":
    report = {"scope": "Independent logits algebra and conditional targets from actual PRM-scored development replies. No policy fits.",
              "uniform_tail_checks": check_random(), "empirical_scores": replay_real_scores(),
              "linear_shared_parameter_case": shared_counterexample()}
    print(json.dumps(report, indent=2, allow_nan=False))
