"""Pass@k and task-stratified paired bootstrap for benchmark evaluation."""

from __future__ import annotations

import json

import numpy as np


def pass_at_k(total, correct, k: int) -> np.ndarray:
    """Unbiased pass@k for each checkpoint/question with n >= k sampled replies."""
    n, c = np.asarray(total), np.asarray(correct)
    if n.shape != c.shape or n.size == 0 or n.dtype.kind not in "iu" or c.dtype.kind not in "iu":
        raise ValueError("Pass@k requires integer counts in aligned nonempty arrays")
    if k < 1 or np.any((n < k) | (c < 0) | (c > n)):
        raise ValueError("Pass@k requires at least k replies and a valid success count")
    if k == 1:
        return c / n
    log_fail = np.zeros(n.shape, dtype=np.float64)
    with np.errstate(divide="ignore"):
        for step in range(k):
            log_fail += np.log1p(-np.minimum(1.0, c / (n - step)))
    return -np.expm1(log_fail)


def paired_ci(base, method, benchmark, *, resamples: int = 5000, seed: int = 123005,
              resample_training_seeds: bool = False) -> dict:
    """Percentile CI when both policies share aligned seed and question identifiers.

    Inputs have shape (paired training seed, question). Each replicate samples
    the same question indices for both methods, preserving each benchmark's
    allocation. The optional seed resampling is shared across both benchmarks.
    """
    a, b = (np.asarray(x, dtype=np.float64) for x in (base, method))
    strata = np.asarray(benchmark)
    if (a.ndim != 2 or a.shape != b.shape or a.shape[0] == 0 or a.shape[1] == 0
            or strata.shape != (a.shape[1],) or resamples < 100):
        raise ValueError("Expected aligned seed-by-question observations and benchmark labels")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("The paired bootstrap cannot silently drop missing outcomes")
    groups = [np.where(strata == name)[0] for name in np.unique(strata)]
    if sum(len(ix) for ix in groups) != a.shape[1]:
        raise ValueError("Benchmark labels must define a complete partition")

    delta = b - a
    estimate = float(delta.mean())
    rng = np.random.default_rng(seed)
    recorded = np.empty(resamples, dtype=np.float64)
    seeds, questions = delta.shape
    for start in range(0, resamples, 96):
        count = min(96, resamples - start)
        seed_draws = rng.integers(seeds, size=(count, seeds)) if resample_training_seeds else None
        drawn = np.zeros(count)
        for group in groups:
            sampled = group[rng.integers(len(group), size=(count, len(group)))]
            if seed_draws is None:
                drawn += delta.mean(axis=0)[sampled].sum(axis=1) / questions
            else:
                values = delta[seed_draws[:, :, None], sampled[:, None, :]]
                drawn += values.sum(axis=(1, 2)) / (questions * seeds)
        recorded[start:start + count] = drawn
    lower, upper = np.quantile(recorded, (.025, .975))
    return {"estimate": estimate, "lower": float(lower), "upper": float(upper), "questions": questions,
            "paired_training_seeds": seeds, "resamples": resamples, "rng_seed": seed,
            "bootstrap": "paired_seed_and_stratified_question" if resample_training_seeds else "paired_question_given_seeds"}


if __name__ == "__main__":
    n = np.array([16, 16, 32, 16])
    c = np.array([0, 1, 1, 16])
    assert np.allclose(pass_at_k(n, c, 8), [0, .5, .25, 1])
    assert np.allclose(pass_at_k(n, c, 16), [0, 1, .5, 1])
    scores = np.array([[.2, .3, .5, .7], [.1, .2, .3, .4], [.25, .5, .8, .9]])
    zero = paired_ci(scores, scores, ["gsm8k", "gsm8k", "math500", "math500"], resample_training_seeds=True)
    assert (zero["estimate"], zero["lower"], zero["upper"]) == (0, 0, 0)
    shift = paired_ci(scores, scores + .05, ["gsm8k", "gsm8k", "math500", "math500"])
    assert np.allclose([shift["estimate"], shift["lower"], shift["upper"]], [.05] * 3)
    print(json.dumps({"status": "estimator_fixture_checks_passed", "null": zero, "shift": shift}, allow_nan=False))
