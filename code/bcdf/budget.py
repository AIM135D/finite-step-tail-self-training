"""Finite categorical certificates used by the BCDF development candidate."""

from __future__ import annotations

from dataclasses import dataclass
import math


def min_tail_for_fitting(initial_tail: float, steps: int, learning_rate: float, update: str) -> float:
    """Sufficient target tail mass to reach four times that mass within the budget."""
    if not 0 < initial_tail < 1 or steps < 0 or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Expected an interior tail mass, nonnegative step budget, and positive learning rate")
    if steps == 0:
        return initial_tail / 4
    if update == "sgd":
        return 1 / (4 * (1 / initial_tail + (steps - 1) * learning_rate * (1 - initial_tail) / 2))
    if update == "signgd":
        contraction = (1 + 3 * math.exp(-2 * learning_rate)) / 4
        contracted_odds = initial_tail / (1 - initial_tail) * contraction**steps
        return contracted_odds / (4 * (1 + contracted_odds))
    raise ValueError(f"No analytic certificate for {update!r}")


def pool_limits(initial_tail: float, pool_size: int) -> tuple[float, float]:
    """Smallest and largest reachable tail mass when choosing one sample per IID pool."""
    if not 0 < initial_tail < 1 or pool_size < 2:
        raise ValueError("Expected an interior tail mass and at least two candidates")
    return initial_tail**pool_size, -math.expm1(pool_size * math.log1p(-initial_tail))


def tail_seen_floor(labels: int, miss_probability: float) -> float:
    """Tail mass required to see at least one tail label at the stated confidence."""
    if labels <= 0 or not 0 < miss_probability < 1:
        raise ValueError("Expected positive label count and a proper miss probability")
    return -math.expm1(math.log(miss_probability) / labels)


@dataclass(frozen=True)
class MixedPoolCertificate:
    minimum_coin: float
    maximum_coin: float
    minimum_target_mass: float
    maximum_target_mass: float

    @property
    def feasible(self) -> bool:
        return self.minimum_coin <= self.maximum_coin


def certify_mixed_pool(
    lower_tail: float,
    upper_tail: float,
    pool_size: int,
    steps: int,
    learning_rate: float,
    retention: float,
    update: str = "sgd",
    minimum_exposure_mass: float = 0.0,
) -> MixedPoolCertificate:
    """Conservative bounds on the shared tail-selection coin in mixed pools.

    The guarantee is conditional on the true tail mass lying in the supplied
    interval. A constant coin is used only when both strata are represented.
    """
    if not 0 < lower_tail <= upper_tail < 1 or not 0 < retention <= 1:
        raise ValueError("Expected an interior interval and a positive retention cap at most one")
    if not 0 <= minimum_exposure_mass <= 1:
        raise ValueError("Exposure floor must be a probability")
    minimum_mass = max(minimum_exposure_mass, min_tail_for_fitting(upper_tail, steps, learning_rate, update))
    maximum_mass = retention * lower_tail
    lo_min, lo_max = pool_limits(lower_tail, pool_size)
    hi_min, hi_max = pool_limits(upper_tail, pool_size)
    lower_coin = max(0.0, (minimum_mass - lo_min) / (lo_max - lo_min))
    upper_coin = min(1.0, (maximum_mass - hi_min) / (hi_max - hi_min))
    return MixedPoolCertificate(lower_coin, upper_coin, minimum_mass, maximum_mass)


def common_step_size(reference: list[float], candidate: list[float], lower: float = 0.85,
                     upper: float = 1.15) -> float | None:
    """Return the common multiplicative step-size factor under a local linear model.

    Candidate and reference entries are positive measured or linearized RMS
    displacements at a common reference rate. A finite-step replay is separate.
    """
    if not reference or len(reference) != len(candidate) or not 0 < lower <= 1 <= upper:
        raise ValueError("Expected aligned nonempty arm vectors and a band containing one")
    if any(x <= 0 or not math.isfinite(x) for x in (*reference, *candidate)):
        return None
    log_ratios = [math.log(a) - math.log(b) for a, b in zip(reference, candidate)]
    lo = max(log_ratios) + math.log(lower)
    hi = min(log_ratios) + math.log(upper)
    if lo > hi:
        return None
    center = (min(log_ratios) + max(log_ratios)) / 2
    return math.exp(min(hi, max(lo, center)))
