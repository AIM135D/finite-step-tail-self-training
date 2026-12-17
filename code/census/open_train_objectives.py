"""Matched candidate targets and the focal group-relative objective."""

from dataclasses import dataclass
from math import isfinite

import numpy as np

from bcdf.exact_windows import normalized
from bcdf.open_targets import choose_pool_target, empirical_pool_target, fixed_mass_tpo, rest_interpolated, standard_reward, strictly_best


@dataclass(frozen=True)
class TrainingTarget:
    weights: np.ndarray | None
    objective: str
    mechanism: str
    tail_probability: float | None = None
    interval: tuple[float, float] | None = None
    score_origin: np.ndarray | None = None


def target_for_arm(arm, scores, logp, correctness, settings):
    pr = np.asarray(scores, dtype=np.float64)
    base = np.asarray(logp, dtype=np.float64)
    if pr.shape != (8,) or base.shape != pr.shape or not np.isfinite(np.r_[pr, base]).all():
        raise ValueError("The controlled generation pool has eight scored, complete rollouts")
    if arm == "bond_forward_kl":
        return TrainingTarget(strictly_best(pr), "sequence_nll", "forward_kl_nll_on_best_of_n")
    if arm == "rest":
        result = rest_interpolated(pr, settings["rest_interpolation"])
        status = "no_accepted_reply" if result is None else "mean_to_maximum_threshold"
        return TrainingTarget(result, "sequence_nll", status)
    if arm == "tpo_original":
        shape = normalized(base + standard_reward(pr) / settings["tpo_temperature"])
        return TrainingTarget(np.exp(shape), "group_cross_entropy", "original_exponential_tilt")
    if arm == "fgrpo":
        rewards = np.asarray(correctness, dtype=np.float64)
        if rewards.shape != pr.shape or not np.isin(rewards, (0, 1)).all():
            raise ValueError("F-GRPO requires verifiable binary response outcomes")
        success = float(rewards.mean())
        sd = float(rewards.std())
        if sd == 0:
            return TrainingTarget(np.zeros_like(rewards), "focal_grpo", "equal_rewards")
        focal = (1 - success) ** settings["focal_gamma"]
        signal = focal * (rewards - success) / sd
        return TrainingTarget(signal, "focal_grpo", "focal_group_advantage")
    if arm not in ("bcdf", "tpo_equal_tail"):
        raise ValueError("Unexpected training arm")

    if settings.get("propensity") == "empirical_slots":
        choice, comparator, _ = empirical_pool_target(
            pr, settings["relative_window"], settings["minimum_reward_span"], settings["step_budget"],
            settings["categorical_rate"], settings["tail_retention"], settings["categorical_fit_update"],
            settings["label_budget"], settings["miss_probability"], settings["tail_temperature"], settings["tpo_temperature"],
        )
        return TrainingTarget(choice.probabilities if arm == "bcdf" else comparator,
                              "group_cross_entropy", choice.status, choice.tail_label_probability,
                              choice.certified_coin_interval, base.copy())

    cutoff = settings["tail_reward_threshold"]
    propensity = base / settings["proposal_temperature"]
    tail = pr < cutoff
    # This proxy conditions on the realized candidate library. A true open-policy
    # confidence interval, when collected, is passed in separately by the caller.
    proxy = float(np.exp(normalized(propensity)[tail]).sum())
    base_interval = (min(1 - 1e-12, max(1e-12, proxy)),) * 2
    interval = settings.get("source_tail_interval", base_interval)
    release = choose_pool_target(
        pr, propensity, cutoff, interval, settings["step_budget"], settings["categorical_rate"],
        settings["tail_retention"], settings["categorical_fit_update"], settings["label_budget"],
        settings["miss_probability"], settings["tail_temperature"], settings["fallback_gamma"],
    )
    # Both arms receive exactly the same selected tail mass on this candidate set.
    if arm == "bcdf":
        q = release.probabilities
    else:
        q = fixed_mass_tpo(propensity, pr, tail, release.tail_label_probability, settings["tpo_temperature"])
    return TrainingTarget(q, "group_cross_entropy", release.status,
                          release.tail_label_probability, release.certified_coin_interval)


def categorical_residual(current_logp, target):
    if target.objective == "sequence_nll":
        return -target.weights
    if target.objective == "group_cross_entropy":
        current = np.asarray(current_logp, dtype=np.float64)
        if target.score_origin is not None:
            current = current - target.score_origin
        log_p = normalized(current)
        log_q = np.full_like(log_p, -np.inf)
        np.log(target.weights, out=log_q, where=target.weights > 0)
        difference = log_p - log_q
        residual = np.sign(difference) * np.exp(np.maximum(log_p, log_q)) * (-np.expm1(-np.abs(difference)))
        head = int(log_p.argmax())
        residual[head] = -np.delete(residual, head).sum()
        return residual
    raise ValueError("The token-level GRPO objective needs token log ratios")


def focal_grpo_token_loss(logp, behavior, reference, scaled_advantage, clip_lower, clip_upper, kl):
    import torch

    if (logp.shape != behavior.shape or logp.shape != reference.shape or logp.numel() == 0
            or not (isfinite(float(scaled_advantage)) and 0 < clip_lower < 1 and clip_upper > 0 and kl >= 0)):
        raise ValueError("F-GRPO requires aligned response tokens and valid loss parameters")
    importance = (logp - behavior).exp()
    clipped = importance.clamp(1 - clip_lower, 1 + clip_upper)
    policy = -torch.minimum(importance * scaled_advantage, clipped * scaled_advantage)
    ref_delta = reference - logp
    return (policy + kl * (torch.expm1(ref_delta) - ref_delta)).mean()
