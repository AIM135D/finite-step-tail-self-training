"""Reconstruct heldout dose and direction directly from the raw response scores."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import exp, fsum, isfinite, log, sqrt
from pathlib import Path
from random import Random
from statistics import median, quantiles
import sys

sys.path.append(str(Path(__file__).resolve().parents[2] / "rsi_rebuild_20261205/audit"))
from recompute_d1 import first_passage, log_tail, normalized, projected, read_rows, subtract


ARMS = ("W", "E", "Wshape_mid", "Wshape_low", "hard_low")
MAX_STEP = 16
EXPECTED = (".05006914672447595", ".05006914672447595", ".01500625", ".0002251875390624999", ".0002251875390624999")


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def close(a, b, name):
    if not all(isfinite(x) and abs(x) <= 1e-10 for x in subtract(a, b)):
        raise ValueError(f"Pin or arithmetic disagrees on {name}")


def condition(log_scores):
    return [exp(x) for x in normalized(log_scores[:-1])]


def ratios(direction):
    if direction is None or direction["coefficient"] == 0:
        return None
    return direction["off_direction_per_target_norm"] / abs(direction["coefficient"])


def pair(start, target, trajectories, arms, tol):
    left, right = arms
    goal = [log_tail(target[arm]) for arm in arms]
    close(goal[:1], goal[1:], "equal target mass")
    desired = subtract(condition(target[left]), condition(target[right]))
    more = trajectories[left][MAX_STEP]
    less = trajectories[right][MAX_STEP]
    observed = subtract(condition(more), condition(less))
    delta = log_tail(normalized(more)) - log_tail(normalized(less))
    initial_tail = normalized(start[:-1])
    fisher = projected(desired, observed, initial_tail)
    euclidean = projected(desired, observed)
    norm_sq = fsum(d * d / exp(x) for x, d in zip(initial_tail, desired, strict=True))
    return {
        "equivalent": abs(delta) + 2 * tol["epsilon_logS"] <= log(1.10),
        "signed_log_mass_ratio": delta,
        "projection_fisher": fisher,
        "projection_euclidean": euclidean,
        "relative_residual_fisher": ratios(fisher),
        "relative_residual_euclidean": ratios(euclidean),
        "intended_fisher_norm_sq": norm_sq,
    }


def reconstruct(path, arms=ARMS):
    if not (path / "block-metrics.json").is_file():
        return None
    target_rows = read_rows(path / "target-bank.jsonl")
    if len(target_rows) != 6 or len({r["row"] for r in target_rows}) != 6:
        raise ValueError(f"Wrong assignments in {path.name}")
    mappings = {row["row"]: row for row in target_rows}
    if not set(arms).issubset(ARMS) or len(set(arms)) != len(arms) or not {"W", "E"}.issubset(arms):
        raise ValueError("Unexpected controlled fitting arms")
    expected_doses = dict(zip(ARMS, EXPECTED, strict=True))
    history = {key: {arm: {} for arm in arms} for key in mappings}
    q = {r["row"]: {a: log_tail(r["targets"][a]) for a in arms} for r in target_rows}
    for item in read_rows(path / "traces.jsonl"):
        row, arm, step = (item[key] for key in ("row", "arm", "step"))
        outcome = history[row][arm]
        if not 0 <= step <= MAX_STEP or step in outcome:
            raise ValueError("Invalid duplicate or out-of-range step")
        reference = mappings[row]
        points = [z + a for z, a in zip(subtract(item["raw_sequence_log_likelihoods"], reference["raw_z0"]),
                                        reference["a0"], strict=True)]
        close(points, item["adjusted_log_scores"], "adjusted score")
        close([log_tail(normalized(points)), q[row][arm]], [item["log_s"], item["log_q"]], "dose")
        outcome[step] = points

    tol = json.loads((path / "calibration.json").read_bytes())
    for row in mappings:
        close(list(q[row].values()), [log(float(expected_doses[a])) for a in arms], "registered dose levels")
        if any(set(steps) != set(range(MAX_STEP + 1)) for steps in history[row].values()):
            raise ValueError("Completed block contains incomplete trajectories")
        for points in history[row].values():
            close(points[0], mappings[row]["a0"], "same reset")
    rows = []
    for row in target_rows:
        key = row["row"]
        trajectories = history[key]
        first = {arm: first_passage(trajectories[arm], q[key][arm], tol["epsilon_logS"]) for arm in arms}
        final = {arm: exp(log_tail(normalized(trajectories[arm][16]))) for arm in arms}
        rms = {}
        for arm in arms:
            shift = subtract(trajectories[arm][1], trajectories[arm][0])
            average = fsum(shift) / len(shift)
            rms[arm] = fsum((x - average) ** 2 for x in shift) / len(shift)
        rows.append({
            "row": key, "final_mass": final, "first_passage": first, "initial_centered_msd": rms,
            "high_pair": pair(row["a0"], row["targets"], trajectories, ("W", "E"), tol),
            "low_pair": (pair(row["a0"], row["targets"], trajectories, ("Wshape_low", "hard_low"), tol)
                         if {"Wshape_low", "hard_low"}.issubset(arms) else None),
        })
    timings = [t for t in read_rows(path / "timing.jsonl") if t["operation"] == "main_update"]
    if sorted((t["arm"],t["step"]) for t in timings) != sorted((arm,step) for arm in arms for step in range(1,MAX_STEP+1)):
        raise ValueError("Incomplete terminal timing stream")
    summed = fsum(x["seconds_total"] for x in timings)
    return {
        "block": path.name, "rows": rows,
        "initial_rms": {arm: sqrt(fsum(r["initial_centered_msd"][arm] for r in rows) / len(rows)) for arm in arms},
        "main_update_seconds": summed, "median_step_seconds": median(t["seconds_total"] for t in timings),
        "peak_reserved_gib": max(t["peak_reserved_gib"] for t in timings),
        "sha256": {n: sha(path / n) for n in ("target-bank.jsonl", "traces.jsonl", "timing.jsonl", "calibration.json")},
    }


def summarize_pairs(pairs):
    qualified = [p for p in pairs if p["projection_fisher"] is not None]
    if not qualified:
        return {"count": 0, "median_fisher": None, "weighted_fisher": None, "median_relative_residual": None}
    values = [p["projection_fisher"]["coefficient"] for p in qualified]
    residuals = [p["relative_residual_fisher"] for p in qualified if p["relative_residual_fisher"] is not None]
    mass = fsum(p["intended_fisher_norm_sq"] for p in qualified)
    return {"count": len(qualified), "median_fisher": median(values),
            "median_euclidean": median(p["projection_euclidean"]["coefficient"] for p in qualified),
            "weighted_fisher": fsum(p["intended_fisher_norm_sq"] * v for p, v in zip(qualified, values, strict=True)) / mass,
            "positive_count": sum(x > 0 for x in values),
            "median_relative_residual": median(residuals) if residuals else None}


def summary(blocks, pair_key):
    pairs = [r[pair_key] for block in blocks for r in block["rows"]]
    matched = [x for x in pairs if x["equivalent"]]
    estimates = {"observed_pairs": len(pairs), "assigned_in_full_study": 24, "count_equivalent": len(matched),
                 "median_absolute_log_mass_ratio": median(abs(x["signed_log_mass_ratio"]) for x in pairs),
                 "all": summarize_pairs(pairs), "equivalent": summarize_pairs(matched)}
    if len(blocks) != 4:
        return estimates
    rng = Random(20261205)
    resamples, matched_draws = [], []
    for _ in range(5000):
        draw = [r[pair_key] for block in rng.choices(blocks, k=4) for r in block["rows"]]
        resamples.append(median(abs(x["signed_log_mass_ratio"]) for x in draw))
        estimate = summarize_pairs([x for x in draw if x["equivalent"]])["weighted_fisher"]
        if estimate is not None:
            matched_draws.append(estimate)
    def interval(values):
        points = quantiles(values, n=1000, method="inclusive")
        return [points[24], points[974]]

    estimates["bootstrap"] = {
        "unit": "paired reset block", "resamples": len(resamples), "seed": 20261205,
        "abs_log_ratio_95_percent_interval": interval(resamples),
        "effective_fisher_replicates": len(matched_draws),
        "matched_weighted_fisher_95_percent_interval": interval(matched_draws) if len(matched_draws) == len(resamples) else None,
    }
    estimates["leave_one_block_out"] = {
        block["block"]: summarize_pairs([r[pair_key] for other in blocks if other is not block
                                         for r in other["rows"] if r[pair_key]["equivalent"]])
        for block in blocks
    }
    return estimates


def analyze(folder):
    blocks = [block for i in range(1, 5) if (block := reconstruct(folder / f"H{i}")) is not None]
    if not blocks:
        return {"status": "no_complete_block", "registered": 24}
    rows = [r for block in blocks for r in block["rows"]]
    if len({r["row"] for r in rows}) != len(rows):
        raise ValueError("Holdout bank ids are not disjoint")
    dose = {}
    for arm in ARMS:
        observations = [r["first_passage"][arm] for r in rows]
        values = [r["final_mass"][arm] for r in rows]
        passes = [item["certain"] for item in observations if item["certain"] is not None]
        dose[arm] = {"observed": len(rows), "assigned": 24, "first_passages_certain": len(passes),
                     "first_passages_possible": sum(r["possible"] is not None for r in observations),
                     "median_first_certain": median(passes) if passes else None,
                     "median_final_mass": median(values)}
    return {"status": "all_four_blocks" if len(blocks) == 4 else "partial_blocks",
            "registered": 24, "readout_rows": len(rows), "dose": dose, "high_pair": summary(blocks, "high_pair"),
            "low_pair": summary(blocks, "low_pair"), "raw_recomputed_blocks": blocks}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.results), allow_nan=False))
