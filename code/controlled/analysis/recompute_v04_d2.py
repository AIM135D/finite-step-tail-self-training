"""Recompute v04 D2 projections and first passages from raw sequence scores."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import exp, fsum, hypot, isfinite, log, sqrt
from pathlib import Path
from statistics import median

from recompute_d1 import first_passage, log_tail, normalized, projected, read_rows, subtract


ARMS = ("W", "E")
LOG_START = [log(x) for x in (.35 * .20, .35 * .24, .35 * .44, .35 * .12, .65)]


def condition(log_scores):
    return list(map(exp, normalized(log_scores[:-1])))


def divergence(goal, current_scores):
    current = normalized(current_scores)
    return fsum(exp(q) * (q - p) for q, p in zip(goal, current, strict=True))


def check_scores(expected, actual, label):
    if len(expected) != len(actual) or not all(map(isfinite, actual)):
        raise ValueError(f"Invalid numerical vector in {label}")
    if max((abs(x - y) for x, y in zip(expected, actual, strict=True)), default=0) > 1e-10:
        raise ValueError(f"Raw score reconstruction disagrees in {label}")


def record_targets(row):
    goals = {arm: row["targets"][arm] for arm in ARMS}
    if any(len(q) != 5 or not all(map(isfinite, q)) for q in goals.values()):
        raise ValueError("Nonfinite target vector or incorrect target size")
    for arm, q in goals.items():
        check_scores(normalized(q), q, f"{arm} target normalization")
    log_q = {arm: log_tail(q) for arm, q in goals.items()}
    if abs(log_q["W"] - log_q["E"]) > 1e-10 or abs(log_q["W"] - log(.05006914672447595)) > 1e-10:
        raise ValueError(f"Targets differ from the frozen equal-Q anchor on row {row['row']}")
    check_scores(LOG_START, row["a0"], "common adjusted start")
    check_scores(subtract(LOG_START, row["raw_z0"]), row["fixed_offsets_log_pstar_minus_z0"], "fixed offset")
    return goals, log_q, subtract(condition(goals["W"]), condition(goals["E"]))


def measure_pair(histories, step, direction, tolerance, log_q):
    if any(step not in histories[arm] for arm in ARMS):
        return None
    vectors = [histories[arm][step] for arm in ARMS]
    u = [condition(v) for v in vectors]
    observed = subtract(*u)
    start = normalized(LOG_START[:-1])
    direction_norm = hypot(*(d * exp(-s / 2) for d, s in zip(direction, start, strict=True)))
    error = 2 * tolerance["epsilon_u"] / (sqrt(exp(min(start))) * direction_norm)
    mass = [log_tail(normalized(v)) for v in vectors]
    weighted_inner = fsum(d * x / exp(s) for d, x, s in zip(direction, observed, start, strict=True))
    return {
        "conditional_euclidean": projected(direction, observed),
        "conditional_fisher": projected(direction, observed, start),
        "weighted_coefficient_numeric_envelope": error,
        "equal_attained_tail": abs(mass[0] - mass[1]) + 2 * tolerance["epsilon_logS"] <= log(1.10),
        "log_S_by_arm": dict(zip(ARMS, mass)),
        "weighted_direction_numerator": weighted_inner,
        "question_weighted_Q_direction": exp(log_q["W"]) * weighted_inner / 6,
    }


def recompute(input_dir):
    targets = read_rows(input_dir / "target-bank.jsonl")
    rows = {r["row"]: r for r in targets}
    if len(rows) not in (0, 6) or len(rows) != len(targets):
        raise ValueError("D2 expected six frozen banks")
    histories = {row: {arm: {} for arm in ARMS} for row in rows}
    for entry in read_rows(input_dir / "traces.jsonl"):
        row, arm, step = entry["row"], entry["arm"], entry["step"]
        history = histories[row][arm]
        if not 0 <= step <= 16 or step in history:
            raise ValueError("Repeated trace row or out-of-protocol step")
        scores = [x + t for x, t in zip(subtract(entry["raw_sequence_log_likelihoods"], rows[row]["raw_z0"]),
                                         LOG_START, strict=True)]
        check_scores(scores, entry["adjusted_log_scores"], "adjusted score trace")
        check_scores([log_tail(normalized(scores))], [entry["log_s"]], "tail trace")
        if step == 0:
            check_scores(LOG_START, scores, "shared reset step")
        history[step] = scores

    tolerance = {"epsilon_u": 1e-7, "epsilon_logS": 1e-6}
    calibration = input_dir / "calibration.json"
    if calibration.exists():
        actual = json.loads(calibration.read_bytes())
        tolerance = {key: actual[key] for key in tolerance}

    results = []
    for row, target in rows.items():
        goals, log_q, direction = record_targets(target)
        history = histories[row]
        fit = {}
        for arm, goal in goals.items():
            initial = divergence(goal, LOG_START)
            point = history[arm].get(16)
            final = divergence(goal, point) if point is not None else None
            fit[arm] = {"KL_at_start": initial, "KL_at_step_16": final,
                        "reduction_fraction": (initial - final) / initial if final is not None and initial > 0 else None}
        results.append({
            "row": row, "Q": exp(log_q["W"]),
            "target_tail_TV": fsum(map(abs, direction)) / 2,
            "direct_tail_conditional": {arm: condition(q) for arm, q in goals.items()},
            "raw_initial_top_probability": exp(normalized(target["raw_z0"])[-1]),
            "first_passage": {arm: first_passage(history[arm], log_q[arm], tolerance["epsilon_logS"]) for arm in ARMS},
            "target_fit": fit,
            "step_1": measure_pair(history, 1, direction, tolerance, log_q),
            "step_16": measure_pair(history, 16, direction, tolerance, log_q),
        })

    charges = [x for x in read_rows(input_dir / "run-index.jsonl") if x["event"] == "reservation"]
    main = sum(x["units"] for x in charges if x["operation"] == "main_update")
    diagnostic = sum(x["units"] for x in charges if x["operation"] != "main_update")
    tokens = sum(x["forward_tokens"] + 2 * x["backward_tokens"] for x in charges)
    if main > 32 or diagnostic > 24 or tokens > 1_250_000:
        raise ValueError("Registered D2 budget exceeded")

    first = [r["step_1"] for r in results if r["step_1"] is not None]
    last = [r["step_16"] for r in results if r["step_16"] is not None]
    matched = [r for r in last if r["equal_attained_tail"]]
    coefficient = lambda row: row["conditional_fisher"]["coefficient"]
    return {
        "original_denominator": 6,
        "targets_read": len(results),
        "step_1_pair_count": len(first),
        "step_1_block_Q_weighted_direction": fsum(x["question_weighted_Q_direction"] for x in first) if len(first) == 6 else None,
        "step_16_pair_count": len(last),
        "step_16_equal_attained_tail_count": len(matched),
        "step_16_median_fisher_all_measured": median(map(coefficient, last)) if last else None,
        "step_16_median_fisher_equal_attainment": median(map(coefficient, matched)) if matched else None,
        "step_16_median_fisher_equal_attainment_numerical_lower": median(
            coefficient(x) - x["weighted_coefficient_numeric_envelope"] for x in matched) if matched else None,
        "main_updates": main,
        "diagnostic_charges": diagnostic,
        "forward_equivalent_tokens": tokens,
        "raw_sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in sorted(input_dir.iterdir())
                       if p.name in {"target-bank.jsonl", "traces.jsonl", "run-index.jsonl", "calibration.json"}},
        "rows": results,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = recompute(args.run)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
