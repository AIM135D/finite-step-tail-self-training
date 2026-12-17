"""Independently recalculate the registered D1 pilot from its raw score logs."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from math import exp, fsum, hypot, isclose, isfinite, log, log1p
from pathlib import Path


def read_rows(file):
    if not file.exists():
        return []
    return [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines() if line]


def normalized(values):
    pivot = max(range(len(values)), key=values.__getitem__)
    centered = [value - values[pivot] for value in values]
    logsum = log1p(fsum(exp(x) for i, x in enumerate(centered) if i != pivot))
    return [x - logsum for x in centered]


def log_tail(values):
    tail = values[:-1]
    pivot = max(tail)
    return pivot + log(fsum(exp(v - pivot) for v in tail))


def subtract(a, b):
    return [x - y for x, y in zip(a, b, strict=True)]


def projected(target, observed, log_initial=None):
    if log_initial is not None:
        # Remove one common scale for stable evaluation of the coefficient.
        pivot = min(log_initial)
        scale = [exp((pivot - log_mass) / 2) for log_mass in log_initial]
        target = [x * weight for x, weight in zip(target, scale, strict=True)]
        observed = [x * weight for x, weight in zip(observed, scale, strict=True)]
    norm = hypot(*target)
    if norm == 0:
        return None
    unit = [x / norm for x in target]
    amplitude = fsum(x * y for x, y in zip(unit, observed, strict=True))
    coefficient = amplitude / norm
    deviation = hypot(*(x - amplitude * y for x, y in zip(observed, unit, strict=True)))
    result = {"coefficient": coefficient, "off_direction_per_target_norm": deviation / norm}
    if log_initial is None:
        return {**result, "amplitude": amplitude, "off_direction_norm": deviation}
    unscale = exp(-pivot / 2) if pivot > -1400 else None
    for key, value in (("amplitude", amplitude), ("off_direction_norm", deviation)):
        absolute = value * unscale if unscale is not None else None
        result[key] = absolute if absolute is None or isfinite(absolute) else None
    return result


def first_passage(scores, log_q, epsilon):
    boundary = log(4) + log_q
    points = [(step, log_tail(normalized(logits))) for step, logits in sorted(scores.items())]
    return {
        "through": points[-1][0] if points else None,
        "possible": next((step for step, mass in points if mass - epsilon <= boundary), None),
        "certain": next((step for step, mass in points if mass + epsilon <= boundary), None),
    }


def categorical_first_passage(initial, target, maximum=32):
    boundary = log(4) + log_tail(target)
    logits = list(initial)
    for step in range(maximum + 1):
        probability = normalized(logits)
        if log_tail(probability) <= boundary:
            return step
        low_delta = [exp(q) - exp(p) for q, p in zip(target[:-1], probability[:-1], strict=True)]
        logits = [value + update for value, update in zip(logits, [*low_delta, -fsum(low_delta)], strict=True)]
    return None


def compare(target, histories, epsilon_u, epsilon_s):
    row = target["row"]
    arms = ("W", "E")
    goals = [target["targets"][arm] for arm in arms]
    log_q = [log_tail(q) for q in goals]
    if abs(log_q[0] - log_q[1]) > 1e-10:
        raise ValueError(f"Unequal target tail masses on row {row}")
    conditional = [list(map(exp, normalized(q[:-1]))) for q in goals]
    target_shape = subtract(*conditional)
    initial = target["initial_logits"]
    results = {
        "row": row,
        "N": target["pool_size"],
        "window_status": target["window_geometry"]["status"],
        "log_S0": log_tail(normalized(initial)),
        "log_Q": log_q[0],
        "conditional_target_TV": fsum(abs(x) for x in target_shape) / 2,
        "conditional_target_distance": hypot(*target_shape),
        "reference_first_passage_h1": dict(zip(arms, [categorical_first_passage(initial, q) for q in goals])),
        "neural_first_passage": {arm: first_passage(histories[arm], log_q[i], epsilon_s)
                                  for i, arm in enumerate(arms)},
    }
    if any(16 not in histories[arm] for arm in arms):
        return {**results, "step16": None}
    actual = [normalized(histories[arm][16]) for arm in arms]
    log_s = list(map(log_tail, actual))
    delta = subtract(*[list(map(exp, values)) for values in actual])
    observed_shape = subtract(*[list(map(exp, normalized(values[:-1]))) for values in actual])
    full_target_delta = [exp(log_q[0]) * x for x in target_shape] + [0.0]
    results["step16"] = {
        "log_S": dict(zip(arms, log_s)),
        "attained_tail_match": abs(log_s[0] - log_s[1]) + 2 * epsilon_s <= log(1.10),
        "conditional_euclidean": projected(target_shape, observed_shape),
        "conditional_initial_inverse_probability": projected(target_shape, observed_shape, normalized(initial[:-1])),
        "full_euclidean": projected(full_target_delta, delta),
        "full_initial_inverse_probability": projected(full_target_delta, delta, normalized(initial)),
        "conditional_target_resolved": hypot(*target_shape) >= max(1e-3, 20 * epsilon_u),
    }
    return results


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    targets = read_rows(args.run / "target-bank.jsonl")
    traces = read_rows(args.run / "traces.jsonl")
    index = read_rows(args.run / "run-index.jsonl")
    calibration = args.run / "calibration.json"
    precision = json.loads(calibration.read_bytes()) if calibration.exists() else {}
    if len(targets) not in (0, 6) or len({t["row"] for t in targets}) != len(targets):
        raise ValueError("The target log is incomplete or repeats a D1 bank")
    histories = {t["row"]: {"W": {}, "E": {}} for t in targets}
    for record in traces:
        history = histories[record["row"]][record["arm"]]
        step, logits = record["step"], record["sequence_log_likelihoods"]
        if step in history or not 0 <= step <= 32 or len(logits) != 5 or not all(map(isfinite, logits)):
            raise ValueError("Invalid or repeated raw step")
        if not isclose(log_tail(normalized(logits)), record["log_s"], abs_tol=1e-11, rel_tol=0):
            raise ValueError("Raw score and reported log-mass differ")
        history[step] = logits
    charges = [entry for entry in index if entry["event"] == "reservation"]
    main = sum(x["units"] for x in charges if x["operation"] == "main_update")
    diagnostic = sum(x["units"] for x in charges if x["operation"] != "main_update")
    tokens = sum(x["forward_tokens"] + 2 * x["backward_tokens"] for x in charges)
    if main > 64 or diagnostic > 24 or tokens > 1_700_000:
        raise ValueError("Registered pilot budget exceeded")
    rows = [compare(t, histories[t["row"]], precision.get("epsilon_u", 1e-7),
                    precision.get("epsilon_logS", 1e-6)) for t in targets]
    result = {
        "D1_preallocated": 6,
        "targets_read": len(rows),
        "window_status_counts": dict(Counter(x["window_status"] for x in rows)),
        "step16_pair_count": sum(x["step16"] is not None for x in rows),
        "main_updates": main,
        "diagnostic_charges": diagnostic,
        "forward_equivalent_tokens": tokens,
        "raw_sha256": {file.name: sha256(file.read_bytes()).hexdigest()
                       for file in (args.run / name for name in ("target-bank.jsonl", "traces.jsonl", "run-index.jsonl",
                                                                 "calibration.json", "block-metrics.json"))
                       if file.exists()},
        "rows": rows,
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
