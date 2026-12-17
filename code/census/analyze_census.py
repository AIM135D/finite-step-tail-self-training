"""Evaluate window feasibility and equal-tail identifiability on paired banks."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from math import isfinite, log
from pathlib import Path
from statistics import median
import sys

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bcdf"))
from exact_windows import matched_tilt, normalized, uniform_window

POOL_SIZES = (4, 8, 16, 32)
MARGINS = (0., .05, .10, .20, .40, .70, 1.)
VARIANTS = ("sequence_sum", "mean_per_token", "global_temperature", "process_reward")
RESPONSE_MIN_TV = .10
FULL_MIN_TV = .005
MAX_RETENTION = .225
CATEGORICAL_STEPS = 16
CATEGORICAL_RATE = 1.0


def decode_scores(path):
    result = {}
    for line in path.read_bytes().splitlines():
        row = json.loads(line)
        key = (row["qid"], row["response_id"])
        if key in result:
            raise ValueError(f"Duplicate score key {key}")
        result[key] = row
    return result


def score_array(scores, row, key):
    values = []
    for response in row["responses"]:
        item = scores.get((row["qid"], response["response_id"]))
        if item is None or item["status"] != "scored":
            return None
        value = item[key]
        if not isfinite(value):
            raise ValueError(f"Nonfinite value in {item['qid']}")
        values.append(value)
    return np.asarray(values, dtype=np.float64)


def fit_temperature(rows, scores):
    raw_range, per_token_range = [], []
    for row in rows:
        values = score_array(scores, row, "log_probability")
        counts = score_array(scores, row, "response_tokens")
        if values is None or counts is None or np.any(counts <= 0):
            raise ValueError("All temperature-fit banks need complete scores")
        raw_range.append(float(np.ptp(values)))
        per_token_range.append(float(np.ptp(values / counts)))
    low, high = median(per_token_range), median(raw_range)
    if low <= 0 or high <= 0:
        raise ValueError("Temperature slope is unidentified on the frozen development set")
    return high / low


def window_representatives(scores):
    gaps = np.abs(scores[:, None] - scores[None, :]).ravel()
    edges = np.unique(np.r_[0., gaps, 1.])
    return np.r_[0., (edges[:-1] + edges[1:]) / 2, 1.]


def aperture(propensity_logits, reward, n, exhaustive=False):
    score_lo, score_hi = reward.min(), reward.max()
    at_top = np.where(reward == score_hi)[0]
    if len(at_top) != 1:
        return {"status": "no_unique_reward_head", "interval": False, "certificate": None, "visible": False}
    head = int(at_top[0])
    tail = np.arange(len(reward)) != head
    centered = (reward - score_lo) / (score_hi - score_lo)
    p = normalized(propensity_logits)
    log_s = np.logaddexp.reduce(p[tail])
    log_lo = -log(4) - np.logaddexp(-log_s, log((CATEGORICAL_STEPS - 1) * CATEGORICAL_RATE / 2) + p[head])
    log_hi = log_s + log(MAX_RETENTION)
    result = {"status": "measured", "log_initial_tail": float(log_s), "head": head,
              "interval": bool(log_lo <= log_hi), "certificate": None, "visible": False}
    if log_lo > log_hi:
        return result
    used_margins = window_representatives(centered) if exhaustive else MARGINS
    for margin in used_margins:
        q = uniform_window(p, centered, n, margin)
        log_q = np.logaddexp.reduce(q[tail])
        if not log_lo <= log_q <= log_hi:
            continue
        result["certificate"] = {"margin": float(margin), "Q": float(np.exp(log_q)), "conditional_TV": None,
                                 "complete_TV": None, "matched_tilt_status": None}
        control = matched_tilt(p, centered, head, q)
        result["certificate"]["matched_tilt_status"] = control["status"]
        if control["status"] != "matched":
            break
        baseline = control["log_target"]
        distance = np.abs(np.exp(normalized(q[tail])) - np.exp(normalized(baseline[tail]))).sum() / 2
        total = np.exp(log_q) * distance
        result["certificate"].update(conditional_TV=float(distance), complete_TV=float(total))
        result["visible"] = bool(distance >= RESPONSE_MIN_TV and total >= FULL_MIN_TV)
        break
    return result


def row_metrics(row, scores, prm, temperature, exhaustive=False):
    p = score_array(scores, row, "log_probability")
    n = score_array(scores, row, "response_tokens")
    r = score_array(prm, row, "prm_min_step_probability")
    opts = {}
    if p is not None and n is not None:
        if np.any(n <= 0) or (r is not None and np.any((r < 0) | (r > 1))):
            raise ValueError("Invalid tokenizer or reward counts")
        opts.update(sequence_sum=(p, p), mean_per_token=(p / n, p / n),
                    global_temperature=(p / temperature, p))
        if r is not None:
            opts["process_reward"] = (p / temperature, r)
    correct = np.asarray([reply["verdict"] == "correct" for reply in row["responses"]])
    ranking = {}
    for method, (_, reward) in opts.items():
        differences = reward[correct, None] - reward[~correct]
        maxima = reward == reward.max()
        ranking[method] = {
            "within_question_AUC": float(((differences > 0) + .5 * (differences == 0)).mean()),
            "best_reward_correct_fraction": float(correct[maxima].mean()),
        }
    return {
        "qid": row["qid"], "benchmark": row["benchmark"], "variant_outcomes": {
            method: {str(size): aperture(*pair, size, exhaustive) for size in POOL_SIZES}
            for method, pair in opts.items()
        },
        "reward_ranking": ranking,
    }


def aggregate(rows):
    fields = defaultdict(list)
    for row in rows:
        fields[row["benchmark"]].append(row)
    report = {}
    for dataset, group in fields.items():
        records = {}
        for variant in VARIANTS:
            for n in POOL_SIZES:
                results = [row["variant_outcomes"][variant][str(n)] for row in group if variant in row["variant_outcomes"]]
                tv = sorted(r["certificate"]["conditional_TV"] for r in results
                            if r["certificate"] is not None and r["certificate"]["conditional_TV"] is not None)
                certificates = sum(r["certificate"] is not None for r in results)
                count = len(group)
                feasible = sum(r["interval"] for r in results)
                visible = sum(r["visible"] for r in results)
                records[f"{variant}:{n}"] = {
                    "assigned": count, "scored": len(results),
                    "unique_reward_head": sum(r["status"] == "measured" for r in results),
                    "feasible_interval": feasible, "feasible_interval_rate": feasible / count,
                    "certified_window": certificates, "certified_window_rate": certificates / count,
                    "identifiable": visible, "identifiable_rate": visible / count,
                    "conditional_TV_ecdf_values": tv, "ecdf_count": len(tv),
                }
        report[dataset] = records
    return report


def ranking_readouts(rows):
    values = defaultdict(list)
    for row in rows:
        for name, metric in row["reward_ranking"].items():
            values[(row["benchmark"], name)].append(metric)
    return {f"{dataset}:{name}": {
        key: float(np.mean([item[key] for item in samples])) for key in samples[0]
    } | {"questions": len(samples)} for (dataset, name), samples in values.items()}


def read_rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line]


def main(args):
    cfg = json.loads(args.config.read_bytes())
    bank = read_rows(Path(cfg["banks"]))
    dev = read_rows(Path(cfg["development_banks"]))
    if not bank or not dev or {r["question_sha256"] for r in bank} & {r["question_sha256"] for r in dev}:
        raise ValueError("Calibration must use a separate development bank")
    prm = decode_scores(Path(cfg["prm_scores"]))
    results = {}
    for model, paths in cfg["policy_scores"].items():
        dev_scores = decode_scores(Path(paths["development_scores"]))
        temperature = fit_temperature(dev, dev_scores)
        scores = decode_scores(Path(paths["locked_scores"]))
        result = [row_metrics(row, scores, prm, temperature, exhaustive=args.exhaustive_windows) for row in bank]
        results[model] = {"temperature": temperature, "data": result, "summary": aggregate(result),
                          "reward_ranking": ranking_readouts(result)}
    report = {"scope": "Unshifted model response logits normalized in a shared five-reply library",
              "source_sha256": sha256(args.config.read_bytes()).hexdigest(), "pool_sizes": POOL_SIZES,
              "margins": MARGINS if not args.exhaustive_windows else "all distinct realized relative-window regimes",
              "sensitivity_analysis_only": args.exhaustive_windows, "steps": CATEGORICAL_STEPS, "categorical_rate": CATEGORICAL_RATE,
              "model_results": results,
              "notes": "Use the first certified margin. The PRM track uses temperature-calibrated LLM propensity "
                       "and actual PRM reward. Unscored banks remain in the registered denominators."}
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("config", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--exhaustive-windows", action="store_true")
    main(cli.parse_args())
