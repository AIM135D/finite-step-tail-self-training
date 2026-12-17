"""Compare nominal and aligned adapters with the paired full-parameter runs."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import fsum, hypot, sqrt
from pathlib import Path
from random import Random
from statistics import mean, median, quantiles
import sys

from analyze_adamw_holdout import ARMS as FULL_ADAMW_ARMS, reconstruct


STUDY = Path(__file__).resolve().parents[1]
PRIOR = STUDY.parent / "rsi_rebuild_20261205"
sys.path.append(str(PRIOR / "audit"))
from recompute_v04_d2 import ARMS, recompute
from recompute_v04_matched_h4 import step_vector
from recompute_d1 import read_rows


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def geometry(data):
    return {"equivalent": data["equal_attained_tail"], "fisher": data["conditional_fisher"],
            "euclidean": data["conditional_euclidean"]}


def full_adamw(folder, arms=FULL_ADAMW_ARMS):
    block = reconstruct(folder,arms)
    if block is None:
        raise ValueError("Full-parameter AdamW reference is incomplete")
    result = {}
    for row in block["rows"]:
        pair = row["high_pair"]
        result[row["row"]] = {"equivalent": pair["equivalent"], "fisher": pair["projection_fisher"],
                              "euclidean": pair["projection_euclidean"]}
    return result


def both(row):
    return all(row["first_passage"][arm]["certain"] is not None for arm in ARMS)


def ratio(record):
    coefficient = record["coefficient"]
    return record["off_direction_per_target_norm"] / abs(coefficient) if coefficient else None


def interval(groups, metric, seed):
    if not groups:
        return None
    rng = Random(seed)
    values = [metric([row for group in rng.choices(groups, k=len(groups)) for row in group]) for _ in range(5000)]
    good = [v for v in values if v is not None]
    limits = quantiles(good, n=1000, method="inclusive") if len(good) == 5000 else None
    return {"paired_reset_block_resamples": 5000, "defined": len(good), "seed": seed,
            "95_percent_interval": [limits[24], limits[974]] if limits else None}


def compare_one(aligned, nominal, full, optimizer, block, same_device=False):
    report = read(aligned / "summary.json")
    if report["status"] != "completed":
        return {"block": block, "status": report["status"], "actual_initial_rms_ratios": report["actual_initial_rms_ratios"]}
    paths = aligned, nominal, full
    targets = [read_rows(path / "target-bank.jsonl") for path in paths]
    numeric = lambda row: (row["row"], row["raw_z0"], row["a0"], *(row["targets"][arm] for arm in ARMS))
    if any(list(map(numeric, t)) != list(map(numeric, targets[0])) for t in targets[1:]):
        raise ValueError("The paired arms do not have identical starting scores or target vectors")
    raw = {row["row"]: row["raw_z0"] for row in targets[0]}
    vectors = [{arm: step_vector(read_rows(path / "traces.jsonl"), raw, arm, 1) for arm in ARMS} for path in paths]
    rms = [{arm: hypot(*record[arm]) / sqrt(len(record[arm])) for arm in ARMS} for record in vectors]
    scales = {arm: rms[0][arm] / rms[2][arm] for arm in ARMS}
    if any(abs(scales[arm] - report["actual_initial_rms_ratios"][arm]) > 1e-9 for arm in ARMS):
        raise ValueError("Raw first-step ratios disagree with the worker-summary ratios")
    traces = [recompute(path) for path in paths[:2]]
    if any(record["main_updates"] != 32 for record in traces):
        raise ValueError("An aligned or nominal block did not complete both 16-update arms")
    if optimizer == "sgd":
        matched = {r["row"]: geometry(r["step_16"]) for r in recompute(full)["rows"]}
    else:
        matched = full_adamw(full,ARMS if same_device else FULL_ADAMW_ARMS)
    rows = []
    for a, n in zip(*(part["rows"] for part in traces), strict=True):
        key = a["row"]
        if key != n["row"] or key not in matched:
            raise ValueError("Paired row identities are inconsistent")
        rows.append({"row": key, "aligned": geometry(a["step_16"]), "nominal": geometry(n["step_16"]),
                     "full": matched[key], "first_pass_both": {"aligned": both(a), "nominal": both(n)}})
    return {"block": block, "status": "completed", "elapsed_seconds_including_alignment": report["elapsed_seconds"],
            "peak_reserved_gib": report["memory"]["peak_reserved_gib"], "actual_initial_rms_ratios": scales,
            "initial_rms": dict(zip(("aligned", "nominal", "full"), rms)), "rows": rows,
            "raw_sha256": {kind: part["raw_sha256"] for kind, part in zip(("aligned", "nominal"), traces)}}


def average(rows, kind):
    values = [row[kind]["fisher"]["coefficient"] for row in rows]
    # The same intended direction and starting shape are verified on every bank.
    return mean(values) if values else None


def matched(rows):
    return [r for r in rows if r["aligned"]["equivalent"] and r["full"]["equivalent"]]


def summary(blocks):
    groups = [b["rows"] for b in blocks if b["status"] == "completed"]
    rows = [row for group in groups for row in group]
    if not rows:
        return {"status": "no_completed_pair", "assigned": 24, "blocks": blocks}
    if len(set(row["row"] for row in rows)) != len(rows):
        raise ValueError("Repeated responses across independently reset blocks")
    common = matched(rows)
    coefficients, relative_residual = {}, {}
    for kind in ("aligned", "full"):
        coefficients[kind] = average(common, kind)
        relative = [ratio(row[kind]["fisher"]) for row in common]
        relative = [r for r in relative if r is not None]
        relative_residual[kind] = median(relative) if relative else None

    def delta(hit_rows):
        return mean(int(r["first_pass_both"]["aligned"]) - int(r["first_pass_both"]["nominal"]) for r in hit_rows)

    def transfer_delta(scopes):
        same = matched(scopes)
        return average(same, "aligned") - average(same, "full") if same else None

    score = coefficients["aligned"] / coefficients["full"] if coefficients["full"] else None
    return {"status": "complete" if len(groups) == 4 else "partial", "assigned": 24, "observed_pairs": len(rows),
            "ratios_in_acceptance_interval": all(.85 <= v <= 1.15 for b in blocks if b["status"] == "completed"
                                                 for v in b["actual_initial_rms_ratios"].values()),
            "first_pass_both": {k: sum(r["first_pass_both"][k] for r in rows) for k in ("aligned", "nominal")},
            "equivalence_count": {k: sum(r[k]["equivalent"] for r in rows) for k in ("aligned", "nominal", "full")},
            "both_full_and_aligned_equivalent": len(common), "matched_weighted_fisher": coefficients,
            "matched_transfer_ratio": score, "matched_median_relative_fisher_residual": relative_residual,
            "matched_weighted_fisher_diff_ci": interval(groups, transfer_delta, 20261206) if len(groups) == 4 else None,
            "first_pass_rate_diff": delta(rows), "first_pass_rate_diff_ci": interval(groups, delta, 20261205) if len(groups) == 4 else None,
            "seconds_including_alignment": fsum(b["elapsed_seconds_including_alignment"] for b in blocks if b["status"] == "completed"),
            "peak_reserved_gib": max(b["peak_reserved_gib"] for b in blocks if b["status"] == "completed"), "blocks": blocks}


def run(config, dest):
    results = {}
    raw = dest / "artifacts"
    proof = read(dest / "artifact-readback.json")
    if any(digest(Path(row["local"])) != row["sha256"] for row in proof["files"]):
        raise ValueError("Verified LoRA readback was changed")
    if config["output"].replace("\\", "/") != proof["remote"]:
        raise ValueError("Run identity does not agree with the readback")
    for opt in config["optimizers"]:
        for rank in config["ranks"]:
            blocks = []
            for block in config["blocks"]:
                aligned = raw / opt / f"r{rank}" / block / "aligned"
                if not (aligned / "summary.json").exists():
                    continue
                if opt == "sgd":
                    full = PRIOR / "evidence/v04_holdout_engineering/holdout-run/artifacts" / block
                    nominal = PRIOR / "evidence/v04_capacity_engineering/holdout-run/artifacts" / f"all_r{rank}" / block
                else:
                    full = STUDY / "formal/adamw_heldout/artifacts" / block
                    nominal = aligned.parent / "nominal"
                blocks.append(compare_one(aligned, nominal, full, opt, block))
            results[f"{opt}:r{rank}"] = summary(blocks)
    return results


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("config", type=Path)
    cli.add_argument("directory", type=Path)
    args = cli.parse_args()
    data = run(read(args.config), args.directory)
    name = max((x.get("observed_pairs", 0) for x in data.values()), default=0)
    target = args.directory / f"recomputed-through-{name:02d}.json"
    target.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps({k: {a: b for a,b in item.items() if a != "blocks"} for k,item in data.items()}, allow_nan=False))
