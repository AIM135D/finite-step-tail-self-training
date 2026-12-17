"""Measure reward agreement and supervision contrasts in a completed on-policy pool."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bcdf.open_targets import empirical_pool_target
from open_train_objectives import target_for_arm
from paired_statistics import paired_ci
from score_open_round import pool_agreement


PARAMETERS = ("relative_window", "minimum_reward_span", "step_budget", "categorical_rate", "tail_retention",
              "categorical_fit_update", "label_budget", "miss_probability", "tail_temperature", "tpo_temperature")
ARMS = ("bond_forward_kl", "rest", "tpo_equal_tail", "bcdf")


def read(path):
    return json.loads(path.read_bytes())


def mean(values):
    return float(np.mean(values)) if len(values) else None


def profile(pool, settings):
    agreement = pool_agreement(pool)
    row = {"qid": pool["qid"], "eligible": pool["eligible_pool"], "correct": pool["number_correct"],
           "prm_top_correct": agreement["top_prm_verifier_agreement"],
           "prm_pairwise_correct": agreement["pairwise_prm_verifier_agreement"]}
    if not pool["eligible_pool"]:
        return row
    reward = [r["reward"] for r in pool["responses"]]
    correct = np.asarray([r["verifier_correct"] for r in pool["responses"]], dtype=np.float64)
    uncertain = np.asarray([r["verification_status"] in ("unparsed", "verifier_error") for r in pool["responses"]])
    target, _, tail = empirical_pool_target(reward, *(settings[key] for key in PARAMETERS))
    weights = {arm:target_for_arm(arm, reward, np.zeros(8), correct, settings).weights for arm in ARMS}
    if any(prob is None or not np.isclose(np.sum(prob), 1.) for prob in weights.values()):
        raise ValueError("The four selection arms require normalized targets on each complete pool")
    bcdf, tilt = weights["bcdf"], weights["tpo_equal_tail"]
    tv = float(np.abs(bcdf-tilt).sum()/2)
    q = float(bcdf[tail].sum())
    certified = target.status == "empirical_categorical_certificate"
    if certified and (not 0 < q < 1 or not np.isclose(q, tilt[tail].sum(), atol=1e-12, rtol=0)
                      or not np.allclose(bcdf[~tail], tilt[~tail], atol=1e-12, rtol=0)):
        raise ValueError("A certified pair must share total tail and head probabilities")
    contrasts = {}
    for arm, prob in weights.items():
        if arm == "bcdf":
            continue
        difference = bcdf - prob
        base = float(difference @ correct)
        unresolved = difference[uncertain]
        contrasts[arm] = [base + float(unresolved[unresolved < 0].sum()),
                          base + float(unresolved[unresolved > 0].sum())]
    row.update(mechanism=target.status, target_tv=tv, target_tail_mass=q, observed_tail_slots=int(tail.sum()),
               observed_correct_tail_slots=int(correct[tail].sum()), conditional_tail_tv=tv/q if certified else None,
               correct_target={k:float(prob @ correct) for k,prob in weights.items()},
               correctness_contrast_bounds=contrasts, unresolved_verifier_replies=int(uncertain.sum()),
               fgrpo_has_nonconstant_advantage=0 < pool["number_correct"] < 8)
    return row


def summarize(rows):
    eligible = [r for r in rows if r["eligible"]]
    active = [r for r in eligible if r["target_tv"] > 1e-12]
    certified = [r for r in eligible if r["mechanism"] == "empirical_categorical_certificate"]
    labels = {arm:[r["correct_target"][arm] for r in eligible] for arm in ARMS}
    sections = [r["qid"].split(":",1)[0] for r in eligible]
    deltas = {arm:paired_ci([labels[arm]], [labels["bcdf"]], sections, seed=20261206)
              for arm in ARMS if arm != "bcdf" and eligible}
    differences = [r["correct_target"]["bcdf"]-r["correct_target"]["tpo_equal_tail"] for r in eligible]
    bounds = {arm:[mean([r["correctness_contrast_bounds"][arm][edge] for r in eligible]) for edge in (0,1)]
              for arm in deltas}
    return {"assigned_prompts":len(rows), "drawn_replies":8*len(rows), "complete_scored_prompts":len(eligible),
            "verifier_correct_replies":sum(r["correct"] for r in rows),
            "certified_prompts":len(certified), "nonzero_selection_contrast_prompts":len(active),
            "nonzero_correct_supervision_contrast_prompts":sum(abs(delta)>1e-12 for delta in differences),
            "certified_with_correct_tail_prompts":sum(r["observed_correct_tail_slots"]>0 for r in certified),
            "mechanism_counts":Counter(r["mechanism"] for r in eligible),
            "fgrpo_mixed_outcome_prompts":sum(r["fgrpo_has_nonconstant_advantage"] for r in eligible),
            "prm_highest_score_correct":mean([r["prm_top_correct"] for r in eligible]),
            "prm_correct_incorrect_pair_order":mean([r["prm_pairwise_correct"] for r in eligible if r["prm_pairwise_correct"] is not None]),
            "full_target_tv_mean":mean([r["target_tv"] for r in eligible]),
            "target_tail_mass_mean_certified":mean([r["target_tail_mass"] for r in certified]),
            "conditional_tail_tv_mean_certified":mean([r["conditional_tail_tv"] for r in certified]),
            "correct_target_mass_mean_by_arm":{arm:mean(x) for arm,x in labels.items()},
            "bcdf_correct_target_mass_difference":deltas,
            "eligible_unresolved_verifier_replies":sum(r["unresolved_verifier_replies"] for r in eligible),
            "bcdf_correct_target_mass_difference_bounds_for_unresolved_labels":bounds}


def inspect(source, settings, expected):
    rows = [json.loads(line) for line in source.splitlines()]
    if len(rows) != len(expected) or len(set(expected)) != len(expected) or [r["qid"] for r in rows] != expected:
        raise ValueError("The scored response pools differ from the assigned training panel")
    if any(len(row["responses"]) != 8 for row in rows):
        raise ValueError("Every assigned question needs its eight observed responses")
    settings = {**settings, "propensity":"empirical_slots"}
    evidence = [profile(row,settings) for row in rows]
    return {"scope":"Selected supervision on observed candidate slots from a single initial policy and seed.",
            "scored_source_sha256":sha256(source).hexdigest(), "total":summarize(evidence),
            "by_domain":{d:summarize([r for r in evidence if r["qid"].startswith(f"train_{d}:")]) for d in ("gsm8k","math")},
            "questions":evidence}


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("score_config", type=Path)
    cli.add_argument("study_settings", type=Path)
    cli.add_argument("report", type=Path)
    args = cli.parse_args()
    cfg = read(args.score_config)
    pool = Path(cfg["output"])
    receipt = read(pool/"summary.json")
    source = (pool/"scored-training-pools.jsonl").read_bytes()
    locks = (sha256(args.study_settings.read_bytes()).hexdigest(), sha256(args.score_config.read_bytes()).hexdigest(),
             sha256(source).hexdigest(), sha256((pool/"prm-verifier-agreement.jsonl").read_bytes()).hexdigest())
    expected = (cfg["study_spec_sha256"], receipt["config_sha256"], receipt["scored_sha256"], receipt["prm_verifier_agreement_sha256"])
    if receipt["status"]!="completed" or locks!=expected:
        raise ValueError("The PRM scores and verifier agreement must match their original hashes")
    result=inspect(source,read(args.study_settings)["target_settings"],cfg["training_qids"])
    print(json.dumps(result["total"],allow_nan=False))
    with args.report.open("x",encoding="utf-8") as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write("\n")
