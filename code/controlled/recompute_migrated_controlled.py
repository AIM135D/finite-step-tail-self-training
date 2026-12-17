"""Recompute the migrated controlled runs from their pinned raw traces."""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys

from prepare_controlled_a800 import ROOT, RECIPES, digest, read, verify_bundle

sys.path.insert(0,str(ROOT/"analysis"))
sys.path.insert(0,str(ROOT/"experiments"))
from analyze_adamw_holdout import reconstruct, summarize_pairs
from controlled_local_reference import reanchor
from recompute_alignment import both, compare_one, interval, summary
from recompute_d1 import read_rows


W_E = ("W","E")
LOW = ("Wshape_low","hard_low")


def analyze_alignment(config,outcome):
    raw = ROOT/"references"
    same_device = config.get("same_device_full_reference",False)
    report = {}
    for optimizer in config["optimizers"]:
        for rank in config["ranks"]:
            records = []
            for block in config["blocks"]:
                cell = outcome/optimizer/f"r{rank}"/block
                aligned = cell/"aligned"
                if not (aligned/"summary.json").is_file():
                    continue
                full = raw/optimizer/block
                nominal = raw/f"sgd-r{rank}"/block if optimizer=="sgd" else cell/"nominal"
                if same_device:
                    full = outcome/"full-reference"/optimizer/block
                    nominal = cell/"nominal"
                    receipt = read(full/"summary.json")
                    if ((receipt["run_id"],receipt["optimizer"],receipt["block"],receipt["status"])
                            != (config["run_id"],optimizer,block,"completed")):
                        raise ValueError("The same-device reference belongs to another run or is incomplete")
                    for file,field in (("target-bank.jsonl","target_hash"),("timing.jsonl","timing_sha256"),
                                       ("traces.jsonl","traces_sha256")):
                        if receipt[field]!=digest(full/file):
                            raise ValueError("The same-device reference changed after fitting")
                    measured = read_rows(full/"target-bank.jsonl")
                    original = read_rows(raw/"sgd"/block/"target-bank.jsonl")
                    targets, drift = reanchor(original,[r["raw_z0"] for r in measured])
                    if measured!=targets or drift!=receipt["archive_origin_max_abs_nats"]:
                        raise ValueError("The local reference changed the frozen response identities or adjusted targets")
                recorded = read(aligned/"summary.json")
                if recorded["run_id"]!=config["run_id"] or recorded["block"]!=block:
                    raise ValueError("The adapter result belongs to a different run")
                cell_report = compare_one(aligned,nominal,full,optimizer,block,same_device=same_device)
                if cell_report["status"]=="completed":
                    timings = [e for e in read_rows(aligned/"timing.jsonl") if e["operation"]=="main_update"]
                    if len(timings)!=32:
                        raise ValueError("The adapter timing record is incomplete")
                    cell_report["main_update_seconds"] = sum(e["seconds_total"] for e in timings)
                    if same_device:
                        cell_report["archive_origin_max_abs_nats"] = drift
                        cell_report["full_reference_timing_sha256"] = receipt["timing_sha256"]
                records.append(cell_report)
            report[f"{optimizer}:r{rank}"] = {**summary(records),"assigned_this_run":6*len(config["blocks"])}
    return report


def pair_summary(blocks,key,assigned):
    groups = [b["rows"] for b in blocks]
    pairs = [r[key] for group in groups for r in group]
    matched = [x for x in pairs if x["equivalent"]]

    def estimate(rows):
        return summarize_pairs([r[key] for r in rows if r[key]["equivalent"]])["weighted_fisher"]

    return {"assigned":assigned,"observed_pairs":len(pairs),"all":summarize_pairs(pairs),
            "matched":summarize_pairs(matched),
            "matched_fisher_ci":interval(groups,estimate,20261206) if len(groups)>1 else None,
            "leave_one_block_out":{b["block"]:estimate([r for other in blocks if other is not b for r in other["rows"]])
                                   for b in blocks} if len(blocks)>1 else {}}


def analyze_mistral(config,outcome):
    arms = W_E if config["mode"]=="development" else (*W_E,*LOW)
    assigned = 6*len(config["blocks"])
    terminal = read(outcome/"summary.json")
    answered = {(row["optimizer"],row["block"]) for row in terminal["results"] if row["status"]=="complete"}
    report = {}
    for optimizer in ("sgd","adamw"):
        blocks = []
        for block, spec in config["blocks"].items():
            if (optimizer,block) not in answered:
                continue
            raw = outcome/optimizer/block
            archive = Path(spec["bank"])
            if digest(archive)!=spec["sha256"]:
                raise ValueError("The original fixed targets changed")
            for prior,actual in zip(read_rows(archive),read_rows(raw/"target-bank.jsonl"),strict=True):
                if (any(prior[k]!=actual[k] for k in ("row","response_ids","a0","targets")) or
                        actual["qwen_reference_raw_z0"]!=prior["raw_z0"]):
                    raise ValueError("Mistral target or response identities differ from the matched design")
            result = reconstruct(raw,arms)
            if result is None:
                raise ValueError("The completed Mistral block lacks its raw endpoint")
            blocks.append(result)
        rows = [r for b in blocks for r in b["rows"]]
        report[optimizer] = {"assignments":assigned,"observed":len(rows),
                             "high_pair":pair_summary(blocks,"high_pair",assigned),
                             "both_high_arms_first_pass":sum(both(r) for r in rows),
                             "first_passage":{arm:sum(r["first_passage"][arm]["certain"] is not None for r in rows)
                                              for arm in arms},"blocks":blocks}
        if config["mode"]=="holdout":
            report[optimizer]["low_pair"] = pair_summary(blocks,"low_pair",assigned)
            report[optimizer]["both_low_arms_first_pass"] = sum(
                all(r["first_passage"][arm]["certain"] is not None for arm in LOW) for r in rows)
    return report


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("config",type=Path)
    params=cli.parse_args()
    verify_bundle(ROOT)
    config=read(params.config)
    allowed={digest(ROOT/"recipes"/f"{recipe}.json") for recipe in RECIPES.values()}
    if config.get("registered_recipe_sha256") not in allowed:
        raise ValueError("Use an actual configuration prepared from a bundled recipe")
    outcome=Path(config["output"])
    lock=read(outcome/"input-lock.json")
    if lock.get("config",lock.get("config_sha256"))!=digest(params.config):
        raise ValueError("Run results and configuration do not match")
    cross="mode" in config
    if not cross:
        expected_comparison = "same_device" if config.get("same_device_full_reference") else "archived_exact_origin"
        if lock.get("comparison", "archived_exact_origin")!=expected_comparison:
            raise ValueError("The comparison provenance differs from the prepared run")
    results=analyze_mistral(config,outcome) if cross else analyze_alignment(config,outcome)
    print(json.dumps({"run_id":config["run_id"],"config_sha256":digest(params.config),
                      "hardware":lock["gpu"],"results":results},indent=2,allow_nan=False))


if __name__=="__main__":
    main()
