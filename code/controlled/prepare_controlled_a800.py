"""Verify and relocate the registered controlled fits without loading model weights."""

from argparse import ArgumentParser
from hashlib import file_digest, sha256
import json
from math import fsum, isfinite, sqrt
from pathlib import Path
import sys
import unicodedata


ROOT = Path(__file__).resolve().parent
RECIPES = {
    "sgd-r32-h4":"lora-sgd-r32-alignment-v1-resume1",
    "adamw-r8":"lora-adamw-r8-alignment-v1",
    "adamw-r32":"lora-adamw-r32-alignment-v1",
    "mistral-development":"mistral-controlled-development",
    "mistral-holdout":"mistral-controlled-development",
}
BLOCKS = ("H1","H2","H3","H4")
ARMS = ("W","E")


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream,"sha256").hexdigest()


def jsonl(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def check(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Registered input changed: {path}")


def verify_bundle(root):
    records = read(root/"manifest.json")
    for name, proof in records.items():
        path = (root/name).resolve(strict=True)
        if not path.is_relative_to(root) or path.stat().st_size != proof["bytes"]:
            raise ValueError(f"Unexpected bundle member: {name}")
        check(path,proof["sha256"])
    return len(records)


def rms_difference(one,zero):
    squares = []
    for new,old in zip(one,zero,strict=True):
        delta = [a-b for a,b in zip(new,old,strict=True)]
        mean = fsum(delta)/len(delta)
        squares.extend((x-mean)**2 for x in delta)
    return sqrt(fsum(squares)/len(squares))


def reference_rms(path, proof, rows, initial, eta):
    traces = path/"traces.jsonl"
    timing = path/"timing.jsonl"
    check(traces,proof["traces_sha256"])
    check(timing,proof["timing_sha256"])
    raw, steps = jsonl(traces),jsonl(timing)
    output = {}
    for arm in ARMS:
        start = [r for r in raw if r["arm"]==arm and r["step"]==0]
        end = [r for r in raw if r["arm"]==arm and r["step"]==1]
        (event,) = [r for r in steps if r["operation"]=="main_update" and r["arm"]==arm and r["step"]==1]
        if ([r["row"] for r in start] != rows or [r["row"] for r in end] != rows
                or [r["raw_sequence_log_likelihoods"] for r in start] != initial or event["eta"]!=eta):
            raise ValueError("Reference trajectory origin or step size changed")
        value = rms_difference([r["raw_sequence_log_likelihoods"] for r in end],initial)
        if not value>0 or abs(value-event["rms_centered_logit_step"])>1e-10:
            raise ValueError("Archived first-step displacement cannot be recomputed")
        output[arm] = value
    return output


def verify_inputs(root):
    members = verify_bundle(root)
    frozen = root/"fixed"
    legacy = root/"legacy/d2"
    origin = read(legacy/"d2-config.json")
    recipe = read(root/"recipes"/(RECIPES["adamw-r8"]+".json"))
    check(legacy/"d2-config.json",recipe["d2_config_sha256"])
    for name, checksum in origin["source_hashes"].items():
        check(legacy/name,checksum)
    check(root/"legacy/capacity/diagnose_lora.py",recipe["capacity_diagnostic_sha256"])
    check(frozen/"split.json",origin["split_sha256"])
    sys.path.insert(0,str(legacy))
    from bank import read_joined

    joined = read_joined(frozen/"library.jsonl",frozen/"labels.jsonl")
    selection = {x["id"]:x["banks"] for x in read(frozen/"split.json")["blocks"]}
    dev = read(root/"recipes"/(RECIPES["mistral-development"]+".json"))
    check(frozen/"development-targets.jsonl",dev["blocks"]["D2"]["sha256"])
    records={"D2":jsonl(frozen/"development-targets.jsonl")}
    reconstructions = {}
    aws = root/"references/adamw"
    check(aws/"summary.json",recipe["adamw_summary_sha256"])
    check(aws/"verified-matrix-completion.json",recipe["adamw_matrix_completion_sha256"])
    completion=read(aws/"verified-matrix-completion.json")
    if completion["status"]!="raw_matrix_complete" or completion["updates"]!=320:
        raise ValueError("The recorded AdamW reference has incomplete trajectories")
    for block in BLOCKS:
        pinned=recipe["first_step_evidence"][block]
        sgd=root/"references/sgd"/block
        adam=aws/block
        check(sgd/"target-bank.jsonl",pinned["original_bank_sha256"])
        check(adam/"target-bank.jsonl",pinned["adamw_targets_sha256"])
        check(adam/"calibration.json",pinned["adamw_calibration_sha256"])
        targets=jsonl(sgd/"target-bank.jsonl")
        for s,a in zip(targets,jsonl(adam/"target-bank.jsonl"),strict=True):
            if (any(s[key]!=a[key] for key in ("row","response_ids","raw_z0","a0","fixed_offsets_log_pstar_minus_z0"))
                    or any(s["targets"][arm]!=a["targets"][arm] for arm in (*ARMS,"pstar"))):
                raise ValueError(f"Optimizer targets or start point differ in {block}")
        rows = [row["row"] for row in targets]
        if rows!=pinned["block_spec"]["rows"]:
            raise ValueError(f"Changed registered block {block}")
        records[block]=targets
        initial=[x["raw_z0"] for x in targets]
        reconstructions[block]={
            "full_sgd":reference_rms(sgd,pinned["full_sgd"],rows,initial,1e-5),
            "full_adamw":reference_rms(adam,pinned["full_adamw"],rows,initial,read(adam/"calibration.json")["eta"]),
        }
        for rank in (8,32):
            key=f"sgd_r{rank}"
            reconstructions[block][key]=reference_rms(root/f"references/sgd-r{rank}"/block,
                                                      pinned[key],rows,initial,1e-5)

    for label, targets in records.items():
        for target, bank in zip(targets,selection[label],strict=True):
            source,ratings = joined[bank["row"]]
            expected = [record["normalized_sha256"] for record in bank["responses"]]
            if (target["row"]!=bank["row"] or target["response_ids"]!=expected
                    or not all(key in ratings for key in expected)):
                raise ValueError(f"Target library no longer identifies the exact replies in {label}")
            by_id={reply["normalized_sha256"]:reply["response"] for reply in source["responses"]}
            for key in expected:
                normalized = " ".join(unicodedata.normalize("NFKC",by_id[key]).split())
                if sha256(normalized.encode("utf-8")).hexdigest()!=key:
                    raise ValueError("A pinned complete response has changed")
    held = read(frozen/"mistral-holdouts.json")["preregistered_split"]
    if list(held) != ["H1", "H2"]:
        raise ValueError("The registered cross-family split changed")
    for block,spec in held.items():
        path = aws/block/"target-bank.jsonl"
        check(path,spec["sha256"])
        if spec["rows"] != [row["row"] for row in records[block]]:
            raise ValueError("The registered Mistral question order changed")
    return {"status":"verified_frozen_controlled_inputs","members":members,"library_questions":len(joined),
            "library_responses":sum(len(item["responses"]) for item,_ in joined.values()),
            "development_questions":len(records["D2"]),"heldout_questions":sum(len(records[k]) for k in BLOCKS),
            "reference_step_rms":reconstructions,"scope":"Recorded inputs and CPU arithmetic. GPU origins still require replay."}


def development_rates(directory, cfg, model):
    report=read(directory/"summary.json")
    lock=read(directory/"input-lock.json")
    path=directory/"development-rates.json"
    rates=read(path)
    entries={(item["block"],item["optimizer"]) for item in report["results"] if item["status"]=="complete"}
    if (lock["run_id"]!=cfg["run_id"] or lock["model"]!=cfg["model_files"] or Path(lock["checkpoint"]).resolve()!=model
            or lock["dtype"]!="bf16" or lock["optimizer_dtype"]!="fp32"
            or report["status"]!="completed" or len(report["results"])!=2
            or entries!={("D2","adamw"),("D2","sgd")} or set(rates)!={"sgd","adamw"}
            or any(not value or not isfinite(value["eta"]) or value["eta"]<=0 or set(value["initial_rms_ratios"])!=set(ARMS)
                   or any(not .85<=ratio<=1.15 for ratio in value["initial_rms_ratios"].values())
                   for value in rates.values())
            or any(any(item[key]!=value for key,value in rates[item["optimizer"]].items()) for item in report["results"])):
        raise ValueError("Both completed and aligned Mistral development fits are required for the held-out recipe")
    return path


def prepare(root, job, model, data_root, output, development=None, wall_seconds=None, same_device=False):
    verify_bundle(root)
    recipe=root/"recipes"/(RECIPES[job]+".json")
    cfg=read(recipe)
    asset=root/"fixed"
    guard=root/"linux_gpu"
    if (not model.is_dir() or not data_root.is_dir() or not output.is_relative_to(data_root)
            or output==data_root or output.exists()):
        raise ValueError("Provide a model directory and a fresh output under the registered data root")
    if same_device and (job.startswith("mistral") or wall_seconds is None):
        raise ValueError("The Qwen same-device rerun requires a budget including both the reference and adapter fits")
    cfg.update(data_root=str(data_root),output=str(output),d2_source=str(root/"legacy/d2"),
               bound_inputs={"bank":str(asset/"library.jsonl"),"labels":str(asset/"labels.jsonl"),
                             "split_manifest":str(asset/"split.json")},
               gpu_lock_source=str(guard),gpu_lock_sha256=digest(guard/"launch.py"),
               registered_recipe_sha256=digest(recipe),run_id=cfg["run_id"]+"-linux")
    if job.startswith("mistral"):
        cfg["model"] = str(model)
        cfg["blocks"]["D2"]["bank"]=str(asset/"development-targets.jsonl")
        if job=="mistral-holdout":
            if development is None or wall_seconds is None:
                raise ValueError("Specify the completed development output and the holdout time budget")
            rates=development_rates(development,cfg,model)
            cfg.update(mode="holdout",run_id=cfg["run_id"].replace("d2-v1","holdout-v1"),
                       development_rates=str(rates),development_rates_sha256=digest(rates))
            cfg["blocks"]=read(asset/"mistral-holdouts.json")["preregistered_split"]
            for block,spec in cfg["blocks"].items():
                spec["bank"]=str(root/f"references/adamw/{block}/target-bank.jsonl")
        entry="fit_cross_family.py"
        launch_args=["--execute"]
    else:
        aws=root/"references/adamw"
        cfg.update(checkpoint=str(model),capacity_source=str(root/"legacy/capacity"),
                   adamw_full_directory=str(aws),adamw_matrix_completion_path=str(aws/"verified-matrix-completion.json"))
        if same_device:
            cfg.update(same_device_full_reference=True,run_id=cfg["run_id"]+"-same-device")
        for block,obj in cfg["first_step_evidence"].items():
            obj["original_bank"]=str(root/f"references/sgd/{block}/target-bank.jsonl")
            for name,folder in (("full_sgd","sgd"),("sgd_r8","sgd-r8"),("sgd_r32","sgd-r32")):
                obj[name]["path"]=str(root/f"references/{folder}/{block}")
        entry="run_lora_alignment.py"
        launch_args=["--execute-matrix"]
    if wall_seconds is not None:
        if wall_seconds<=0:
            raise ValueError("Specify a positive measured time budget")
        cfg["wall_seconds"]=wall_seconds
    return cfg,entry,launch_args


def main():
    cli=ArgumentParser(description=__doc__)
    modes=cli.add_subparsers(dest="action",required=True)
    modes.add_parser("verify")
    plan=modes.add_parser("prepare")
    plan.add_argument("job",choices=RECIPES)
    for key in ("model","data_root","output","config"):
        plan.add_argument(key,type=Path)
    plan.add_argument("--development",type=Path)
    plan.add_argument("--wall-seconds",type=int)
    plan.add_argument("--same-device-reference",action="store_true")
    args=cli.parse_args()
    if args.action=="verify":
        print(json.dumps(verify_inputs(ROOT),indent=2))
        return
    cfg,entry,launch_args=prepare(ROOT,args.job,args.model.resolve(strict=True),args.data_root.resolve(strict=True),
                                  args.output.resolve(),args.development,args.wall_seconds,args.same_device_reference)
    with args.config.open("x",encoding="utf-8") as stream:
        json.dump(cfg,stream,indent=2)
        stream.write("\n")
    command=[sys.executable,str(ROOT/"experiments"/entry),str(args.config.resolve())]
    report={"inputs_check":command,"run":command+launch_args}
    if entry=="run_lora_alignment.py":
        report["forward_origin_check"]=command+["--verify-origin"]
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
