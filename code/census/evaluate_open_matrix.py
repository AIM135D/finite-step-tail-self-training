"""Recompute the prescribed full-test Pass@k comparisons from complete fixed-seed runs."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from build_census_bank import BENCHMARKS, bench_file
from open_rollouts import fixed_seed
from paired_statistics import pass_at_k, paired_ci


PROPOSED = "bcdf"
BASELINES = ("bond_forward_kl", "rest", "tpo_equal_tail", "fgrpo")
CHECKPOINTS = (0, 1, 2, 3, 4, 5)
K_VALUES = (1, 8, 16)


def path_in(root, local):
    relative = Path(local)
    if relative.is_absolute():
        raise ValueError("A matrix artifact must have a relative path")
    selected = (root/relative).resolve()
    if not selected.is_relative_to(root):
        raise ValueError("Output manifest has a path outside the evaluated study")
    return selected


def verify(path, expected):
    data = path.read_bytes()
    if sha256(data).hexdigest()!=expected:
        raise ValueError(f"The declared bytes changed at {path.name}")
    return data


def read_evidence(root, item, key):
    return json.loads(verify(path_in(root, item[key]), item[f"{key}_sha256"]))


def verify_lineage(root, item, graded, identity, questions, sampling, draws, tracking_sha256):
    model, seed, method, checkpoint, benchmark = identity
    generation = read_evidence(root, item, "generation_config")
    lock = read_evidence(root, item, "generation_lock")
    completed = read_evidence(root, item, "generation_receipt")
    grading = read_evidence(root, item, "grading_config")
    count = len(questions)
    expected = (model, seed, method, checkpoint, benchmark, draws)
    keys = ("model_id", "seed", "method", "round", "split", "responses")
    if tuple(generation[key] for key in keys) != expected:
        raise ValueError("The generation configuration belongs to a different policy or evaluation batch")
    if (any(generation[key] != sampling[key] for key in ("temperature", "top_p"))
            or lock["config_sha256"] != item["generation_config_sha256"]
            or int(lock["responses"]) != draws):
        raise ValueError("Generation used a different registered sampler configuration")
    if ((checkpoint > 0) != bool(generation.get("adapter"))
            or (checkpoint > 0 and not generation.get("adapter_files"))):
        raise ValueError("The checkpoint lacks the declared actual adapter identities")
    if (completed["status"] != "completed" or completed["covered"] != count
            or completed["registered"] != count or completed["rollouts_per_question"] != draws
            or grading["rollouts_sha256"] != completed["rollouts_sha256"]
            or grading["split"] != benchmark or graded["grading_config_sha256"] != item["grading_config_sha256"]):
        raise ValueError("Generation and grading receipts describe different rollouts or coverage")
    for cfg in (generation, grading):
        if tracking_sha256 is None:
            if "benchmark_qids" in cfg or cfg.get("job", {}).get("panel") == "tracking":
                raise ValueError("A tracking job cannot stand in for a whole-benchmark endpoint")
        elif (cfg.get("job", {}).get("panel") != "tracking" or
                cfg.get("tracking_panel_sha256") != tracking_sha256 or
                cfg.get("benchmark_qids") != [row["qid"] for row in questions]):
            raise ValueError("Tracking generation and grading must bind the same frozen panel")


def load_verified_batch(root, item, questions, sampling, *, draws=16, tracking_sha256=None):
    identity = tuple(item[key] for key in ("model","seed","method","round","benchmark"))
    _, seed, _, checkpoint, benchmark = identity
    meta = read_evidence(root,item,"receipt")
    if meta["status"]!="completed" or meta["split"]!=benchmark or meta["questions"]!=len(questions):
        raise ValueError("Incomplete evaluation of a registered seed, round, or method")
    verify_lineage(root,item,meta,identity,questions,sampling,draws,tracking_sha256)
    file = path_in(root,item["graded_file"])
    actual = [json.loads(line) for line in verify(file,meta["graded_sha256"]).splitlines()]
    if [x["qid"] for x in actual] != [x["qid"] for x in questions]:
        raise ValueError("Test problem identifiers must exactly match the registered full split")
    for record, question in zip(actual,questions,strict=True):
        replies = record["responses"]
        if (record["round"]!=checkpoint or record["seed"]!=fixed_seed(seed,checkpoint,benchmark,record["qid"],0)
                or record["question_sha256"]!=sha256(question["question"].encode()).hexdigest()
                or len(replies)!=draws or len(replies)!=record["number_drawn"]
                or any(type(reply["verifier_correct"]) is not bool for reply in replies)
                or sum(reply["verifier_correct"] for reply in replies)!=record["number_correct"]):
            raise ValueError("Response count, verified correctness, or round changed")
    return actual


def report_scope(config, screening):
    models, seeds = config["models"], config["seeds"]
    if len(models)!=2 or len(set(models))!=2 or len(seeds)!=3 or len(set(seeds))!=3:
        raise ValueError("Use two different actual policies and three distinct registered seeds")
    protocol = config.get("evaluation_protocol")
    if protocol not in (None, "r0_r5"):
        raise ValueError("Unknown evaluation protocol")
    if protocol == "r0_r5" and config["shared_initial_seed"] != seeds[0]:
        raise ValueError("The common baseline must use the registered first seed")
    if screening:
        if protocol != "r0_r5" or config["screening_model"] != models[0] or config["screening_seed"] != seeds[0]:
            raise ValueError("The screen is limited to the first model and the first training seed")
        return models[:1], seeds[:1]
    return models, seeds


def collect(config, root, *, screening=False):
    registered = {key: bench_file(path_in(root,value),key) for key,value in config["benchmarks"].items()}
    if set(registered) != set(BENCHMARKS):
        raise ValueError("Both complete held-out benchmarks are required")
    models, seeds = report_scope(config, screening)
    shared = config.get("evaluation_protocol") == "r0_r5"
    rounds = (5,) if shared else CHECKPOINTS[1:]
    initial_seeds = seeds[:1] if shared else seeds
    expected = {(model,seed,method,checkpoint,bench) for model in models for seed in seeds
                for method in (PROPOSED,*BASELINES) for checkpoint in rounds for bench in registered}
    expected.update((model,seed,"base",0,bench) for model in models for seed in initial_seeds for bench in registered)
    selected = {}
    used = set()
    entries = config["results"]
    for item in entries:
        model,seed,method,k,benchmark=(item[key] for key in ("model","seed","method","round","benchmark"))
        loc=(model,seed,method,k,benchmark)
        if screening and (model not in models or seed not in seeds):
            continue
        if loc not in expected or loc in selected:
            raise ValueError("Unexpected or duplicate full-test evaluation key")
        file=path_in(root,item["graded_file"])
        if file in used:
            raise ValueError("Reuse of a graded evaluation file")
        used.add(file)
        actual = load_verified_batch(root,item,registered[benchmark],config["sampling"])
        total=np.array([r["number_drawn"] for r in actual],dtype=int)
        correct=np.array([r["number_correct"] for r in actual],dtype=int)
        selected[loc]={k:pass_at_k(total,correct,k) for k in K_VALUES}
    return selected, expected-selected.keys(), registered


def mean_by_seed(data, model, seeds, method, checkpoint, bench, k):
    return np.stack([data[(model,seed,method,checkpoint,bench)][k] for seed in seeds])


def tracking_readout(config, root, benches, models, seeds):
    if config.get("evaluation_protocol") != "r0_r5":
        return []
    questions = {}
    for bench, rows in benches.items():
        ids = config["tracking_qids"][bench]
        picked = set(ids)
        questions[bench] = [row for row in rows if row["qid"] in picked]
        if len(ids) != 100 or [r["qid"] for r in questions[bench]] != ids:
            raise ValueError("Tracking problem order and identity changed")
    reports, seen = [], set()
    for item in config["tracking_results"]:
        model, seed, method, round_, bench = (item[k] for k in ("model", "seed", "method", "round", "benchmark"))
        if model not in models or seed not in seeds:
            continue
        key = (model, seed, method, round_, bench)
        if key in seen or round_ not in (1, 2, 3, 4) or method not in (PROPOSED, *BASELINES):
            raise ValueError("Unexpected or duplicate tracking batch")
        seen.add(key)
        actual = load_verified_batch(root, item, questions[bench], config["sampling"], draws=8,
                                     tracking_sha256=config["tracking_panel_sha256"])
        counted = [row["number_correct"] for row in actual]
        reports.append({"model":model,"seed":seed,"method":method,"round":round_,"benchmark":bench,
                        "questions":len(actual),"pass_at_k":{str(k):float(pass_at_k([8]*len(actual), counted, k).mean())
                                                             for k in (1, 8)}})
    return reports


def analyze(config, root, *, screening=False):
    data, missing, benches=collect(config,root,screening=screening)
    primary_missing=[row for row in sorted(missing) if row[3] in (0,5)]
    if primary_missing:
        return {"status":"incomplete_full_test_matrix","available_batches":len(data),
                "missing_primary_batches":primary_missing,"missing_round_batches":len(missing)}
    values, success, pass1={}, [], []
    models, seeds = report_scope(config, screening)
    shared = config.get("evaluation_protocol") == "r0_r5"
    for model in models:
        record={}
        for bench, questions in benches.items():
            panel=[bench]*len(questions)
            comp, rates={}, {}
            baseline_hold={k:mean_by_seed(data,model,seeds[:1] if shared else seeds,"base",0,bench,k) for k in K_VALUES}
            rates["base"]={str(k):float(val.mean()) for k,val in baseline_hold.items()}
            proposed={k:mean_by_seed(data,model,seeds,PROPOSED,5,bench,k) for k in K_VALUES}
            rates[PROPOSED]={str(k):float(val.mean()) for k,val in proposed.items()}
            subsets = {}
            if shared and model == config["screening_model"] and bench == "gsm8k":
                for name, n in (("gsm8k_correct_1_to_8",134), ("gsm8k_correct_1_to_14",304)):
                    members = config["analysis_subsets"][name]
                    ordered = {row["qid"]: i for i, row in enumerate(questions)}
                    if len(members) != n or len(set(members)) != n or not set(members) <= ordered.keys():
                        raise ValueError("The prescribed nonsaturated baseline subset changed")
                    subsets[name] = {"questions":n, "indices":[ordered[q] for q in members], "paired_comparisons":{}}
            for arm in BASELINES:
                other={k:mean_by_seed(data,model,seeds,arm,5,bench,k) for k in K_VALUES}
                rates[arm]={str(k):float(val.mean()) for k,val in other.items()}
                seen={}
                for k in K_VALUES:
                    ci=paired_ci(other[k],proposed[k],panel,seed=20261205+k)
                    hierarchical=(paired_ci(other[k],proposed[k],panel,seed=20261205+k,resample_training_seeds=True)
                                  if not screening else None)
                    item={"stratified_paired_questions":ci,"paired_seed_sensitivity":hierarchical,
                          "mean_delta_by_seed":[float(x) for x in (proposed[k]-other[k]).mean(axis=1)],
                          "max_possible_delta_from_baseline":1-rates[arm][str(k)]}
                    if shared and not screening and model == config["screening_model"]:
                        item["additional_seeds_only"] = paired_ci(other[k][1:],proposed[k][1:],panel,
                                                                  seed=20261205+k)
                    if not screening and k in (8,16) and arm in ("bond_forward_kl","rest"):
                        item["primary_endpoint_met"] = ci["estimate"]>=.02 and ci["lower"]>0
                        success.append(item["primary_endpoint_met"])
                    seen[str(k)]=item
                comp[arm]=seen
                for subset in subsets.values():
                    indices = subset["indices"]
                    subset["paired_comparisons"][arm] = {
                        str(k):paired_ci(other[k][:,indices],proposed[k][:,indices],[bench]*len(indices),seed=20261205+k)
                        for k in K_VALUES}
            history={}
            for k in CHECKPOINTS[1:-1]:
                completed={}
                for m in (PROPOSED,*BASELINES):
                    if all((model,seed,m,k,bench) in data for seed in seeds):
                        completed[m]={str(b):float(mean_by_seed(data,model,seeds,m,k,bench,b).mean()) for b in K_VALUES}
                history[str(k)]=completed
            pass1_delta=rates[PROPOSED]["1"]-max(rates[m]["1"] for m in BASELINES)
            pass1.append(pass1_delta>=0)
            record[bench]={"assigned":len(questions),"pass_at_k_at_round_5":rates,
                           "earlier_full_checkpoint_rates":history,"paired_comparisons":comp,
                           "pass1_delta_vs_best_point_baseline":pass1_delta}
            if subsets:
                for subset in subsets.values():
                    del subset["indices"]
                record[bench]["baseline_defined_sensitivity_subsets"] = subsets
        values[model]=record
    if screening:
        return {"status":"seed1_screening_readout","available_batches":len(data),"models":values,
                "study_spec_sha256":config["study_spec_sha256"],
                "tracking":tracking_readout(config,root,benches,models,seeds),
                "scope":"Exploratory first-seed screen for the frozen recipe."}
    result = {"status":"round5_accuracy_only" if missing else "complete_accuracy_readout",
            "available_batches":len(data),"missing_round_batches":len(missing),"models":values,
            "pass_at_1_point_estimate_held_in_each_domain_and_model":all(pass1),
            "both_preregistered_large_k_endpoints_passed_in_each_domain_and_model":all(success),
            "scope":"Paired full-test accuracy. The budget AUC and solution strategy retention require their own measured readouts."}
    if shared:
        result.update(shared_initial_seed=config["shared_initial_seed"],
                      tracking=tracking_readout(config,root,benches,models,seeds))
    return result


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("matrix",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--screening",action="store_true")
    args=cli.parse_args()
    config=json.loads(args.matrix.read_bytes())
    observed=analyze(config,args.matrix.resolve().parent,screening=args.screening)
    args.output.write_text(json.dumps(observed,indent=2,allow_nan=False)+"\n")
    print(observed["status"])
