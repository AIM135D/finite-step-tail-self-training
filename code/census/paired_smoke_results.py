"""Compare completed development evaluations before and after one open fit."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from paired_statistics import paired_ci, pass_at_k


DOMAINS = ("train_gsm8k", "train_math")
UNRESOLVED = {"unparsed", "verifier_error"}


def read(path):
    return json.loads(path.read_bytes())


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def verified_rows(parent):
    cfg_file = parent / "config.json"
    cfg = read(cfg_file)
    trace = parent / "result/graded-rollouts.jsonl"
    receipt = read(parent / "result/summary.json")
    if (receipt["status"] != "completed" or receipt["questions"] != 64 or
            receipt["grading_config_sha256"] != checksum(cfg_file) or receipt["graded_sha256"] != checksum(trace)):
        raise ValueError("A complete development grade bound to its source is required")
    if cfg["job"]["panel"] != "development" or cfg["job"]["stage"] != "grade":
        raise ValueError("Use the registered independent development panel")
    rows = [json.loads(line) for line in trace.read_bytes().splitlines()]
    if [x["qid"] for x in rows] != cfg["training_qids"] or len(rows) != len({r["qid"] for r in rows}) or len(rows) != 64:
        raise ValueError("The graded question order or count disagrees with the control")
    result = []
    for row in rows:
        candidates = row["responses"]
        correct = sum(c["verifier_correct"] for c in candidates)
        if len(candidates) != 8 or row["number_drawn"] != 8 or row["number_correct"] != correct:
            raise ValueError("Every question needs eight verifier outcomes")
        unresolved = sum(c["verification_status"] in UNRESOLVED for c in candidates)
        result.append({"qid":row["qid"],"question_sha256":row["question_sha256"],"prompt_sha256":row["prompt_sha256"],
                       "correct":correct,"unresolved":unresolved,
                       "capped":sum(c["verification_status"]=="capped" for c in candidates),
                       "completion_tokens":sum(c["generated_tokens"] for c in candidates)})
    return cfg, receipt, result


def profile(a, b, strata):
    n = np.full(len(a),8,dtype=int)
    aa, bb = ([r["correct"] for r in group] for group in (a,b))
    aa_max, bb_max = ([r["correct"]+r["unresolved"] for r in group] for group in (a,b))
    values = {}
    for k in (1,8):
        x,y = (pass_at_k(n, counts, k) for counts in (aa,bb))
        x_max,y_max = (pass_at_k(n, counts, k) for counts in (aa_max,bb_max))
        values[str(k)] = {"base":float(x.mean()), "fitted":float(y.mean()),
                          "difference":paired_ci([x],[y],strata,seed=20261206),
                          "possible_difference_with_unresolved_labels":[float((y-x_max).mean()),float((y_max-x).mean())]}
    return {"questions":len(a),"pass_at_k":values,"completion_tokens":{
            "base":sum(x["completion_tokens"] for x in a),"fitted":sum(y["completion_tokens"] for y in b)},
            "capped":{"base":sum(x["capped"] for x in a),"fitted":sum(y["capped"] for y in b)}}


def compare(base, fitted, *, same_round=False, calibration=None):
    old, old_ref, a = verified_rows(base)
    new, new_ref, b = verified_rows(fitted)
    ident = ("model","seed","panel","split")
    old_job, new_job = old["job"], new["job"]
    same_stage = old_job["round"] == new_job["round"] == 1 and old_job["method"] != new_job["method"]
    before_after = old_job["round"] == 0 and old_job["method"] == "base" and new_job["round"] == 1
    if (any(old_job[k] != new_job[k] for k in ident) or not (same_stage if same_round else before_after) or
            any(old[k] != new[k] for k in ("study_spec_sha256","training_panel_sha256","math_verify_normalizer_sha256"))):
        raise ValueError("The paired policies must share registered panel, study, model and verifier")
    identity = ("qid","question_sha256","prompt_sha256")
    if any(any(x[k]!=y[k] for k in identity) for x,y in zip(a,b,strict=True)):
        raise ValueError("A problem or prompt changed in the paired evaluation")
    strata = [x["qid"].split(":", 1)[0] for x in a]
    sizes = {d:sum(x==d for x in strata) for d in DOMAINS}
    if sizes != dict.fromkeys(DOMAINS,32):
        raise ValueError("Expected 32 problems from each registered development domain")
    by_domain = {}
    for domain in DOMAINS:
        ap,bp = ([row for key,row in zip(strata, group, strict=True) if key == domain] for group in (a,b))
        by_domain[domain] = profile(ap, bp, [domain]*sizes[domain])
    result = {"scope":"Paired evaluation on fixed training-domain development prompts, conditional on one seed.",
            "method":new_job["method"],"reference_method":old_job["method"],"seed":new_job["seed"],"assigned":64,
            "base_graded_sha256":old_ref["graded_sha256"],"fitted_graded_sha256":new_ref["graded_sha256"],
            "total":profile(a,b,strata),"by_domain":by_domain}
    if calibration is not None:
        proof = read(calibration)
        source_config = calibration.parent.parent / "config.json"
        initial = read(source_config)
        excluded = set(proof["calibration_qids"])
        existing = {row["qid"] for row in a}
        if (proof["status"] != "completed" or proof["model_id"] != new_job["model"] or len(excluded)!=4
                or proof["config_sha256"] != checksum(source_config) or initial["seed"] != new_job["seed"]
                or initial["calibration_qids"] != proof["calibration_qids"] or not excluded <= existing):
            raise ValueError("The recorded calibration slate must identify four prompts from this model's panel")
        kept = [i for i,r in enumerate(a) if r["qid"] not in excluded]
        subset = {domain:[i for i in kept if strata[i]==domain] for domain in DOMAINS}
        if any(len(indices)!=30 for indices in subset.values()):
            raise ValueError("The four calibration questions must include two per domain")
        result["excluding_calibration"] = {"alignment_sha256":checksum(calibration),"excluded_qids":sorted(excluded),
            "by_domain":{domain:profile([a[i] for i in indices],[b[i] for i in indices],[domain]*len(indices))
                         for domain,indices in subset.items()}}
    return result


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for key in ("base","fitted","report"):
        cli.add_argument(key,type=Path)
    cli.add_argument("--same-round",action="store_true")
    cli.add_argument("--calibration",type=Path)
    args = cli.parse_args()
    result = compare(args.base,args.fitted,same_round=args.same_round,calibration=args.calibration)
    with args.report.open("x",encoding="utf-8") as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write("\n")
    print(json.dumps(result,allow_nan=False))
