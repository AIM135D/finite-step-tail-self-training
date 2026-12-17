"""Regrade aligned open-generation samples using the pinned verifier."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path

from build_census_bank import evaluate
from open_rollouts import registered_cases, registered_draw_count, TRAIN_SHA
from runtime_paths import output_directory
from score_census_bank import sha, verify


def read_sources(cfg):
    path = Path(cfg["rollouts"])
    verify(path, cfg["rollouts_sha256"])
    observed = [json.loads(line) for line in path.read_bytes().splitlines()]
    split = cfg["split"]
    cases = registered_cases(cfg)
    if split == "train" and not cfg.get("training_panel"):
        file = Path(cfg["training"])
        verify(file, TRAIN_SHA)
        source = [json.loads(line) for line in file.read_bytes().splitlines()]
        for row in cases:
            row["gold"] = source[row["source_index"]]["answer"].rsplit("####", 1)[1].strip()
    expected = [r["qid"] for r in cases]
    if not expected or [g["qid"] for g in observed] != expected:
        raise ValueError("Evaluation cannot drop missing benchmark questions")
    n = registered_draw_count(cfg)
    if any(len(g["responses"]) != n for g in observed):
        raise ValueError("All registered responses are required for unbiased pass@k")
    groups = []
    for row, case in zip(observed, cases, strict=True):
        if row["question_sha256"] != sha256(case["question"].encode()).hexdigest():
            raise ValueError("Official problem text changed between generation and grading")
        groups.append({"qid": case["qid"], "gold": case["gold"], "provided_gold": [],
                       "responses": [{"response_id": str(i), "response": reply["text"]} for i, reply in enumerate(row["responses"])]})
    return observed, groups


def run(path, cfg, records, work):
    output = output_directory(cfg)
    if cfg.get("math_verify_normalizer"):
        normalizer = Path(cfg["math_verify_normalizer"]).resolve(strict=True)
        verify(normalizer, cfg["math_verify_normalizer_sha256"])
        os.environ["RSI_MATH_VERIFY_NORMALIZER"] = str(normalizer)
    output.mkdir(parents=True)
    groups = [work[i:i+16] for i in range(0, len(work), 16)]
    assigned, count = Counter(), 0
    source = {row["qid"]: row for row in records}
    with ThreadPoolExecutor(max_workers=4) as worker, (output / "graded-rollouts.jsonl").open("x", encoding="utf-8") as stream:
        for original, scored in zip(groups, worker.map(evaluate, groups), strict=True):
            for bank, labels in zip(original, scored, strict=True):
                qid = bank["qid"]
                if labels["qid"] != qid:
                    raise ValueError("Verifier changed question order")
                row = source[qid]
                exact = 0
                for i, (candidate, label) in enumerate(zip(row["responses"], labels["responses"], strict=True)):
                    if label["response_id"] != str(i):
                        raise ValueError("Verifier changed candidate order")
                    reason = label["verdict"] if candidate["stop"] else "capped"
                    candidate["verification_status"] = reason
                    candidate["verifier_correct"] = reason == "correct"
                    exact += candidate["verifier_correct"]
                    assigned[reason] += 1
                stream.write(json.dumps({**row, "number_correct": exact, "number_drawn": len(row["responses"])},
                                        ensure_ascii=False) + "\n")
                count += 1
            stream.flush()
    report = {"status": "completed", "questions": count, "split": cfg["split"], "outcome_counts": assigned,
              "grading_config_sha256": sha(path), "graded_sha256": sha(output / "graded-rollouts.jsonl")}
    (output / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("config", type=Path)
    config_path = cli.parse_args().config
    config = json.loads(config_path.read_bytes())
    run(config_path, config, *read_sources(config))
