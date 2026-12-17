"""Use the frozen mathematical process reward model on fresh training pools."""

from argparse import ArgumentParser
from collections import Counter
import json
import os
from pathlib import Path
import sys
from time import monotonic

from open_rollouts import registered_cases, utc
from runtime_paths import output_directory
from score_census_bank import batches, sha, verify


def pool_agreement(row):
    """Record the agreement of the two actual training signals on a complete slate."""
    candidates = row["responses"]
    outcomes = [item["verifier_correct"] for item in candidates]
    if any(type(label) is not bool for label in outcomes) or sum(outcomes) != row["number_correct"]:
        raise ValueError("Verifier outcomes disagree with the graded pool")
    result = {"qid": row["qid"], "eligible_pool": row["eligible_pool"],
              "verifier_correct": sum(outcomes), "assigned_draws": len(candidates),
              "verification_status_counts": dict(Counter(item["verification_status"] for item in candidates)),
              "top_prm_verifier_agreement": None, "pairwise_prm_verifier_agreement": None,
              "correct_incorrect_pairs": 0, "tied_pairs": 0}
    if not row["eligible_pool"]:
        return result
    rewards = [item["reward"] for item in candidates]
    if any(not 0 <= score <= 1 for score in rewards):
        raise ValueError("Invalid process reward in a completed pool")
    highest = max(rewards)
    top = [flag for score,flag in zip(rewards,outcomes,strict=True) if score == highest]
    positive = [score for score,flag in zip(rewards,outcomes,strict=True) if flag]
    negative = [score for score,flag in zip(rewards,outcomes,strict=True) if not flag]
    n = len(positive) * len(negative)
    wins = sum(p > q for p in positive for q in negative)
    ties = sum(p == q for p in positive for q in negative)
    return {**result, "top_prm_verifier_agreement": sum(top)/len(top),
            "pairwise_prm_verifier_agreement": (wins + .5*ties)/n if n else None,
            "correct_incorrect_pairs": n, "tied_pairs": ties}


def inputs(cfg):
    rollout = Path(cfg["rollouts"])
    verify(rollout, cfg["rollouts_sha256"])
    cases = registered_cases(cfg)
    prompts = {row["qid"]: row for row in cases}
    source = [json.loads(line) for line in rollout.read_bytes().splitlines()]
    if cfg["split"] != "train" or [row["qid"] for row in source] != [p["qid"] for p in cases]:
        raise ValueError("Frozen source must contain all assigned training prompts in official order")
    if any(row["round"] != cfg["round"] or len(row["responses"]) != 8 for row in source):
        raise ValueError("An on-policy pool is out of the registered training round")
    from hashlib import sha256

    for row in source:
        question = prompts[row["qid"]]["question"]
        if sha256(question.encode()).hexdigest() != row["question_sha256"]:
            raise ValueError("Official training prompt identity changed")
        row["question"] = question
    checkpoint = Path(cfg["reward_model"])
    weights = json.loads((checkpoint / "model.safetensors.index.json").read_bytes())["weight_map"]
    if not set(weights.values()).issubset(cfg["reward_model_files"]):
        raise ValueError("Missing release-version PRM weight shard proof")
    for name, checksum in cfg["reward_model_files"].items():
        if Path(name).name != name:
            raise ValueError("Unsafe process reward model file")
        verify(checkpoint / name, checksum)
    source_module = Path(cfg["reward_scoring_module"])
    verify(source_module, cfg["reward_scoring_module_sha256"])
    guard = Path(cfg["gpu_lock_source"])
    verify(guard / "launch.py", cfg["gpu_lock_sha256"])
    return source, checkpoint, source_module.parent, guard


def run(config_path, cfg, rows, checkpoint, rewards, guard):
    sys.path.insert(0, str(guard))
    from launch import gpu_lock, verify_gpu

    location = output_directory(cfg)
    with gpu_lock():
        hardware = verify_gpu()
        os.environ.update(CUDA_VISIBLE_DEVICES=hardware["device"]["uuid"], HF_HUB_OFFLINE="1",
                          TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
        sys.path.insert(0, str(rewards))
        from qwen_prm_score import SYSTEM_MESSAGE, STEP_MARKER, load_reward_model, score_responses
        import torch

        start = monotonic()
        model, tokenizer, token, _ = load_reward_model(checkpoint, "cuda:0")
        tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
        location.mkdir(parents=True)
        torch.cuda.reset_peak_memory_stats()
        work = []
        tally = Counter()
        for row in rows:
            responses = row["responses"]
            if any(not item["stop"] or not item["text"].strip() for item in responses):
                tally["pool_contains_capped_or_empty_candidate"] += 1
                row["eligible_pool"] = False
                continue
            planned = []
            for slot, candidate in enumerate(responses):
                question, text = row["question"], candidate["text"]
                if STEP_MARKER in question or STEP_MARKER in text:
                    raise ValueError("Reserved process boundary occurs in the unmodified input")
                normalized = STEP_MARKER.join(x.strip() for x in text.split("\n\n") if x.strip()) + STEP_MARKER
                messages = [{"role": "system", "content": SYSTEM_MESSAGE}, {"role": "user", "content": question},
                            {"role": "assistant", "content": normalized}]
                rendered = tokenizer.apply_chat_template(messages, add_generation_prompt=False, tokenize=False)
                count = len(tokenizer.encode(rendered, add_special_tokens=False))
                if count > cfg["maximum_reward_tokens"]:
                    break
                planned.append((count, (row["qid"], slot), (question, text)))
            if len(planned) != 8:
                tally["pool_exceeds_reward_token_bound"] += 1
                row["eligible_pool"] = False
                continue
            row["eligible_pool"] = True
            work.extend(planned)
        lookup = {r["qid"]: r for r in rows}
        count = 0
        status = "completed"
        with (location / "prm-scores.jsonl").open("x", encoding="utf-8") as stream:
            for batch in batches(work):
                if monotonic() - start >= cfg["wall_seconds"] - 15:
                    status = "wall_budget"
                    break
                if torch.cuda.mem_get_info()[0] < 1.5 * 1024**3:
                    torch.cuda.empty_cache()
                    if torch.cuda.mem_get_info()[0] < 1.5 * 1024**3:
                        status = "free_memory_budget"
                        break
                actual = score_responses(model, tokenizer, token, [item[2] for item in batch])
                for (_, (qid, slot), _), result in zip(batch, actual, strict=True):
                    score = min(result["step_probabilities"])
                    if not 0 <= score <= 1:
                        raise ValueError("Invalid frozen PRM score")
                    candidate = lookup[qid]["responses"][slot]
                    candidate["reward"] = score
                    stream.write(json.dumps({"qid": qid, "slot": slot, "reward": score, **result},
                                            allow_nan=False) + "\n")
                    count += 1
                stream.flush()
        scored = location / "scored-training-pools.jsonl"
        agreement = location / "prm-verifier-agreement.jsonl"
        if status == "completed":
            if count != len(work):
                raise ValueError("PRM result coverage does not match prepared candidates")
            with scored.open("x", encoding="utf-8") as stream:
                for row in rows:
                    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            with agreement.open("x", encoding="utf-8") as stream:
                for row in rows:
                    stream.write(json.dumps(pool_agreement(row),allow_nan=False) + "\n")
        report = {"status": status, "assigned_prompts": len(rows), "prepared_pools": len(work) // 8,
                  "computed_rewards": count, "excluded": tally, "peak_reserved_gib": torch.cuda.max_memory_reserved() / 1024**3,
                  "seconds": monotonic() - start, "gpu": hardware, "config_sha256": sha(config_path),
                  "inputs_sha256": cfg["rollouts_sha256"], "scored_sha256": sha(scored) if status == "completed" else None,
                  "prm_verifier_agreement_sha256": sha(agreement) if status == "completed" else None,
                  "utc": utc()}
        (location / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report))
    return 0 if status == "completed" else 2


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("config", type=Path)
    cli.add_argument("--score", action="store_true")
    args = cli.parse_args()
    cfg = json.loads(args.config.read_bytes())
    assets = inputs(cfg)
    if args.score:
        raise SystemExit(run(args.config, cfg, *assets))
    print(json.dumps({"status": "verified_inputs", "prompts": len(assets[0])}))
