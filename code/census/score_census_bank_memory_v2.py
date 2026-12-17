"""Score the common, verified response library on a single workstation GPU."""

from argparse import ArgumentParser
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
from time import monotonic
import sys


MAX_SEQUENCE_TOKENS = 2048
MAX_BATCH_TOKENS = 4096
MAX_BATCH_ROWS = 8
VOCAB_CHUNK = 64
INSTRUCTION = r"Please reason step by step, and put your final answer within \boxed{}."


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    result = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def verify(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Input changed at {path}")


def load_inputs(config):
    base = Path(config["gpu_lock_source"])
    verify(base / "launch.py", config["gpu_lock_sha256"])
    if config["scorer_kind"] == "prm":
        verify(Path(config["reward_module"]), config["reward_module_sha256"])
    for name, checksum in config["model_files"].items():
        if Path(name).name != name:
            raise ValueError("Unsafe model file name")
        verify(Path(config["model"]) / name, checksum)
    index = Path(config["model"]) / "model.safetensors.index.json"
    if index.exists():
        referenced = set(json.loads(index.read_bytes())["weight_map"].values())
        if not referenced.issubset(config["model_files"]):
            raise ValueError("The verified model manifest does not cover every weight shard")
    elif not any(name.endswith(".safetensors") for name in config["model_files"]):
        raise ValueError("No verified weights")
    path = Path(config["bank"])
    verify(path, config["bank_sha256"])
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    seen = set()
    for row in rows:
        ids = [r["response_id"] for r in row["responses"]]
        if row["qid"] in seen or not len(ids) == len(set(ids)) == 5:
            raise ValueError("Missing or repeated registered question or response")
        for reply in row["responses"]:
            if reply["verdict"] not in ("correct", "incorrect"):
                raise ValueError("Only parsed replies belong in the controlled library")
        seen.add(row["qid"])
    return rows, base


def likelihood_inputs(tok, row, reply):
    messages = [{"role": "user", "content": row["question"] + "\n\n" + INSTRUCTION}]
    prompt = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    prompt_ids = tok.encode(prompt, add_special_tokens=False)
    reply_ids = tok.encode(reply["response"], add_special_tokens=False)
    if not prompt_ids or not reply_ids or tok.eos_token_id is None or tok.eos_token_id in reply_ids:
        return None
    response = [*reply_ids, tok.eos_token_id]
    tokens = [*prompt_ids, *response]
    return (tokens, len(prompt_ids)) if len(tokens) <= MAX_SEQUENCE_TOKENS else None


def likelihood_scores(model, tok, examples):
    import torch

    width = max(len(seq[0]) for seq in examples)
    n = len(examples)
    padded = torch.full((n, width), tok.eos_token_id, dtype=torch.long, device="cuda:0")
    mask = torch.zeros_like(padded)
    for i, (ids, _) in enumerate(examples):
        padded[i, :len(ids)] = torch.tensor(ids, dtype=torch.long, device=padded.device)
        mask[i, :len(ids)] = 1
    decoded = model.model(input_ids=padded, attention_mask=mask, use_cache=False).last_hidden_state
    out = []
    for i, (seq, prompt) in enumerate(examples):
        target = padded[i, prompt:len(seq)]
        hidden = decoded[i, prompt - 1:len(seq) - 1]
        values = []
        for start in range(0, len(target), VOCAB_CHUNK):
            state = hidden[start:start + VOCAB_CHUNK]
            label = target[start:start + VOCAB_CHUNK]
            logits = model.lm_head(state).float()
            peak, index = logits.max(dim=-1, keepdim=True)
            centered = logits - peak
            chosen = centered.gather(-1, label.view(-1, 1)).squeeze(-1)
            centered.scatter_(-1, index, -torch.inf)
            rest = centered.exp_().sum(dim=-1, dtype=torch.float64)
            values.append((chosen - torch.log1p(rest)).sum())
        log_prob = torch.stack(values).sum().item()
        if not isfinite(log_prob) or log_prob > 0:
            raise ValueError("Invalid complete-response log likelihood")
        out.append({"log_probability": log_prob, "response_tokens": len(target), "scored_tokens": len(seq)})
    return out


def batches(items):
    batch, width = [], 0
    for item in sorted(items, key=lambda v: v[0]):
        size = item[0]
        if batch and (len(batch) >= MAX_BATCH_ROWS or (len(batch) + 1) * max(width, size) > MAX_BATCH_TOKENS):
            yield batch
            batch, width = [], 0
        batch.append(item)
        width = max(width, size)
    if batch:
        yield batch


def run(config_path, cfg, rows, lock_module):
    sys.path.insert(0, str(lock_module))
    from launch import gpu_lock, verify_gpu

    destination = Path(cfg["output"])
    if os.name != "nt" or destination.drive.casefold() != "d:":
        raise ValueError("Census scoring output must use the verified workstation data drive")
    start = monotonic()
    with gpu_lock():
        hardware = verify_gpu()
        os.environ.update(CUDA_VISIBLE_DEVICES=hardware["device"]["uuid"], HF_HUB_OFFLINE="1",
                          TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.set_num_threads(4)
        torch.cuda.reset_peak_memory_stats()
        model_path = Path(cfg["model"])
        kind = cfg["scorer_kind"]
        if kind == "likelihood":
            tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
            model = AutoModelForCausalLM.from_pretrained(
                model_path, local_files_only=True, trust_remote_code=False, use_safetensors=True,
                dtype=torch.bfloat16, device_map={"": "cuda:0"}, attn_implementation="sdpa",
            ).eval()

            def package(row, response):
                inputs = likelihood_inputs(tok, row, response)
                return (len(inputs[0]), inputs) if inputs is not None else None

            def score(examples):
                return likelihood_scores(model, tok, examples)

        elif kind == "prm":
            sys.path.insert(0, str(Path(cfg["reward_module"]).parent))
            from qwen_prm_score import STEP_MARKER, SYSTEM_MESSAGE, load_reward_model, score_responses

            model, tok, marker, _ = load_reward_model(model_path, "cuda:0")
            tok.pad_token = tok.pad_token or tok.eos_token

            def package(row, response):
                text = response["response"]
                steps = [x.strip() for x in text.split("\n\n") if x.strip()]
                messages = [{"role": "system", "content": SYSTEM_MESSAGE},
                            {"role": "user", "content": row["question"]},
                            {"role": "assistant", "content": STEP_MARKER.join(steps) + STEP_MARKER}]
                rendered = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
                length = len(tok.encode(rendered, add_special_tokens=False))
                return (length, (row["question"], text)) if 0 < length <= MAX_SEQUENCE_TOKENS else None

            def score(examples):
                values = score_responses(model, tok, marker, examples)
                return [{**r, "prm_min_step_probability": min(r["step_probabilities"])} for r in values]

        else:
            raise ValueError("Unknown frozen scoring track")

        destination.mkdir(parents=True)
        (destination / "input-lock.json").write_text(json.dumps({
            "config_sha256": sha(config_path), "script_sha256": sha(Path(__file__)), "torch": torch.__version__,
            "device": hardware, "cuda": torch.version.cuda, "maximum_sequence_tokens": MAX_SEQUENCE_TOKENS,
            "model_files": cfg["model_files"], "utc": utc(),
        }, indent=2), encoding="utf-8")
        prepared, failure = [], []
        bank = {row["qid"]: row for row in rows}
        tally = Counter()
        cache_releases = 0
        status = "complete"
        with torch.inference_mode(), (destination / "reply-scores.jsonl").open("x", encoding="utf-8") as stream:
            for row in rows:
                for reply in row["responses"]:
                    pack = package(row, reply)
                    assignment = (row["qid"], reply["response_id"])
                    if pack is None:
                        failure.append({"qid": assignment[0], "response_id": assignment[1], "status": "unscored_input"})
                    else:
                        prepared.append((pack[0], assignment, pack[1]))
            for item in failure:
                stream.write(json.dumps(item) + "\n")
            for step, batch in enumerate(batches(prepared)):
                if monotonic() - start >= cfg["wall_seconds"] - 15:
                    status = "wall_budget"
                    break
                free = torch.cuda.mem_get_info()[0] / (1024 ** 3)
                if free < 1.5:
                    torch.cuda.empty_cache()
                    cache_releases += 1
                    free = torch.cuda.mem_get_info()[0] / (1024 ** 3)
                if free < 1.5:
                    status = "free_memory_budget"
                    break
                results = score([x[2] for x in batch])
                for (_, (qid, response), _), value in zip(batch, results, strict=True):
                    key = bank[qid]["benchmark"]
                    tally[key] += 1
                    stream.write(json.dumps({"qid": qid, "response_id": response, "status": "scored", **value},
                                            allow_nan=False) + "\n")
                stream.flush()
                if step % 40 == 0:
                    print(json.dumps({"scored": sum(tally.values()), "total": len(prepared), "utc": utc()}), flush=True)
        receipt = {"status": status, "model_id": cfg["model_id"], "kind": kind,
                   "questions_assigned": len(rows), "scored": dict(tally), "unscored_inputs": len(failure),
                   "allocator_cache_releases": cache_releases,
                   "peak_reserved_gib": torch.cuda.max_memory_reserved() / (1024 ** 3),
                   "real_elapsed_seconds": monotonic() - start, "scores_sha256": sha(destination / "reply-scores.jsonl")}
        (destination / "summary.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        print(json.dumps(receipt), flush=True)
        return 0 if status == "complete" else 2


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("config", type=Path)
    cli.add_argument("--execute-scoring", action="store_true")
    ns = cli.parse_args()
    settings = json.loads(ns.config.read_bytes())
    inputs, source = load_inputs(settings)
    if ns.execute_scoring:
        raise SystemExit(run(ns.config, settings, inputs, source))
    print(json.dumps({"status": "inputs_verified", "model": settings["model_id"],
                      "questions": dict(Counter(row["benchmark"] for row in inputs))}))
