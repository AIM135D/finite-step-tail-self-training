"""Checkpointed, seeded mathematical rollouts for the planned open evaluation."""

from argparse import ArgumentParser
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import monotonic

from build_census_bank import BENCHMARKS, bench_file, normalized
from runtime_paths import output_directory
from score_census_bank import INSTRUCTION, sha, verify


MAX_COMPLETION = {"gsm8k": 1024, "math500": 2048, "train": 1024}
TRAIN_SHA = "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465"


def utc():
    return datetime.now(timezone.utc).isoformat()


def registered_draw_count(config):
    tracking = config.get("job", {}).get("panel") == "tracking"
    return 8 if config["split"] == "train" or tracking else 16


def registered_cases(config):
    work = config["split"]
    if work in BENCHMARKS:
        rows = bench_file(config["benchmarks"][work], work)
        if config.get("job", {}).get("panel") != "tracking":
            if "benchmark_qids" in config:
                raise ValueError("A whole-benchmark job cannot substitute a subset")
            return rows
        expected = config["benchmark_qids"]
        selected = set(expected)
        filtered = [row for row in rows if row["qid"] in selected]
        if len(expected) != 100 or len(selected) != 100 or [r["qid"] for r in filtered] != expected:
            raise ValueError("Use the frozen, canonically ordered 100-question tracking panel")
        return filtered
    if work != "train":
        raise ValueError("Unknown experiment split")
    bench = {name: bench_file(config["benchmarks"][name], name) for name in BENCHMARKS}
    if config.get("training_panel"):
        panel = Path(config["training_panel"])
        verify(panel, config["training_panel_sha256"])
        rows = [json.loads(line) for line in panel.read_bytes().splitlines()]
        held = {normalized(row["question"]) for subset in bench.values() for row in subset}
        expected = config["training_qids"]
        if ([row["qid"] for row in rows] != expected or len(set(expected)) != len(expected)
                or any(normalized(row["question"]) in held for row in rows)):
            raise ValueError("Training panel identity, order or benchmark separation changed")
        return rows
    path = Path(config["training"])
    verify(path, TRAIN_SHA)
    train = [json.loads(line) for line in path.read_bytes().splitlines()]
    final = {normalized(row["question"]) for group in bench.values() for row in group}
    subset = config["training_rows"]
    if len(subset) != len(set(subset)) or any(not 0 <= i < len(train) for i in subset):
        raise ValueError("Training prompt identity is out of range or repeated")
    cases = []
    for i in subset:
        row = train[i]
        if normalized(row["question"]) in final:
            raise ValueError("Frozen training and test prompts overlap")
        cases.append({"qid": f"train:{i}", "question": row["question"], "source_index": i})
    return cases


def fixed_seed(seed, checkpoint_round, split, qid, block):
    material = f"{seed}:{checkpoint_round}:{split}:{qid}:{block}".encode()
    return int.from_bytes(sha256(material).digest()[:8], "little") & ((1 << 63) - 1)


def read_existing(path, cases, k):
    work_by_q = {row["qid"]: row for row in cases}
    seen = set()
    if not path.exists():
        return seen
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            group = json.loads(line)
            key = group["qid"]
            if key in seen or key not in work_by_q or len(group["responses"]) != k:
                raise ValueError("Existing output is incomplete or has a changed prompt identity")
            check = sha256(work_by_q[key]["question"].encode()).hexdigest()
            if check != group["question_sha256"]:
                raise ValueError("Existing output is for a different prompt")
            seen.add(key)
    return seen


def format_prompt(tokenizer, question):
    messages = [{"role": "user", "content": question + "\n\n" + INSTRUCTION}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def generate(model, tokenizer, formatted, k, seed, maximum):
    import torch

    encoded = tokenizer(formatted, return_tensors="pt", add_special_tokens=False)
    inputs = {name: tensor.to("cuda:0") for name, tensor in encoded.items()}
    cfg = model.generation_config
    stop = cfg.eos_token_id
    stops = {stop} if isinstance(stop, int) else set(stop or ())
    if not stops:
        raise ValueError("The verified generation configuration has no stop ids")
    torch.manual_seed(seed)
    with torch.inference_mode():
        values = model.generate(**inputs, do_sample=True, temperature=.7, top_p=.95, top_k=0,
                                max_new_tokens=maximum, num_return_sequences=k,
                                eos_token_id=sorted(stops), pad_token_id=tokenizer.pad_token_id,
                                use_cache=True, return_dict_in_generate=False)
    width = inputs["input_ids"].shape[-1]
    result = []
    for ids in values[:, width:].tolist():
        stop_at = next((i for i, t in enumerate(ids) if t in stops), None)
        stopped = stop_at is not None
        answer = ids[:stop_at + 1] if stopped else ids
        if not stopped and len(answer) != maximum:
            raise ValueError("Unstopped generation length differs from the declared cap")
        result.append({"token_ids": answer, "text": tokenizer.decode(answer, skip_special_tokens=True),
                       "stop": stopped, "generated_tokens": len(answer)})
    return result


def configure(config):
    path = Path(config["model"])
    for name, digest in config["model_files"].items():
        if Path(name).name != name:
            raise ValueError("Unsafe checkpoint path")
        verify(path / name, digest)
    module = Path(config["gpu_lock_source"])
    verify(module / "launch.py", config["gpu_lock_sha256"])
    if config.get("adapter"):
        adapter = Path(config["adapter"])
        for name, digest in config["adapter_files"].items():
            if Path(name).name != name:
                raise ValueError("Unsafe adapter path")
            verify(adapter / name, digest)
    return module


def run(config_path, config, cases, lock_source):
    sys.path.insert(0, str(lock_source))
    from launch import gpu_lock, verify_gpu

    destination = output_directory(config)
    k = config["responses"]
    method = config["split"]
    if k != registered_draw_count(config):
        raise ValueError("Use the registered training, tracking or full-benchmark response count")
    deadline = monotonic() + config["wall_seconds"]
    with gpu_lock():
        device = verify_gpu()
        os.environ.update(CUDA_VISIBLE_DEVICES=device["device"]["uuid"], HF_HUB_OFFLINE="1",
                          TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model = AutoModelForCausalLM.from_pretrained(
            config["model"], local_files_only=True, trust_remote_code=False,
            use_safetensors=True, dtype=torch.bfloat16, device_map={"": "cuda:0"},
            attn_implementation="sdpa",
        ).eval()
        if config.get("adapter"):
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, config["adapter"], is_trainable=False, local_files_only=True).eval()
        tokenizer = AutoTokenizer.from_pretrained(config["model"], local_files_only=True, trust_remote_code=False)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        destination.mkdir(parents=True, exist_ok=True)
        manifest = destination / "input-lock.json"
        manifest_info = {"config_sha256": sha(config_path), "script_sha256": sha(Path(__file__)),
                         "questions": len(cases), "gpu_uuid": device["device"]["uuid"], "dtype": "bfloat16",
                         "torch": torch.__version__, "cuda": torch.version.cuda, "utc_start": utc()}
        if manifest.exists():
            old = json.loads(manifest.read_text(encoding="utf-8"))
            for key in ("config_sha256", "script_sha256", "torch", "cuda", "gpu_uuid"):
                if old[key] != manifest_info[key]:
                    raise ValueError("Cannot resume modified generation configurations")
        else:
            manifest.write_text(json.dumps(manifest_info, indent=2), encoding="utf-8")
        stream_file = destination / "rollouts.jsonl"
        done = read_existing(stream_file, cases, k)
        sampled = Counter()
        start = monotonic()
        torch.cuda.reset_peak_memory_stats()
        with stream_file.open("a", encoding="utf-8") as stream:
            for row in cases:
                if row["qid"] in done:
                    continue
                if monotonic() > deadline - config["unit_time_reserve_seconds"]:
                    break
                formatted = format_prompt(tokenizer, row["question"])
                seed = fixed_seed(config["seed"], config["round"], method, row["qid"], 0)
                t0 = monotonic()
                maximum = MAX_COMPLETION["math500"] if method == "train" and row.get("train_dataset") == "math" else MAX_COMPLETION[method]
                generations = generate(model, tokenizer, formatted, k, seed, maximum)
                stats = {"qid": row["qid"], "seed": seed, "round": config["round"],
                         "question_sha256": sha256(row["question"].encode()).hexdigest(),
                         "prompt_sha256": sha256(formatted.encode()).hexdigest(),
                         "responses": generations, "elapsed_seconds": monotonic() - t0}
                stream.write(json.dumps(stats, ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
                done.add(row["qid"])
                sampled["new_questions"] += 1
                sampled["completion_tokens"] += sum(item["generated_tokens"] for item in generations)
                sampled["capped_responses"] += sum(not item["stop"] for item in generations)
                if len(done) % 32 == 0:
                    print(json.dumps({"covered": len(done), "registered": len(cases), "utc": utc()}), flush=True)
        total_seconds = monotonic() - start
        report = {"status": "completed" if len(done) == len(cases) else "ready_to_resume", "covered": len(done),
                  "registered": len(cases), "rollouts_per_question": k, "new_sample_counters": sampled,
                  "elapsed_seconds": total_seconds, "peak_reserved_gib": torch.cuda.max_memory_reserved() / (1024 ** 3),
                  "new_output_tokens_per_second": sampled["completion_tokens"] / max(1e-9, total_seconds),
                  "rollouts_sha256": sha(stream_file), "utc": utc()}
        receipt = destination / f"report-{len(done):04d}.json"
        receipt.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        print(json.dumps(report, allow_nan=False), flush=True)
    return 0 if len(done) == len(cases) else 2


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("config", type=Path)
    cli.add_argument("--generate", action="store_true")
    args = cli.parse_args()
    config = json.loads(args.config.read_bytes())
    rows = registered_cases(config)
    source = configure(config)
    if args.generate:
        raise SystemExit(run(args.config, config, rows, source))
    print(json.dumps({"status": "verified_inputs", "questions": len(rows), "split": config["split"]}))
