"""Full-parameter BF16 CUDA/FP32 host controlled fitting for the Mistral transfer."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isfinite, sqrt
import os
from pathlib import Path
import sys
from time import monotonic, perf_counter

from run_adamw_dev import checked, utc
from runtime_paths import bound_input, controlled_gpu_guard, output_directory
from score_census_bank import likelihood_inputs, verify


PAIR = ("W", "E")
ALL = (*PAIR, "Wshape_low", "hard_low")
OPTIMIZERS = ("sgd", "adamw")


def inputs(settings):
    model_path = Path(settings["model"])
    for name, checksum in settings["model_files"].items():
        if Path(name).name != name:
            raise ValueError("Unexpected checkpoint file name")
        verify(model_path / name, checksum)
    official_pins = set(json.loads((model_path / "model.safetensors.index.json").read_bytes())["weight_map"].values())
    if not official_pins.issubset(settings["model_files"]):
        raise ValueError("All official weight shards must be verified")
    prior = Path(settings["d2_source"])
    science = json.loads(checked(prior / "d2-config.json", settings["d2_config_sha256"]))
    for name, checksum in science["source_hashes"].items():
        verify(prior / name, checksum)
    sys.path.insert(0, str(prior))
    from bank import read_joined

    original = read_joined(bound_input(settings,science,"bank"),bound_input(settings,science,"labels"))
    parts = {}
    for name, spec in settings["blocks"].items():
        t = [json.loads(line) for line in checked(Path(spec["bank"]), spec["sha256"]).splitlines()]
        if [row["row"] for row in t] != spec["rows"] or len(t) != 6:
            raise ValueError("Mistral comparison must contain the six fixed response banks")
        groups = []
        for target in t:
            source, _ = original[target["row"]]
            lookup = {item["normalized_sha256"]: item["response"] for item in source["responses"]}
            groups.append([({"question": source["question"]}, {"response": lookup[r]})
                           for r in target["response_ids"]])
        parts[name] = (groups, t)
    mode = settings["mode"]
    expected = ["D2"] if mode == "development" else ["H1", "H2"]
    if list(parts) != expected:
        raise ValueError("Target split or order differs")
    return model_path, parts


class Batch:
    def __init__(self, tokenizer, texts, device):
        import torch

        pairs = [likelihood_inputs(tokenizer, row, reply) for group in texts for row, reply in group]
        if any(item is None for item in pairs):
            raise ValueError("A fixed reply cannot be encoded in the complete controlled input")
        width = max(len(x[0]) for x in pairs)
        if len(pairs) * width > 17_000:
            raise ValueError("Padded controlled input exceeds the batch resource plan")
        packed = torch.full((len(pairs), width), tokenizer.eos_token_id, dtype=torch.long, device=device)
        mask = torch.zeros_like(packed)
        labels = []
        for i, (sequence, prefix) in enumerate(pairs):
            packed[i, :len(sequence)] = torch.as_tensor(sequence, device=device)
            mask[i, :len(sequence)] = 1
            labels.append((prefix, packed[i, prefix:len(sequence)]))
        self.inputs = packed
        self.attention = mask
        self.labels = labels
        self.tokens = sum(len(x[0]) for x in pairs)
        self.batch_size = len(texts)

    def score(self, model):
        import torch
        from torch.utils.checkpoint import checkpoint

        decoder = model.model(input_ids=self.inputs, attention_mask=self.attention, use_cache=False).last_hidden_state

        def head_score(state, labels):
            raw = model.lm_head(state).float()
            peak, index = raw.max(dim=-1, keepdim=True)
            shifted = raw - peak
            numerator = shifted.gather(-1, labels.view(-1, 1)).squeeze(-1)
            others = shifted.scatter(-1, index, -torch.inf)
            return (numerator - torch.log1p(others.exp().sum(-1, dtype=torch.float64))).sum()

        out = []
        for i, (prefix, labels) in enumerate(self.labels):
            hidden = decoder[i, prefix - 1:prefix - 1 + labels.numel()]
            scores = []
            for start in range(0, labels.numel(), 48):
                a, b = hidden[start:start + 48], labels[start:start + 48]
                if torch.is_grad_enabled():
                    scores.append(checkpoint(head_score, a, b, use_reentrant=False))
                else:
                    scores.append(head_score(a, b))
            out.append(torch.stack(scores).sum())
        return torch.stack(out).reshape(self.batch_size, 5)


def target_bank(model, batch, reference):
    import torch

    with torch.no_grad():
        base = batch.score(model).cpu().tolist()
    out = []
    for target, scores in zip(reference, base, strict=True):
        out.append({**target, "raw_z0": scores, "qwen_reference_raw_z0": target["raw_z0"],
                    "fixed_offsets_log_pstar_minus_z0": [a - s for a, s in zip(target["a0"], scores, strict=True)]})
    return base, out


def compute_step(state, model, batch, which, targets, rate):
    import torch
    from fit import group_measure
    from model import check_memory

    state.begin(rate)
    scores = batch.score(model)
    measured = group_measure(scores.detach().cpu().tolist(), targets, which)
    gradient = torch.as_tensor([r["residual"] for r in measured], dtype=scores.dtype, device=scores.device)
    scores.backward(gradient / batch.batch_size)
    state.commit()
    with torch.no_grad():
        result = batch.score(model).cpu().tolist()
    return result, check_memory()


def calibration(model, state, checkpoint, shards, batch, raw, targets, references, clock, out, optimizer):
    from fit import group_measure, mean_loss, rms_delta
    from budget import common_step_size

    rate = 1e-5 if optimizer == "sgd" else 1e-6
    for attempt in range(1, 5):
        records = {}
        for label in PAIR:
            if monotonic() > clock - 100:
                raise RuntimeError("Development time budget exhausted")
            state.reset(checkpoint, shards)
            before = mean_loss(group_measure(raw, targets, label))
            scores, mem = compute_step(state, model, batch, label, targets, rate)
            max_delta, rms = rms_delta(scores, raw)
            after = mean_loss(group_measure(scores, targets, label))
            entry = {"arm": label, "attempt": attempt, "eta": rate, "rms": rms, "max_logit_delta": max_delta,
                     "ref_rms": references[label], "rms_ratio": rms / references[label],
                     "loss_difference": after - before, "raw": scores, "memory": mem}
            records[label] = entry
            out.write(json.dumps(entry, allow_nan=False) + "\n")
            out.flush()
        stable = all(x["max_logit_delta"] <= 2 and x["loss_difference"] <= 1e-6 for x in records.values())
        ratios = {a: item["rms_ratio"] for a, item in records.items()}
        if stable and all(.85 <= r <= 1.15 for r in ratios.values()):
            return {"eta": rate, "initial_rms_ratios": ratios, "probe_count": attempt * 2}
        goal = [references[arm] for arm in PAIR]
        measured = [records[arm]["rms"] for arm in PAIR]
        bump = common_step_size(goal, measured)
        if bump is None:
            bump = sqrt((goal[0] / measured[0]) * (goal[1] / measured[1])) if min(measured) > 0 else 4
        rate *= max(.25, min(4., bump)) if stable else .5
        if not 1e-10 <= rate <= .02:
            break
    return None


def trajectories(model, state, checkpoint, shards, batch, initial, targets, spec, eta, directory, deadline):
    import torch
    from fit import Records, group_measure, log_step, mean_loss, rms_delta, summarized

    case = {"block": spec["block"], "optimizer": spec["optimizer"], "run_id": spec["run_id"],
            "capacity": "full_bf16_device_fp32_host_masters", "target_hash": sha256((directory / "target-bank.jsonl").read_bytes()).hexdigest()}
    limit = {"max_main_updates": 16 * len(spec["arms"]), "max_diagnostic_updates": 0,
             "checkpoint_every": 16, "max_forward_equivalent_tokens": 16 * len(spec["arms"]) * batch.tokens * 5,
             "checkpoint_reserve_seconds": 70}
    records = Records(directory, case, limit, deadline)
    cal = {"eta": eta, "epsilon_logS": 1e-6, "epsilon_u": 1e-7, "structural_count": len(targets)}
    for label in spec["arms"]:
        state.reset(checkpoint, shards)
        with torch.no_grad():
            exact = batch.score(model).cpu().tolist()
        if exact != initial:
            raise ValueError(f"Shared BF16 checkpoint reset does not replay for {label}")
        now = initial
        stats = group_measure(now, targets, label)
        original_loss = mean_loss(stats)
        log_step(records, label, 0, stats)
        consecutive = 0
        for step in range(1, 17):
            if monotonic() > deadline - 70:
                raise RuntimeError("The complete-workload budget expired")
            records.reserve("main_update", 2*batch.tokens, batch.tokens, units=1, arm=label, step=step)
            start = perf_counter()
            updated, memory = compute_step(state, model, batch, label, targets, eta)
            delta, rms = rms_delta(updated, now)
            now = updated
            stats = group_measure(now, targets, label)
            nll = mean_loss(stats)
            consecutive = consecutive + 1 if nll > original_loss + .10 else 0
            log_step(records, label, step, stats)
            elapsed = perf_counter() - start
            records.elapsed.append(elapsed)
            records.emit("timing", {"arm": label, "operation": "main_update", "step": step, "eta": eta,
                         "loss": nll, "seconds_total": elapsed, "rms_centered_logit_step": rms, "maximum": delta, **memory})
            if not isfinite(nll) or delta > 20 or consecutive >= 2:
                raise RuntimeError(f"Unstable controlled optimization in {label} at step {step}")
        records.emit("run-index", {"event": "trajectory_complete", "arm": label, "steps": 16})
    summarized(records, targets, "completed", cal)


def run(settings, checkpoint, parts, config_sha256=None):
    target = output_directory(settings)
    development = settings["mode"] == "development"
    if not 0 < settings["wall_seconds"] <= 21_600:
        raise ValueError("The cross-family budget must be bounded")
    deadline = monotonic() + settings["wall_seconds"]
    guard = controlled_gpu_guard(settings)
    with guard.gpu_lock():
        gpu = guard.verify_gpu()
        os.environ.update(CUDA_VISIBLE_DEVICES=gpu["device"]["uuid"], CUBLAS_WORKSPACE_CONFIG=":4096:8",
                          HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
        import torch
        from bank import atomic_output, json_bytes
        from cross_family_host_optimizer import HostMasterOptimizer
        from model import check_memory, configure_precision
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.set_num_threads(8)
        configure_precision()
        torch.manual_seed(0)
        model = AutoModelForCausalLM.from_pretrained(
            checkpoint, local_files_only=True, trust_remote_code=False, use_safetensors=True,
            dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"},
        )
        if model.config.model_type != "mistral" or model.config.attention_dropout != 0:
            raise ValueError("Only the official deterministic Mistral decoder matches this experiment")
        model.requires_grad_(True)
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.train()
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
        shards = json.loads((checkpoint / "model.safetensors.index.json").read_bytes())["weight_map"]
        tokenizer.padding_side = "right"
        torch.cuda.reset_peak_memory_stats()
        check_memory()
        target.mkdir(parents=True)
        atomic_output(target / "input-lock.json", {"gpu": gpu, "dtype": "bf16", "optimizer_dtype": "fp32",
                      "model": settings["model_files"], "checkpoint": checkpoint.as_posix(), "utc": utc(),
                      "config_sha256":config_sha256,"run_id":settings["run_id"]})
        learn = {} if development else json.loads(checked(Path(settings["development_rates"]), settings["development_rates_sha256"]))
        results, reason = [], "worker_error"
        try:
            for optimizer in OPTIMIZERS:
                state = HostMasterOptimizer(model, optimizer)
                for block, (texts, original) in parts.items():
                    state.reset(checkpoint, shards)
                    batch = Batch(tokenizer, texts, torch.device("cuda:0"))
                    raw, fixed = target_bank(model, batch, original)
                    directory = target / optimizer / block
                    directory.mkdir(parents=True)
                    (directory / "target-bank.jsonl").write_bytes(b"".join(json_bytes(item) for item in fixed))
                    if development:
                        with (directory / "scale-probes.jsonl").open("x", encoding="utf-8") as stream:
                            learn[optimizer] = calibration(model, state, checkpoint, shards, batch, raw, fixed,
                                                           settings["development_qwen_rms"], deadline, stream, optimizer)
                    entry = learn[optimizer]
                    if entry is None:
                        results.append({"optimizer": optimizer, "block": block, "status": "initial_scale_unmatched"})
                        continue
                    spec = {"arms": PAIR if development else ALL, "run_id": settings["run_id"],
                            "block": block, "optimizer": optimizer}
                    atomic_output(directory / "calibration.json", {**entry, "epsilon_logS": 1e-6, "epsilon_u": 1e-7})
                    trajectories(model, state, checkpoint, shards, batch, raw, fixed, spec, entry["eta"], directory, deadline)
                    results.append({"optimizer": optimizer, "block": block, "status": "complete", **entry})
                    print(json.dumps(results[-1]), flush=True)
                    del batch
                state.close()
                del state
            reason = "completed" if all(row["status"] == "complete" for row in results) else "initial_scale_unmatched"
        finally:
            if development:
                atomic_output(target / "development-rates.json", learn)
            atomic_output(target / "summary.json", {"status": reason, "results": results, "utc": utc()})
    return 0 if reason in ("completed", "initial_scale_unmatched") else 2


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("config", type=Path)
    cli.add_argument("--execute", action="store_true")
    args = cli.parse_args()
    raw = args.config.read_bytes()
    settings = json.loads(raw)
    path, items = inputs(settings)
    if args.execute:
        raise SystemExit(run(settings, path, items,sha256(raw).hexdigest()))
    print(json.dumps({"status": "inputs_verified", "blocks": {k: [t["row"] for t in v[1]] for k,v in items.items()}}))
