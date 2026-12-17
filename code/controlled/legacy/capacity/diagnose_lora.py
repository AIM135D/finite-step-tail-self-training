"""Measure the preregistered single-step LoRA scales on the D2 development block."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import monotonic


PROFILES = (("last2_r8", "last2_lora", 8), ("all_r8", "all_lora", 8), ("all_r32", "all_lora", 32))
ETA = 1e-5
D2_CONFIG = "2aa1a16ebecad0b6aea23023042e08093ede4371641115b3615d352e6ff60d50"
D2_TARGETS = "532830f788d79e5d24e6a9faa0255f4fa7bf1a21959bf590485e2f8bd6e773d3"
D2_CALIBRATION = "20806b1ba6d3c95d1fcb31ec6cd833543306bde23071b7ae176f7696d559e6bc"


def verified(path, checksum):
    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() != checksum:
        raise ValueError(f"Frozen input changed: {path}")
    return raw


def utc():
    return datetime.now(timezone.utc).isoformat()


def prepare(config):
    if config["profiles"] != [p[0] for p in PROFILES] or config["maximum_updates"] != 24:
        raise ValueError("The only supported diagnostic is the three preregistered LoRA profiles")
    source = Path(config["d2_source"])
    saved_run = Path(config["d2_run"])
    d2 = json.loads(verified(source / "d2-config.json", D2_CONFIG))
    for name, expected in d2["source_hashes"].items():
        verified(source / name, expected)
    sys.path.insert(0, str(source))
    from binding import load_inputs
    from objective import normalize
    import numpy as np

    block, sequences, model_hashes, audit = load_inputs(d2, source, weights=True)
    calibration = json.loads(verified(saved_run / "calibration.json", D2_CALIBRATION))
    targets = list(map(json.loads, verified(saved_run / "target-bank.jsonl", D2_TARGETS).splitlines()))
    if [row["row"] for row in block["banks"]] != [row["row"] for row in targets] or calibration["eta"] != ETA:
        raise ValueError("The frozen D2 origin or common learning rate changed")
    for row in targets:
        log_w, log_e = (np.asarray(row["targets"][arm]) for arm in ("W", "E"))
        row["targets"]["C"] = normalize(np.logaddexp(log_w, log_e)).tolist()
    return Path(d2["model"]), model_hashes, calibration, sequences, targets, audit


def initialize(checkpoint, capacity, rank, reference):
    import model

    model.LORA_RANK = rank
    state = model.ModelState(model.load_qwen(checkpoint), capacity, 17)
    current = {}
    for name in state.adapters:
        adapter = state.model.get_submodule(name)
        prefix = adapter.a[:8].detach().cpu().numpy().tobytes()
        current[name] = sha256(prefix).hexdigest()
        if name in reference and reference[name] != current[name]:
            raise ValueError(f"The shared rank-8 rows changed at {name}")
        if tuple(adapter.a.shape)[0] != rank or adapter.b.detach().count_nonzero().item() != 0:
            raise ValueError(f"The requested rank or zero-B initialization failed at {name}")
    reference.update(current)
    return state, current


def probe(state, sequences, targets, raw, arm, eta, meter, deadline):
    from fit import group_measure, rms_delta
    from model import accumulate, score_block

    charge = 4 * meter["tokens_per_scoring"]
    if meter["updates"] >= 24 or meter["tokens"] + charge > 600_000 or monotonic() > deadline - 30:
        raise RuntimeError("The fixed diagnostic limit was reached")
    meter["updates"] += 1
    meter["tokens"] += charge
    state.reset()
    measured = group_measure(raw, targets, arm)
    gradient = accumulate(state, sequences, [r["residual"] for r in measured], raw)
    state.apply(eta)
    state.clear_gradients()
    scores, elapsed = score_block(state, sequences)
    maximum, rms = rms_delta(scores, raw)
    record = {"arm": arm, "eta": eta, "max_centered": maximum, "centered_rms": rms,
              "raw_after_step": scores, "score_seconds": elapsed, "gradient": gradient, "utc": utc()}
    return record


def geometry(readouts, targets, tolerance):
    from fit import from_scores

    left, right = [readouts[arm]["raw_after_step"] for arm in ("W", "E")]
    scores = from_scores(left, right, targets, tolerance)
    weighted = [row["fisher"]["inner_product"] for row in scores]
    return {"pairs": scores, "positive_mean_weighted_direction": sum(weighted) > 0,
            "resolved_weighted_pairs": sum(row["fisher"]["above_replay_error"] for row in scores)}


def run(config_path, config, inputs):
    from launch import gpu_lock, verify_gpu

    checkpoint, model_hashes, tolerance, sequences, targets, input_audit = inputs
    output = Path(config["output"])
    if os.name != "nt" or output.drive.upper() != "D:" or not 60 <= config["maximum_seconds"] <= 1_200:
        raise ValueError("Invalid workstation diagnostic location or duration")
    started = monotonic()
    meter = {"updates": 0, "tokens": 0, "tokens_per_scoring": input_audit["processed_tokens"]}
    prefixes, results = {}, {}
    with gpu_lock():
        hardware = verify_gpu()
        output.mkdir(parents=True)
        os.environ.update(CUDA_VISIBLE_DEVICES=hardware["device"]["uuid"], CUBLAS_WORKSPACE_CONFIG=":4096:8",
                          HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                          OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        import torch
        from bank import atomic_output, digest
        from model import check_memory, configure_precision, memory, score_block

        configure_precision()
        torch.cuda.reset_peak_memory_stats()
        raw = [row["raw_z0"] for row in targets]
        deadline = started + config["maximum_seconds"] - 15
        atomic_output(output / "input-lock.json", {"config_sha256": digest(config_path), "script_sha256": digest(__file__),
                      "hardware": hardware, "data": input_audit, "pinned_model": model_hashes,
                      "d2_targets_sha256": D2_TARGETS, "d2_calibration_sha256": D2_CALIBRATION,
                      "fixed_eta": ETA, "seed": 17, "multiplicative_factor": 1, "utc": utc()})
        print(json.dumps({"status": "gpu_lock_acquired", "utc": utc()}), flush=True)
        status = "completed"
        try:
            for name, depth, rank in PROFILES:
                state, hashes = initialize(checkpoint, depth, rank, prefixes)
                meter["tokens"] += meter["tokens_per_scoring"]
                baseline, _ = score_block(state, sequences)
                if baseline != raw:
                    raise ValueError("Zero-B adapter did not reproduce the source-model origin")
                original = {arm: probe(state, sequences, targets, raw, arm, ETA, meter, deadline) for arm in ("C", "W", "E")}
                original["C_half"] = probe(state, sequences, targets, raw, "C", ETA / 2, meter, deadline)
                results[name] = {"depth": depth, "rank": rank, "A_prefix_sha256": hashes, "fixed_eta": original,
                                 "fixed_eta_pair": geometry(original, targets, tolerance),
                                 "memory": check_memory(), "matched_eta": None}
                del state
                torch.cuda.empty_cache()
            rms_ref = results["all_r8"]["fixed_eta"]["C"]["centered_rms"]
            for name, depth, rank in PROFILES:
                item = results[name]
                native_rms = item["fixed_eta"]["C"]["centered_rms"]
                if native_rms <= 0 or rms_ref <= 0:
                    continue
                ratio = rms_ref / native_rms
                if not 1 / 64 <= ratio <= 64:
                    continue
                if ratio == 1:
                    matched = item["fixed_eta"]
                    pair = item["fixed_eta_pair"]
                else:
                    state, hashes = initialize(checkpoint, depth, rank, prefixes)
                    if hashes != item["A_prefix_sha256"]:
                        raise ValueError("Matched-step adapter did not share the same initialization")
                    meter["tokens"] += meter["tokens_per_scoring"]
                    if score_block(state, sequences)[0] != raw:
                        raise ValueError("The matched-step baseline changed")
                    eta = ETA * ratio
                    matched = {arm: probe(state, sequences, targets, raw, arm, eta, meter, deadline) for arm in ("C", "W", "E")}
                    matched["C_half"] = probe(state, sequences, targets, raw, "C", eta / 2, meter, deadline)
                    pair = geometry(matched, targets, tolerance)
                    check_memory()
                    del state
                    torch.cuda.empty_cache()
                observed = matched["C"]["centered_rms"] / rms_ref
                item["matched_eta"] = {"ratio_eta": ratio, "observed_rms_ratio": observed,
                                       "within_preregistered_range": .8 <= observed <= 1.25,
                                       "probes": matched, "direction": pair}
        except Exception:
            status = "worker_error"
            raise
        finally:
            atomic_output(output / "summary.json", {"status": status, "diagnostic_updates": meter["updates"],
                          "forward_equivalent_tokens": meter["tokens"],
                          "profiles": results, "utc": utc(), "elapsed_seconds": monotonic() - started,
                          "memory": memory()})
    return 0


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--verify-inputs", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_bytes())
    inputs = prepare(config)
    if args.verify_inputs:
        print(json.dumps({"status": "inputs_verified", "profiles": config["profiles"], "causal_tokens": inputs[-1]["processed_tokens"],
                          "frozen_eta": ETA, "utc": utc()}))
        return 0
    return run(args.config, config, inputs)


if __name__ == "__main__":
    raise SystemExit(main())
