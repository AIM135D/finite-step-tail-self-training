"""Candidate AdamW development fit on the already reserved six D2 banks."""

from __future__ import annotations

from argparse import ArgumentParser
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import monotonic


ARMS = ("W", "E")
PROBE_RATE = 1e-6
RATE_LIMITS = (1e-9, 1e-3)


def utc():
    return datetime.now(timezone.utc).isoformat()


def checked(path: Path, checksum: str) -> bytes:
    data = path.read_bytes()
    if sha256(data).hexdigest() != checksum:
        raise ValueError(f"Pinned input differs: {path}")
    return data


def open_inputs(cfg):
    root = Path(cfg["source_directory"])
    original = json.loads(checked(root / "d2-config.json", cfg["source_config_sha256"]))
    for name, expected in original["source_hashes"].items():
        checked(root / name, expected)
    for phase, h in cfg["new_modules_sha256"].items():
        checked(Path(__file__).with_name(phase), h)
    sys.path.insert(0, str(root))
    from binding import load_inputs

    block, sequences, hashes, audit = load_inputs(original, root, weights=True)
    historical = Path(cfg["historical_fit_directory"])
    targets_raw = checked(historical / "target-bank.jsonl", cfg["target_bank_sha256"])
    timing_raw = checked(historical / "timing.jsonl", cfg["old_timing_sha256"])
    calibration = json.loads(checked(historical / "calibration.json", cfg["old_calibration_sha256"]))
    targets = [json.loads(row) for row in targets_raw.splitlines()]
    if [row["row"] for row in targets] != [row["row"] for row in block["banks"]]:
        raise ValueError("Historical D2 target order does not match the verified development block")
    first = [json.loads(row) for row in timing_raw.splitlines()]
    first = {row["arm"]: row["rms_centered_logit_step"] for row in first
             if row.get("operation") == "main_update" and row.get("step") == 1}
    if set(first) != set(ARMS) or min(first.values()) <= 0:
        raise ValueError("Missing paired nonzero SGD step-one calibration data")
    return Path(original["model"]), sequences, hashes, audit, targets, targets_raw, calibration, first


def model_state(checkpoint):
    import torch
    from model import ModelState, load_qwen
    from cpu_adamw import HostAdamW

    class AdamWState(ModelState):
        def __init__(self):
            super().__init__(load_qwen(checkpoint), "full", None)
            self.host_state = HostAdamW(self.named_trainable)

        def reset(self, preserve_gradients=False):
            if preserve_gradients:
                raise ValueError("Independent AdamW arms do not reuse gradients or moments")
            self.host_state.reset(self.initial)

        def apply(self, eta):
            self.host_state.step(eta)
            sizes = torch.stack([torch.linalg.vector_norm(p.detach()) for p in self.params])
            if not bool(torch.isfinite(sizes).all()):
                raise RuntimeError("AdamW produced a nonfinite parameter")

        def restore(self, saved):
            raise ValueError("This bounded fresh pilot cannot resume an old SGD-format checkpoint without AdamW moments")

    return AdamWState()


def choose_rate(records, state, sequences, targets, raw, first_sgd, tokens):
    import torch
    from budget import common_step_size
    from fit import group_measure, mean_loss, rms_delta
    from model import accumulate, score_block

    rate = PROBE_RATE
    for attempt in range(1, 4):
        current = {}
        for arm in ARMS:
            state.reset()
            records.reserve("adamw_first_step_probe", 2 * tokens, tokens, units=1, arm=arm, eta=rate)
            before = group_measure(raw, targets, arm)
            grad = accumulate(state, sequences, [row["residual"] for row in before], raw)
            state.apply(rate)
            torch.cuda.synchronize()
            state.clear_gradients()
            updated, _ = score_block(state, sequences)
            maximum, rms = rms_delta(updated, raw)
            row = {"operation": "adamw_first_step_probe", "arm": arm, "eta": rate, "attempt": attempt,
                   "maximum_centered_logit_delta": maximum, "rms": rms,
                   "reference_rms": first_sgd[arm], "rms_ratio": rms / first_sgd[arm],
                   "loss_change": mean_loss(group_measure(updated, targets, arm)) - mean_loss(before),
                   "raw_after": updated, **grad}
            records.emit("numerics", row)
            current[arm] = row
        if all(.85 <= x["rms_ratio"] <= 1.15 and x["maximum_centered_logit_delta"] <= 2
               and x["loss_change"] <= 1e-6 for x in current.values()):
            return rate, {arm: current[arm]["rms_ratio"] for arm in ARMS}
        scale = common_step_size([first_sgd[arm] for arm in ARMS], [current[arm]["rms"] for arm in ARMS])
        if scale is None or not RATE_LIMITS[0] <= rate * scale <= RATE_LIMITS[1]:
            break
        new = rate * scale
        if abs(new - rate) <= 1e-12 * rate:
            break
        rate = new
    return None, {}


def run(cfg, inp, config_file):
    from launch import gpu_lock, verify_gpu

    checkpoint, sequences, hashes, audit, targets, target_bytes, old_calibration, first = inp
    output = Path(cfg["output"])
    if os.name != "nt" or output.drive.casefold() != "d:":
        raise ValueError("This workload needs the verified D drive of the workstation")
    started = monotonic()
    with gpu_lock():
        hardware = verify_gpu()
        os.environ.update(CUDA_VISIBLE_DEVICES=hardware["device"]["uuid"], CUBLAS_WORKSPACE_CONFIG=":4096:8",
                          HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
        import torch
        from bank import atomic_output
        from fit import Records, StopRun, fit_arm, summarized
        from model import check_memory, configure_precision, memory, score_block

        configure_precision()
        torch.manual_seed(0)
        torch.set_num_threads(cfg["host_threads"])
        output.mkdir(parents=True)
        (output / "target-bank.jsonl").write_bytes(target_bytes)
        state = model_state(checkpoint)
        check_memory()
        token_count = audit["processed_tokens"]
        raw = [x["raw_z0"] for x in targets]
        keys = {"run_id": cfg["run_id"], "block": "D2", "split": "development", "optimizer": "AdamW_CPU_FP32",
                "target_hash": sha256(target_bytes).hexdigest()}
        limits = {"max_main_updates": 32, "max_diagnostic_updates": 6,
                  "max_forward_equivalent_tokens": cfg["token_cap"], "checkpoint_every": 16,
                  "checkpoint_reserve_seconds": 100}
        records = Records(output, keys, limits, started + cfg["wall_seconds"] - 20)
        atomic_output(output / "input-lock.json", {**keys, "config_sha256": sha256(config_file.read_bytes()).hexdigest(),
                      "weights": hashes, "hardware": hardware, "first_step_sgd_rms": first,
                      "torch": torch.__version__, "host_threads": cfg["host_threads"], "utc": utc()})
        records.reserve("identical_initial_forward", token_count, 0)
        if score_block(state, sequences)[0] != raw:
            raise ValueError("The common frozen response scores did not replay exactly")
        rate, ratios = choose_rate(records, state, sequences, targets, raw, first, token_count)
        if rate is None:
            atomic_output(output / "summary.json", {"status": "scale_unmatched", "utc": utc(), "memory": memory()})
            return 2
        calibration = {**old_calibration, "eta": rate, "adamw_initial_rms_ratios": ratios,
                       "same_common_start": True, "beta1": .9, "beta2": .999,
                       "epsilon": 1e-8, "weight_decay": .01}
        atomic_output(output / "calibration.json", calibration)
        print(json.dumps({"status": "both_first_steps_matched", "eta": rate, "ratios": ratios}), flush=True)
        status = "worker_error"
        try:
            for arm in ARMS:
                fit_arm(state, sequences, targets, raw, records, token_count, arm, calibration)
            status = "completed"
        except StopRun as stop:
            status = str(stop)
        finally:
            summarized(records, targets, status, calibration)
            atomic_output(output / "summary.json", {"status": status, "arm_steps": {a: records.last_step(a) for a in ARMS},
                          "elapsed_seconds": monotonic() - started, "memory": memory(), "utc": utc()})
        return 0 if status == "completed" else 2


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--execute-development", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_bytes())
    inputs = open_inputs(cfg)
    if not args.execute_development:
        print(json.dumps({"status": "inputs_verified", "targets": [x["row"] for x in inputs[4]],
                          "tokens": inputs[3]["processed_tokens"], "sgd_first_rms": inputs[-1]}))
    else:
        if cfg["wall_seconds"] > 1_800 or cfg["token_cap"] > 1_200_000 or not 1 <= cfg["host_threads"] <= 16:
            raise ValueError("Configuration exceeds the bounded development runner limits")
        raise SystemExit(run(cfg, inputs, args.config))
