"""Run the two-rank, two-optimizer initial-displacement comparison."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isfinite, log, sqrt
import os
from pathlib import Path
import sys
from time import monotonic

from budget import common_step_size
from run_adamw_dev import checked, utc
from runtime_paths import bound_input, controlled_gpu_guard, output_directory


ARMS = ("W", "E")
BLOCKS = ("H1", "H2", "H3", "H4")
OPTIMIZERS = ("sgd", "adamw")
RANKS = (8, 32)
NOMINAL = 1e-5
LOW_RATE, HIGH_RATE = 1e-10, .02048
MAX_TRIALS = 4


def bind(config):
    root = Path(config["capacity_source"])
    checked(root / "diagnose_lora.py", config["capacity_diagnostic_sha256"])
    wrapper = Path(config["d2_source"])
    old = json.loads(checked(wrapper / "d2-config.json", config["d2_config_sha256"]))
    for name, checksum in old["source_hashes"].items():
        checked(wrapper / name, checksum)
    sys.path[:0] = [str(wrapper), str(root)]
    from bank import encode_block, load_tokenizer, read_joined, text_sha, verify_model

    checkpoint = Path(config["checkpoint"])
    hashes = verify_model(checkpoint, weights=True)
    split = json.loads(checked(bound_input(config,old,"split_manifest"), old["split_sha256"]))
    if {k: v for k, v in hashes.items() if not k.endswith(".safetensors")} != split["model_metadata_hashes"]:
        raise ValueError("Restored checkpoint tokenizer and configuration must match the original bytes")
    tokenizer = load_tokenizer(checkpoint)
    if tokenizer.eos_token_id != 151645 or text_sha(tokenizer.chat_template) != split["chat_template_sha256"]:
        raise ValueError("The frozen tokenizer or EOS changed")
    control = Path(config["adamw_full_directory"])
    finished = json.loads(checked(control / "summary.json", config["adamw_summary_sha256"]))
    replacement_receipt = json.loads(checked(Path(config["adamw_matrix_completion_path"]), config["adamw_matrix_completion_sha256"]))
    if (replacement_receipt["status"] != "raw_matrix_complete" or replacement_receipt["updates"] != 320
            or replacement_receipt["source"]["terminal_receipt_sha256"] != config["adamw_summary_sha256"]
            or replacement_receipt["controller_status"] != finished["status"]
            or finished["main_updates_attempted"] != 320 or len(finished["completed_blocks"]) != 4):
        raise ValueError("Full-parameter AdamW receipt does not verify all completed training trajectories")
    questions = read_joined(bound_input(config,old,"bank"),bound_input(config,old,"labels"))
    raw_split = {item["id"]: item for item in split["blocks"]}
    by_id = {}
    for name in BLOCKS:
        expected = config["first_step_evidence"][name]
        record = json.loads(checked(control / name / "calibration.json", expected["adamw_calibration_sha256"]))
        original = [
            json.loads(line) for line in checked(Path(expected["original_bank"]), expected["original_bank_sha256"]).splitlines()
        ]
        if name == "H1":
            calibration = record
        elif record != calibration:
            raise ValueError("Fixed AdamW calibration changed across reset blocks")
        spec, banks = expected["block_spec"], raw_split[name]["banks"]
        if spec["rows"] != [bank["row"] for bank in banks] or spec["rows"] != [row["row"] for row in original]:
            raise ValueError("Original response groups changed in a reset block")
        sequences = encode_block(raw_split[name], questions, tokenizer)
        tokens = sum(seq.length - 1 for group in sequences for seq in group)
        responses = [[s.response_sha for s in group] for group in sequences]
        if [t["response_ids"] for t in original] != responses or tokens + 30 != spec["sequence_input_tokens_upper"]:
            raise ValueError("Restored model inputs do not reproduce the fixed library")
        records = [json.loads(line) for line in checked(control / name / "target-bank.jsonl", expected["adamw_targets_sha256"]).splitlines()]
        for left, right in zip(original, records, strict=True):
            if (left["row"] != right["row"] or left["raw_z0"] != right["raw_z0"]
                    or any(left["targets"][arm] != right["targets"][arm] for arm in ARMS)):
                raise ValueError("Original SGD and AdamW arm targets differ")
        by_id[name] = ((spec, banks, sequences, tokens, [t["raw_z0"] for t in original]), original, record)
    return checkpoint, hashes, calibration, by_id, control


def trace_rms(path, rows, raw, info, rate):
    from fit import rms_delta

    traces = [json.loads(x) for x in checked(path / "traces.jsonl", info["traces_sha256"]).splitlines()]
    timing = [json.loads(x) for x in checked(path / "timing.jsonl", info["timing_sha256"]).splitlines()]
    measured = {}
    for arm in ARMS:
        step_zero = [x for x in traces if x["arm"] == arm and x["step"] == 0]
        step_one = [x for x in traces if x["arm"] == arm and x["step"] == 1]
        update, = [x for x in timing if x["operation"] == "main_update" and x["arm"] == arm and x["step"] == 1]
        if ([v["row"] for v in step_zero] != rows or [v["row"] for v in step_one] != rows
                or [v["raw_sequence_log_likelihoods"] for v in step_zero] != raw or update["eta"] != rate):
            raise ValueError("Reference reset, row IDs or nominal rate differ")
        rms = rms_delta([x["raw_sequence_log_likelihoods"] for x in step_one], raw)[1]
        if abs(rms - update["rms_centered_logit_step"]) > 1e-10 or not rms > 0:
            raise ValueError("Reference RMS cannot be reproduced from raw scores")
        measured[arm] = rms
    return measured


def use_adamw(state):
    import torch

    opt = torch.optim.AdamW(state.params, lr=NOMINAL, betas=(.9, .999), eps=1e-8,
                            weight_decay=.01, foreach=False, fused=False)
    reset_parameters = state.reset

    def reset(preserve_gradients=False):
        if preserve_gradients:
            raise ValueError("Independent AdamW resets require fresh gradients and optimizer moments")
        reset_parameters()
        opt.state.clear()

    def apply(eta):
        opt.param_groups[0]["lr"] = eta
        opt.step()
        if not bool(torch.isfinite(torch.stack([torch.linalg.vector_norm(p) for p in state.params])).all()):
            raise ValueError("Adapter AdamW produced a nonfinite weight")

    state.reset = reset
    state.apply = apply
    return state


def probe(state, records, sequences, targets, raw, tokens, arm, rate):
    from fit import group_measure, mean_loss, rms_delta
    from model import accumulate, score_block

    state.reset()
    records.reserve("alignment_probe", 2 * tokens, tokens, units=1, eta=rate, arm=arm)
    initial = group_measure(raw, targets, arm)
    stats = accumulate(state, sequences, [v["residual"] for v in initial], raw)
    state.apply(rate)
    state.clear_gradients()
    after, seconds = score_block(state, sequences)
    maximum, rms = rms_delta(after, raw)
    difference = mean_loss(group_measure(after, targets, arm)) - mean_loss(initial)
    result = {"arm": arm, "eta": rate, "rms": rms, "maximum": maximum, "loss_difference": difference,
              "stable": all(map(isfinite, (rms, maximum, difference))) and maximum <= 2 and difference <= 1e-6,
              "real_first_step_scores": after, "forward_seconds": seconds, "gradient": stats}
    records.emit("numerics", result)
    return result


def aligned_parameters(state, records, sequences, targets, raw, tokens, full, nominal):
    baseline = [full[a] for a in ARMS]
    step = NOMINAL
    candidate = [nominal[a] for a in ARMS]
    for trial in range(MAX_TRIALS):
        factor = common_step_size(baseline, candidate)
        if factor is None:
            # If local ratios disagree, test their geometric centre before declaring infeasibility.
            if any(not x > 0 for x in candidate):
                return None
            factor = sqrt((baseline[0] / candidate[0]) * (baseline[1] / candidate[1]))
        proposed = min(HIGH_RATE, max(LOW_RATE, step * factor))
        if trial and abs(log(proposed / step)) < .005:
            return None
        measurements = {a: probe(state, records, sequences, targets, raw, tokens, a, proposed) for a in ARMS}
        ratios = {a: measurements[a]["rms"] / full[a] for a in ARMS}
        valid = all(x["stable"] for x in measurements.values())
        accepted = valid and all(.85 <= x <= 1.15 for x in ratios.values())
        records.emit("numerics", {"operation": "alignment_pair", "trial": trial + 1, "eta": proposed,
                                  "ratios": ratios, "accepted": accepted, "stable": valid})
        if accepted:
            return {"eta": proposed, "initial_rms_ratios": ratios, "full_initial_rms": full,
                    "nominal_initial_rms": nominal, "real_first_step_replayed": True}
        step = proposed
        candidate = [measurements[a]["rms"] for a in ARMS]
        if not valid:
            candidate = [max(x, 2 * ref) for ref, x in zip(baseline, candidate, strict=True)]
    return None


def selected_cells(config):
    optimizers, ranks, split = config["optimizers"], config["ranks"], config["blocks"]
    if not split or not set(split) <= set(BLOCKS) or len(set(split)) != len(split):
        raise ValueError("Unexpected reset blocks")
    if not set(optimizers) <= set(OPTIMIZERS) or not set(ranks) <= set(RANKS):
        raise ValueError("Unexpected optimizer or rank")
    return optimizers, ranks, split


def verify_origin(config_path, config, assets):
    """Compare the actual zero-B score origin with the immutable full-fit origin."""
    from bank import atomic_output, digest
    from diagnose_lora import initialize

    checkpoint, hashes, _, blocks, _ = assets
    _, ranks, split = selected_cells(config)
    planned = Path(config["output"])
    output = output_directory({**config, "output":str(planned.with_name(planned.name+"-origin"))})
    guard = controlled_gpu_guard(config)
    with guard.gpu_lock():
        hw = guard.verify_gpu()
        os.environ.update(CUDA_VISIBLE_DEVICES=hw["device"]["uuid"], CUBLAS_WORKSPACE_CONFIG=":4096:8",
                          HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
        import torch
        from model import configure_precision, score_block

        configure_precision()
        torch.manual_seed(0)
        entries, prefixes = [], {}
        for rank in ranks:
            state, prefix = initialize(checkpoint,"all_lora",rank,prefixes)
            if prefix != config["nested_rank8_initialization"]:
                raise ValueError("LoRA A initialization differs from the frozen rank-8 subspace")
            for name in split:
                job, targets, _ = blocks[name]
                _, _, sequences, _, raw = job
                observed, seconds = score_block(state,sequences)
                difference = max(abs(a-b) for x,y in zip(observed,raw,strict=True)
                                 for a,b in zip(x,y,strict=True))
                entries.append({"block":name,"rank":rank,"exact":observed==raw,
                                "max_abs_nats":difference,"seconds":seconds,
                                "rows":[t["row"] for t in targets],"raw_sequence_log_likelihoods":observed})
            del state
            torch.cuda.empty_cache()
        exact = all(row["exact"] for row in entries)
        report = {"status":"origin_matches" if exact else "origin_differs","blocks":entries,
                  "scope":"zero-B forward scores only","config_sha256":digest(config_path),
                  "model":hashes,"gpu":hw,"torch":torch.__version__,"utc":utc()}
        output.mkdir(parents=True)
        atomic_output(output/"summary.json",report)
        print(json.dumps({"status":report["status"],"receipt":str(output/"summary.json")}),flush=True)
    return 0 if exact else 2


def run(config_path, config, assets):
    from bank import atomic_output, digest, json_bytes
    from diagnose_lora import initialize

    checkpoint, hashes, adamw_cal, blocks, adamw_full = assets
    output = output_directory(config)
    started = monotonic()
    deadline = started + config["wall_seconds"] - 25
    optimizers, ranks, split = selected_cells(config)
    done, prefixes = [], {}
    tokens_left = config["maximum_forward_equivalent_tokens"]
    guard = controlled_gpu_guard(config)
    with guard.gpu_lock():
        hw = guard.verify_gpu()
        os.environ.update(CUDA_VISIBLE_DEVICES=hw["device"]["uuid"], CUBLAS_WORKSPACE_CONFIG=":4096:8",
                          HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
        import torch
        from fit import Records, StopRun, fit_arm, summarized
        from model import configure_precision, memory

        configure_precision()
        torch.manual_seed(0)
        output.mkdir(parents=True)
        same_device = config.get("same_device_full_reference",False)
        comparison = "same_device" if same_device else "archived_exact_origin"
        atomic_output(output / "input-lock.json", {"config": digest(config_path), "model": hashes,
                      "gpu": hw, "torch": torch.__version__, "comparison":comparison,"utc": utc()})
        local = {}
        if same_device:
            from controlled_local_reference import full_reference

            torch.set_num_threads(8)
            local = full_reference(checkpoint,adamw_cal,blocks,optimizers,split,output/"full-reference",
                                   config,deadline,NOMINAL)
        for optimizer in optimizers:
            for rank in ranks:
                state, prefix = initialize(checkpoint, "all_lora", rank, prefixes)
                if prefix != config["nested_rank8_initialization"]:
                    raise ValueError("LoRA A initialization differs from the frozen rank-8 subspace")
                if optimizer == "adamw":
                    state = use_adamw(state)
                for name in split:
                    if monotonic() >= deadline - 180:
                        raise StopRun("no_time_for_next_block")
                    job, prior, _ = blocks[name]
                    spec, _, sequences, tokens, raw = job
                    rows = [t["row"] for t in prior]
                    targets = prior
                    info = config["first_step_evidence"][name]
                    if same_device:
                        reference = local[(optimizer,name)]
                        raw, targets = reference["raw"],reference["targets"]
                        full = trace_rms(reference["path"],rows,raw,reference["receipt"],reference["rate"])
                        nominal = None
                    elif optimizer == "sgd":
                        full = trace_rms(Path(info["full_sgd"]["path"]), rows, raw, info["full_sgd"], NOMINAL)
                        control = info[f"sgd_r{rank}"]
                        nominal = trace_rms(Path(control["path"]), rows, raw, control, NOMINAL)
                    else:
                        full = trace_rms(adamw_full / name, rows, raw, info["full_adamw"], adamw_cal["eta"])
                        nominal = None
                    checksum_bytes = b"".join(json_bytes(t) for t in targets)
                    proper = output / optimizer / f"r{rank}" / name
                    proper.mkdir(parents=True)
                    cells = ["aligned"] if nominal is not None else ["nominal", "aligned"]
                    for cell in cells:
                        subfolder = proper / cell
                        subfolder.mkdir()
                        torch.cuda.reset_peak_memory_stats()
                        t0 = monotonic()
                        bank = subfolder / "target-bank.jsonl"
                        bank.write_bytes(checksum_bytes)
                        key = {"block": name, "run_id": config["run_id"], "optimizer": optimizer, "rank": rank,
                               "condition": cell, "target_hash": digest(bank), "candidate_hash": config["candidate_sha256"]}
                        limits = {"max_main_updates": 32, "max_diagnostic_updates": 2 * MAX_TRIALS,
                                  "max_forward_equivalent_tokens": tokens_left, "checkpoint_every": 16,
                                  "checkpoint_reserve_seconds": 55}
                        records = Records(subfolder, key, limits, deadline)
                        selection = {"eta": NOMINAL, "full_initial_rms": full}
                        if cell == "aligned":
                            selection = aligned_parameters(state, records, sequences, targets, raw, tokens, full, nominal)
                        status = "alignment_unavailable"
                        ratios = None
                        if selection is not None:
                            calibration = {**adamw_cal, **selection}
                            atomic_output(subfolder / "calibration.json", calibration)
                            try:
                                for arm in spec["pair_order"]:
                                    fit_arm(state, sequences, targets, raw, records, tokens, arm, calibration)
                                status = "completed"
                            except StopRun as stop:
                                if not str(stop).startswith("D2_divergence"):
                                    raise
                                status = str(stop)
                            summarized(records, targets, status, calibration)
                            updates = [x for x in records.read("timing") if x["operation"] == "main_update" and x["step"] == 1]
                            ratios = {x["arm"]: x["rms_centered_logit_step"] / full[x["arm"]] for x in updates}
                            if cell == "aligned" and status == "completed" and (
                                set(ratios) != set(ARMS) or any(not .85 <= x <= 1.15 for x in ratios.values())
                            ):
                                raise ValueError("The actual first step did not replay in the accepted alignment interval")
                        if cell == "nominal":
                            updates = [x for x in records.read("timing") if x["operation"] == "main_update" and x["step"] == 1]
                            nominal = {x["arm"]: x["rms_centered_logit_step"] for x in updates}
                        billed = sum(x["forward_equivalent_tokens"] for x in records.charges)
                        tokens_left -= billed
                        receipt = {**key, "status": status, "config": selection, "elapsed_seconds": monotonic() - t0,
                                   "actual_initial_rms_ratios": ratios,
                                   "forward_equivalent_tokens": billed, "memory": memory(), "utc": utc()}
                        atomic_output(subfolder / "summary.json", receipt)
                        done.append(receipt)
                        print(json.dumps(receipt), flush=True)
                if optimizer == "adamw":
                    del state.apply
                    del state.reset
                del state
                torch.cuda.empty_cache()
        atomic_output(output / "summary.json", {"status": "completed_matrix", "cells": done,
                      "comparison":comparison,"elapsed_seconds": monotonic() - started, "utc": utc()})
    return 0


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("config", type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--execute-matrix", action="store_true")
    mode.add_argument("--verify-origin", action="store_true")
    args = cli.parse_args()
    cfg = json.loads(args.config.read_bytes())
    assets = bind(cfg)
    if args.execute_matrix:
        raise SystemExit(run(args.config, cfg, assets))
    if args.verify_origin:
        raise SystemExit(verify_origin(args.config, cfg, assets))
    print(json.dumps({"status": "inputs_verified", "blocks": list(assets[3]), "rank_choices": cfg["ranks"]}))
