"""Rebuild the fixed-library full-fit reference under the active GPU lock."""

from math import isfinite


def reanchor(targets, raw_scores):
    updated = []
    maximum = 0.
    for target, raw in zip(targets,raw_scores,strict=True):
        archived = target["raw_z0"]
        if not all(isfinite(value) for value in raw):
            raise ValueError("A measured origin log likelihood is nonfinite")
        maximum = max(maximum,*(abs(new-original) for new,original in zip(raw,archived,strict=True)))
        offset = [a-z for a,z in zip(target["a0"],raw,strict=True)]
        updated.append({**target,"raw_z0":raw,"archived_raw_z0":archived,
                        "fixed_offsets_log_pstar_minus_z0":offset})
    return updated,maximum


def full_reference(checkpoint, calibration, blocks, optimizers, names, root, config, deadline, nominal):
    import torch
    from bank import atomic_output, digest, json_bytes
    from fit import Records, fit_arm, summarized
    from model import ModelState, load_qwen, score_block
    from run_adamw_dev import model_state, utc

    references = {}
    for optimizer in optimizers:
        state = (ModelState(load_qwen(checkpoint),"full",None) if optimizer=="sgd"
                 else model_state(checkpoint))
        rate = nominal if optimizer=="sgd" else calibration["eta"]
        parameters = {**calibration,"eta":rate}
        for name in names:
            (spec, _, sequences, tokens, _), archived, _ = blocks[name]
            state.reset()
            raw, seconds = score_block(state,sequences)
            targets, discrepancy = reanchor(archived,raw)
            path = root/optimizer/name
            path.mkdir(parents=True)
            bank = path/"target-bank.jsonl"
            bank.write_bytes(b"".join(json_bytes(row) for row in targets))
            atomic_output(path/"calibration.json",parameters)
            key = {"block":name,"run_id":config["run_id"],"optimizer":optimizer,
                   "condition":"same_device_full","target_hash":digest(bank),
                   "candidate_hash":config["candidate_sha256"]}
            # One origin forward plus two arms with a reset and sixteen updates each.
            limits = {"max_main_updates":32,"max_diagnostic_updates":0,"checkpoint_every":16,
                      "max_forward_equivalent_tokens":131*tokens,"checkpoint_reserve_seconds":105}
            records = Records(path,key,limits,deadline)
            records.reserve("device_origin",tokens,0)
            records.emit("timing",{"operation":"device_origin","seconds":seconds,"archived_max_abs_nats":discrepancy})
            torch.cuda.reset_peak_memory_stats()
            for arm in spec["pair_order"]:
                fit_arm(state,sequences,targets,raw,records,tokens,arm,parameters)
            summarized(records,targets,"completed",parameters)
            receipt = {**key,"status":"completed","archive_origin_max_abs_nats":discrepancy,
                       "traces_sha256":digest(path/"traces.jsonl"),"timing_sha256":digest(path/"timing.jsonl"),
                       "utc":utc()}
            atomic_output(path/"summary.json",receipt)
            print(json_bytes(receipt).decode().strip(),flush=True)
            references[(optimizer,name)] = {"path":path,"targets":targets,"raw":raw,
                                            "rate":rate,"receipt":receipt}
        del state
        torch.cuda.empty_cache()
    return references
