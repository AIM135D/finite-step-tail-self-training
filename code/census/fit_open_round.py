"""Fit one recursion round on frozen complete mathematical rollouts."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from random import Random
import sys
from time import monotonic

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from open_rollouts import configure, format_prompt, utc
from open_train_objectives import TrainingTarget, categorical_residual, focal_grpo_token_loss, target_for_arm
from runtime_paths import output_directory
from score_census_bank import sha, verify


MATRIX_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def adapter_fingerprint(trainable):
    signature = sha256()
    for param in trainable:
        signature.update(str(tuple(param.shape)).encode("ascii"))
        signature.update(param.detach().cpu().contiguous().numpy().tobytes())
    return signature.hexdigest()


def read_groups(cfg):
    path = Path(cfg["frozen_rollout_evidence"])
    verify(path, cfg["frozen_rollout_sha256"])
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    expected = cfg.get("training_qids") or [f"train:{i}" for i in cfg["training_rows"]]
    if [row["qid"] for row in rows] != expected or len(set(expected)) != len(expected):
        raise ValueError("Only the registered training prompts can be fit")
    if "prm_verifier_agreement" in cfg:
        from score_open_round import pool_agreement

        diagnostic = Path(cfg["prm_verifier_agreement"])
        verify(diagnostic,cfg["prm_verifier_agreement_sha256"])
        for row, recorded in zip(rows,diagnostic.read_bytes().splitlines(),strict=True):
            observed = json.loads(recorded)
            if observed != pool_agreement(row):
                raise ValueError("Training-pool agreement does not match the scored candidates")
            row["prm_verifier_agreement"] = observed
    valid, dropped = [], Counter()
    for row in rows:
        replies = row["responses"]
        if len(replies) != 8:
            raise ValueError("The training pool must contain exactly eight samples")
        if any(not candidate["stop"] or not candidate["text"].strip() for candidate in replies):
            dropped["incomplete_pool"] += 1
            continue
        if row.get("eligible_pool") is False:
            dropped["reward_token_budget"] += 1
            continue
        scores = [candidate["reward"] for candidate in replies]
        if not all(math.isfinite(s) and 0 <= s <= 1 for s in scores):
            raise ValueError("Each complete response must have a finite pinned PRM score")
        valid.append(row)
    return valid, dropped


def load_policy(cfg):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    precision = {"bf16": torch.bfloat16, "fp32": torch.float32}[cfg.get("precision", "bf16")]
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model"], local_files_only=True, trust_remote_code=False, use_safetensors=True,
        dtype=precision, device_map={"": "cuda:0"}, attn_implementation="sdpa",
    )
    model.config.use_cache = False
    if cfg.get("adapter"):
        adapted = PeftModel.from_pretrained(model, cfg["adapter"], is_trainable=True, local_files_only=True,
                                            autocast_adapter_dtype=True)
    else:
        adapted = get_peft_model(model, LoraConfig(r=cfg["rank"], lora_alpha=cfg["rank"],
                                  lora_dropout=0., init_lora_weights=True, bias="none",
                                  target_modules=list(MATRIX_MODULES), task_type="CAUSAL_LM"))
    trainable = [param for param in adapted.parameters() if param.requires_grad]
    actual = {name.rsplit(".", 3)[0].rsplit(".", 1)[-1]
              for name, param in adapted.named_parameters() if param.requires_grad}
    locations = [name for name, submodule in adapted.named_modules() if hasattr(submodule, "lora_A")]
    expected = adapted.get_base_model().config.num_hidden_layers * len(MATRIX_MODULES)
    if not trainable or not all(p.dtype == torch.float32 for p in trainable) or len(locations) != expected:
        raise ValueError("Expected FP32, all-layer adapters with all seven projections")
    if actual != set(MATRIX_MODULES):
        raise ValueError("Unexpected trainable projection set")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    adapted.eval()
    tok = AutoTokenizer.from_pretrained(cfg["model"], local_files_only=True, trust_remote_code=False)
    return adapted, tok, trainable


def selected_log_probabilities(model, hidden, labels):
    import torch
    from torch.utils.checkpoint import checkpoint

    def block_logprob(hidden, targets):
        logits = model.lm_head(hidden).float()
        peak, index = logits.max(dim=-1, keepdim=True)
        centered = logits - peak
        selected = centered.gather(-1, targets.view(-1, 1)).squeeze(-1)
        other = centered.scatter(-1, index, -torch.inf)
        return selected - torch.log1p(other.exp().sum(-1, dtype=torch.float64))

    output = []
    for segment, targets in zip(hidden.split(48), labels.split(48), strict=True):
        logprob = (checkpoint(block_logprob, segment, targets, use_reentrant=False)
                   if torch.is_grad_enabled() else block_logprob(segment, targets))
        output.append(logprob)
    return torch.cat(output)


def causal_tokens(model, prompt, reply):
    import torch

    underlying = model.get_base_model() if hasattr(model, "get_base_model") else model
    device = underlying.lm_head.weight.device
    user_and_reply = torch.tensor([prompt + reply[:-1]], device=device, dtype=torch.long)
    labels = torch.tensor(reply, device=device, dtype=torch.long)
    decoder = underlying.model(input_ids=user_and_reply, use_cache=False).last_hidden_state[0, len(prompt)-1:]
    if decoder.size(0)!=labels.size(0):
        raise ValueError("Response causal shift is invalid")
    return selected_log_probabilities(underlying,decoder,labels)


def packed_tokens(model, prompt, replies):
    import torch

    if len(replies)==1:
        return [causal_tokens(model,prompt,replies[0])]
    underlying = model.get_base_model() if hasattr(model, "get_base_model") else model
    device = underlying.lm_head.weight.device
    sequences = [prompt+reply[:-1] for reply in replies]
    lengths = [len(reply) for reply in replies]
    width = max(map(len,sequences))
    ids = torch.tensor([seq+[0]*(width-len(seq)) for seq in sequences],device=device,dtype=torch.long)
    mask = torch.arange(width,device=device)[None,:] < torch.tensor(
        [len(seq) for seq in sequences],device=device)[:,None]
    decoder = underlying.model(input_ids=ids,attention_mask=mask,use_cache=False).last_hidden_state
    start = len(prompt)-1
    active = torch.cat([decoder[row,start:start+n] for row,n in enumerate(lengths)])
    labels = torch.tensor([value for reply in replies for value in reply],device=device,dtype=torch.long)
    return list(selected_log_probabilities(underlying,active,labels).split(lengths))


def response_packs(prompt, replies, token_limit):
    if token_limit<=0:
        return [[reply] for reply in replies]
    packs = []
    current, width = [],0
    for reply in replies:
        size = len(prompt)+len(reply)-1
        if current and max(size,width)*(len(current)+1)>token_limit:
            packs.append(current)
            current,width = [],0
        current.append(reply)
        width = max(width,size)
    if current:
        packs.append(current)
    return packs


def group_tokens(model,prompt,replies,token_limit):
    return [tokens for pack in response_packs(prompt,replies,token_limit)
            for tokens in packed_tokens(model,prompt,pack)]


def bind_group(model, tokenizer, row, cfg, *, fixed_weights=None):
    import torch

    prefix = tokenizer.encode(format_prompt(tokenizer, row["question"]), add_special_tokens=False)
    replies = [v["token_ids"] for v in row["responses"]]
    if not prefix or any(not 0 < len(answer) <= 2048 for answer in replies):
        raise ValueError("Prompt or completed response token boundary is missing")
    token_limit = cfg.get("packed_token_limit",0)
    method = cfg["method"]
    target = None
    if fixed_weights is None:
        rewards = [item["reward"] for item in row["responses"]]
        correctness = [item.get("verifier_correct") for item in row["responses"]]
        if method in ("bond_forward_kl", "rest", "fgrpo"):
            target = target_for_arm(method,rewards,[0.] * len(replies),correctness,cfg["target_settings"])
            if target.objective == "sequence_nll" and target.weights is not None:
                selected = [i for i,weight in enumerate(target.weights) if weight != 0]
                replies = [replies[i] for i in selected]
                target = replace(target,weights=target.weights[selected])
            if target.objective == "sequence_nll" or (cfg["fgrpo_kl"] == 0 and not any(target.weights)):
                return {"qid":row["qid"],"prompt":prefix,"replies":replies,"behavior":[],"reference":[],
                        "packed_token_limit":token_limit,"target":target}
    model.eval()
    with torch.no_grad():
        behavior = [tokens.cpu() for tokens in group_tokens(model,prefix,replies,token_limit)]
        if cfg["method"] == "fgrpo" and cfg["fgrpo_kl"] > 0:
            with model.disable_adapter():
                reference = [tokens.cpu() for tokens in group_tokens(model,prefix,replies,token_limit)]
        else:
            reference = behavior
    origin = [t.sum().item() for t in behavior]
    if fixed_weights is None:
        fitted = target if target is not None else target_for_arm(method,rewards,origin,correctness,cfg["target_settings"])
    else:
        import numpy as np

        fitted = TrainingTarget(np.asarray(fixed_weights,dtype=np.float64),"group_cross_entropy",
                                cfg["method"],score_origin=np.asarray(origin,dtype=np.float64))
    return {"qid": row["qid"], "prompt": prefix, "replies": replies, "behavior": behavior,"packed_token_limit":token_limit,
            "reference": reference, "target": fitted}


def backward_group(model, bound, cfg, batches):
    import torch

    group = bound["target"]
    if group.weights is None:
        return 0
    if group.objective == "focal_grpo" and cfg["fgrpo_kl"] == 0 and not any(group.weights):
        return 0
    prefix, replies = bound["prompt"], bound["replies"]
    if bound.get("packed_token_limit",0)>0:
        return packed_backward(model,bound,cfg,batches)
    if group.objective == "focal_grpo":
        for j, reply in enumerate(replies):
            new = causal_tokens(model, prefix, reply)
            loss = focal_grpo_token_loss(new, bound["behavior"][j].to(new.device), bound["reference"][j].to(new.device),
                                        group.weights[j], cfg["clip_lower"], cfg["clip_upper"], cfg["fgrpo_kl"])
            (loss / (batches * len(replies))).backward()
        return sum(map(len, replies))
    if group.objective == "sequence_nll":
        residual = -group.weights
    else:
        with torch.no_grad():
            logp = [causal_tokens(model, prefix, reply).sum().item() for reply in replies]
        residual = categorical_residual(logp, group)
    for value, reply in zip(residual, replies, strict=True):
        if value != 0:
            z = causal_tokens(model, prefix, reply).sum()
            z.backward(z.new_tensor(value / batches))
    return sum(map(len, replies))


def packed_backward(model,bound,cfg,batches):
    import torch

    group = bound["target"]
    prefix,replies = bound["prompt"],bound["replies"]
    packs = response_packs(prefix,replies,bound["packed_token_limit"])
    residual = None
    if group.objective=="sequence_nll":
        residual = -group.weights
    elif group.objective!="focal_grpo":
        with torch.no_grad():
            scores = torch.stack([x.sum() for pack in packs for x in packed_tokens(model,prefix,pack)])
        residual = categorical_residual(scores.cpu().tolist(),group)
    offset = 0
    for pack in packs:
        tokens = packed_tokens(model,prefix,pack)
        if residual is None:
            loss = torch.stack([focal_grpo_token_loss(
                new,bound["behavior"][j].to(new.device),bound["reference"][j].to(new.device),
                group.weights[j],cfg["clip_lower"],cfg["clip_upper"],cfg["fgrpo_kl"])
                for j,new in enumerate(tokens,offset)]).sum()/len(replies)
        else:
            scores = torch.stack([x.sum() for x in tokens])
            loss = (scores*scores.new_tensor(residual[offset:offset+len(pack)])).sum()
        (loss/batches).backward()
        offset+=len(pack)
    return sum(map(len,replies))


def run(config_path, cfg, groups, dropped, lock_source):
    sys.path.insert(0, str(lock_source))
    from launch import gpu_lock, verify_gpu

    loc = output_directory(cfg)
    if not 1 <= cfg["epochs"] <= 4 or cfg["rank"] not in (8, 16, 32) or cfg["batch_prompts"] <= 0 or not groups:
        raise ValueError("Use a registered nonempty pool and validated training budgets")
    with gpu_lock():
        hw = verify_gpu()
        os.environ.update(CUDA_VISIBLE_DEVICES=hw["device"]["uuid"], CUBLAS_WORKSPACE_CONFIG=":4096:8",
                          HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
        import torch

        torch.manual_seed(cfg["seed"])
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.use_deterministic_algorithms(True)
        torch.cuda.reset_peak_memory_stats()
        clock = monotonic()
        model, tokenizer, adapters = load_policy(cfg)
        alignment = Path(cfg["alignment_record"])
        verify(alignment, cfg["alignment_sha256"])
        proof = json.loads(alignment.read_bytes())
        lr = proof["learning_rate"]
        ratios = proof["initial_rms_ratios"]
        if isinstance(ratios, dict):
            ratios = list(ratios.values())
        if (proof["model_id"] != cfg["model_id"] or proof["rank"] != cfg["rank"] or proof["optimizer"] != "adamw"
                or proof.get("precision", "bf16") != cfg.get("precision", "bf16")
                or not 0 < lr <= .02048 or not isinstance(ratios, list) or len(ratios) != 2
                or not all(.85 <= x <= 1.15 for x in ratios)):
            raise ValueError("The aligned learning rate is out of scope")
        initial = proof.get("adapter_initialization_sha256")
        initial_fingerprint = adapter_fingerprint(adapters)
        if initial and not cfg.get("adapter") and initial_fingerprint != initial:
            raise ValueError("The actual starting adapters differ from the measured calibration")
        loc.mkdir(parents=True)
        (loc / "input-lock.json").write_text(json.dumps({
            "config_sha256": sha(config_path), "pinned_evidence": cfg["frozen_rollout_sha256"],
            "device": hw, "utc": utc(), "alignment": cfg["alignment_sha256"], "torch": torch.__version__,
        }, indent=2), encoding="utf-8")
        opt = torch.optim.AdamW(adapters, lr=lr, betas=(.9, .999), eps=1e-8, weight_decay=.01, foreach=False)
        bound = [bind_group(model, tokenizer, group, cfg) for group in groups]
        if model.get_base_model().config.attention_dropout != 0:
            raise ValueError("Dropout changes the frozen-score comparison")
        model.train()
        state = Counter(b["target"].mechanism for b in bound)
        updates = 0
        status = "completed"
        with (loc / "training.jsonl").open("x", encoding="utf-8") as log:
            for epoch in range(cfg["epochs"]):
                order = list(range(len(bound)))
                Random(f"{cfg['seed']}:{cfg['round']}:{epoch}").shuffle(order)
                samples = [order[i:i + cfg["batch_prompts"]] for i in range(0, len(bound), cfg["batch_prompts"])]
                for part in samples:
                    if monotonic() - clock > cfg["wall_seconds"] - 45:
                        status = "wall_budget"
                        break
                    opt.zero_grad(set_to_none=True)
                    t0 = monotonic()
                    used = sum(backward_group(model, bound[k], cfg, len(part)) for k in part)
                    loss_signal = torch.nn.utils.clip_grad_norm_(adapters, cfg["clip_grad_norm"])
                    if not math.isfinite(loss_signal.item()):
                        raise ValueError("A training step produced nonfinite gradients")
                    if loss_signal.item() > 0:
                        opt.step()
                        updates += 1
                    record = {"epoch": epoch, "questions": [bound[k]["qid"] for k in part], "response_tokens": used,
                              "gradient_norm": loss_signal.item(), "optimizer_updated": bool(loss_signal.item() > 0),
                              "utc": utc(), "seconds": monotonic() - t0}
                    if "prm_verifier_agreement" in cfg:
                        record["prm_verifier_agreement"] = [groups[k]["prm_verifier_agreement"] for k in part]
                    log.write(json.dumps(record, allow_nan=False) + "\n")
                    log.flush()
                if status != "completed":
                    break
        terminal = loc / ("adapter" if status == "completed" else "partial-adapter")
        model.save_pretrained(terminal, safe_serialization=True)
        report = {"status": status, "method": cfg["method"], "round": cfg["round"], "used_prompts": len(bound),
                  "dropped": dropped, "training_targets": state, "optimizer_updates": updates,
                  "elapsed_seconds": monotonic() - clock, "lr": lr, "torch": torch.__version__,
                  "adapter_initial_sha256": initial_fingerprint, "adapter_final_sha256": adapter_fingerprint(adapters),
                  "training_log_sha256": sha(loc/"training.jsonl"),
                  "prm_verifier_agreement_sha256": cfg.get("prm_verifier_agreement_sha256"),
                  "adapter_sha256": {p.name: sha(p) for p in terminal.glob("*") if p.is_file()},
                  "peak_reserved_gib": torch.cuda.max_memory_reserved() / (1024 ** 3)}
        (loc / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report))
    return 0 if status == "completed" else 2


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("config", type=Path)
    cli.add_argument("--fit", action="store_true")
    args = cli.parse_args()
    cfg = json.loads(args.config.read_bytes())
    cases, dropped = read_groups(cfg)
    source = configure(cfg)
    if args.fit:
        raise SystemExit(run(args.config, cfg, cases, dropped, source))
    print(json.dumps({"status": "ready_for_verification", "complete_groups": len(cases), "dropped": dropped}))
