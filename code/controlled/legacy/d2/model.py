"""FP32 Qwen scoring and exact per-sequence CE backward passes."""
from hashlib import sha256
from math import fsum, sqrt
from time import perf_counter

import numpy as np
import torch
from torch import nn

from bank import require

CAPACITIES = ("full", "last2_lora", "all_lora")
LORA_SUFFIXES = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                 "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
LORA_RANK = 8
HEAD_ROWS = 32


class TokenLogLikelihood(torch.autograd.Function):
    """Full-vocabulary log-probabilities with bounded FP64 workspace."""

    @staticmethod
    def forward(ctx, logits, target):
        double = logits.to(torch.float64)
        log_normalizer = torch.logsumexp(double, dim=-1, keepdim=True)
        selected = double.gather(-1, target)
        ctx.save_for_backward(logits, target, log_normalizer)
        return (selected - log_normalizer).sum()

    @staticmethod
    def backward(ctx, partial):
        logits, target, log_normalizer = ctx.saved_tensors
        log_prob = logits.to(torch.float64) - log_normalizer
        diagonal = -torch.expm1(log_prob.gather(-1, target))
        grad = log_prob.exp_().neg_().scatter_(-1, target, diagonal)
        return grad.mul_(partial).to(logits.dtype), None


class LowRankLinear(nn.Module):
    def __init__(self, base, name, seed):
        super().__init__()
        self.base = base
        generator = torch.Generator(device="cpu")
        identity = sha256(f"rsi-v03-lora:{seed}:{name}".encode()).digest()
        generator.manual_seed(int.from_bytes(identity[:8], "little"))
        bound = 1 / sqrt(base.in_features)
        a = torch.empty(LORA_RANK, base.in_features, dtype=torch.float32)
        a.uniform_(-bound, bound, generator=generator)
        self.a = nn.Parameter(a.to(base.weight.device))
        self.b = nn.Parameter(torch.zeros(base.out_features, LORA_RANK, device=base.weight.device,
                                          dtype=torch.float32))
        self.a_sha256 = sha256(a.numpy().tobytes()).hexdigest()

    def forward(self, x):
        return self.base(x) + nn.functional.linear(nn.functional.linear(x, self.a), self.b)


def configure_precision():
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    require(not torch.is_autocast_enabled(), "Autocast must be disabled.")


def load_qwen(model_directory):
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        str(model_directory), local_files_only=True, trust_remote_code=False, use_safetensors=True,
        dtype=torch.float32, attn_implementation="eager",
    )
    require(model.config.model_type == "qwen2" and len(model.model.layers) == 28,
            "Unexpected architecture for pinned Qwen2.5 Math model.")
    require(sum(p.numel() for p in model.parameters()) == 1543714304, "Unexpected parameter count.")
    require(all(p.dtype == torch.float32 for p in model.parameters()), "A Qwen parameter is outside FP32.")
    model.config.use_cache = False
    model.eval()
    return model


class ModelState:
    def __init__(self, model, capacity, seed):
        self.model = model
        self.adapters = {}
        self.model.requires_grad_(capacity == "full")
        if capacity == "full":
            require(seed is None and model.lm_head.weight.requires_grad, "Full SGD must include its LM head.")
        else:
            require(capacity in CAPACITIES and seed in (17, 29), "Invalid LoRA capacity or seed.")
            layers = range(26 if capacity == "last2_lora" else 0, 28)
            for layer in layers:
                for suffix in LORA_SUFFIXES:
                    name = f"model.layers.{layer}.{suffix}"
                    parent, key = name.rsplit(".", 1)
                    container = model.get_submodule(parent)
                    adapter = LowRankLinear(getattr(container, key), name, seed)
                    setattr(container, key, adapter)
                    self.adapters[name] = adapter.a_sha256
        self.named_trainable = {name: parameter for name, parameter in model.named_parameters()
                                if parameter.requires_grad}
        self.params = tuple(self.named_trainable.values())
        self.initial = {name: param.detach().to(device="cpu", copy=True)
                        for name, param in self.named_trainable.items()}
        self.model.to("cuda:0").eval()

    @torch.no_grad()
    def reset(self, preserve_gradients=False):
        if not preserve_gradients:
            self.clear_gradients()
        for name, parameter in self.named_trainable.items():
            parameter.copy_(self.initial[name])

    def clear_gradients(self):
        self.model.zero_grad(set_to_none=True)

    @torch.no_grad()
    def apply(self, eta):
        for parameter in self.params:
            if parameter.grad is not None:
                parameter.add_(parameter.grad, alpha=-eta)
        master_norms = torch.stack([torch.linalg.vector_norm(parameter) for parameter in self.params])
        require(bool(torch.isfinite(master_norms).all()), "A parameter became nonfinite during the SGD update.")

    @torch.no_grad()
    def restore(self, saved):
        require(self.named_trainable.keys() == saved.keys(), "Checkpoint parameter identities changed.")
        for name, parameter in self.named_trainable.items():
            loaded = saved[name]
            require(loaded.shape == parameter.shape and loaded.dtype == torch.float32,
                    f"Invalid master tensor in checkpoint: {name}.")
            parameter.copy_(loaded)

    def gradient_norm(self):
        gradients = [p.grad for p in self.params if p.grad is not None]
        require(gradients and all(p.dtype == torch.float32 for p in gradients),
                "Gradient pass produced no FP32 master gradients.")
        norms = torch.stack([torch.linalg.vector_norm(grad) for grad in gradients])
        require(bool(torch.isfinite(norms).all()), "A master gradient is nonfinite.")
        return float(torch.linalg.vector_norm(norms.to(torch.float64)))

    @torch.no_grad()
    def master_audit(self, eta, count_update=False):
        """Audit first-step parameter movement against the exact FP32 reset point."""
        changed = 0
        maximum_delta = 0.
        norms = []
        rounding_error_norms = []
        for name, parameter in self.named_trainable.items():
            current = parameter.detach().cpu().numpy().reshape(-1)
            before = self.initial[name].numpy().reshape(-1)
            grad = (parameter.grad.detach().cpu().numpy().reshape(-1)
                    if parameter.grad is not None and count_update else None)
            for i in range(0, current.size, 1 << 19):
                updated = current[i:i+(1 << 19)]
                old = before[i:i+(1 << 19)]
                delta = updated.astype(np.float64) - old
                require(np.isfinite(delta).all(), f"Nonfinite FP32 master parameter: {name}.")
                changed += int(np.count_nonzero(delta))
                maximum_delta = max(maximum_delta, float(np.max(np.abs(delta), initial=0.)))
                norms.append(float(np.dot(delta, delta)))
                if grad is not None:
                    error = delta + eta * grad[i:i+(1 << 19)].astype(np.float64)
                    rounding_error_norms.append(float(np.dot(error, error)))
        return {"changed_parameters": changed, "max_abs_delta": maximum_delta,
                "master_l2_delta": sqrt(fsum(norms)),
                "rounding_error_l2_including_ulp": sqrt(fsum(rounding_error_norms))}

    def gradient_cpu(self):
        return {name: p.grad.detach().cpu() for name, p in self.named_trainable.items() if p.grad is not None}


def gradient_comparison(state, reference):
    base_terms, diff_terms, dot_terms, actual_terms = [], [], [], []
    for name, p in state.named_trainable.items():
        if name not in reference:
            require(p.grad is None, f"Gradient support changed for {name}.")
            continue
        require(p.grad is not None, f"Missing actual gradient: {name}.")
        a = p.grad.detach().cpu().numpy().reshape(-1)
        b = reference[name].numpy().reshape(-1)
        for i in range(0, a.size, 1 << 19):
            left = a[i:i+(1 << 19)].astype(np.float64)
            right = b[i:i+(1 << 19)].astype(np.float64)
            d = left - right
            base_terms.append(float(np.dot(right, right)))
            diff_terms.append(float(np.dot(d, d)))
            dot_terms.append(float(np.dot(left, right)))
            actual_terms.append(float(np.dot(left, left)))
    base, diff, actual = map(lambda terms: sqrt(fsum(terms)), (base_terms, diff_terms, actual_terms))
    return {"reference_l2": base, "actual_l2": actual, "difference_l2": diff,
            "relative_l2_error": diff / base if base > 0 else 0. if diff == 0 else None,
            "cosine": fsum(dot_terms) / (base * actual) if base > 0 and actual > 0 else None}


def sequence_score(model, sequence):
    input_ids = torch.tensor([(*sequence.prompt, *sequence.reply[:-1])], device=model.device, dtype=torch.long)
    target = torch.tensor(sequence.reply, device=model.device, dtype=torch.long).unsqueeze(-1)
    output = model.model(input_ids=input_ids, use_cache=False, return_dict=True).last_hidden_state
    predict = output[0, len(sequence.prompt)-1:]
    require(predict.size(0) == target.size(0), "Teacher-forcing causal shift mismatch.")
    scores = []
    for position in range(0, target.size(0), HEAD_ROWS):
        logits = model.lm_head(predict[position:position+HEAD_ROWS])
        score = TokenLogLikelihood.apply(logits, target[position:position+HEAD_ROWS])
        scores.append(score)
    return torch.stack(scores).sum()


def memory():
    gib = 1024 ** 3
    free, total = torch.cuda.mem_get_info(0)
    return {"free_gib": free / gib, "total_gib": total / gib,
            "reserved_gib": torch.cuda.memory_reserved(0) / gib,
            "peak_reserved_gib": torch.cuda.max_memory_reserved(0) / gib,
            "peak_allocated_gib": torch.cuda.max_memory_allocated(0) / gib}


def check_memory():
    observed = memory()
    require(observed["peak_reserved_gib"] <= 21.5 and observed["free_gib"] >= 2.,
            f"Memory guard exceeded: {observed}")
    return observed


@torch.no_grad()
def score_block(state, sequences):
    start = perf_counter()
    values = [[float(sequence_score(state.model, sequence)) for sequence in bank] for bank in sequences]
    require(np.isfinite(values).all(), "Nonfinite complete sequence log-likelihood.")
    return values, perf_counter() - start


def accumulate(state, sequences, residuals, scores, reverse=False, order_tolerance=1e-6):
    state.clear_gradients()
    start = perf_counter()
    indexes = [(i,j) for i, bank in enumerate(sequences) for j in range(len(bank))]
    if reverse:
        indexes.reverse()
    largest_replay = 0.
    for i, j in indexes:
        weight = float(residuals[i][j]) / len(sequences)
        z = sequence_score(state.model, sequences[i][j])
        actual = float(z.detach())
        largest_replay = max(largest_replay, abs(actual - scores[i][j]))
        require(np.isfinite(actual) and largest_replay <= order_tolerance,
                f"Gradient replay differed from scoring by {largest_replay:.6g} nats.")
        z.backward(z.new_tensor(weight))
    norm = state.gradient_norm()
    return {"seconds": perf_counter() - start, "gradient_l2": norm,
            "max_abs_replay_logit_error": largest_replay, **check_memory()}


def retained_graph_ce(state, bank, log_target):
    state.clear_gradients()
    z = torch.stack([sequence_score(state.model, sequence) for sequence in bank])
    log_q = z.new_tensor(log_target)
    # This relative-to-top form retains the top derivative even when exp(log_p_top) rounds to one.
    log_partition_rel = torch.logaddexp(z.new_zeros(()), torch.logsumexp(z[:-1] - z[-1], dim=0))
    loss = log_partition_rel - torch.dot(log_q[:-1].exp(), z[:-1] - z[-1])
    loss.backward()
    state.gradient_norm()
    check_memory()
    return state.gradient_cpu()
