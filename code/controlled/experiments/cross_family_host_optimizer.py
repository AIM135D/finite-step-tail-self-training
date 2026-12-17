"""One complete backward pass per step with FP32 CPU masters for a 7B policy."""

from pathlib import Path
import math

import torch


class HostMasterOptimizer:
    """Release each GPU gradient after updating its ordinary host optimizer.

    GPU weights change only at commit. A failed backward invalidates the
    current in-memory trajectory and requires an exact reset before retry.
    """

    def __init__(self, model, optimizer):
        self.weights = dict(model.named_parameters())
        if not self.weights or any(not p.requires_grad for p in self.weights.values()):
            raise ValueError("The cross-family full fit requires all parameters")
        self.masters = {name: torch.nn.Parameter(p.detach().to(device="cpu", dtype=torch.float32, copy=True))
                        for name, p in self.weights.items()}
        if optimizer == "adamw":
            new = lambda p: torch.optim.AdamW([p], lr=1., betas=(.9, .999), eps=1e-8, weight_decay=.01,
                                              fused=False, foreach=False)
        elif optimizer == "sgd":
            new = lambda p: torch.optim.SGD([p], lr=1., foreach=False)
        else:
            raise ValueError("Unexpected full-parameter optimizer")
        self.optimizers = {name: new(master) for name, master in self.masters.items()}
        self.rate = None
        self.seen = set()
        self.handles = []
        for name, weight in self.weights.items():
            self.handles.append(weight.register_post_accumulate_grad_hook(self.hook(name)))

    def hook(self, name):
        @torch.no_grad()
        def consume(weight):
            if self.rate is None or name in self.seen or weight.grad is None:
                raise RuntimeError("Unexpected backward pass or duplicate actual accumulation")
            gradient = weight.grad.detach().to(device="cpu", dtype=torch.float32, copy=True)
            if not torch.isfinite(gradient).all():
                raise ValueError(f"Nonfinite cross-family gradient in {name}")
            master = self.masters[name]
            opt = self.optimizers[name]
            master.grad = gradient
            opt.param_groups[0]["lr"] = self.rate
            opt.step()
            master.grad = None
            weight.grad = None
            self.seen.add(name)

        return consume

    def begin(self, rate):
        if self.rate is not None or not math.isfinite(rate) or rate <= 0 or self.seen:
            raise ValueError("An unfinished or invalid master update cannot begin")
        self.rate = rate

    @torch.no_grad()
    def commit(self):
        if self.rate is None or self.seen != self.weights.keys():
            raise RuntimeError("Cannot publish an incomplete FP32 master update")
        for name, weight in self.weights.items():
            weight.copy_(self.masters[name])
        self.rate = None
        self.seen.clear()

    @torch.no_grad()
    def reset(self, folder, by_name):
        from safetensors import safe_open

        names_by_shard = {}
        for name in self.weights:
            file = by_name[name]
            if Path(file).name != file:
                raise ValueError("Unexpected nonlocal checkpoint shard")
            names_by_shard.setdefault(file, []).append(name)
        for shard, names in names_by_shard.items():
            with safe_open(Path(folder) / shard, framework="pt", device="cpu") as source:
                for name in names:
                    value = source.get_tensor(name)
                    master, weight = self.masters[name], self.weights[name]
                    if master.shape != value.shape or weight.dtype != value.dtype:
                        raise ValueError(f"Checkpoint parameter shape or dtype changed for {name}")
                    master.copy_(value)
                    weight.copy_(value)
                    self.optimizers[name].state.clear()
                    master.grad = None
                    weight.grad = None
        self.rate = None
        self.seen.clear()

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def cpu_parity():
    torch.manual_seed(20261205)
    data, target = torch.randn(6, 4), torch.randn(6, 3)
    errors = {}
    for kind, opt in (("adamw", torch.optim.AdamW), ("sgd", torch.optim.SGD)):
        model = torch.nn.Sequential(torch.nn.Linear(4, 7), torch.nn.Tanh(), torch.nn.Linear(7, 3))
        shared = torch.nn.Sequential(torch.nn.Linear(4, 7), torch.nn.Tanh(), torch.nn.Linear(7, 3))
        shared.load_state_dict(model.state_dict())
        reference = opt(shared.parameters(), lr=.002, foreach=False)
        master = HostMasterOptimizer(model, kind)
        for _ in range(10):
            master.begin(.002)
            (model(data) - target).square().mean().backward()
            master.commit()
            reference.zero_grad(set_to_none=True)
            (shared(data) - target).square().mean().backward()
            reference.step()
        errors[kind] = max(float((p.detach() - q.detach()).abs().max())
                           for p, q in zip(model.parameters(), shared.parameters(), strict=True))
        master.close()
    if any(errors.values()):
        raise ValueError(f"Host FP32 optimizer fixture diverged: {errors}")
    return errors


if __name__ == "__main__":
    print(cpu_parity())
