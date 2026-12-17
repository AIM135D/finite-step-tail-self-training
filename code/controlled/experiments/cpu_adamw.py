"""CPU optimizer state for the FP32 fixed-library fit.

Sequence forwards and backwards can remain on CUDA. AdamW uses the ordinary
PyTorch implementation on host FP32 parameters; no low-precision state enters
the update. This module also has a small CPU-only parity check.
"""

from __future__ import annotations

import json
import math

import torch


class HostAdamW:
    """Keep FP32 master weights and AdamW moments on the host."""

    def __init__(self, live: dict[str, torch.Tensor], *, betas=(0.9, 0.999),
                 epsilon: float = 1e-8, weight_decay: float = 0.01, allow_bfloat16: bool = False):
        allowed = {torch.float32, torch.bfloat16} if allow_bfloat16 else {torch.float32}
        if not live or any(p.dtype not in allowed for p in live.values()):
            raise ValueError("Full fits require registered nonempty FP32 or explicitly enabled BF16 weights")
        self.live = live
        self.host = {name: torch.nn.Parameter(p.detach().to(device="cpu", dtype=torch.float32, copy=True))
                     for name, p in live.items()}
        self.optimizer = torch.optim.AdamW(
            list(self.host.values()), lr=1.0, betas=betas, eps=epsilon, weight_decay=weight_decay,
            foreach=False, fused=False,
        )

    @torch.no_grad()
    def reset(self, source: dict[str, torch.Tensor]) -> None:
        """Restore the common parameter point and clear the preceding arm's moment history."""
        if source.keys() != self.host.keys():
            raise ValueError("Checkpoint parameter identities differ")
        self.optimizer.zero_grad(set_to_none=True)
        self.optimizer.state.clear()
        for name, p in self.host.items():
            if source[name].shape != p.shape or source[name].dtype not in (p.dtype, self.live[name].dtype):
                raise ValueError(f"Incompatible parameter {name}")
            p.copy_(source[name])
            self.live[name].copy_(p)
            self.live[name].grad = None

    @torch.no_grad()
    def step(self, learning_rate: float) -> None:
        if not math.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("AdamW learning rate must be finite and positive")
        self.optimizer.param_groups[0]["lr"] = learning_rate
        has_gradient = False
        for name, p in self.host.items():
            gradient = self.live[name].grad
            p.grad = None if gradient is None else gradient.detach().to(device="cpu", dtype=torch.float32, copy=True)
            has_gradient |= p.grad is not None
        if not has_gradient:
            raise ValueError("Expected a completed backward pass")
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        for name, p in self.host.items():
            self.live[name].copy_(p)

    @torch.no_grad()
    def load_checkpoint(self, parameters: dict[str, torch.Tensor], optimizer_state: dict) -> None:
        """Restore both weights and moments after a verified exact checkpoint."""
        self.reset(parameters)
        self.optimizer.load_state_dict(optimizer_state)


def check_cpu_parity():
    generator = torch.Generator().manual_seed(6205)
    source = {"matrix": torch.randn(5, 4, generator=generator),
              "vector": torch.randn(8, generator=generator)}
    live = {name: torch.nn.Parameter(p.clone()) for name, p in source.items()}
    direct = {name: torch.nn.Parameter(p.clone()) for name, p in source.items()}
    host = HostAdamW(live)
    reference = torch.optim.AdamW(list(direct.values()), lr=1.0, foreach=False, fused=False)
    max_error = 0.0
    for arm in range(2):
        host.reset(source)
        reference.state.clear()
        with torch.no_grad():
            for name, p in direct.items():
                p.copy_(source[name])
        for step in range(16):
            rate = (1e-4 if arm else 3e-5) / (1 + step / 8)
            for name, p in direct.items():
                gradient = None if name == "vector" and step % 5 == 0 else torch.randn(p.shape, generator=generator)
                p.grad = gradient
                live[name].grad = None if gradient is None else gradient.clone()
            reference.param_groups[0]["lr"] = rate
            reference.step()
            host.step(rate)
            for name in source:
                max_error = max(max_error, float((direct[name].detach() - live[name].detach()).abs().max()))
    if max_error != 0:
        raise RuntimeError(f"CPU AdamW state transfer mismatch: {max_error}")
    return {"status": "cpu_optimizer_parity_passed", "updates": 32, "max_abs_error": max_error,
            "torch": torch.__version__}


if __name__ == "__main__":
    print(json.dumps(check_cpu_parity(), allow_nan=False))
