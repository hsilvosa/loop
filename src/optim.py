"""Optimizadores (AdamW y Muon híbrido) y calendarios de LR (Cosine y WSD 1-sqrt)."""

from __future__ import annotations

import math
from typing import Iterable

import torch
from torch.optim import AdamW, Optimizer


def zeropower_via_newtonschulz5(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Ortogonalización aproximada de matrices 2D mediante 5 pasos de Newton-Schulz."""
    assert g.ndim == 2, f"Se esperaba matriz 2D, recibido {g.ndim}D"
    a, b, c = (3.4445, -4.7750, 2.0315)
    work_dtype = torch.bfloat16 if g.is_cuda else torch.float32
    x = g.to(work_dtype)

    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.transpose(0, 1)

    x = x / x.norm().clamp(min=1e-7)
    for _ in range(steps):
        a_mat = x @ x.transpose(0, 1)
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x

    if transposed:
        x = x.transpose(0, 1)
    return x.to(g.dtype)


class Muon(Optimizer):
    """Muon con alineación de RMS estilo Moonlight (`0.2 * sqrt(max(m, n))`)."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 4e-3,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.1,
    ) -> None:
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            weight_decay=weight_decay,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta = group["momentum"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]
            wd = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p)
                buf = state["momentum_buffer"]
                buf.mul_(beta).add_(g)
                upd = g.add(buf, alpha=beta) if nesterov else buf
                orth = zeropower_via_newtonschulz5(upd, steps=ns_steps)
                rms_scale = 0.2 * math.sqrt(max(p.shape[0], p.shape[1]))
                if wd > 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(orth, alpha=-lr * rms_scale)
        return loss


class HybridOptimizer:
    """Contenedor uniforme para AdamW puro o Muon (matrices ocultas 2D) + AdamW."""

    def __init__(
        self, optimizers: list[Optimizer], base_lrs: list[list[float]]
    ) -> None:
        self.optimizers = optimizers
        self.base_lrs = base_lrs

    def zero_grad(self, set_to_none: bool = True) -> None:
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        for opt in self.optimizers:
            opt.step()

    def set_lr_scale(self, scale: float) -> None:
        for opt, lrs in zip(self.optimizers, self.base_lrs):
            for pg, base_lr in zip(opt.param_groups, lrs):
                pg["lr"] = base_lr * scale

    def primary_lr(self) -> float:
        return float(self.optimizers[0].param_groups[0]["lr"])

    def state_dict(self) -> dict[str, object]:
        return {"optimizers": [o.state_dict() for o in self.optimizers]}

    def load_state_dict(self, sd: dict[str, object]) -> None:
        if "optimizers" in sd:
            for o, sub in zip(self.optimizers, sd["optimizers"]):  # type: ignore[index]
                o.load_state_dict(sub)
        else:
            # Retrocompatibilidad con checkpoints resume.pt de AdamW puro
            assert len(self.optimizers) == 1
            self.optimizers[0].load_state_dict(sd)  # type: ignore[arg-type]


def build_optimizer(
    model: torch.nn.Module,
    optimizer_name: str = "adamw",
    lr: float = 6e-4,
    muon_lr: float = 4e-3,
    weight_decay: float = 0.1,
    betas: tuple[float, float] = (0.9, 0.95),
    fused: bool = False,
) -> HybridOptimizer:
    """Construye AdamW estándar (idéntico al baseline) o Muon híbrido + AdamW."""
    if optimizer_name == "adamw":
        decay = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
        rest = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
        opt = AdamW(
            [
                {"params": decay, "weight_decay": weight_decay},
                {"params": rest, "weight_decay": 0.0},
            ],
            lr=lr,
            betas=betas,
            fused=fused,
        )
        return HybridOptimizer([opt], [[lr, lr]])

    if optimizer_name != "muon":
        raise ValueError(f"Optimizador no soportado: {optimizer_name}")

    muon_params: list[torch.nn.Parameter] = []
    adamw_decay: list[torch.nn.Parameter] = []
    adamw_no_decay: list[torch.nn.Parameter] = []
    zero_centered = bool(getattr(model, "zero_centered_norm", False))

    seen: set[int] = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))

        is_special = (
            name == "emb.weight"
            or name.startswith("recall_bridge.")
            or "lora_a" in name
            or "lora_b" in name
        )
        is_norm = p.dim() < 2 or "ln" in name or "_norm" in name

        if is_special:
            adamw_no_decay.append(p)
        elif is_norm:
            if zero_centered:
                adamw_decay.append(p)
            else:
                adamw_no_decay.append(p)
        elif p.dim() == 2:
            muon_params.append(p)
        else:
            adamw_decay.append(p)

    opts: list[Optimizer] = []
    base_lrs: list[list[float]] = []

    if muon_params:
        opts.append(Muon(muon_params, lr=muon_lr, weight_decay=weight_decay))
        base_lrs.append([muon_lr])

    groups = []
    group_lrs = []
    if adamw_decay:
        groups.append({"params": adamw_decay, "lr": lr, "weight_decay": weight_decay})
        group_lrs.append(lr)
    if adamw_no_decay:
        groups.append({"params": adamw_no_decay, "lr": lr, "weight_decay": 0.0})
        group_lrs.append(lr)
    if groups:
        opts.append(AdamW(groups, betas=betas, fused=fused))
        base_lrs.append(group_lrs)

    return HybridOptimizer(opts, base_lrs)


def lr_scale_at(
    step: int,
    total: int,
    schedule: str = "cosine",
    warmup_ratio: float = 0.02,
    floor: float = 0.1,
    cooldown_ratio: float = 0.15,
) -> float:
    """Factor multiplicativo de LR en [floor, 1.0] para `cosine` o `wsd` (1-sqrt)."""
    warm = max(int(total * warmup_ratio), 1)
    if step < warm:
        return (step + 1) / warm

    if schedule == "cosine":
        t = (step - warm) / max(total - warm - 1, 1)
        return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * min(t, 1.0)))

    if schedule == "wsd":
        cool = max(int(total * cooldown_ratio), 1)
        stable_end = max(warm, total - cool)
        if step < stable_end:
            return 1.0
        t = (step - stable_end) / max(total - stable_end - 1, 1)
        decay = 1.0 - math.sqrt(min(max(t, 0.0), 1.0))
        return floor + (1.0 - floor) * decay

    raise ValueError(f"Calendario no soportado: {schedule}")
