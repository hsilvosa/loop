"""Optimizadores (AdamW y Muon híbrido con grupos de LR y warmup de momento),
calendarios de LR (`cosine`, `wsd`, `wsd_linear`) y promedio móvil de pesos (`WeightEMA`)."""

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
    """Contenedor uniforme para AdamW puro o Muon (matrices ocultas 2D) + AdamW por grupos."""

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

    def set_muon_momentum(self, momentum: float) -> None:
        for opt in self.optimizers:
            if isinstance(opt, Muon):
                for pg in opt.param_groups:
                    pg["momentum"] = momentum

    def primary_lr(self) -> float:
        return float(self.optimizers[0].param_groups[0]["lr"])

    def state_dict(self) -> dict[str, object]:
        return {"optimizers": [o.state_dict() for o in self.optimizers]}

    def load_state_dict(self, sd: dict[str, object]) -> None:
        if "optimizers" in sd:
            for o, sub in zip(self.optimizers, sd["optimizers"]):  # type: ignore[index]
                o.load_state_dict(sub)
        else:
            assert len(self.optimizers) == 1
            self.optimizers[0].load_state_dict(sd)  # type: ignore[arg-type]


class WeightEMA:
    """Promedio móvil exponencial de pesos (`alpha = max(1/step, min_alpha)`)."""

    def __init__(self, model: torch.nn.Module, min_alpha: float = 0.005) -> None:
        self.min_alpha = float(min_alpha)
        self.shadow: dict[str, torch.Tensor] = {
            k.replace("._orig_mod.", "."): v.detach().clone().float()
            for k, v in model.state_dict().items()
        }

    @torch.no_grad()
    def update(self, model: torch.nn.Module, step: int) -> None:
        alpha = max(1.0 / max(step, 1), self.min_alpha)
        one_minus = 1.0 - alpha
        for k, v in model.state_dict().items():
            ck = k.replace("._orig_mod.", ".")
            if ck in self.shadow:
                self.shadow[ck].mul_(one_minus).add_(v.detach().float(), alpha=alpha)
            else:
                self.shadow[ck] = v.detach().clone().float()

    def export_state_dict(self, model: torch.nn.Module) -> dict[str, torch.Tensor]:
        """Devuelve pesos suavizados en CPU con los dtypes originales del modelo."""
        out: dict[str, torch.Tensor] = {}
        for k, v in model.state_dict().items():
            ck = k.replace("._orig_mod.", ".")
            out[ck] = self.shadow[ck].detach().cpu().to(v.dtype)
        return out

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu() for k, v in self.shadow.items()}

    def load_state_dict(self, sd: dict[str, torch.Tensor]) -> None:
        for k, v in sd.items():
            if k in self.shadow:
                self.shadow[k].copy_(v.to(self.shadow[k].device, dtype=self.shadow[k].dtype))
            else:
                self.shadow[k] = v.clone().float()


def build_optimizer(
    model: torch.nn.Module,
    optimizer_name: str = "adamw",
    lr: float = 6e-4,
    muon_lr: float = 4e-3,
    emb_lr: float | None = None,
    head_lr: float | None = None,
    weight_decay: float = 0.1,
    betas: tuple[float, float] = (0.9, 0.95),
    fused: bool = False,
) -> HybridOptimizer:
    """Construye AdamW estándar (idéntico al baseline) o Muon híbrido con LRs diferenciados."""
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

    eff_emb_lr = lr if emb_lr is None else emb_lr
    eff_head_lr = lr if head_lr is None else head_lr

    muon_params: list[torch.nn.Parameter] = []
    emb_params: list[torch.nn.Parameter] = []
    head_params: list[torch.nn.Parameter] = []
    norm_decay: list[torch.nn.Parameter] = []
    norm_no_decay: list[torch.nn.Parameter] = []
    zero_centered = bool(getattr(model, "zero_centered_norm", False))

    seen: set[int] = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        clean = name.replace("._orig_mod.", ".")

        is_emb_table = clean in ("emb.weight", "bigram_hash.table.weight")
        is_head_or_aux = (
            clean == "lm_head.weight"
            or clean.startswith("recall_bridge.proj")
            or clean.startswith("bigram_hash.proj")
            or clean.startswith("copy_head.")
            or "lora_a" in clean
            or "lora_b" in clean
        )
        is_norm_or_1d = (
            p.dim() < 2
            or "ln" in clean
            or "_norm" in clean
            or clean == "smear_weight"
            or clean.endswith(".gate")
            or clean.endswith(".alpha")
            or clean.endswith(".scale")
        )

        if is_emb_table:
            emb_params.append(p)
        elif is_norm_or_1d:
            if zero_centered and ("ln" in clean or "_norm" in clean):
                norm_decay.append(p)
            else:
                norm_no_decay.append(p)
        elif is_head_or_aux:
            head_params.append(p)
        elif p.dim() == 2:
            muon_params.append(p)
        else:
            norm_decay.append(p)

    opts: list[Optimizer] = []
    base_lrs: list[list[float]] = []

    if muon_params:
        opts.append(Muon(muon_params, lr=muon_lr, weight_decay=weight_decay))
        base_lrs.append([muon_lr])

    groups = []
    group_lrs = []
    if emb_params:
        groups.append({"params": emb_params, "lr": eff_emb_lr, "weight_decay": 0.0})
        group_lrs.append(eff_emb_lr)
    if head_params:
        groups.append({"params": head_params, "lr": eff_head_lr, "weight_decay": 0.0})
        group_lrs.append(eff_head_lr)
    if norm_decay:
        groups.append({"params": norm_decay, "lr": lr, "weight_decay": weight_decay})
        group_lrs.append(lr)
    if norm_no_decay:
        groups.append({"params": norm_no_decay, "lr": lr, "weight_decay": 0.0})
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
    warmup_steps: int | None = None,
    floor: float = 0.1,
    cooldown_ratio: float = 0.15,
) -> float:
    """Factor multiplicativo de LR en [floor, 1.0] para `cosine`, `wsd` (1-sqrt) o `wsd_linear`."""
    warm = (
        max(int(warmup_steps), 1)
        if warmup_steps is not None and warmup_steps > 0
        else max(int(total * warmup_ratio), 1)
    )
    if step < warm:
        return (step + 1) / warm

    if schedule == "cosine":
        t = (step - warm) / max(total - warm - 1, 1)
        return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * min(t, 1.0)))

    if schedule in ("wsd", "wsd_linear"):
        cool = max(int(total * cooldown_ratio), 1)
        stable_end = max(warm, total - cool)
        if step < stable_end:
            return 1.0
        t = min(max((step - stable_end) / max(total - stable_end - 1, 1), 0.0), 1.0)
        decay = (1.0 - t) if schedule == "wsd_linear" else (1.0 - math.sqrt(t))
        return floor + (1.0 - floor) * decay

    raise ValueError(f"Calendario no soportado: {schedule}")


def muon_momentum_at(
    step: int,
    warmup_steps: int = 100,
    start: float = 0.85,
    end: float = 0.95,
) -> float:
    """Rampa suave de momento para Muon (0.85 -> 0.95 en los primeros pasos)."""
    if warmup_steps <= 0 or step >= warmup_steps:
        return end
    frac = step / float(warmup_steps)
    return start + (end - start) * frac
