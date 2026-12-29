"""Suite de parada adaptativa (Halting Etapa 2 + políticas training-free) para BPB.

Evalúa en igualdad de condiciones sobre el mismo backbone (y en los mismos documentos):
  1. `fixed_k`           : profundidad fija K = 1..K_max (detecta ganancia y overthinking)
  2. `oracle_bpb`        : techo teórico (menor k a <= eps nats del mínimo por token)
  3. `kl_huginn`         : D_KL(p_k || p_{k-1}) < tau (sin entrenamiento)
  4. `latent_delta`      : ||h_k - h_{k-1}||_2 / ||h_k||_2 < eps (cero coste de LM Head)
  5. `entropy_margin`    : H(p_k) < tau_H (sin entrenamiento)
  6. `ouro_marginal_cdf` : puerta Etapa 2 de Utilidad Marginal sobre NLL (CDF >= q)
  7. `pondernet_cdf`     : puerta variacional Etapa 2 con prior geométrico (CDF >= q)
  8. `hybrid_ouro_kl`    : Ouro CDF + confirmación por KL baja
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F

from model import HaltingHead, LoopedTransformer, n_executed_params

LN2 = math.log(2.0)
BPB_WEIGHTS = {"es": 0.40, "ca": 0.20, "gl": 0.20, "eu": 0.20}


def compute_exit_distribution(
    gate_logits: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convierte logits `[K, ...]` en `(probs, cdf, hazard)` truncados al paso K."""
    hazard = torch.sigmoid(gate_logits.float())
    k_steps = hazard.shape[0]
    probs_list: list[torch.Tensor] = []
    surv = torch.ones_like(hazard[0])
    for k in range(k_steps):
        if k == k_steps - 1:
            p_k = surv
        else:
            p_k = surv * hazard[k]
            surv = surv * (1.0 - hazard[k])
        probs_list.append(p_k)
    probs = torch.stack(probs_list, dim=0)
    cdf = torch.cumsum(probs, dim=0)
    return probs, cdf, hazard


def compute_marginal_utility_targets(
    per_step_nll: torch.Tensor,
    delta: float = 0.05,
    temp: float = 0.05,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Objetivos de parada de Ouro Marginal Utility sobre NLL por paso `[K, N]` (nats).

    Para cada paso k in 0..K-2:
      R_k = max(0, nll_k - min_{j > k} nll_j)
    Si R_k <= delta (convergido o los pasos futuros empeoran la NLL), el objetivo -> 1 (parar).
    """
    k_steps, n_tok = per_step_nll.shape
    assert k_steps >= 2
    suffix_min = torch.empty(
        (k_steps - 1, n_tok), device=per_step_nll.device, dtype=torch.float32
    )
    running_min = per_step_nll[k_steps - 1].float()
    for k in range(k_steps - 2, -1, -1):
        suffix_min[k] = running_min
        running_min = torch.minimum(running_min, per_step_nll[k].float())
    remaining_gain = (per_step_nll[: k_steps - 1].float() - suffix_min).clamp_min(0.0)
    halt_targets = torch.sigmoid((delta - remaining_gain) / max(temp, 1e-4))
    return halt_targets, remaining_gain


def geometric_prior(k_steps: int, p: float, device: torch.device) -> torch.Tensor:
    ks = torch.arange(k_steps, device=device, dtype=torch.float32)
    probs = ((1.0 - p) ** ks) * p
    return probs / probs.sum().clamp_min(1e-8)


def train_stage2_gates(
    model: LoopedTransformer,
    batch_iter: Iterable[torch.Tensor],
    max_loops: int = 6,
    steps: int = 300,
    lr: float = 3e-3,
    utility_delta: float = 0.05,
    utility_temp: float = 0.05,
    ponder_prior_p: float = 0.25,
    ponder_kl_beta: float = 0.05,
    device: torch.device | str = "cuda",
) -> tuple[HaltingHead, HaltingHead, dict[str, list[dict[str, float]]]]:
    """Entrena `ouro_gate` y `ponder_gate` en Etapa 2 con el backbone estrictamente congelado."""
    device = torch.device(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    ouro_gate = HaltingHead(model.width, hidden_dim=0, init_bias=-1.0).to(device)
    ponder_gate = HaltingHead(model.width, hidden_dim=0, init_bias=-1.0).to(device)
    opt_ouro = torch.optim.AdamW(ouro_gate.parameters(), lr=lr, weight_decay=1e-4)
    opt_ponder = torch.optim.AdamW(ponder_gate.parameters(), lr=lr, weight_decay=1e-4)

    prior = geometric_prior(max_loops, ponder_prior_p, device).view(max_loops, 1)
    k_grid = torch.arange(1, max_loops + 1, device=device, dtype=torch.float32).view(
        max_loops, 1
    )
    history: dict[str, list[dict[str, float]]] = {"ouro": [], "ponder": []}
    it = iter(batch_iter)
    use_cuda = device.type == "cuda"

    for step in range(1, steps + 1):
        try:
            batch = next(it)
        except StopIteration:
            break
        batch = batch.to(device, non_blocking=use_cuda)
        inp, tgt = batch[:, :-1], batch[:, 1:]

        with torch.no_grad():
            amp_ctx = (
                torch.autocast("cuda", dtype=torch.bfloat16)
                if use_cuda
                else torch.no_grad()
            )
            with amp_ctx:
                step_states, step_logits = model.forward_all_steps(
                    inp, max_loops=max_loops
                )
            k_steps, bsz, seq_len, vocab = step_logits.shape
            flat_states = step_states.reshape(k_steps, bsz * seq_len, model.width).float()
            flat_tgt = tgt.reshape(bsz * seq_len)
            per_step_nll = torch.stack(
                [
                    F.cross_entropy(
                        step_logits[k].float().reshape(bsz * seq_len, vocab),
                        flat_tgt,
                        reduction="none",
                    )
                    for k in range(k_steps)
                ],
                dim=0,
            )
            halt_targets, rem_gain = compute_marginal_utility_targets(
                per_step_nll, delta=utility_delta, temp=utility_temp
            )

        # 1. Ouro Marginal Utility
        opt_ouro.zero_grad(set_to_none=True)
        ouro_logits = torch.stack(
            [ouro_gate(flat_states[k]) for k in range(k_steps)], dim=0
        )
        loss_ouro = F.binary_cross_entropy_with_logits(
            ouro_logits[: k_steps - 1].float(), halt_targets
        )
        loss_ouro.backward()
        torch.nn.utils.clip_grad_norm_(ouro_gate.parameters(), 1.0)
        opt_ouro.step()

        # 2. PonderNet Variational Gate
        opt_ponder.zero_grad(set_to_none=True)
        ponder_logits = torch.stack(
            [ponder_gate(flat_states[k]) for k in range(k_steps)], dim=0
        )
        p_probs, _, _ = compute_exit_distribution(ponder_logits)
        expected_nll = (p_probs * per_step_nll).sum(dim=0).mean()
        kl_prior = (
            p_probs
            * (torch.log(p_probs.clamp_min(1e-8)) - torch.log(prior.clamp_min(1e-8)))
        ).sum(dim=0).mean()
        loss_ponder = expected_nll + ponder_kl_beta * kl_prior
        loss_ponder.backward()
        torch.nn.utils.clip_grad_norm_(ponder_gate.parameters(), 1.0)
        opt_ponder.step()

        if step % 50 == 0 or step == steps:
            with torch.no_grad():
                o_probs, _, _ = compute_exit_distribution(ouro_logits)
                o_exp_k = float((o_probs * k_grid).sum(dim=0).mean().item())
                p_exp_k = float((p_probs * k_grid).sum(dim=0).mean().item())
            history["ouro"].append(
                {
                    "step": float(step),
                    "loss": round(float(loss_ouro.item()), 4),
                    "exp_k": round(o_exp_k, 3),
                    "mean_rem_gain_nats": round(float(rem_gain.mean().item()), 4),
                }
            )
            history["ponder"].append(
                {
                    "step": float(step),
                    "loss": round(float(loss_ponder.item()), 4),
                    "exp_nll": round(float(expected_nll.item()), 4),
                    "kl_prior": round(float(kl_prior.item()), 4),
                    "exp_k": round(p_exp_k, 3),
                }
            )

    ouro_gate.eval()
    ponder_gate.eval()
    return ouro_gate, ponder_gate, history


@dataclass
class LangTrace:
    """Traza compacta por token de una lengua del examen BPB v1.2."""

    lang: str
    total_bytes: int
    nll_nats: np.ndarray  # [K, N_tok] float32
    kl_prev: np.ndarray  # [K, N_tok] float32 (k=0 -> +inf)
    latent_delta: np.ndarray  # [K, N_tok] float32 (k=0 -> +inf)
    entropy: np.ndarray  # [K, N_tok] float32
    ouro_cdf: np.ndarray | None = None  # [K, N_tok] float32
    ponder_cdf: np.ndarray | None = None  # [K, N_tok] float32


def _first_true_idx(cond: np.ndarray) -> np.ndarray:
    """Dada `cond` booleana `[K, N]`, devuelve el primer índice `k` verdadero o `K-1`."""
    k_steps, n_tok = cond.shape
    any_true = cond.any(axis=0)
    first = np.argmax(cond, axis=0)
    return np.where(any_true, first, k_steps - 1)


def _score_selection(
    traces: dict[str, LangTrace],
    selectors: dict[str, np.ndarray],
    model: LoopedTransformer,
    ref_k: int = 3,
) -> dict[str, object]:
    """Calcula BPB por lengua, BPB ponderado, K medio, overthinking y ahorro FLOPs."""
    bpb_lang: dict[str, float] = {}
    mean_k_lang: dict[str, float] = {}
    overthink_hits = 0
    total_tokens = 0
    sum_k = 0.0
    sum_exec_params = 0.0

    # Precalcular parámetros ejecutados por cada k = 1..K_max
    any_trace = next(iter(traces.values()))
    k_max = any_trace.nll_nats.shape[0]
    exec_p_by_idx = np.array(
        [n_executed_params(model, k) for k in range(1, k_max + 1)], dtype=np.float64
    )
    ref_exec_p = float(n_executed_params(model, ref_k))

    for lang, tr in traces.items():
        idx = selectors[lang]  # [N_tok] en 0..K-1
        n_tok = len(idx)
        tok_arange = np.arange(n_tok)
        chosen_nll = tr.nll_nats[idx, tok_arange]
        total_bits = float(chosen_nll.sum()) / LN2
        bpb_lang[lang] = round(total_bits / tr.total_bytes, 6)
        mean_k_lang[lang] = round(float(idx.mean() + 1.0), 4)

        # Overthinking: un paso estrictamente anterior tenía NLL menor por > 0.05 nats
        if k_max > 1:
            prefix_min = np.minimum.accumulate(tr.nll_nats, axis=0)
            earlier_min = np.where(
                idx > 0,
                prefix_min[np.maximum(idx - 1, 0), tok_arange],
                chosen_nll,
            )
            overthink_hits += int(((chosen_nll - earlier_min) > 0.05).sum())

        total_tokens += n_tok
        sum_k += float((idx + 1).sum())
        sum_exec_params += float(exec_p_by_idx[idx].sum())

    if set(bpb_lang.keys()) == set(BPB_WEIGHTS.keys()):
        weighted_bpb = sum(BPB_WEIGHTS[l] * bpb_lang[l] for l in BPB_WEIGHTS)
    else:
        weighted_bpb = float(np.mean(list(bpb_lang.values())))

    mean_k = sum_k / max(total_tokens, 1)
    mean_exec_p = sum_exec_params / max(total_tokens, 1)
    flops_ratio = mean_exec_p / max(ref_exec_p, 1.0)

    return {
        "bpb_ponderado": round(weighted_bpb, 6),
        "bpb_por_lengua": bpb_lang,
        "k_medio": round(mean_k, 4),
        "k_medio_por_lengua": mean_k_lang,
        "params_ejecutados_medios": round(mean_exec_p),
        "ratio_flops_vs_ref": round(flops_ratio, 4),
        "overthinking_rate": round(overthink_hits / max(total_tokens, 1), 4),
    }


def evaluate_all_policies(
    traces: dict[str, LangTrace],
    model: LoopedTransformer,
    ref_k: int = 3,
) -> dict[str, list[dict[str, object]]]:
    """Barre todas las políticas de parada y devuelve la frontera Pareto completa."""
    any_trace = next(iter(traces.values()))
    k_max = any_trace.nll_nats.shape[0]
    results: dict[str, list[dict[str, object]]] = {}

    # 1. Fixed-K (K = 1..K_max)
    fixed_rows = []
    for k in range(1, k_max + 1):
        sel = {l: np.full(tr.nll_nats.shape[1], k - 1, dtype=np.int64) for l, tr in traces.items()}
        row = _score_selection(traces, sel, model, ref_k=ref_k)
        row["threshold"] = k
        fixed_rows.append(row)
    results["fixed_k"] = fixed_rows

    # 2. Oracle BPB (techo teórico: menor k dentro de eps nats del mínimo por token)
    oracle_rows = []
    for eps in (0.0, 0.02, 0.05, 0.10):
        sel = {}
        for l, tr in traces.items():
            best = tr.nll_nats.min(axis=0, keepdims=True)
            sel[l] = _first_true_idx(tr.nll_nats <= best + eps)
        row = _score_selection(traces, sel, model, ref_k=ref_k)
        row["threshold"] = eps
        oracle_rows.append(row)
    results["oracle_bpb"] = oracle_rows

    # 3. KL-Huginn (training-free)
    kl_rows = []
    for tau in (0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.40, 0.80):
        sel = {l: _first_true_idx(tr.kl_prev < tau) for l, tr in traces.items()}
        row = _score_selection(traces, sel, model, ref_k=ref_k)
        row["threshold"] = tau
        kl_rows.append(row)
    results["kl_huginn"] = kl_rows

    # 4. Latent Delta (training-free, CERO coste extra de LM Head)
    lat_rows = []
    for eps in (0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.45, 0.60):
        sel = {l: _first_true_idx(tr.latent_delta < eps) for l, tr in traces.items()}
        row = _score_selection(traces, sel, model, ref_k=ref_k)
        row["threshold"] = eps
        lat_rows.append(row)
    results["latent_delta"] = lat_rows

    # 5. Entropy threshold (training-free)
    ent_rows = []
    for tau_h in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0):
        sel = {l: _first_true_idx(tr.entropy < tau_h) for l, tr in traces.items()}
        row = _score_selection(traces, sel, model, ref_k=ref_k)
        row["threshold"] = tau_h
        ent_rows.append(row)
    results["entropy_margin"] = ent_rows

    # 6. Ouro Marginal Utility (Etapa 2)
    if any_trace.ouro_cdf is not None:
        ouro_rows = []
        for q in (0.15, 0.25, 0.35, 0.50, 0.65, 0.75, 0.85, 0.92, 0.97):
            sel = {
                l: _first_true_idx(tr.ouro_cdf >= q)  # type: ignore[operator]
                for l, tr in traces.items()
            }
            row = _score_selection(traces, sel, model, ref_k=ref_k)
            row["threshold"] = q
            ouro_rows.append(row)
        results["ouro_marginal_cdf"] = ouro_rows

        # 7. Hybrid Ouro + KL
        hyb_rows = []
        for q, tau in ((0.35, 0.25), (0.50, 0.15), (0.65, 0.10), (0.80, 0.05), (0.90, 0.02)):
            sel = {
                l: _first_true_idx((tr.ouro_cdf >= q) & (tr.kl_prev < tau))  # type: ignore[operator]
                for l, tr in traces.items()
            }
            row = _score_selection(traces, sel, model, ref_k=ref_k)
            row["threshold"] = f"q={q},kl={tau}"
            hyb_rows.append(row)
        results["hybrid_ouro_kl"] = hyb_rows

    # 8. PonderNet (Etapa 2)
    if any_trace.ponder_cdf is not None:
        pon_rows = []
        for q in (0.15, 0.25, 0.35, 0.50, 0.65, 0.75, 0.85, 0.92, 0.97):
            sel = {
                l: _first_true_idx(tr.ponder_cdf >= q)  # type: ignore[operator]
                for l, tr in traces.items()
            }
            row = _score_selection(traces, sel, model, ref_k=ref_k)
            row["threshold"] = q
            pon_rows.append(row)
        results["pondernet_cdf"] = pon_rows

    return results
