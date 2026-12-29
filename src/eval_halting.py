#!/usr/bin/env python3
"""Evaluador Etapa 2 (Halting adaptativo) y frontera Pareto BPB vs K medio.

Carga un checkpoint exportado con `save_looped_hf` (o `resume.pt`), entrena opcionalmente
las puertas de parada en Etapa 2 (`ouro_marginal_cdf` y `pondernet_cdf`) con el backbone
congelado y evalúa todas las políticas de parada sobre el examen oficial BPB v1.2
(`spanislm_bpb_heldout`, 600 documentos, `prefix_token_id=1`).

Ejemplo:
  python src/eval_halting.py \
    --checkpoint resultados/minigolfo_loop_recall_sandwich_vark/ck_100 \
    --eval-dir ../parametro-golfo/evals/bpb_heldout/data \
    --max-loops 8 \
    --out-dir resultados/eval_halting_vark
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors
from tokenizers import Tokenizer

from halting import (
    BPB_WEIGHTS,
    LangTrace,
    compute_exit_distribution,
    evaluate_all_policies,
    train_stage2_gates,
)
from model import HaltingHead, LoopedTransformer
from train import CTX, ensure_tokenizer, load_rows

ROOT = Path(__file__).resolve().parent.parent
PREFIX_TOKEN_ID = 1  # <eos>, igual que en lm-eval para Parámetro Golfo


def load_looped_from_checkpoint(
    ckpt_path: Path, device: torch.device
) -> LoopedTransformer:
    """Reconstruye `LoopedTransformer` desde una carpeta `ck_XXX` (`looped_hf`) o `resume.pt`."""
    if ckpt_path.is_dir():
        cfg = json.loads((ckpt_path / "config.json").read_text(encoding="utf-8"))
        if cfg.get("model_type") != "cervantes_looped":
            raise ValueError(
                f"El checkpoint {ckpt_path} tiene model_type={cfg.get('model_type')}; "
                "usa --export-format looped_hf o pasa resume.pt para evaluar K variable."
            )
        model = LoopedTransformer(
            vocab=cfg["vocab_size"],
            width=cfg["hidden_size"],
            heads=cfg["num_attention_heads"],
            kv_heads=cfg["num_key_value_heads"],
            mlp=cfg["intermediate_size"],
            n_prelude=cfg["n_prelude"],
            n_core=cfg["n_core"],
            n_coda=cfg["n_coda"],
            num_loops=cfg["num_loops"],
            lora_rank=cfg.get("lora_rank", 0),
            lora_alpha=cfg.get("lora_alpha", 32.0),
            per_loop_norm=cfg.get("per_loop_norm", False),
            recall_bridge=cfg.get("recall_bridge", "none"),
            sandwich_norm=cfg.get("sandwich_norm", False),
            zero_centered_norm=cfg.get("zero_centered_norm", False),
            tied_embeddings=cfg.get("tie_word_embeddings", True),
            gated_attn=cfg.get("gated_attn", False),
            xsa=cfg.get("xsa", False),
            smear_gate=cfg.get("smear_gate", False),
            bigram_buckets=cfg.get("bigram_buckets", 0),
            bigram_dim=cfg.get("bigram_dim", 64),
            copy_head=cfg.get("copy_head", False),
            copy_dim=cfg.get("copy_dim", 128),
            context=cfg.get("max_position_embeddings", CTX),
        )
        sf_path = ckpt_path / "model.safetensors"
        pt_path = ckpt_path / "pytorch_model.bin"
        raw_sd = (
            load_safetensors(str(sf_path))
            if sf_path.exists()
            else torch.load(pt_path, map_location="cpu", weights_only=True)
        )
        sd = {}
        for k, v in raw_sd.items():
            if k == "lm_head.weight":
                if not cfg.get("tie_word_embeddings", True):
                    sd[k] = v
            elif k.startswith("copy_head."):
                sd[k] = v
            else:
                sd[k.removeprefix("model.")] = v
        missing, unexpected = model.load_state_dict(sd, strict=True)
        assert not missing and not unexpected, (missing, unexpected)
        return model.to(device).eval()

    # Carga directa desde resume.pt
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = state.get("config")
    if cfg is None:
        raise ValueError("resume.pt antiguo sin clave 'config'; indica el ck_100.")
    model = LoopedTransformer(
        width=cfg["width"],
        heads=cfg["heads"],
        kv_heads=cfg["kv_heads"],
        mlp=cfg["mlp"],
        n_prelude=cfg["prelude"],
        n_core=cfg["core"],
        n_coda=cfg["coda"],
        num_loops=cfg["loops"],
        lora_rank=cfg.get("lora_rank", 0),
        recall_bridge=cfg.get("recall_bridge", "none"),
        sandwich_norm=cfg.get("sandwich_norm", False),
        zero_centered_norm=cfg.get("zero_centered_norm", False),
        context=cfg.get("ctx", CTX),
    )
    model.load_state_dict(state["model"], strict=True)
    return model.to(device).eval()


def rolling_windows(
    token_ids: list[int], ctx: int = CTX, prefix_id: int = PREFIX_TOKEN_ID
) -> list[tuple[list[int], list[int]]]:
    """Ventanas rodantes sin solape idénticas a `lm_eval` `loglikelihood_rolling` (context_len=1)."""
    if not token_ids:
        return []
    windows: list[tuple[list[int], list[int]]] = []
    n = len(token_ids)
    pos = 0
    while pos < n:
        end = min(pos + ctx, n)
        tgt = token_ids[pos:end]
        first = prefix_id if pos == 0 else token_ids[pos - 1]
        inp = [first] + tgt[:-1]
        windows.append((inp, tgt))
        pos = end
    return windows


def _stage2_batches(
    rows: np.ndarray, batch_size: int, steps: int, seed: int
) -> Iterator[torch.Tensor]:
    """Itera sobre filas del final del shard para entrenar las puertas Etapa 2 sin contaminar el examen."""
    rng = np.random.default_rng(seed)
    n_rows = len(rows)
    # Usamos el último 5 % del shard de entrenamiento (o todo si es pequeño)
    pool_start = max(0, n_rows - max(batch_size * steps * 2, 10_000))
    pool = rows[pool_start:]
    for _ in range(steps):
        idx = rng.integers(0, len(pool), size=batch_size)
        yield torch.from_numpy(pool[idx].astype(np.int64))


@torch.no_grad()
def collect_bpb_traces(
    model: LoopedTransformer,
    eval_dir: Path,
    tokenizer: Tokenizer,
    max_loops: int,
    device: torch.device,
    ouro_gate: HaltingHead | None = None,
    ponder_gate: HaltingHead | None = None,
    batch_size: int = 8,
    max_docs_per_lang: int | None = None,
) -> dict[str, LangTrace]:
    """Evalúa los 600 documentos de BPB v1.2 registrando señales por token y profundidad k=1..K."""
    model.eval()
    use_cuda = device.type == "cuda"
    traces: dict[str, LangTrace] = {}

    for lang in ("es", "ca", "gl", "eu"):
        jsonl_path = eval_dir / f"bpb_{lang}.jsonl"
        if not jsonl_path.exists():
            continue

        docs: list[str] = []
        with open(jsonl_path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                docs.append(obj["text"])
                if max_docs_per_lang is not None and len(docs) >= max_docs_per_lang:
                    break

        total_bytes = sum(len(d.encode("utf-8")) for d in docs)
        all_windows: list[tuple[list[int], list[int]]] = []
        for d in docs:
            ids = tokenizer.encode(d, add_special_tokens=False).ids
            all_windows.extend(rolling_windows(ids, ctx=model.context))

        # Agrupamos ventanas por longitud para procesar en lotes sin padding (exactitud total)
        by_len: dict[int, list[tuple[list[int], list[int]]]] = {}
        for w in all_windows:
            by_len.setdefault(len(w[0]), []).append(w)

        nll_chunks: list[np.ndarray] = []
        kl_chunks: list[np.ndarray] = []
        lat_chunks: list[np.ndarray] = []
        ent_chunks: list[np.ndarray] = []
        ouro_chunks: list[np.ndarray] = []
        ponder_chunks: list[np.ndarray] = []

        for seq_len, group in sorted(by_len.items()):
            for i in range(0, len(group), batch_size):
                sub = group[i : i + batch_size]
                inp = torch.tensor([w[0] for w in sub], dtype=torch.long, device=device)
                tgt = torch.tensor([w[1] for w in sub], dtype=torch.long, device=device)
                bsz = inp.shape[0]
                n_tok = bsz * seq_len

                amp_ctx = (
                    torch.autocast("cuda", dtype=torch.bfloat16)
                    if use_cuda
                    else torch.no_grad()
                )
                with amp_ctx:
                    states, logits = model.forward_all_steps(inp, max_loops=max_loops)

                k_steps, _, _, vocab = logits.shape
                flat_states = states.float().reshape(k_steps, n_tok, model.width)
                flat_tgt = tgt.reshape(n_tok)

                nll_k = torch.empty((k_steps, n_tok), device=device, dtype=torch.float32)
                kl_k = torch.full(
                    (k_steps, n_tok), float("inf"), device=device, dtype=torch.float32
                )
                lat_k = torch.full(
                    (k_steps, n_tok), float("inf"), device=device, dtype=torch.float32
                )
                ent_k = torch.empty((k_steps, n_tok), device=device, dtype=torch.float32)

                prev_logp: torch.Tensor | None = None
                for k in range(k_steps):
                    logp = F.log_softmax(
                        logits[k].float().reshape(n_tok, vocab), dim=-1
                    )
                    p = logp.exp()
                    nll_k[k] = -logp.gather(-1, flat_tgt.unsqueeze(-1)).squeeze(-1)
                    ent_k[k] = -(p * logp).sum(dim=-1)
                    if prev_logp is not None:
                        # D_KL(p_k || p_{k-1})
                        kl_k[k] = (p * (logp - prev_logp)).sum(dim=-1).clamp_min(0.0)
                        diff = (flat_states[k] - flat_states[k - 1]).norm(dim=-1)
                        denom = flat_states[k].norm(dim=-1).clamp_min(1e-8)
                        lat_k[k] = diff / denom
                    prev_logp = logp

                nll_chunks.append(nll_k.cpu().numpy())
                kl_chunks.append(kl_k.cpu().numpy())
                lat_chunks.append(lat_k.cpu().numpy())
                ent_chunks.append(ent_k.cpu().numpy())

                if ouro_gate is not None:
                    o_logits = torch.stack(
                        [ouro_gate(flat_states[k]) for k in range(k_steps)], dim=0
                    )
                    _, o_cdf, _ = compute_exit_distribution(o_logits)
                    ouro_chunks.append(o_cdf.cpu().numpy())

                if ponder_gate is not None:
                    p_logits = torch.stack(
                        [ponder_gate(flat_states[k]) for k in range(k_steps)], dim=0
                    )
                    _, p_cdf, _ = compute_exit_distribution(p_logits)
                    ponder_chunks.append(p_cdf.cpu().numpy())

        traces[lang] = LangTrace(
            lang=lang,
            total_bytes=total_bytes,
            nll_nats=np.concatenate(nll_chunks, axis=1),
            kl_prev=np.concatenate(kl_chunks, axis=1),
            latent_delta=np.concatenate(lat_chunks, axis=1),
            entropy=np.concatenate(ent_chunks, axis=1),
            ouro_cdf=np.concatenate(ouro_chunks, axis=1) if ouro_chunks else None,
            ponder_cdf=np.concatenate(ponder_chunks, axis=1) if ponder_chunks else None,
        )
        print(
            f"[EvalBPB] {lang.upper()}: {len(docs)} docs | {total_bytes:,} bytes | "
            f"{traces[lang].nll_nats.shape[1]:,} tokens",
            flush=True,
        )
    return traces


def plot_pareto(
    policies: dict[str, list[dict[str, object]]],
    out_png: Path,
    baseline_bpb: float = 1.1688,
    title: str = "Frontera Pareto — BPB ponderado v1.2 vs profundidad media (K)",
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[Aviso] matplotlib no instalado; se omite la gráfica PNG.")
        return

    fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=160)
    styles = {
        "fixed_k": ("#1f2937", "o-", "Fixed K (1..K_max)"),
        "ouro_marginal_cdf": ("#2563eb", "s-", "Ouro Marginal (Etapa 2)"),
        "pondernet_cdf": ("#7c3aed", "^-", "PonderNet (Etapa 2)"),
        "hybrid_ouro_kl": ("#059669", "D-", "Hybrid Ouro + KL"),
        "kl_huginn": ("#d97706", "v--", "KL-Huginn (0-shot)"),
        "latent_delta": ("#dc2626", "x--", "Latent Delta (0 coste LM Head)"),
        "oracle_bpb": ("#6b7280", "*:", "Oracle BPB (techo teórico)"),
    }
    for name, (color, fmt, label) in styles.items():
        rows = policies.get(name)
        if not rows:
            continue
        pts = sorted(rows, key=lambda r: float(r["k_medio"]))
        xs = [float(r["k_medio"]) for r in pts]
        ys = [float(r["bpb_ponderado"]) for r in pts]
        ax.plot(xs, ys, fmt, color=color, label=label, linewidth=1.8, markersize=5.5)

    ax.axhline(
        baseline_bpb,
        color="#111827",
        linestyle="-.",
        linewidth=1.2,
        alpha=0.75,
        label=f"Baseline Denso 97.6M ({baseline_bpb:.4f})",
    )
    ax.set_xlabel("Profundidad media ejecutada por token (K medio)")
    ax.set_ylabel("BPB ponderado v1.2 (menor es mejor)")
    ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.5, frameon=True)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
    print(f"[Plot] Guardado -> {out_png}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--eval-dir", type=Path, required=True)
    ap.add_argument(
        "--tokenizer",
        type=Path,
        default=ROOT / "tokenizer" / "spanislm-16k-baseline" / "tokenizer.json",
    )
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-loops", type=int, default=6)
    ap.add_argument("--ref-k", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    ap.add_argument("--skip-stage2", action="store_true")
    ap.add_argument("--stage2-steps", type=int, default=300)
    ap.add_argument("--stage2-batch", type=int, default=8)
    ap.add_argument("--stage2-lr", type=float, default=3e-3)
    ap.add_argument("--etapa", choices=("minigolfo", "golfo"), default="minigolfo")
    ap.add_argument("--max-docs-per-lang", type=int, default=None)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--title", type=str, default=None)
    args = ap.parse_args()

    use_cuda = (args.device == "cuda") or (
        args.device == "auto" and torch.cuda.is_available()
    )
    device = torch.device("cuda" if use_cuda else "cpu")

    tok_path = ensure_tokenizer(args.tokenizer)
    tokenizer = Tokenizer.from_file(str(tok_path))
    model = load_looped_from_checkpoint(args.checkpoint, device=device)

    ouro_gate: HaltingHead | None = None
    ponder_gate: HaltingHead | None = None
    stage2_history: dict[str, list[dict[str, float]]] = {}

    if not args.skip_stage2:
        print(
            f"[Stage 2] Entrenando puertas Ouro + PonderNet ({args.stage2_steps} pasos, K_max={args.max_loops})...",
            flush=True,
        )
        rows = load_rows(args.etapa)
        batch_it = _stage2_batches(rows, args.stage2_batch, args.stage2_steps, args.seed)
        ouro_gate, ponder_gate, stage2_history = train_stage2_gates(
            model=model,
            batch_iter=batch_it,
            max_loops=args.max_loops,
            steps=args.stage2_steps,
            lr=args.stage2_lr,
            device=device,
        )
        args.out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "ouro_gate": ouro_gate.state_dict(),
                "ponder_gate": ponder_gate.state_dict(),
                "max_loops": args.max_loops,
            },
            args.out_dir / "stage2_gates.pt",
        )

    traces = collect_bpb_traces(
        model=model,
        eval_dir=args.eval_dir,
        tokenizer=tokenizer,
        max_loops=args.max_loops,
        device=device,
        ouro_gate=ouro_gate,
        ponder_gate=ponder_gate,
        batch_size=args.batch_size,
        max_docs_per_lang=args.max_docs_per_lang,
    )
    policies = evaluate_all_policies(traces, model=model, ref_k=args.ref_k)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "checkpoint": str(args.checkpoint),
        "max_loops": args.max_loops,
        "ref_k": args.ref_k,
        "stage2_history": stage2_history,
        "policies": policies,
    }
    out_json = args.out_dir / "halting_pareto.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Tabla resumen en consola
    print("\n=== Fixed-K BPB ponderado v1.2 ===")
    print(f"{'K':>3} | {'BPB':>8} | {'ES':>7} | {'CA':>7} | {'GL':>7} | {'EU':>7} | {'Overthk':>7}")
    for row in policies["fixed_k"]:
        bl = row["bpb_por_lengua"]
        print(
            f"{row['threshold']:>3} | {row['bpb_ponderado']:>8.4f} | "
            f"{bl.get('es', math.nan):>7.4f} | {bl.get('ca', math.nan):>7.4f} | "
            f"{bl.get('gl', math.nan):>7.4f} | {bl.get('eu', math.nan):>7.4f} | "
            f"{row['overthinking_rate']:>7.3f}"
        )

    print("\n=== Mejor punto por política (menor BPB) ===")
    for pname, rows in policies.items():
        best = min(rows, key=lambda r: float(r["bpb_ponderado"]))
        print(
            f"  {pname:<18} BPB={best['bpb_ponderado']:.4f} @ K_medio={best['k_medio']:.2f} "
            f"(FLOPs={best['ratio_flops_vs_ref']:.2f}x, thr={best['threshold']})"
        )

    plot_pareto(
        policies,
        args.out_dir / "pareto_bpb_vs_k.png",
        title=args.title or f"Pareto BPB v1.2 vs K medio ({args.checkpoint.parent.name})",
    )
    print(f"\n[OK] Informe guardado en {out_json}", flush=True)


if __name__ == "__main__":
    main()
