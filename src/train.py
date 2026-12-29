#!/usr/bin/env python3
"""Entrenamiento de LoopedTransformer sobre el dataset oficial de Parámetro Golfo.

Soporta:
  - Loop puro estilo Inkling y RRT LoRA opcional (100 % compatible con la v1)
  - RecallBridge (`additive` | `gated_concat`), Sandwich Core Norm, Gated Attention y XSA
  - Entrada/salida desatadas (`--untied-embeddings`), SmearGate, BigramHash y CausalCopyHead
  - K variable por paso con coste exacto en FLOPs (`--variable-k`)
  - Optimizadores `adamw` y `muon` (con LRs por grupo y warmup de momento), calendarios
    `cosine`, `wsd` (`1-sqrt`) y `wsd_linear`, y promedio móvil de pesos (`--ema`)
  - Exportación automática a `Qwen3ForCausalLM` o `LoopedGPTForCausalLM` autocontenido
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import shutil
import time
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from hf_export.configuration_looped import LoopedGPTConfig
from hf_export.modeling_looped import LoopedGPTForCausalLM
from model import LoopedTransformer, n_executed_params, n_params
from optim import WeightEMA, build_optimizer, lr_scale_at, muon_momentum_at

ROOT = Path(__file__).resolve().parent.parent
DATASET = "rubenfb23/parametro-golfo-train"
REVISION = "afaac338583a34e7437504a26f2bfb12f7424285"
TOKENIZER_URL = (
    "https://raw.githubusercontent.com/cervanteslabs/parametro-golfo/main/"
    "tokenizer/spanislm-16k-baseline/tokenizer.json"
)
TOKENIZER_SHA256 = "05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55"

STAGES = {
    "minigolfo": {
        "flops_budget": 6 * 97_638_912 * 499_968_000,
        "max_tokens": 500_000_000,
        "ficheros": 1,
    },
    "golfo": {
        "flops_budget": 6 * 97_638_912 * 2_000_000_000,
        "max_tokens": 2_000_000_000,
        "ficheros": 4,
    },
}
VOCAB, CTX, BATCH, SEED = 16384, 1000, 128, 101
LR, MUON_LR, BETAS, WEIGHT_DECAY, CLIP, WARMUP, FLOOR = (
    6e-4,
    4e-3,
    (0.9, 0.95),
    0.1,
    1.0,
    0.02,
    0.1,
)
CHECKPOINTS = (0.10, 0.25, 0.50, 0.75, 1.00)


def ensure_tokenizer(tok_path: Path) -> Path:
    """Usa `tok_path` si existe; si no, descarga y verifica por SHA-256 el tokenizador oficial."""
    if not tok_path.exists():
        tok_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(TOKENIZER_URL, tok_path)
    digest = hashlib.sha256(tok_path.read_bytes()).hexdigest()
    assert digest == TOKENIZER_SHA256, f"SHA-256 inesperado en {tok_path}: {digest}"
    return tok_path


def load_rows(stage: str) -> np.ndarray:
    parts = []
    for i in range(STAGES[stage]["ficheros"]):
        path = hf_hub_download(
            DATASET,
            f"data/train-{i:05d}-of-00004.parquet",
            repo_type="dataset",
            revision=REVISION,
        )
        col = pq.read_table(path, columns=["tokens"]).column("tokens").combine_chunks()
        parts.append(col.flatten().to_numpy().reshape(-1, CTX + 1))
    return np.concatenate(parts) if len(parts) > 1 else parts[0]


def lr_at(
    step: int,
    total: int,
    lr: float = LR,
    schedule: str = "cosine",
) -> float:
    return lr * lr_scale_at(step, total, schedule=schedule, warmup_ratio=WARMUP, floor=FLOOR)


def build_k_schedule(
    net: LoopedTransformer,
    stage_flops_budget: int,
    stage_max_tokens: int,
    variable_k: bool,
    k_min: int,
    k_max: int,
    seed: int,
    fixed_steps: int | None = None,
    batch_size: int = BATCH,
    ctx: int = CTX,
) -> tuple[list[int], int]:
    """Construye la secuencia determinista de profundidades `k` respetando FLOPs y datos."""
    tokens_per_step = batch_size * ctx

    if not variable_k:
        exec_p = n_executed_params(net)
        if fixed_steps is not None:
            steps = fixed_steps
        else:
            max_tokens_by_flops = stage_flops_budget // (6 * exec_p)
            tokens_target = min(max_tokens_by_flops, stage_max_tokens)
            steps = tokens_target // tokens_per_step
        ks = [net.num_loops] * steps
        total_flops = steps * 6 * exec_p * tokens_per_step
        return ks, total_flops

    if net.lora_rank > 0 or net.per_loop_norm:
        raise ValueError(
            "--variable-k requiere núcleo homogéneo en k (--lora-rank 0 y sin per_loop_norm)."
        )

    assert 1 <= k_min <= net.num_loops <= k_max, (
        f"Se requiere 1 <= k_min ({k_min}) <= loops ({net.num_loops}) <= k_max ({k_max})"
    )
    vals = np.arange(k_min, k_max + 1, dtype=np.int64)
    dist_from_center = np.abs(vals - net.num_loops).astype(np.float64)
    raw_w = np.exp(-0.35 * dist_from_center)
    probs = raw_w / raw_w.sum()

    if abs(float(np.dot(vals, probs)) - float(net.num_loops)) > 1e-6 and len(vals) > 1:
        lo, hi = -10.0, 10.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            w = raw_w * np.exp(mid * (vals - net.num_loops))
            p = w / w.sum()
            if float(np.dot(vals, p)) < float(net.num_loops):
                lo = mid
            else:
                hi = mid
        probs = raw_w * np.exp(0.5 * (lo + hi) * (vals - net.num_loops))
        probs = probs / probs.sum()

    flops_per_k = {
        int(k): 6 * n_executed_params(net, int(k)) * tokens_per_step for k in vals
    }
    rng = np.random.default_rng(seed + 1000)

    if fixed_steps is not None:
        ks = [int(k) for k in rng.choice(vals, size=fixed_steps, p=probs)]
        return ks, sum(flops_per_k[k] for k in ks)

    max_data_steps = stage_max_tokens // tokens_per_step
    ks: list[int] = []
    cum_flops = 0
    for _ in range(max_data_steps):
        k_cand = int(rng.choice(vals, p=probs))
        f_cand = flops_per_k[k_cand]
        if cum_flops + f_cand > stage_flops_budget:
            break
        ks.append(k_cand)
        cum_flops += f_cand
    return ks, cum_flops


def _save_tokenizer(tok_path: Path, out: Path) -> None:
    PreTrainedTokenizerFast(
        tokenizer_file=str(tok_path),
        bos_token="<bos>",
        eos_token="<eos>",
        clean_up_tokenization_spaces=False,
    ).save_pretrained(out)


def clean_state_dict(net: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Devuelve state_dict en CPU eliminando prefijos `._orig_mod.` de torch.compile por bloque."""
    return {
        k.replace("._orig_mod.", "."): v.detach().cpu()
        for k, v in net.state_dict().items()
    }


def _net_with_override(
    net: LoopedTransformer, state_dict_override: dict[str, torch.Tensor] | None
) -> LoopedTransformer:
    if state_dict_override is None:
        return net
    tmp = LoopedTransformer(
        vocab=net.vocab,
        width=net.width,
        heads=net.heads,
        kv_heads=net.kv_heads,
        mlp=net.mlp,
        n_prelude=net.n_prelude,
        n_core=net.n_core,
        n_coda=net.n_coda,
        num_loops=net.num_loops,
        lora_rank=net.lora_rank,
        lora_alpha=net.lora_alpha,
        per_loop_norm=net.per_loop_norm,
        recall_bridge=net.recall_bridge_mode,
        sandwich_norm=net.sandwich_norm,
        zero_centered_norm=net.zero_centered_norm,
        tied_embeddings=net.tied_embeddings,
        gated_attn=net.gated_attn,
        xsa=net.xsa,
        smear_gate=net.smear_gate,
        bigram_buckets=net.bigram_buckets,
        bigram_dim=net.bigram_dim,
        copy_head=net.copy_head_enabled,
        copy_dim=net.copy_dim,
        context=net.context,
    )
    tmp.load_state_dict(state_dict_override, strict=True)
    return tmp


def save_qwen3_hf(
    net: LoopedTransformer,
    out: Path,
    tok_path: Path,
    state_dict_override: dict[str, torch.Tensor] | None = None,
) -> None:
    """Desenrolla LoopedTransformer (fusionando LoRAs si aplica) a Qwen3ForCausalLM."""
    src = _net_with_override(net, state_dict_override)
    cfg = Qwen3Config(
        vocab_size=src.vocab,
        hidden_size=src.width,
        intermediate_size=src.mlp,
        num_hidden_layers=src.effective_layers,
        num_attention_heads=src.heads,
        num_key_value_heads=src.kv_heads,
        head_dim=src.head_dim,
        hidden_act="silu",
        max_position_embeddings=src.context,
        rms_norm_eps=1e-6,
        tie_word_embeddings=True,
        rope_theta=10000.0,
        attention_bias=False,
        attention_dropout=0.0,
        bos_token_id=0,
        eos_token_id=1,
    )
    new: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": src.emb.weight.detach().cpu(),
        "model.norm.weight": src.ln.weight.detach().cpu(),
    }
    for i, layer_sd in enumerate(src.unrolled_layer_tensors()):
        prefix = f"model.layers.{i}."
        for k, v in layer_sd.items():
            new[prefix + k] = v

    hf = Qwen3ForCausalLM(cfg)
    missing, unexpected = hf.load_state_dict(new, strict=False)
    hf.tie_weights()
    assert not unexpected and set(missing) <= {"lm_head.weight"}, (missing, unexpected)
    hf.save_pretrained(out)
    _save_tokenizer(tok_path, out)


def save_looped_hf(
    net: LoopedTransformer,
    out: Path,
    tok_path: Path,
    eval_loops: int | None = None,
    state_dict_override: dict[str, torch.Tensor] | None = None,
) -> None:
    """Exporta LoopedTransformer como paquete HF autocontenido (`trust_remote_code=True`)."""
    cfg = LoopedGPTConfig(
        vocab_size=net.vocab,
        hidden_size=net.width,
        num_attention_heads=net.heads,
        num_key_value_heads=net.kv_heads,
        intermediate_size=net.mlp,
        n_prelude=net.n_prelude,
        n_core=net.n_core,
        n_coda=net.n_coda,
        num_loops=net.num_loops,
        eval_loops=net.num_loops if eval_loops is None else eval_loops,
        lora_rank=net.lora_rank,
        lora_alpha=net.lora_alpha,
        per_loop_norm=net.per_loop_norm,
        recall_bridge=net.recall_bridge_mode,
        sandwich_norm=net.sandwich_norm,
        zero_centered_norm=net.zero_centered_norm,
        gated_attn=net.gated_attn,
        xsa=net.xsa,
        smear_gate=net.smear_gate,
        bigram_buckets=net.bigram_buckets,
        bigram_dim=net.bigram_dim,
        copy_head=net.copy_head_enabled,
        copy_dim=net.copy_dim,
        max_position_embeddings=net.context,
        rope_theta=10000.0,
        rms_norm_eps=1e-6,
        tie_word_embeddings=net.tied_embeddings,
        bos_token_id=0,
        eos_token_id=1,
    )
    cfg.auto_map = {
        "AutoConfig": "configuration_looped.LoopedGPTConfig",
        "AutoModelForCausalLM": "modeling_looped.LoopedGPTForCausalLM",
    }
    cfg.architectures = ["LoopedGPTForCausalLM"]

    hf = LoopedGPTForCausalLM(cfg)
    raw_sd = (
        clean_state_dict(net) if state_dict_override is None else state_dict_override
    )
    hf_sd: dict[str, torch.Tensor] = {}
    for k, v in raw_sd.items():
        if k == "lm_head.weight" or k.startswith("copy_head."):
            hf_sd[k] = v
        else:
            hf_sd[f"model.{k}"] = v
    missing, unexpected = hf.load_state_dict(hf_sd, strict=False)
    if net.tied_embeddings:
        hf.tie_weights()
        assert not unexpected and set(missing) <= {"lm_head.weight"}, (missing, unexpected)
    else:
        assert not unexpected and not missing, (missing, unexpected)

    out.mkdir(parents=True, exist_ok=True)
    hf.save_pretrained(out)
    hf_export_dir = Path(__file__).resolve().parent / "hf_export"
    for fname in ("configuration_looped.py", "modeling_looped.py"):
        shutil.copy2(hf_export_dir / fname, out / fname)
    _save_tokenizer(tok_path, out)


def save_hf(
    net: LoopedTransformer,
    out: Path,
    tok_path: Path,
    export_format: str = "auto",
    prefer_looped: bool = False,
    state_dict_override: dict[str, torch.Tensor] | None = None,
) -> str:
    """Exporta a Qwen3ForCausalLM o LoopedGPTForCausalLM según arquitectura y preferencias."""
    if export_format == "qwen3":
        save_qwen3_hf(net, out, tok_path, state_dict_override=state_dict_override)
        return "qwen3"
    if export_format == "looped_hf":
        save_looped_hf(net, out, tok_path, state_dict_override=state_dict_override)
        return "looped_hf"
    if net.can_export_qwen3() and not prefer_looped:
        save_qwen3_hf(net, out, tok_path, state_dict_override=state_dict_override)
        return "qwen3"
    save_looped_hf(net, out, tok_path, state_dict_override=state_dict_override)
    return "looped_hf"


def compile_model_blocks(net: LoopedTransformer) -> None:
    """Compila los bloques internamente para evitar recompilaciones al variar K."""
    for i in range(len(net.prelude)):
        net.prelude[i] = torch.compile(net.prelude[i])  # type: ignore[assignment]
    for i in range(len(net.core)):
        net.core[i] = torch.compile(net.core[i])  # type: ignore[assignment]
    for i in range(len(net.coda)):
        net.coda[i] = torch.compile(net.coda[i])  # type: ignore[assignment]
    if net.recall_bridge_mode != "none":
        net.recall_bridge = torch.compile(net.recall_bridge)  # type: ignore[assignment]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--etapa", choices=list(STAGES), default="minigolfo")
    ap.add_argument("--salida", type=Path, default=ROOT / "resultados" / "loop_puro")
    ap.add_argument(
        "--tokenizer",
        type=Path,
        default=ROOT / "tokenizer" / "spanislm-16k-baseline" / "tokenizer.json",
    )
    ap.add_argument("--microbatch", type=int, default=16)
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--ctx", type=int, default=CTX)
    ap.add_argument("--pasos", type=int, help="prueba corta con este número de pasos")
    ap.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument(
        "--synthetic-smoke",
        action="store_true",
        help="usa bloques aleatorios en memoria para pruebas locales sin descargar parquets",
    )
    # Arquitectura estilo Inkling (prelude -> core x K -> coda)
    ap.add_argument("--width", type=int, default=768)
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--kv-heads", type=int, default=12)
    ap.add_argument("--mlp", type=int, default=2048)
    ap.add_argument("--prelude", type=int, default=2)
    ap.add_argument("--core", type=int, default=3)
    ap.add_argument("--coda", type=int, default=1)
    ap.add_argument("--loops", type=int, default=3)
    ap.add_argument("--lora-rank", type=int, default=0)
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    # Extensiones arquitectónicas
    ap.add_argument(
        "--recall-bridge",
        choices=("none", "additive", "gated_concat"),
        default="none",
    )
    ap.add_argument("--sandwich-norm", action="store_true")
    ap.add_argument("--zero-centered-norm", action="store_true")
    ap.add_argument("--untied-embeddings", action="store_true")
    ap.add_argument("--gated-attn", action="store_true")
    ap.add_argument("--xsa", action="store_true")
    ap.add_argument("--smear-gate", action="store_true")
    ap.add_argument("--bigram-buckets", type=int, default=0)
    ap.add_argument("--bigram-dim", type=int, default=64)
    ap.add_argument("--copy-head", action="store_true")
    ap.add_argument("--copy-dim", type=int, default=128)
    # Extensiones de entrenamiento
    ap.add_argument("--variable-k", action="store_true")
    ap.add_argument("--k-min", type=int, default=1)
    ap.add_argument("--k-max", type=int, default=None)
    ap.add_argument("--bptt-window", type=int, default=0)
    ap.add_argument("--optimizer", choices=("adamw", "muon"), default="adamw")
    ap.add_argument(
        "--schedule", choices=("cosine", "wsd", "wsd_linear"), default="cosine"
    )
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--muon-lr", type=float, default=MUON_LR)
    ap.add_argument("--emb-lr", type=float, default=None)
    ap.add_argument("--head-lr", type=float, default=None)
    ap.add_argument("--beta2", type=float, default=BETAS[1])
    ap.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    ap.add_argument("--warmup-steps", type=int, default=0)
    ap.add_argument("--cooldown-ratio", type=float, default=0.15)
    ap.add_argument("--floor", type=float, default=FLOOR)
    ap.add_argument("--muon-momentum-warmup", type=int, default=0)
    ap.add_argument("--ema", action="store_true")
    ap.add_argument("--ema-min-alpha", type=float, default=0.005)
    ap.add_argument(
        "--export-format",
        choices=("auto", "qwen3", "looped_hf"),
        default="auto",
    )
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    use_cuda = (args.device == "cuda") or (
        args.device == "auto" and torch.cuda.is_available()
    )
    device = torch.device("cuda" if use_cuda else "cpu")

    world, local = (
        int(os.environ.get("WORLD_SIZE", "1")),
        int(os.environ.get("LOCAL_RANK", "0")),
    )
    if use_cuda:
        torch.cuda.set_device(local)
    if world > 1:
        dist.init_process_group("nccl" if use_cuda else "gloo")
    main_rank = local == 0

    tok_path = ensure_tokenizer(args.tokenizer) if main_rank else args.tokenizer
    if world > 1:
        dist.barrier()

    torch.manual_seed(args.seed)
    if use_cuda:
        torch.set_float32_matmul_precision("high")

    net = LoopedTransformer(
        vocab=VOCAB,
        width=args.width,
        heads=args.heads,
        kv_heads=args.kv_heads,
        mlp=args.mlp,
        n_prelude=args.prelude,
        n_core=args.core,
        n_coda=args.coda,
        num_loops=args.loops,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        recall_bridge=args.recall_bridge,
        sandwich_norm=args.sandwich_norm,
        zero_centered_norm=args.zero_centered_norm,
        tied_embeddings=not args.untied_embeddings,
        gated_attn=args.gated_attn,
        xsa=args.xsa,
        smear_gate=args.smear_gate,
        bigram_buckets=args.bigram_buckets,
        bigram_dim=args.bigram_dim,
        copy_head=args.copy_head,
        copy_dim=args.copy_dim,
        context=args.ctx,
    ).to(device)

    k_max = args.k_max if args.k_max is not None else max(2 * args.loops - 1, args.loops)
    stage_cfg = STAGES[args.etapa]
    k_schedule, total_flops = build_k_schedule(
        net=net,
        stage_flops_budget=stage_cfg["flops_budget"],
        stage_max_tokens=stage_cfg["max_tokens"],
        variable_k=args.variable_k,
        k_min=args.k_min,
        k_max=k_max,
        seed=args.seed,
        fixed_steps=args.pasos,
        batch_size=args.batch,
        ctx=args.ctx,
    )
    total = len(k_schedule)
    unique_p = n_params(net)
    exec_p_nom = n_executed_params(net)
    mean_k = float(np.mean(k_schedule))
    mean_exec_p = round(
        float(np.mean([n_executed_params(net, k) for k in k_schedule]))
    )

    if args.synthetic_smoke:
        rng_data = np.random.default_rng(args.seed)
        rows = rng_data.integers(
            0, VOCAB, size=(total * args.batch, args.ctx + 1), dtype=np.int32
        )
    else:
        rows = load_rows(args.etapa)
        assert len(rows) >= total * args.batch, (
            f"Dataset tiene {len(rows)} filas, hacen falta {total * args.batch}"
        )

    run_config = {
        "etapa": args.etapa,
        "total": total,
        "seed": args.seed,
        "width": args.width,
        "heads": args.heads,
        "kv_heads": args.kv_heads,
        "mlp": args.mlp,
        "prelude": args.prelude,
        "core": args.core,
        "coda": args.coda,
        "loops": args.loops,
        "lora_rank": args.lora_rank,
        "recall_bridge": args.recall_bridge,
        "sandwich_norm": args.sandwich_norm,
        "zero_centered_norm": args.zero_centered_norm,
        "tied_embeddings": not args.untied_embeddings,
        "gated_attn": args.gated_attn,
        "xsa": args.xsa,
        "smear_gate": args.smear_gate,
        "bigram_buckets": args.bigram_buckets,
        "copy_head": args.copy_head,
        "variable_k": args.variable_k,
        "k_min": args.k_min if args.variable_k else args.loops,
        "k_max": k_max if args.variable_k else args.loops,
        "optimizer": args.optimizer,
        "schedule": args.schedule,
        "lr": args.lr,
        "muon_lr": args.muon_lr,
        "emb_lr": args.emb_lr,
        "head_lr": args.head_lr,
        "beta2": args.beta2,
        "ema": args.ema,
        "batch": args.batch,
        "ctx": args.ctx,
    }

    if main_rank:
        print(
            f"[LoopedTransformer] {args.prelude}+{args.core}x{args.loops}+{args.coda}={net.effective_layers}L "
            f"kv={args.kv_heads} | bridge={args.recall_bridge} sw={args.sandwich_norm} "
            f"gated={args.gated_attn} xsa={args.xsa} untied={args.untied_embeddings} "
            f"smear={args.smear_gate} bigram={args.bigram_buckets} copy={args.copy_head} | "
            f"opt={args.optimizer}/{args.schedule} ema={args.ema} bs={args.batch} | "
            f"unique={unique_p:,} | exec={mean_exec_p:,} | steps={total} "
            f"({total * args.batch * args.ctx:,} tok, {total_flops:.3e} FLOPs)",
            flush=True,
        )

    opt = build_optimizer(
        net,
        optimizer_name=args.optimizer,
        lr=args.lr,
        muon_lr=args.muon_lr,
        emb_lr=args.emb_lr,
        head_lr=args.head_lr,
        weight_decay=args.weight_decay,
        betas=(BETAS[0], args.beta2),
        fused=use_cuda,
    )
    ema = WeightEMA(net, min_alpha=args.ema_min_alpha) if args.ema else None

    out = args.salida
    if main_rank:
        out.mkdir(parents=True, exist_ok=True)
    start, elapsed, resume = 0, 0.0, out / "resume.pt"
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        saved_cfg = state.get("config")
        if saved_cfg is not None and saved_cfg != run_config:
            raise ValueError(
                f"resume.pt incompatible con la configuración actual: {saved_cfg} != {run_config}"
            )
        assert state["total"] == total, (
            "el resume.pt es de otra ejecución; usa otra carpeta"
        )
        clean_sd = {k.replace("._orig_mod.", "."): v for k, v in state["model"].items()}
        net.load_state_dict(clean_sd)
        opt.load_state_dict(state["opt"])
        if ema is not None and "ema" in state:
            ema.load_state_dict(state["ema"])
        start, elapsed = state["step"], state["elapsed"]

    if use_cuda and not args.no_compile:
        if args.variable_k or args.copy_head:
            compile_model_blocks(net)
            net_compiled = net
        else:
            net_compiled = torch.compile(net)
    else:
        net_compiled = net

    ddp = (
        torch.nn.parallel.DistributedDataParallel(
            net, device_ids=[local] if use_cuda else None
        )
        if world > 1
        else None
    )
    forward = ddp or net_compiled

    cuts = {max(1, round(total * f)): round(f * 100) for f in CHECKPOINTS}
    log_every = 100 if total >= 8000 else 25
    t0 = mark = time.time()
    window, steps_in_window = torch.zeros((), device=device), 0
    export_used = args.export_format
    bptt_win = args.bptt_window if args.bptt_window > 0 else None

    with open(
        out / "log.jsonl" if main_rank else os.devnull, "a", encoding="utf-8"
    ) as log:
        for step in range(start, total):
            k_step = k_schedule[step]
            batch = torch.from_numpy(
                rows[step * args.batch : (step + 1) * args.batch].astype(np.int64)
            )
            scale = lr_scale_at(
                step,
                total,
                schedule=args.schedule,
                warmup_ratio=WARMUP,
                warmup_steps=args.warmup_steps if args.warmup_steps > 0 else None,
                floor=args.floor,
                cooldown_ratio=args.cooldown_ratio,
            )
            opt.set_lr_scale(scale)
            if args.optimizer == "muon" and args.muon_momentum_warmup > 0:
                opt.set_muon_momentum(
                    muon_momentum_at(step, warmup_steps=args.muon_momentum_warmup)
                )
            opt.zero_grad(set_to_none=True)
            chunks = batch[local::world].split(args.microbatch)
            for i, chunk in enumerate(chunks):
                chunk = chunk.to(device, non_blocking=use_cuda)
                sync = (
                    ddp.no_sync()
                    if ddp is not None and i < len(chunks) - 1
                    else contextlib.nullcontext()
                )
                with sync:
                    amp_ctx = (
                        torch.autocast("cuda", dtype=torch.bfloat16)
                        if use_cuda
                        else contextlib.nullcontext()
                    )
                    with amp_ctx:
                        if args.variable_k or bptt_win is not None:
                            logits = forward(
                                chunk[:, :-1],
                                num_loops=k_step,
                                bptt_window=bptt_win,
                            )
                        else:
                            logits = forward(chunk[:, :-1])
                        loss = F.cross_entropy(
                            logits.float().flatten(0, 1), chunk[:, 1:].flatten()
                        )
                    (loss * len(chunk) / len(batch) * world).backward()
                window += loss.detach() * len(chunk) / len(batch)
            torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP)
            opt.step()

            done, steps_in_window = step + 1, steps_in_window + 1
            if ema is not None:
                ema.update(net, done)

            if done % log_every == 0 or done == total:
                mean = window.clone()
                if world > 1:
                    dist.all_reduce(mean)
                mean = mean.item() / steps_in_window
                if not math.isfinite(mean):
                    raise RuntimeError(f"pérdida no finita en el paso {done}")
                tps = (
                    steps_in_window
                    * args.batch
                    * args.ctx
                    / max(time.time() - mark, 1e-6)
                )
                line = {
                    "paso": done,
                    "tokens": done * args.batch * args.ctx,
                    "k": k_step,
                    "perdida": round(mean, 4),
                    "lr": round(opt.primary_lr(), 7),
                    "tokens_por_s": round(tps),
                }
                if main_rank:
                    print(json.dumps(line), file=log, flush=True)
                    print(line, flush=True)
                window, steps_in_window, mark = (
                    torch.zeros((), device=device),
                    0,
                    time.time(),
                )
            if done in cuts and main_rank:
                export_sd = ema.export_state_dict(net) if ema is not None else None
                export_used = save_hf(
                    net,
                    out / f"ck_{cuts[done]:03d}",
                    tok_path,
                    export_format=args.export_format,
                    prefer_looped=args.variable_k,
                    state_dict_override=export_sd,
                )
                ckpt_payload = {
                    "model": clean_state_dict(net),
                    "opt": opt.state_dict(),
                    "step": done,
                    "total": total,
                    "elapsed": elapsed + time.time() - t0,
                    "config": run_config,
                }
                if ema is not None:
                    ckpt_payload["ema"] = ema.state_dict()
                torch.save(ckpt_payload, resume)
                print("checkpoint", done * args.batch * args.ctx, flush=True)

    if main_rank:
        seconds = elapsed + time.time() - t0
        tokens = total * args.batch * args.ctx
        arch_tag = (
            f"loop_{args.prelude}+{args.core}x{args.loops}+{args.coda}"
            f"_kv{args.kv_heads}_r{args.lora_rank}"
            + (f"_rb-{args.recall_bridge}" if args.recall_bridge != "none" else "")
            + ("_sw" if args.sandwich_norm else "")
            + ("_ga" if args.gated_attn else "")
            + ("_xsa" if args.xsa else "")
            + ("_untied" if args.untied_embeddings else "")
            + ("_smear" if args.smear_gate else "")
            + (f"_bg{args.bigram_buckets}" if args.bigram_buckets > 0 else "")
            + ("_copy" if args.copy_head else "")
            + (f"_vark{args.k_min}-{k_max}" if args.variable_k else "")
            + (f"_{args.optimizer}-{args.schedule}" if args.optimizer != "adamw" or args.schedule != "cosine" else "")
            + ("_ema" if args.ema else "")
        )
        summary = {
            "etapa": args.etapa,
            "parcial": args.pasos is not None,
            "semilla": args.seed,
            "arquitectura": arch_tag,
            "capas_efectivas": net.effective_layers,
            "kv_heads": args.kv_heads,
            "recall_bridge": args.recall_bridge,
            "sandwich_norm": args.sandwich_norm,
            "gated_attn": args.gated_attn,
            "xsa": args.xsa,
            "tied_embeddings": not args.untied_embeddings,
            "smear_gate": args.smear_gate,
            "bigram_buckets": args.bigram_buckets,
            "copy_head": args.copy_head,
            "variable_k": args.variable_k,
            "k_medio": round(mean_k, 4),
            "optimizer": args.optimizer,
            "schedule": args.schedule,
            "ema": args.ema,
            "batch": args.batch,
            "steps": total,
            "export_format": export_used,
            "parametros_totales": unique_p,
            "parametros_ejecutados": exec_p_nom,
            "parametros_ejecutados_medios": mean_exec_p,
            "tokens": tokens,
            "flops_6nd_ejecutados": total_flops,
            "gpus": world,
            "gpu": torch.cuda.get_device_name() if use_cuda else "cpu",
            "segundos": round(seconds),
            "horas_gpu": round(seconds * world / 3600, 2),
            "tokens_por_s": round(tokens / max(seconds, 1e-6)),
            "vram_max_gb": (
                round(torch.cuda.max_memory_allocated() / 2**30, 2) if use_cuda else 0.0
            ),
            "dataset": "synthetic" if args.synthetic_smoke else DATASET,
            "revision": REVISION,
            "torch": torch.__version__,
        }
        (out / "resumen.json").write_text(
            json.dumps(summary, indent=1) + "\n", encoding="utf-8"
        )
        print(summary, flush=True)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
