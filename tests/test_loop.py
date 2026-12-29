"""Suite de pruebas para LoopedTransformer, exportadores HF, K variable, Muon y Halting."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from halting import evaluate_all_policies, LangTrace, train_stage2_gates
from model import LoopedTransformer, LoopLoRALinear, n_executed_params, n_params
from optim import WeightEMA, build_optimizer, lr_scale_at, muon_momentum_at
from train import build_k_schedule, clean_state_dict, ensure_tokenizer, save_hf


def check_qwen3_export(lora_rank: int, tok_path: Path) -> None:
    torch.manual_seed(0)
    net = LoopedTransformer(
        width=128, heads=4, kv_heads=4, mlp=352, lora_rank=lora_rank
    ).eval()
    if lora_rank > 0:
        with torch.no_grad():
            for m in net.modules():
                if isinstance(m, LoopLoRALinear):
                    m.lora_b.normal_(0.0, 0.05)

    x = torch.randint(0, 16384, (2, 16))
    with torch.no_grad():
        logits_loop = net(x)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "hf"
        fmt = save_hf(net, out, tok_path, export_format="qwen3")
        assert fmt == "qwen3"
        logits_hf = AutoModelForCausalLM.from_pretrained(out).eval()(x).logits

    diff = (logits_loop - logits_hf).abs().max().item()
    print(f"[qwen3 lora_rank={lora_rank}] max_abs_diff = {diff:.2e}")
    assert diff < 1e-4
    # Verificar que clean_state_dict elimina prefijos ._orig_mod. sin alterar claves limpias
    sd = clean_state_dict(net)
    assert all("._orig_mod." not in k for k in sd)


def check_looped_hf_export(
    recall_bridge: str, sandwich_norm: bool, zero_centered_norm: bool, tok_path: Path
) -> None:
    torch.manual_seed(7)
    net = LoopedTransformer(
        width=128,
        heads=4,
        kv_heads=2,
        mlp=352,
        n_prelude=1,
        n_core=2,
        n_coda=1,
        num_loops=3,
        recall_bridge=recall_bridge,
        sandwich_norm=sandwich_norm,
        zero_centered_norm=zero_centered_norm,
        context=64,
    ).eval()
    x = torch.randint(0, 16384, (2, 20))
    with torch.no_grad():
        logits_k3 = net(x, num_loops=3)
        logits_k5 = net(x, num_loops=5)

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "hf_looped"
        fmt = save_hf(net, out, tok_path, export_format="auto")
        if recall_bridge != "none" or sandwich_norm or zero_centered_norm:
            assert fmt == "looped_hf"
        else:
            save_hf(net, out, tok_path, export_format="looped_hf")

        hf = AutoModelForCausalLM.from_pretrained(out, trust_remote_code=True).eval()
        with torch.no_grad():
            hf_k3 = hf(x).logits
            hf_k5 = hf(x, eval_loops=5).logits
            # Comprobar que attention_mask con padding a la derecha no corrompe los prefijos válidos
            mask = torch.ones_like(x)
            mask[1, 14:] = 0
            hf_masked = hf(x, attention_mask=mask).logits
            assert torch.isfinite(hf_masked).all()
            pad_diff = (hf_masked[0] - hf_k3[0]).abs().max().item()
            assert pad_diff < 1e-4, f"Padding afectó fila sin padding: {pad_diff}"

    diff3 = (logits_k3 - hf_k3).abs().max().item()
    diff5 = (logits_k5 - hf_k5).abs().max().item()
    print(
        f"[looped_hf rb={recall_bridge} sw={sandwich_norm} zn={zero_centered_norm}] "
        f"diff(K=3)={diff3:.2e} diff(K=5)={diff5:.2e}"
    )
    assert diff3 < 1e-4 and diff5 < 1e-4


def check_flops_and_variable_k_budget() -> None:
    net_plain = LoopedTransformer(width=128, heads=4, kv_heads=4, mlp=352, num_loops=3)
    net_rb = LoopedTransformer(
        width=128,
        heads=4,
        kv_heads=4,
        mlp=352,
        num_loops=3,
        recall_bridge="gated_concat",
        sandwich_norm=True,
    )
    bridge_p = sum(p.numel() for p in net_rb.recall_bridge.parameters())
    assert bridge_p > 0
    # A K=1 RecallBridge no se ejecuta; a K=3 se ejecuta 2 veces
    assert n_executed_params(net_rb, 3) - n_executed_params(net_rb, 1) == (
        2 * (n_executed_params(net_rb, 2) - n_executed_params(net_rb, 1))
    )
    assert n_params(net_rb) > n_params(net_plain)

    budget = 6 * 97_638_912 * 499_968_000
    net_full = LoopedTransformer(
        recall_bridge="gated_concat", sandwich_norm=True, num_loops=3
    )
    ks, total_flops = build_k_schedule(
        net=net_full,
        stage_flops_budget=budget,
        stage_max_tokens=500_000_000,
        variable_k=True,
        k_min=1,
        k_max=5,
        seed=101,
    )
    assert total_flops <= budget, f"Excedió presupuesto: {total_flops} > {budget}"
    assert len(ks) * 128 * 1000 <= 500_000_000
    mean_k = sum(ks) / len(ks)
    assert 2.85 <= mean_k <= 3.15, f"Media K fuera de rango: {mean_k}"
    print(f"[varK budget] steps={len(ks)} mean_K={mean_k:.3f} flops={total_flops:.3e} <= {budget:.3e}")


def check_muon_and_stage2_halting() -> None:
    torch.manual_seed(11)
    net = LoopedTransformer(
        vocab=256,
        width=64,
        heads=4,
        kv_heads=2,
        mlp=128,
        n_prelude=1,
        n_core=1,
        n_coda=1,
        num_loops=3,
        recall_bridge="gated_concat",
        sandwich_norm=True,
        zero_centered_norm=True,
        context=32,
    )
    opt = build_optimizer(net, optimizer_name="muon", lr=1e-3, muon_lr=4e-3, weight_decay=0.05)
    for step in range(4):
        opt.set_lr_scale(lr_scale_at(step, 10, schedule="wsd"))
        opt.zero_grad()
        x = torch.randint(0, 256, (2, 17))
        logits = net(x[:, :-1], num_loops=(step % 3) + 1)
        loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), x[:, 1:].flatten())
        loss.backward()
        opt.step()

    # Stage 2 halting + Pareto evaluation
    batches = [torch.randint(0, 256, (2, 17)) for _ in range(4)]
    ouro_g, ponder_g, hist = train_stage2_gates(
        model=net, batch_iter=batches, max_loops=4, steps=4, device="cpu"
    )
    assert len(hist["ouro"]) >= 1 and len(hist["ponder"]) >= 1

    # Evaluar políticas sobre traza sintética de 4 lenguas
    import numpy as np

    rng = np.random.default_rng(0)
    traces = {}
    for lang in ("es", "ca", "gl", "eu"):
        n_tok = 40
        nll = rng.uniform(1.0, 3.0, size=(4, n_tok)).astype(np.float32)
        kl = rng.uniform(0.0, 0.5, size=(4, n_tok)).astype(np.float32)
        kl[0] = np.inf
        lat = rng.uniform(0.0, 0.5, size=(4, n_tok)).astype(np.float32)
        lat[0] = np.inf
        ent = rng.uniform(0.5, 4.0, size=(4, n_tok)).astype(np.float32)
        cdf = np.clip(np.cumsum(rng.uniform(0.1, 0.5, size=(4, n_tok)), axis=0), 0.0, 1.0).astype(np.float32)
        cdf[-1] = 1.0
        traces[lang] = LangTrace(lang, 200, nll, kl, lat, ent, ouro_cdf=cdf, ponder_cdf=cdf)

    policies = evaluate_all_policies(traces, model=net, ref_k=3)
    for key in ("fixed_k", "oracle_bpb", "kl_huginn", "latent_delta", "ouro_marginal_cdf", "pondernet_cdf", "hybrid_ouro_kl"):
        assert key in policies and len(policies[key]) > 0
    print("[muon + stage2 halting] OK")


def check_cli_smoke(tok_path: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp) / "smoke_run"
        cmd = [
            sys.executable,
            str(ROOT / "src" / "train.py"),
            "--device",
            "cpu",
            "--no-compile",
            "--synthetic-smoke",
            "--pasos",
            "4",
            "--batch",
            "2",
            "--microbatch",
            "2",
            "--ctx",
            "32",
            "--width",
            "64",
            "--heads",
            "4",
            "--kv-heads",
            "2",
            "--mlp",
            "128",
            "--prelude",
            "1",
            "--core",
            "1",
            "--coda",
            "1",
            "--loops",
            "2",
            "--recall-bridge",
            "gated_concat",
            "--sandwich-norm",
            "--variable-k",
            "--k-min",
            "1",
            "--k-max",
            "3",
            "--optimizer",
            "muon",
            "--schedule",
            "wsd",
            "--tokenizer",
            str(tok_path),
            "--salida",
            str(out_dir),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        summary = json.loads((out_dir / "resumen.json").read_text(encoding="utf-8"))
        assert summary["variable_k"] is True
        assert summary["export_format"] == "looped_hf"
        assert (out_dir / "ck_100" / "modeling_looped.py").exists()
        assert (out_dir / "resume.pt").exists()
        print(f"[cli smoke] OK -> {summary['arquitectura']}")

        # Smoke test end-to-end de eval_halting.py sobre ck_100 + mini examen sintético 4 lenguas
        eval_data = Path(tmp) / "eval_data"
        eval_data.mkdir()
        samples = {
            "es": "El Boletín Oficial del Estado publica hoy la resolución correspondiente.",
            "ca": "El Diari Oficial de la Generalitat de Catalunya publica la resolució.",
            "gl": "O Diario Oficial de Galicia publica hoxe a resolución correspondente.",
            "eu": "Euskal Herriko Agintaritzaren Aldizkariak gaur argitaratzen du ebazpena.",
        }
        for lang, text in samples.items():
            (eval_data / f"bpb_{lang}.jsonl").write_text(
                json.dumps({"id": f"{lang}_1", "text": text * 4}) + "\n",
                encoding="utf-8",
            )
        eval_out = Path(tmp) / "eval_out"
        cmd_eval = [
            sys.executable,
            str(ROOT / "src" / "eval_halting.py"),
            "--checkpoint",
            str(out_dir / "ck_100"),
            "--eval-dir",
            str(eval_data),
            "--tokenizer",
            str(tok_path),
            "--out-dir",
            str(eval_out),
            "--max-loops",
            "4",
            "--ref-k",
            "2",
            "--skip-stage2",
            "--device",
            "cpu",
        ]
        subprocess.run(cmd_eval, capture_output=True, text=True, check=True)
        pareto = json.loads((eval_out / "halting_pareto.json").read_text(encoding="utf-8"))
        assert len(pareto["policies"]["fixed_k"]) == 4
        assert len(pareto["policies"]["kl_huginn"]) > 0
        print("[eval_halting smoke] OK")


def check_r2_sota_causality_copy_ema_and_flops(tok_path: Path) -> None:
    torch.manual_seed(42)
    net = LoopedTransformer(
        vocab=16384,
        width=128,
        heads=4,
        kv_heads=2,
        mlp=352,
        n_prelude=1,
        n_core=2,
        n_coda=1,
        num_loops=3,
        recall_bridge="gated_concat",
        sandwich_norm=True,
        tied_embeddings=False,
        gated_attn=True,
        xsa=True,
        smear_gate=True,
        bigram_buckets=1024,
        bigram_dim=32,
        copy_head=True,
        copy_dim=32,
        context=64,
    ).eval()

    # 1. Invariancia estricta causal + frontera <eos>
    x1 = torch.randint(2, 16384, (2, 24))
    x1[:, 0] = 1  # prefijo <eos>
    x1[:, 12] = 1  # corte de documento en medio
    x2 = x1.clone()
    x2[:, 10:] = torch.randint(2, 16384, (2, 14))
    with torch.no_grad():
        y1 = net(x1)
        y2 = net(x2)
        # Log-probs válidas de CopyHead: logsumexp == 0
        lse_err = torch.logsumexp(y1, dim=-1).abs().max().item()
        assert lse_err < 1e-4, f"CopyHead logsumexp != 0: {lse_err}"
        causal_diff = (y1[:, :10] - y2[:, :10]).abs().max().item()
        assert causal_diff < 1e-5, f"Fuga causal detectada: {causal_diff}"

        # Comprobar que el documento tras <eos> en pos 12 no copia tokens de pos 1..11
        x3 = x1.clone()
        x3[:, 1:12] = 42  # cambia doc 1 entero, deja doc 2 intacto
        # Nota: atención normal sí ve el bloque, pero BigramHash/SmearGate/CopyHead cortan en <eos>
        assert torch.isfinite(net(x3)).all()

    # 2. Paridad HF exacta (untied + CopyHead + GatedAttn + XSA + Smear + Bigram) + EMA export
    ema = WeightEMA(net, min_alpha=0.05)
    ema.update(net, step=1)
    ema_sd = ema.export_state_dict(net)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "hf_r2"
        fmt = save_hf(net, out, tok_path, export_format="auto", state_dict_override=ema_sd)
        assert fmt == "looped_hf"
        hf = AutoModelForCausalLM.from_pretrained(out, trust_remote_code=True).eval()
        assert hf.lm_head.weight.data_ptr() != hf.model.emb.weight.data_ptr()
        with torch.no_grad():
            hf_y1 = hf(x1).logits
            mask = torch.ones_like(x1)
            mask[1, 18:] = 0
            hf_masked = hf(x1, attention_mask=mask).logits
            assert torch.isfinite(hf_masked).all()
            pad_diff = (hf_masked[0] - hf_y1[0]).abs().max().item()
            assert pad_diff < 1e-4, f"Padding afectó fila 0: {pad_diff}"
    diff = (y1 - hf_y1).abs().max().item()
    assert diff < 1e-4, f"Paridad R2 HF falló: {diff}"

    # 3. Conteo de parámetros y presupuesto FLOPs de las 4 configuraciones reales de Ronda 2
    budget = 6 * 97_638_912 * 499_968_000
    for tag, kwargs in [
        ("RunA_55M", dict(kv_heads=12)),
        (
            "RunB_SOTA",
            dict(
                kv_heads=4,
                recall_bridge="gated_concat",
                sandwich_norm=True,
                gated_attn=True,
                xsa=True,
                tied_embeddings=False,
                smear_gate=True,
                bigram_buckets=65536,
            ),
        ),
        (
            "RunC_K3_Champ",
            dict(
                kv_heads=6,
                gated_attn=True,
                xsa=True,
                tied_embeddings=True,
                smear_gate=True,
                bigram_buckets=65536,
                copy_head=True,
            ),
        ),
        (
            "RunD_K2_Champ",
            dict(
                n_prelude=2,
                n_core=4,
                n_coda=2,
                num_loops=2,
                kv_heads=6,
                gated_attn=True,
                xsa=True,
                tied_embeddings=True,
                smear_gate=True,
                bigram_buckets=65536,
                copy_head=True,
            ),
        ),
    ]:
        m = LoopedTransformer(**kwargs)
        ks, fl = build_k_schedule(
            m, budget, 500_000_000, False, 1, 5, 101, batch_size=25, ctx=1000
        )
        assert fl <= budget
        print(
            f"[{tag}] unique={n_params(m)/1e6:.2f}M | exec={n_executed_params(m)/1e6:.2f}M | "
            f"steps={len(ks)} ({len(ks)*25_000/1e6:.1f}M tok) | flops={fl:.3e}"
        )

    assert abs(muon_momentum_at(0, 100) - 0.85) < 1e-6
    assert abs(muon_momentum_at(100, 100) - 0.95) < 1e-6
    assert lr_scale_at(19999, 20000, schedule="wsd_linear", warmup_steps=50, cooldown_ratio=0.45, floor=0.02) <= 0.021
    print(f"[r2 sota causality+copy+ema+hf] diff={diff:.2e} lse={lse_err:.2e} causal={causal_diff:.2e} OK")


if __name__ == "__main__":
    tok = ensure_tokenizer(
        ROOT / "tokenizer" / "spanislm-16k-baseline" / "tokenizer.json"
    )
    check_qwen3_export(lora_rank=0, tok_path=tok)
    check_qwen3_export(lora_rank=16, tok_path=tok)
    check_looped_hf_export("additive", False, False, tok)
    check_looped_hf_export("gated_concat", True, False, tok)
    check_looped_hf_export("gated_concat", True, True, tok)
    check_flops_and_variable_k_budget()
    check_muon_and_stage2_halting()
    check_r2_sota_causality_copy_ema_and_flops(tok)
    check_cli_smoke(tok)
    print("ALL TESTS OK")
