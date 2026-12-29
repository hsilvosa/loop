"""Looped Transformer estilo Inkling (prelude -> core x K -> coda) con extensiones SOTA 2026:
  - Loop puro y RRT LoRA opcional (100 % retrocompatible con la v1 y Qwen3ForCausalLM)
  - RecallBridge (input injection) y Sandwich Core Norm
  - Atención con puertas (`gated_attn`, arXiv:2505.06708) y XSA (`xsa`, Exclusive Self-Attention)
  - Entrada/salida desatadas (`tied_embeddings=False`)
  - SmearGate (mezcla causal por canal con el token anterior, reinicio en <eos>)
  - BigramHash (memoria léxica causal de pares por hash, reinicio en <eos>)
  - CausalCopyHead (cabeza Pointer-Generator causal intra-documento)
  - K variable y extrapolación en test-time (`num_loops` / `forward_all_steps`)
"""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn.functional as F
from torch import nn

RecallBridgeMode = Literal["none", "additive", "gated_concat"]
EOS_TOKEN_ID = 1


class RMSNorm(nn.Module):
    def __init__(
        self, dim: int, eps: float = 1e-6, zero_centered: bool = False
    ) -> None:
        super().__init__()
        self.eps = eps
        self.zero_centered = zero_centered
        self.weight = nn.Parameter(
            torch.zeros(dim) if zero_centered else torch.ones(dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        normed = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        scale = (1.0 + self.weight.float()) if self.zero_centered else self.weight.float()
        return (normed * scale).to(x.dtype)


def rope_cache(
    length: int, head_dim: int, device: torch.device | str, base: float = 10000.0
):
    inv = 1.0 / base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim)
    ang = torch.outer(torch.arange(length, device=device).float(), inv)
    ang = torch.cat([ang, ang], -1)
    return ang.cos(), ang.sin()


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat([-b, a], -1) * sin


def apply_xsa(attn_out: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Exclusive Self-Attention: resta la proyección paralela al vector V propio por cabeza."""
    v_hat = F.normalize(v.float(), dim=-1, eps=1e-6).to(attn_out.dtype)
    proj = (attn_out * v_hat).sum(dim=-1, keepdim=True) * v_hat
    return attn_out - proj


class BigramHashInput(nn.Module):
    """Tabla hash causal de bigramas `(token_{t-1}, token_t)` con reinicio en `<eos>`."""

    def __init__(
        self,
        width: int,
        buckets: int = 65536,
        bigram_dim: int = 64,
        eos_token_id: int = EOS_TOKEN_ID,
    ) -> None:
        super().__init__()
        assert buckets > 0 and (buckets & (buckets - 1)) == 0, (
            "bigram_buckets debe ser potencia de 2"
        )
        self.buckets = buckets
        self.bigram_dim = bigram_dim
        self.eos_token_id = eos_token_id
        self.table = nn.Embedding(buckets, bigram_dim)
        self.proj = nn.Linear(bigram_dim, width, bias=False)
        self.gate = nn.Parameter(torch.full((width,), -1.0))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.table.weight, 0.0, 0.02)
        nn.init.normal_(self.proj.weight, 0.0, 0.01)
        with torch.no_grad():
            self.gate.fill_(-1.0)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        prev = F.pad(idx[:, :-1], (1, 0), value=self.eos_token_id)
        valid = (prev != self.eos_token_id) & (idx != self.eos_token_id)
        valid[:, 0] = False
        h = (
            (prev.to(torch.int64) * 1_000_003)
            ^ (idx.to(torch.int64) * 9_176 + 1_315_423_911)
        ) & (self.buckets - 1)
        b_emb = self.table(h)
        out = self.proj(b_emb) * torch.sigmoid(self.gate).to(b_emb.dtype)
        return out * valid.unsqueeze(-1).to(out.dtype)


class CausalCopyHead(nn.Module):
    """Cabeza Pointer-Generator causal intra-documento: mezcla vocabulario + copia local.

    Devuelve log-probabilidades exactas `log((1 - g) * p_vocab + g * p_copy)` en FP32,
    totalmente compatibles con `F.cross_entropy` y `lm-eval` (`log_softmax(log_p) == log_p`).
    """

    def __init__(
        self,
        width: int,
        copy_dim: int = 128,
        eos_token_id: int = EOS_TOKEN_ID,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.copy_dim = copy_dim
        self.eos_token_id = eos_token_id
        self.q_proj = nn.Linear(width, copy_dim, bias=False)
        self.k_proj = nn.Linear(width, copy_dim, bias=False)
        self.q_norm = RMSNorm(copy_dim, eps=eps)
        self.k_norm = RMSNorm(copy_dim, eps=eps)
        self.gate_proj = nn.Linear(width, 1, bias=True)
        self.scale = nn.Parameter(torch.tensor(1.5))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.q_proj.weight, 0.0, 0.02)
        nn.init.normal_(self.k_proj.weight, 0.0, 0.02)
        nn.init.zeros_(self.gate_proj.weight)
        nn.init.constant_(self.gate_proj.bias, -2.0)
        with torch.no_grad():
            self.scale.fill_(1.5)

    def forward(
        self,
        h_final: torch.Tensor,
        logits_vocab: torch.Tensor,
        idx: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = h_final.shape
        device = h_final.device

        q = self.q_norm(self.q_proj(h_final)).float()
        k = self.k_norm(self.k_proj(h_final)).float()
        scores = torch.matmul(q, k.transpose(-1, -2)) * (
            self.scale.float() / math.sqrt(self.copy_dim)
        )

        # Máscara estrictamente causal e intra-documento (se corta en <eos>)
        is_eos = idx == self.eos_token_id
        doc_id = torch.cumsum(
            F.pad(is_eos[:, :-1].to(torch.long), (1, 0), value=0), dim=1
        )
        pos = torch.arange(seq_len, device=device)
        causal = pos.unsqueeze(0) <= pos.unsqueeze(1)  # [T, T]: j <= i
        same_doc = doc_id.unsqueeze(2) == doc_id.unsqueeze(1)  # [B, T, T]
        not_eos_src = (~is_eos).unsqueeze(1)  # [B, 1, T]
        valid = causal.unsqueeze(0) & same_doc & not_eos_src
        if attention_mask is not None:
            valid = valid & attention_mask[:, :seq_len].bool().unsqueeze(1)

        has_valid = valid.any(dim=-1, keepdim=True)  # [B, T, 1]
        masked_scores = scores.masked_fill(~valid, -1e9)
        attn_w = F.softmax(masked_scores, dim=-1) * valid.float()

        p_vocab = F.softmax(logits_vocab.float(), dim=-1)
        p_copy = torch.zeros_like(p_vocab)
        src_ids = idx.unsqueeze(1).expand(bsz, seq_len, seq_len)
        p_copy.scatter_add_(dim=-1, index=src_ids, src=attn_w)

        gate = torch.sigmoid(self.gate_proj(h_final).float()) * has_valid.float()
        p_final = (1.0 - gate) * p_vocab + gate * p_copy
        return torch.log(p_final.clamp_min(1e-30))


class ModernBlock(nn.Module):
    """Bloque Transformer moderno sin bias (RMSNorm + QK-Norm + RoPE + SwiGLU + Gated/XSA)."""

    def __init__(
        self,
        width: int,
        heads: int,
        kv_heads: int,
        mlp: int,
        zero_centered_norm: bool = False,
        gated_attn: bool = False,
        xsa: bool = False,
    ) -> None:
        super().__init__()
        assert width % heads == 0 and heads % kv_heads == 0
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = width // heads
        self.gated_attn = gated_attn
        self.xsa = xsa

        self.ln1 = RMSNorm(width, zero_centered=zero_centered_norm)
        self.ln2 = RMSNorm(width, zero_centered=zero_centered_norm)
        self.q_proj = nn.Linear(width, heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(width, kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(width, kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(heads * self.head_dim, width, bias=False)
        self.gate_attn = (
            nn.Linear(width, heads * self.head_dim, bias=False) if gated_attn else None
        )
        self.q_norm = RMSNorm(self.head_dim, zero_centered=zero_centered_norm)
        self.k_norm = RMSNorm(self.head_dim, zero_centered=zero_centered_norm)

        self.gate_proj = nn.Linear(width, mlp, bias=False)
        self.up_proj = nn.Linear(width, mlp, bias=False)
        self.down_proj = nn.Linear(mlp, width, bias=False)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        b, t, c = x.shape
        h = self.ln1(x)
        q = self.q_norm(self.q_proj(h).view(b, t, self.heads, self.head_dim)).transpose(
            1, 2
        )
        k = self.k_norm(
            self.k_proj(h).view(b, t, self.kv_heads, self.head_dim)
        ).transpose(1, 2)
        v = self.v_proj(h).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        q, k = rotate(q, cos, sin).to(v.dtype), rotate(k, cos, sin).to(v.dtype)

        if self.kv_heads != self.heads:
            rep = self.heads // self.kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        if self.xsa:
            a = apply_xsa(a, v)
        a_flat = a.transpose(1, 2).reshape(b, t, c)
        if self.gate_attn is not None:
            a_flat = a_flat * torch.sigmoid(self.gate_attn(h))
        x = x + self.o_proj(a_flat)
        h2 = self.ln2(x)
        return x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))

    def export_layer_tensors(self) -> dict[str, torch.Tensor]:
        return {
            "input_layernorm.weight": self.ln1.weight.detach().cpu(),
            "post_attention_layernorm.weight": self.ln2.weight.detach().cpu(),
            "self_attn.q_proj.weight": self.q_proj.weight.detach().cpu(),
            "self_attn.k_proj.weight": self.k_proj.weight.detach().cpu(),
            "self_attn.v_proj.weight": self.v_proj.weight.detach().cpu(),
            "self_attn.o_proj.weight": self.o_proj.weight.detach().cpu(),
            "self_attn.q_norm.weight": self.q_norm.weight.detach().cpu(),
            "self_attn.k_norm.weight": self.k_norm.weight.detach().cpu(),
            "mlp.gate_proj.weight": self.gate_proj.weight.detach().cpu(),
            "mlp.up_proj.weight": self.up_proj.weight.detach().cpu(),
            "mlp.down_proj.weight": self.down_proj.weight.detach().cpu(),
        }


class LoopLoRALinear(nn.Module):
    """Proyección lineal compartida con adaptador LoRA opcional por cada iteración k."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_loops: int,
        lora_rank: int = 0,
        lora_alpha: float = 32.0,
    ) -> None:
        super().__init__()
        self.base = nn.Linear(in_features, out_features, bias=False)
        self.num_loops = num_loops
        self.lora_rank = lora_rank
        self.scale = (lora_alpha / lora_rank) if lora_rank > 0 else 0.0
        if lora_rank > 0:
            self.lora_a = nn.Parameter(torch.empty(num_loops, lora_rank, in_features))
            self.lora_b = nn.Parameter(torch.zeros(num_loops, out_features, lora_rank))
            for k in range(num_loops):
                nn.init.kaiming_uniform_(self.lora_a[k], a=math.sqrt(5))
        else:
            self.register_parameter("lora_a", None)
            self.register_parameter("lora_b", None)

    def forward(self, x: torch.Tensor, loop_idx: int) -> torch.Tensor:
        out = self.base(x)
        if self.lora_rank > 0:
            idx = min(loop_idx, self.num_loops - 1)
            delta = F.linear(F.linear(x, self.lora_a[idx]), self.lora_b[idx])
            out = out + self.scale * delta
        return out

    @torch.no_grad()
    def merged_weight(self, loop_idx: int) -> torch.Tensor:
        w = self.base.weight.detach().cpu().float()
        if self.lora_rank > 0:
            idx = min(loop_idx, self.num_loops - 1)
            a = self.lora_a[idx].detach().cpu().float()
            b = self.lora_b[idx].detach().cpu().float()
            w = w + self.scale * (b @ a)
        return w.to(self.base.weight.dtype)


class RecallBridge(nn.Module):
    """Puente de reinyección del estado del prelude `e` antes de cada iteración k >= 1."""

    def __init__(
        self,
        width: int,
        mode: RecallBridgeMode = "none",
        eps: float = 1e-6,
        zero_centered_norm: bool = False,
    ) -> None:
        super().__init__()
        if mode not in ("none", "additive", "gated_concat"):
            raise ValueError(f"Modo de recall_bridge no soportado: {mode}")
        self.width = width
        self.mode: RecallBridgeMode = mode
        if mode != "none":
            self.norm_h = RMSNorm(width, eps=eps, zero_centered=zero_centered_norm)
            self.norm_e = RMSNorm(width, eps=eps, zero_centered=zero_centered_norm)
        if mode == "additive":
            self.alpha = nn.Parameter(torch.tensor(0.0))
        elif mode == "gated_concat":
            self.proj = nn.Linear(2 * width, width, bias=False)
            self.out_norm = RMSNorm(width, eps=eps, zero_centered=zero_centered_norm)
            self.reset_parameters()

    def reset_parameters(self) -> None:
        if self.mode == "additive":
            with torch.no_grad():
                self.alpha.zero_()
        elif self.mode == "gated_concat":
            with torch.no_grad():
                eye = torch.eye(self.width, device=self.proj.weight.device)
                self.proj.weight[:, : self.width].copy_(0.5 * eye)
                self.proj.weight[:, self.width :].copy_(0.5 * eye)
                self.proj.weight.add_(torch.randn_like(self.proj.weight) * 0.005)

    def forward(self, h: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        if self.mode == "none":
            return h
        if self.mode == "additive":
            a = torch.sigmoid(self.alpha).to(h.dtype)
            return a * self.norm_h(h) + (1.0 - a) * self.norm_e(e)
        combined = torch.cat([self.norm_h(h), self.norm_e(e)], dim=-1)
        return self.out_norm(self.proj(combined))


class RecursiveBlock(nn.Module):
    """Bloque core compartido en profundidad con LoRA, Sandwich Norm, Gated Attention y XSA."""

    def __init__(
        self,
        width: int,
        heads: int,
        kv_heads: int,
        mlp: int,
        num_loops: int,
        lora_rank: int = 0,
        lora_alpha: float = 32.0,
        per_loop_norm: bool = False,
        sandwich_norm: bool = False,
        zero_centered_norm: bool = False,
        gated_attn: bool = False,
        xsa: bool = False,
    ) -> None:
        super().__init__()
        assert width % heads == 0 and heads % kv_heads == 0
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = width // heads
        self.num_loops = num_loops
        self.per_loop_norm = per_loop_norm
        self.sandwich_norm = sandwich_norm
        self.gated_attn = gated_attn
        self.xsa = xsa

        if per_loop_norm:
            self.ln1 = nn.ModuleList(
                RMSNorm(width, zero_centered=zero_centered_norm)
                for _ in range(num_loops)
            )
            self.ln2 = nn.ModuleList(
                RMSNorm(width, zero_centered=zero_centered_norm)
                for _ in range(num_loops)
            )
            self.q_norm = nn.ModuleList(
                RMSNorm(self.head_dim, zero_centered=zero_centered_norm)
                for _ in range(num_loops)
            )
            self.k_norm = nn.ModuleList(
                RMSNorm(self.head_dim, zero_centered=zero_centered_norm)
                for _ in range(num_loops)
            )
            if sandwich_norm:
                self.post_ln1 = nn.ModuleList(
                    RMSNorm(width, zero_centered=zero_centered_norm)
                    for _ in range(num_loops)
                )
                self.post_ln2 = nn.ModuleList(
                    RMSNorm(width, zero_centered=zero_centered_norm)
                    for _ in range(num_loops)
                )
            else:
                self.post_ln1 = None
                self.post_ln2 = None
        else:
            self.ln1 = RMSNorm(width, zero_centered=zero_centered_norm)
            self.ln2 = RMSNorm(width, zero_centered=zero_centered_norm)
            self.q_norm = RMSNorm(self.head_dim, zero_centered=zero_centered_norm)
            self.k_norm = RMSNorm(self.head_dim, zero_centered=zero_centered_norm)
            if sandwich_norm:
                self.post_ln1 = RMSNorm(width, zero_centered=zero_centered_norm)
                self.post_ln2 = RMSNorm(width, zero_centered=zero_centered_norm)
            else:
                self.post_ln1 = None
                self.post_ln2 = None

        self.q_proj = LoopLoRALinear(
            width, heads * self.head_dim, num_loops, lora_rank, lora_alpha
        )
        self.k_proj = LoopLoRALinear(
            width, kv_heads * self.head_dim, num_loops, lora_rank, lora_alpha
        )
        self.v_proj = LoopLoRALinear(
            width, kv_heads * self.head_dim, num_loops, lora_rank, lora_alpha
        )
        self.o_proj = LoopLoRALinear(
            heads * self.head_dim, width, num_loops, lora_rank, lora_alpha
        )
        self.gate_attn = (
            LoopLoRALinear(
                width, heads * self.head_dim, num_loops, lora_rank, lora_alpha
            )
            if gated_attn
            else None
        )

        self.gate_proj = LoopLoRALinear(width, mlp, num_loops, lora_rank, lora_alpha)
        self.up_proj = LoopLoRALinear(width, mlp, num_loops, lora_rank, lora_alpha)
        self.down_proj = LoopLoRALinear(mlp, width, num_loops, lora_rank, lora_alpha)

    def _norms(
        self, loop_idx: int
    ) -> tuple[RMSNorm, RMSNorm, RMSNorm, RMSNorm, RMSNorm | None, RMSNorm | None]:
        if self.per_loop_norm:
            idx = min(loop_idx, self.num_loops - 1)
            return (
                self.ln1[idx],  # type: ignore[index]
                self.ln2[idx],  # type: ignore[index]
                self.q_norm[idx],  # type: ignore[index]
                self.k_norm[idx],  # type: ignore[index]
                self.post_ln1[idx] if self.post_ln1 is not None else None,  # type: ignore[index]
                self.post_ln2[idx] if self.post_ln2 is not None else None,  # type: ignore[index]
            )
        return (
            self.ln1,  # type: ignore[return-value]
            self.ln2,  # type: ignore[return-value]
            self.q_norm,  # type: ignore[return-value]
            self.k_norm,  # type: ignore[return-value]
            self.post_ln1,  # type: ignore[return-value]
            self.post_ln2,  # type: ignore[return-value]
        )

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, loop_idx: int
    ) -> torch.Tensor:
        b, t, c = x.shape
        ln1, ln2, q_norm, k_norm, post_ln1, post_ln2 = self._norms(loop_idx)
        h = ln1(x)
        q = q_norm(
            self.q_proj(h, loop_idx).view(b, t, self.heads, self.head_dim)
        ).transpose(1, 2)
        k = k_norm(
            self.k_proj(h, loop_idx).view(b, t, self.kv_heads, self.head_dim)
        ).transpose(1, 2)
        v = (
            self.v_proj(h, loop_idx)
            .view(b, t, self.kv_heads, self.head_dim)
            .transpose(1, 2)
        )
        q, k = rotate(q, cos, sin).to(v.dtype), rotate(k, cos, sin).to(v.dtype)

        if self.kv_heads != self.heads:
            rep = self.heads // self.kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        if self.xsa:
            a = apply_xsa(a, v)
        a_flat = a.transpose(1, 2).reshape(b, t, c)
        if self.gate_attn is not None:
            a_flat = a_flat * torch.sigmoid(self.gate_attn(h, loop_idx))
        attn_out = self.o_proj(a_flat, loop_idx)
        if post_ln1 is not None:
            attn_out = post_ln1(attn_out)
        x = x + attn_out

        h2 = ln2(x)
        ffn_out = self.down_proj(
            F.silu(self.gate_proj(h2, loop_idx)) * self.up_proj(h2, loop_idx), loop_idx
        )
        if post_ln2 is not None:
            ffn_out = post_ln2(ffn_out)
        return x + ffn_out

    def export_layer_tensors(self, loop_idx: int) -> dict[str, torch.Tensor]:
        ln1, ln2, q_norm, k_norm, post_ln1, post_ln2 = self._norms(loop_idx)
        if post_ln1 is not None or post_ln2 is not None or self.gated_attn or self.xsa:
            raise ValueError(
                "Esta variante no es exportable a Qwen3ForCausalLM; usa export_looped_hf."
            )
        return {
            "input_layernorm.weight": ln1.weight.detach().cpu(),
            "post_attention_layernorm.weight": ln2.weight.detach().cpu(),
            "self_attn.q_proj.weight": self.q_proj.merged_weight(loop_idx),
            "self_attn.k_proj.weight": self.k_proj.merged_weight(loop_idx),
            "self_attn.v_proj.weight": self.v_proj.merged_weight(loop_idx),
            "self_attn.o_proj.weight": self.o_proj.merged_weight(loop_idx),
            "self_attn.q_norm.weight": q_norm.weight.detach().cpu(),
            "self_attn.k_norm.weight": k_norm.weight.detach().cpu(),
            "mlp.gate_proj.weight": self.gate_proj.merged_weight(loop_idx),
            "mlp.up_proj.weight": self.up_proj.merged_weight(loop_idx),
            "mlp.down_proj.weight": self.down_proj.merged_weight(loop_idx),
        }


class HaltingHead(nn.Module):
    """Puerta ligera de parada por token para entrenamiento Etapa 2 (Ouro / PonderNet)."""

    def __init__(
        self,
        width: int,
        hidden_dim: int = 0,
        init_bias: float = -1.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.norm = RMSNorm(width, eps=eps)
        if hidden_dim > 0:
            self.net: nn.Module = nn.Sequential(
                nn.Linear(width, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, 1),
            )
            nn.init.normal_(self.net[0].weight, 0.0, 0.02)
            nn.init.zeros_(self.net[0].bias)
            nn.init.zeros_(self.net[2].weight)
            nn.init.constant_(self.net[2].bias, init_bias)
        else:
            linear = nn.Linear(width, 1)
            nn.init.zeros_(linear.weight)
            nn.init.constant_(linear.bias, init_bias)
            self.net = linear

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(self.norm(h)).squeeze(-1)


class LoopedTransformer(nn.Module):
    """Looped Transformer estilo Inkling (prelude -> core x K -> coda) con extensiones opcionales."""

    def __init__(
        self,
        vocab: int = 16384,
        width: int = 768,
        heads: int = 12,
        kv_heads: int = 12,
        mlp: int = 2048,
        n_prelude: int = 2,
        n_core: int = 3,
        n_coda: int = 1,
        num_loops: int = 3,
        lora_rank: int = 0,
        lora_alpha: float = 32.0,
        per_loop_norm: bool | None = None,
        recall_bridge: RecallBridgeMode = "none",
        sandwich_norm: bool = False,
        zero_centered_norm: bool = False,
        tied_embeddings: bool = True,
        gated_attn: bool = False,
        xsa: bool = False,
        smear_gate: bool = False,
        bigram_buckets: int = 0,
        bigram_dim: int = 64,
        copy_head: bool = False,
        copy_dim: int = 128,
        context: int = 1000,
    ) -> None:
        super().__init__()
        self.vocab = vocab
        self.width = width
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = width // heads
        self.mlp = mlp
        self.n_prelude = n_prelude
        self.n_core = n_core
        self.n_coda = n_coda
        self.num_loops = num_loops
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        self.per_loop_norm = (lora_rank > 0) if per_loop_norm is None else per_loop_norm
        self.recall_bridge_mode: RecallBridgeMode = recall_bridge
        self.sandwich_norm = sandwich_norm
        self.zero_centered_norm = zero_centered_norm
        self.tied_embeddings = tied_embeddings
        self.gated_attn = gated_attn
        self.xsa = xsa
        self.smear_gate = smear_gate
        self.bigram_buckets = bigram_buckets
        self.bigram_dim = bigram_dim
        self.copy_head_enabled = copy_head
        self.copy_dim = copy_dim
        self.context = context
        self.effective_layers = n_prelude + n_core * num_loops + n_coda

        self.emb = nn.Embedding(vocab, width)
        self.smear_weight = (
            nn.Parameter(torch.full((width,), -2.0)) if smear_gate else None
        )
        self.bigram_hash = (
            BigramHashInput(width, buckets=bigram_buckets, bigram_dim=bigram_dim)
            if bigram_buckets > 0
            else None
        )
        self.prelude = nn.ModuleList(
            ModernBlock(
                width,
                heads,
                kv_heads,
                mlp,
                zero_centered_norm=zero_centered_norm,
                gated_attn=gated_attn,
                xsa=xsa,
            )
            for _ in range(n_prelude)
        )
        self.recall_bridge = RecallBridge(
            width, mode=recall_bridge, zero_centered_norm=zero_centered_norm
        )
        self.core = nn.ModuleList(
            RecursiveBlock(
                width,
                heads,
                kv_heads,
                mlp,
                num_loops=num_loops,
                lora_rank=lora_rank,
                lora_alpha=lora_alpha,
                per_loop_norm=self.per_loop_norm,
                sandwich_norm=sandwich_norm,
                zero_centered_norm=zero_centered_norm,
                gated_attn=gated_attn,
                xsa=xsa,
            )
            for _ in range(n_core)
        )
        self.coda = nn.ModuleList(
            ModernBlock(
                width,
                heads,
                kv_heads,
                mlp,
                zero_centered_norm=zero_centered_norm,
                gated_attn=gated_attn,
                xsa=xsa,
            )
            for _ in range(n_coda)
        )
        self.ln = RMSNorm(width, zero_centered=zero_centered_norm)
        self.lm_head = (
            None if tied_embeddings else nn.Linear(width, vocab, bias=False)
        )
        self.copy_head = (
            CausalCopyHead(width, copy_dim=copy_dim) if copy_head else None
        )

        cos, sin = rope_cache(context, self.head_dim, "cpu")
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, 0.0, 0.02)
        residual_std = 0.02 / math.sqrt(2 * max(self.effective_layers, 1))
        for name, p in self.named_parameters():
            if name.endswith(
                (
                    "o_proj.weight",
                    "down_proj.weight",
                    "o_proj.base.weight",
                    "down_proj.base.weight",
                )
            ):
                nn.init.normal_(p, 0.0, residual_std)
        for m in self.modules():
            if isinstance(m, LoopLoRALinear) and m.lora_rank > 0:
                for k in range(m.num_loops):
                    nn.init.kaiming_uniform_(m.lora_a[k], a=math.sqrt(5))
                nn.init.zeros_(m.lora_b)
        self.recall_bridge.reset_parameters()
        if self.bigram_hash is not None:
            self.bigram_hash.reset_parameters()
        if self.copy_head is not None:
            self.copy_head.reset_parameters()
        if self.smear_weight is not None:
            with torch.no_grad():
                self.smear_weight.fill_(-2.0)

    def _embed_input(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.emb(idx)
        if self.smear_weight is not None:
            x_prev = F.pad(x[:, :-1, :], (0, 0, 1, 0), value=0.0)
            prev_tok = F.pad(idx[:, :-1], (1, 0), value=EOS_TOKEN_ID)
            keep = (prev_tok != EOS_TOKEN_ID).unsqueeze(-1).to(x.dtype)
            x = x + torch.sigmoid(self.smear_weight).to(x.dtype) * x_prev * keep
        if self.bigram_hash is not None:
            x = x + self.bigram_hash(idx).to(x.dtype)
        return x

    def _run_coda_head(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        for block in self.coda:
            x = block(x, cos, sin)
        h_final = self.ln(x)
        if self.lm_head is not None:
            logits = self.lm_head(h_final)
        else:
            logits = F.linear(h_final, self.emb.weight)
        if self.copy_head is not None:
            logits = self.copy_head(h_final, logits, idx)
        return h_final, logits

    def forward(
        self,
        idx: torch.Tensor,
        num_loops: int | None = None,
        bptt_window: int | None = None,
    ) -> torch.Tensor:
        t = idx.shape[1]
        cos, sin = self.cos[:t], self.sin[:t]
        k_total = self.num_loops if num_loops is None else int(num_loops)

        x = self._embed_input(idx)
        for block in self.prelude:
            x = block(x, cos, sin)
        e = x

        detach_before = (
            (k_total - bptt_window)
            if (bptt_window is not None and bptt_window > 0 and k_total > bptt_window)
            else 0
        )
        for k in range(k_total):
            if k > 0 and k == detach_before:
                x = x.detach()
            if k > 0 and self.recall_bridge_mode != "none":
                x = self.recall_bridge(x, e)
            for block in self.core:
                x = block(x, cos, sin, k)

        _, logits = self._run_coda_head(x, cos, sin, idx)
        return logits

    def forward_all_steps(
        self, idx: torch.Tensor, max_loops: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Devuelve `(step_states [K, B, T, C], step_logits [K, B, T, V])` para k = 1..K."""
        t = idx.shape[1]
        cos, sin = self.cos[:t], self.sin[:t]
        k_total = self.num_loops if max_loops is None else int(max_loops)

        x = self._embed_input(idx)
        for block in self.prelude:
            x = block(x, cos, sin)
        e = x

        states: list[torch.Tensor] = []
        logits_list: list[torch.Tensor] = []
        for k in range(k_total):
            if k > 0 and self.recall_bridge_mode != "none":
                x = self.recall_bridge(x, e)
            for block in self.core:
                x = block(x, cos, sin, k)
            h_final, logits = self._run_coda_head(x, cos, sin, idx)
            states.append(h_final)
            logits_list.append(logits)

        return torch.stack(states, dim=0), torch.stack(logits_list, dim=0)

    def can_export_qwen3(self) -> bool:
        return (
            self.recall_bridge_mode == "none"
            and not self.sandwich_norm
            and not self.zero_centered_norm
            and self.tied_embeddings
            and not self.gated_attn
            and not self.xsa
            and not self.smear_gate
            and self.bigram_buckets == 0
            and not self.copy_head_enabled
        )

    def unrolled_layer_tensors(self) -> list[dict[str, torch.Tensor]]:
        if not self.can_export_qwen3():
            raise ValueError(
                "Esta variante requiere export_looped_hf (usa módulos fuera de Qwen3 estándar)."
            )
        layers: list[dict[str, torch.Tensor]] = []
        for block in self.prelude:
            layers.append(block.export_layer_tensors())
        for k in range(self.num_loops):
            for block in self.core:
                layers.append(block.export_layer_tensors(k))
        for block in self.coda:
            layers.append(block.export_layer_tensors())
        assert len(layers) == self.effective_layers
        return layers


def n_params(model: nn.Module) -> int:
    """Parámetros únicos totales almacenados en memoria/disco (incluye tablas de consulta)."""
    return sum(p.numel() for p in model.parameters())


def n_executed_params(
    model: LoopedTransformer, num_loops: int | None = None
) -> int:
    """Parámetros matriciales ejecutados por token para `num_loops` pasadas del core.

    Nota: cuando `tied_embeddings=False`, la tabla de entrada `emb` es lookup (0 FLOPs) y
    la proyección de salida `lm_head` cuenta una sola vez (igual que cuando están atados).
    Igualmente, en `bigram_hash` la tabla es lookup y solo cuentan `proj` + `gate`.
    """
    k_exec = model.num_loops if num_loops is None else int(num_loops)
    out_head_p = (
        model.lm_head.weight.numel()
        if model.lm_head is not None
        else model.emb.weight.numel()
    )
    ln_p = sum(p.numel() for p in model.ln.parameters())
    smear_p = model.smear_weight.numel() if model.smear_weight is not None else 0
    bigram_matmul_p = (
        model.bigram_hash.proj.weight.numel() + model.bigram_hash.gate.numel()
        if model.bigram_hash is not None
        else 0
    )
    copy_p = (
        sum(p.numel() for p in model.copy_head.parameters())
        if model.copy_head is not None
        else 0
    )
    prelude_p = sum(p.numel() for p in model.prelude.parameters())
    coda_p = sum(p.numel() for p in model.coda.parameters())
    bridge_p = sum(p.numel() for p in model.recall_bridge.parameters())

    core_per_pass = 0
    for block in model.core:
        for norm in block._norms(0):
            if norm is not None:
                core_per_pass += sum(p.numel() for p in norm.parameters())
        linears = [
            block.q_proj,
            block.k_proj,
            block.v_proj,
            block.o_proj,
            block.gate_proj,
            block.up_proj,
            block.down_proj,
        ]
        if block.gate_attn is not None:
            linears.append(block.gate_attn)
        for lin in linears:
            core_per_pass += sum(p.numel() for p in lin.base.parameters())
            if lin.lora_rank > 0:
                core_per_pass += lin.lora_a[0].numel() + lin.lora_b[0].numel()

    bridge_calls = max(0, k_exec - 1)
    return (
        out_head_p
        + ln_p
        + smear_p
        + bigram_matmul_p
        + copy_p
        + prelude_p
        + k_exec * core_per_pass
        + bridge_calls * bridge_p
        + coda_p
    )
