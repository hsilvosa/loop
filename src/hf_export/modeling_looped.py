"""PreTrainedModel autocontenido de LoopedTransformer para Hugging Face y lm-eval.

Sin dependencias externas más allá de PyTorch y Transformers (compatible con 4.57+ y 5.x).
Soporta RecallBridge, Sandwich Core Norm, Zero-Centered RMSNorm, RRT LoRA, Gated Attention,
XSA, SmearGate, BigramHash, entrada/salida desatadas, CausalCopyHead y `eval_loops` dinámico.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from transformers import GenerationMixin, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

from .configuration_looped import LoopedGPTConfig

_EOS_TOKEN_ID = 1


class _RMSNorm(nn.Module):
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


def _rope_cache(
    length: int, head_dim: int, device: torch.device | str, base: float = 10000.0
) -> tuple[torch.Tensor, torch.Tensor]:
    inv = 1.0 / base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim)
    ang = torch.outer(torch.arange(length, device=device).float(), inv)
    ang = torch.cat([ang, ang], -1)
    return ang.cos(), ang.sin()


def _rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat([-b, a], -1) * sin


def _apply_xsa(attn_out: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    v_hat = F.normalize(v.float(), dim=-1, eps=1e-6).to(attn_out.dtype)
    proj = (attn_out * v_hat).sum(dim=-1, keepdim=True) * v_hat
    return attn_out - proj


def _sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: torch.Tensor | None,
) -> torch.Tensor:
    if attn_mask is not None:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
    return F.scaled_dot_product_attention(q, k, v, is_causal=True)


class _BigramHashInput(nn.Module):
    def __init__(self, cfg: LoopedGPTConfig) -> None:
        super().__init__()
        self.buckets = cfg.bigram_buckets
        self.bigram_dim = cfg.bigram_dim
        self.eos_token_id = cfg.eos_token_id if cfg.eos_token_id is not None else _EOS_TOKEN_ID
        self.table = nn.Embedding(self.buckets, self.bigram_dim)
        self.proj = nn.Linear(self.bigram_dim, cfg.hidden_size, bias=False)
        self.gate = nn.Parameter(torch.full((cfg.hidden_size,), -1.0))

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


class _CausalCopyHead(nn.Module):
    def __init__(self, cfg: LoopedGPTConfig) -> None:
        super().__init__()
        self.copy_dim = cfg.copy_dim
        self.eos_token_id = cfg.eos_token_id if cfg.eos_token_id is not None else _EOS_TOKEN_ID
        self.q_proj = nn.Linear(cfg.hidden_size, self.copy_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.copy_dim, bias=False)
        self.q_norm = _RMSNorm(self.copy_dim, eps=cfg.rms_norm_eps)
        self.k_norm = _RMSNorm(self.copy_dim, eps=cfg.rms_norm_eps)
        self.gate_proj = nn.Linear(cfg.hidden_size, 1, bias=True)
        self.scale = nn.Parameter(torch.tensor(1.5))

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

        is_eos = idx == self.eos_token_id
        doc_id = torch.cumsum(
            F.pad(is_eos[:, :-1].to(torch.long), (1, 0), value=0), dim=1
        )
        pos = torch.arange(seq_len, device=device)
        causal = pos.unsqueeze(0) <= pos.unsqueeze(1)
        same_doc = doc_id.unsqueeze(2) == doc_id.unsqueeze(1)
        not_eos_src = (~is_eos).unsqueeze(1)
        valid = causal.unsqueeze(0) & same_doc & not_eos_src
        if attention_mask is not None:
            valid = valid & attention_mask[:, :seq_len].bool().unsqueeze(1)

        has_valid = valid.any(dim=-1, keepdim=True)
        masked_scores = scores.masked_fill(~valid, -1e9)
        attn_w = F.softmax(masked_scores, dim=-1) * valid.float()

        p_vocab = F.softmax(logits_vocab.float(), dim=-1)
        p_copy = torch.zeros_like(p_vocab)
        src_ids = idx.unsqueeze(1).expand(bsz, seq_len, seq_len)
        p_copy.scatter_add_(dim=-1, index=src_ids, src=attn_w)

        gate = torch.sigmoid(self.gate_proj(h_final).float()) * has_valid.float()
        p_final = (1.0 - gate) * p_vocab + gate * p_copy
        return torch.log(p_final.clamp_min(1e-30))


class _ModernBlock(nn.Module):
    def __init__(self, cfg: LoopedGPTConfig) -> None:
        super().__init__()
        self.heads = cfg.num_attention_heads
        self.kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.xsa = cfg.xsa

        self.ln1 = _RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, cfg.zero_centered_norm)
        self.ln2 = _RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, cfg.zero_centered_norm)
        self.q_proj = nn.Linear(cfg.hidden_size, self.heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.heads * self.head_dim, cfg.hidden_size, bias=False)
        self.gate_attn = (
            nn.Linear(cfg.hidden_size, self.heads * self.head_dim, bias=False)
            if cfg.gated_attn
            else None
        )
        self.q_norm = _RMSNorm(self.head_dim, cfg.rms_norm_eps, cfg.zero_centered_norm)
        self.k_norm = _RMSNorm(self.head_dim, cfg.rms_norm_eps, cfg.zero_centered_norm)

        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, t, c = x.shape
        h = self.ln1(x)
        q = self.q_norm(self.q_proj(h).view(b, t, self.heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(h).view(b, t, self.kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(h).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        q, k = _rotate(q, cos, sin).to(v.dtype), _rotate(k, cos, sin).to(v.dtype)

        if self.kv_heads != self.heads:
            rep = self.heads // self.kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        a = _sdpa(q, k, v, attn_mask)
        if self.xsa:
            a = _apply_xsa(a, v)
        a_flat = a.transpose(1, 2).reshape(b, t, c)
        if self.gate_attn is not None:
            a_flat = a_flat * torch.sigmoid(self.gate_attn(h))
        x = x + self.o_proj(a_flat)
        h2 = self.ln2(x)
        return x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))


class _LoopLoRALinear(nn.Module):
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


class _RecallBridge(nn.Module):
    def __init__(self, cfg: LoopedGPTConfig) -> None:
        super().__init__()
        self.mode = cfg.recall_bridge
        self.width = cfg.hidden_size
        if self.mode != "none":
            self.norm_h = _RMSNorm(self.width, cfg.rms_norm_eps, cfg.zero_centered_norm)
            self.norm_e = _RMSNorm(self.width, cfg.rms_norm_eps, cfg.zero_centered_norm)
        if self.mode == "additive":
            self.alpha = nn.Parameter(torch.tensor(0.0))
        elif self.mode == "gated_concat":
            self.proj = nn.Linear(2 * self.width, self.width, bias=False)
            self.out_norm = _RMSNorm(self.width, cfg.rms_norm_eps, cfg.zero_centered_norm)

    def forward(self, h: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        if self.mode == "none":
            return h
        if self.mode == "additive":
            a = torch.sigmoid(self.alpha).to(h.dtype)
            return a * self.norm_h(h) + (1.0 - a) * self.norm_e(e)
        combined = torch.cat([self.norm_h(h), self.norm_e(e)], dim=-1)
        return self.out_norm(self.proj(combined))


class _RecursiveBlock(nn.Module):
    def __init__(self, cfg: LoopedGPTConfig) -> None:
        super().__init__()
        self.heads = cfg.num_attention_heads
        self.kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.num_loops = cfg.num_loops
        self.per_loop_norm = cfg.per_loop_norm
        self.sandwich_norm = cfg.sandwich_norm
        self.xsa = cfg.xsa

        if cfg.per_loop_norm:
            self.ln1 = nn.ModuleList(
                _RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, cfg.zero_centered_norm)
                for _ in range(cfg.num_loops)
            )
            self.ln2 = nn.ModuleList(
                _RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, cfg.zero_centered_norm)
                for _ in range(cfg.num_loops)
            )
            self.q_norm = nn.ModuleList(
                _RMSNorm(self.head_dim, cfg.rms_norm_eps, cfg.zero_centered_norm)
                for _ in range(cfg.num_loops)
            )
            self.k_norm = nn.ModuleList(
                _RMSNorm(self.head_dim, cfg.rms_norm_eps, cfg.zero_centered_norm)
                for _ in range(cfg.num_loops)
            )
            if cfg.sandwich_norm:
                self.post_ln1 = nn.ModuleList(
                    _RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, cfg.zero_centered_norm)
                    for _ in range(cfg.num_loops)
                )
                self.post_ln2 = nn.ModuleList(
                    _RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, cfg.zero_centered_norm)
                    for _ in range(cfg.num_loops)
                )
            else:
                self.post_ln1 = None
                self.post_ln2 = None
        else:
            self.ln1 = _RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, cfg.zero_centered_norm)
            self.ln2 = _RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, cfg.zero_centered_norm)
            self.q_norm = _RMSNorm(self.head_dim, cfg.rms_norm_eps, cfg.zero_centered_norm)
            self.k_norm = _RMSNorm(self.head_dim, cfg.rms_norm_eps, cfg.zero_centered_norm)
            if cfg.sandwich_norm:
                self.post_ln1 = _RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, cfg.zero_centered_norm)
                self.post_ln2 = _RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, cfg.zero_centered_norm)
            else:
                self.post_ln1 = None
                self.post_ln2 = None

        self.q_proj = _LoopLoRALinear(
            cfg.hidden_size, self.heads * self.head_dim, cfg.num_loops, cfg.lora_rank, cfg.lora_alpha
        )
        self.k_proj = _LoopLoRALinear(
            cfg.hidden_size, self.kv_heads * self.head_dim, cfg.num_loops, cfg.lora_rank, cfg.lora_alpha
        )
        self.v_proj = _LoopLoRALinear(
            cfg.hidden_size, self.kv_heads * self.head_dim, cfg.num_loops, cfg.lora_rank, cfg.lora_alpha
        )
        self.o_proj = _LoopLoRALinear(
            self.heads * self.head_dim, cfg.hidden_size, cfg.num_loops, cfg.lora_rank, cfg.lora_alpha
        )
        self.gate_attn = (
            _LoopLoRALinear(
                cfg.hidden_size, self.heads * self.head_dim, cfg.num_loops, cfg.lora_rank, cfg.lora_alpha
            )
            if cfg.gated_attn
            else None
        )
        self.gate_proj = _LoopLoRALinear(
            cfg.hidden_size, cfg.intermediate_size, cfg.num_loops, cfg.lora_rank, cfg.lora_alpha
        )
        self.up_proj = _LoopLoRALinear(
            cfg.hidden_size, cfg.intermediate_size, cfg.num_loops, cfg.lora_rank, cfg.lora_alpha
        )
        self.down_proj = _LoopLoRALinear(
            cfg.intermediate_size, cfg.hidden_size, cfg.num_loops, cfg.lora_rank, cfg.lora_alpha
        )

    def _norms(self, loop_idx: int):
        if self.per_loop_norm:
            idx = min(loop_idx, self.num_loops - 1)
            return (
                self.ln1[idx],
                self.ln2[idx],
                self.q_norm[idx],
                self.k_norm[idx],
                self.post_ln1[idx] if self.post_ln1 is not None else None,
                self.post_ln2[idx] if self.post_ln2 is not None else None,
            )
        return self.ln1, self.ln2, self.q_norm, self.k_norm, self.post_ln1, self.post_ln2

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        loop_idx: int,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, t, c = x.shape
        ln1, ln2, q_norm, k_norm, post_ln1, post_ln2 = self._norms(loop_idx)
        h = ln1(x)
        q = q_norm(self.q_proj(h, loop_idx).view(b, t, self.heads, self.head_dim)).transpose(1, 2)
        k = k_norm(self.k_proj(h, loop_idx).view(b, t, self.kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(h, loop_idx).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        q, k = _rotate(q, cos, sin).to(v.dtype), _rotate(k, cos, sin).to(v.dtype)

        if self.kv_heads != self.heads:
            rep = self.heads // self.kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        a = _sdpa(q, k, v, attn_mask)
        if self.xsa:
            a = _apply_xsa(a, v)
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


class LoopedGPTPreTrainedModel(PreTrainedModel):
    config_class = LoopedGPTConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = False


class LoopedGPTModel(LoopedGPTPreTrainedModel):
    def __init__(self, config: LoopedGPTConfig) -> None:
        super().__init__(config)
        self.eos_token_id = config.eos_token_id if config.eos_token_id is not None else _EOS_TOKEN_ID
        self.emb = nn.Embedding(config.vocab_size, config.hidden_size)
        self.smear_weight = (
            nn.Parameter(torch.full((config.hidden_size,), -2.0))
            if config.smear_gate
            else None
        )
        self.bigram_hash = (
            _BigramHashInput(config) if config.bigram_buckets > 0 else None
        )
        self.prelude = nn.ModuleList(_ModernBlock(config) for _ in range(config.n_prelude))
        self.recall_bridge = _RecallBridge(config)
        self.core = nn.ModuleList(_RecursiveBlock(config) for _ in range(config.n_core))
        self.coda = nn.ModuleList(_ModernBlock(config) for _ in range(config.n_coda))
        self.ln = _RMSNorm(config.hidden_size, config.rms_norm_eps, config.zero_centered_norm)
        self._cos: torch.Tensor | None = None
        self._sin: torch.Tensor | None = None
        self.post_init()

    def get_input_embeddings(self) -> nn.Embedding:
        return self.emb

    def set_input_embeddings(self, value: nn.Embedding) -> None:
        self.emb = value

    def _get_rope(self, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            self._cos is None
            or self._sin is None
            or seq_len > self._cos.shape[0]
            or self._cos.device != device
        ):
            cos, sin = _rope_cache(
                max(seq_len, self.config.max_position_embeddings),
                self.config.head_dim,
                device,
                base=self.config.rope_theta,
            )
            self._cos = cos
            self._sin = sin
        return self._cos[:seq_len], self._sin[:seq_len]

    @staticmethod
    def _build_sdpa_mask(
        attention_mask: torch.Tensor | None, seq_len: int, device: torch.device
    ) -> torch.Tensor | None:
        if attention_mask is None or torch.all(attention_mask == 1):
            return None
        q_pos = torch.arange(seq_len, device=device).unsqueeze(1)
        k_pos = torch.arange(seq_len, device=device).unsqueeze(0)
        causal = (k_pos <= q_pos).unsqueeze(0).unsqueeze(0)
        pad_keep = attention_mask[:, :seq_len].bool().unsqueeze(1).unsqueeze(2)
        mask = causal & pad_keep
        all_false = ~mask.any(dim=-1, keepdim=True)
        return mask | (all_false & causal)

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        eval_loops: int | None = None,
    ) -> torch.Tensor:
        seq_len = input_ids.shape[1]
        cos, sin = self._get_rope(seq_len, input_ids.device)
        sdpa_mask = self._build_sdpa_mask(attention_mask, seq_len, input_ids.device)
        k_total = self.config.eval_loops if eval_loops is None else int(eval_loops)

        x = self.emb(input_ids)
        if self.smear_weight is not None:
            x_prev = F.pad(x[:, :-1, :], (0, 0, 1, 0), value=0.0)
            prev_tok = F.pad(input_ids[:, :-1], (1, 0), value=self.eos_token_id)
            keep = (prev_tok != self.eos_token_id).unsqueeze(-1).to(x.dtype)
            x = x + torch.sigmoid(self.smear_weight).to(x.dtype) * x_prev * keep
        if self.bigram_hash is not None:
            x = x + self.bigram_hash(input_ids).to(x.dtype)

        for block in self.prelude:
            x = block(x, cos, sin, sdpa_mask)
        e = x
        for k in range(k_total):
            if k > 0 and self.config.recall_bridge != "none":
                x = self.recall_bridge(x, e)
            for block in self.core:
                x = block(x, cos, sin, k, sdpa_mask)
        for block in self.coda:
            x = block(x, cos, sin, sdpa_mask)
        return self.ln(x)


class LoopedGPTForCausalLM(LoopedGPTPreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.emb.weight"}

    def __init__(self, config: LoopedGPTConfig) -> None:
        super().__init__(config)
        self.model = LoopedGPTModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.copy_head = _CausalCopyHead(config) if config.copy_head else None
        self.post_init()

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.emb

    def set_input_embeddings(self, value: nn.Embedding) -> None:
        self.model.emb = value

    def get_output_embeddings(self) -> nn.Linear:
        return self.lm_head

    def set_output_embeddings(self, new_embeddings: nn.Linear) -> None:
        self.lm_head = new_embeddings

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        eval_loops: int | None = None,
        **kwargs: Any,
    ) -> CausalLMOutputWithPast:
        hidden = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            eval_loops=eval_loops,
        )
        logits = self.lm_head(hidden)
        if self.copy_head is not None:
            logits = self.copy_head(
                hidden, logits, input_ids, attention_mask=attention_mask
            )
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits[:, :-1, :].contiguous().view(-1, self.config.vocab_size),
                labels[:, 1:].contiguous().view(-1),
                ignore_index=-100,
            )
        return CausalLMOutputWithPast(loss=loss, logits=logits)
