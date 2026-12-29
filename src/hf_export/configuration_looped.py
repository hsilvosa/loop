"""PretrainedConfig autocontenido para checkpoints de CervantesLabs Loop."""

from __future__ import annotations

from transformers import PretrainedConfig


class LoopedGPTConfig(PretrainedConfig):
    model_type = "cervantes_looped"

    def __init__(
        self,
        vocab_size: int = 16384,
        hidden_size: int = 768,
        num_attention_heads: int = 12,
        num_key_value_heads: int = 12,
        intermediate_size: int = 2048,
        n_prelude: int = 2,
        n_core: int = 3,
        n_coda: int = 1,
        num_loops: int = 3,
        eval_loops: int | None = None,
        lora_rank: int = 0,
        lora_alpha: float = 32.0,
        per_loop_norm: bool = False,
        recall_bridge: str = "none",
        sandwich_norm: bool = False,
        zero_centered_norm: bool = False,
        gated_attn: bool = False,
        xsa: bool = False,
        smear_gate: bool = False,
        bigram_buckets: int = 0,
        bigram_dim: int = 64,
        copy_head: bool = False,
        copy_dim: int = 128,
        max_position_embeddings: int = 1000,
        rope_theta: float = 10000.0,
        rms_norm_eps: float = 1e-6,
        tie_word_embeddings: bool = True,
        bos_token_id: int = 0,
        eos_token_id: int = 1,
        **kwargs,
    ) -> None:
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.num_attention_heads = int(num_attention_heads)
        self.num_key_value_heads = int(num_key_value_heads)
        self.intermediate_size = int(intermediate_size)
        self.n_prelude = int(n_prelude)
        self.n_core = int(n_core)
        self.n_coda = int(n_coda)
        self.num_loops = int(num_loops)
        self.eval_loops = int(num_loops if eval_loops is None else eval_loops)
        self.lora_rank = int(lora_rank)
        self.lora_alpha = float(lora_alpha)
        self.per_loop_norm = bool(per_loop_norm)
        self.recall_bridge = str(recall_bridge)
        self.sandwich_norm = bool(sandwich_norm)
        self.zero_centered_norm = bool(zero_centered_norm)
        self.gated_attn = bool(gated_attn)
        self.xsa = bool(xsa)
        self.smear_gate = bool(smear_gate)
        self.bigram_buckets = int(bigram_buckets)
        self.bigram_dim = int(bigram_dim)
        self.copy_head = bool(copy_head)
        self.copy_dim = int(copy_dim)
        self.max_position_embeddings = int(max_position_embeddings)
        self.rope_theta = float(rope_theta)
        self.rms_norm_eps = float(rms_norm_eps)
        self.num_hidden_layers = (
            self.n_prelude + self.n_core * self.eval_loops + self.n_coda
        )
        super().__init__(
            tie_word_embeddings=tie_word_embeddings,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            **kwargs,
        )

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads
