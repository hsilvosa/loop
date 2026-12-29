"""Exportador autocontenido de LoopedTransformer a Hugging Face (`trust_remote_code=True`)."""

from .configuration_looped import LoopedGPTConfig
from .modeling_looped import LoopedGPTForCausalLM

__all__ = ["LoopedGPTConfig", "LoopedGPTForCausalLM"]
