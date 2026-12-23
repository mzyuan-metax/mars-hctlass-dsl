"""flash_attn_4_mars — FlashAttention-4 API forward pass on Mars GPU.

A standalone implementation of the FA4 public API surface that runs real
kernels on Mars hardware through the mars_hctlass_dsl codegen path (C++ →
htcc → Mars GPU). It does NOT route to flash_attn/FA2 and does not use any
vendor attention library.

Public API (FA4-compatible subset):
    flash_attn_func(q, k, v, ...)            dense [B,S,H,D]
    flash_attn_varlen_func(q, k, v, ...)     varlen [total,H,D] + cu_seqlens
    flash_attn_qkvpacked_func(qkv, ...)      packed [B,S,3,H,D]
    flash_attn_combine(out_partial, ...)     split-KV merge (pure torch)
    get_scheduler_metadata(...)              documented stub (NotImplementedError)

Supported: fp16/bf16, head_dim multiples of 16 (validated: 64/128), causal,
sliding window (FA4 window semantics), softcap, GQA, LSE (natural log),
varlen. Unsupported FA4 features raise NotImplementedError with reasons
(qv/MLA, learnable sink, score_mod/mask_mod, block sparsity, pack_gqa,
split-KV, fp8, backward) — see fa4/README.md and mars/reports/.
"""
from .interface import (flash_attn_func, flash_attn_qkvpacked_func,
                        flash_attn_varlen_func, get_fa4_backend,
                        resolve_window, set_fa4_runtime)
from .combine import flash_attn_combine
from .scheduler import get_scheduler_metadata
from .fa4_kernel import Fa4Forward, Fa4ForwardHandle

__version__ = "0.1.0"

__all__ = [
    "flash_attn_func",
    "flash_attn_varlen_func",
    "flash_attn_qkvpacked_func",
    "flash_attn_combine",
    "get_scheduler_metadata",
    "resolve_window",
    "get_fa4_backend",
    "set_fa4_runtime",
    "Fa4Forward",
    "Fa4ForwardHandle",
    "__version__",
]