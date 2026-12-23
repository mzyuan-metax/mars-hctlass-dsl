"""interface — FA4-compatible public API for Mars hardware.

``flash_attn_func`` mirrors the FlashAttention-4 CuTeDSL signature for the
subset that is implementable on Mars (see fa4/README.md and
mars/reports/FA4_API_COVERAGE.md): dense + varlen forward, fp16/bf16,
D ∈ multiples of 16, causal, sliding window, softcap, GQA, LSE. Features
with no Mars counterpart or not in the current codegen (qv/MLA, learnable
sink, score_mod/mask_mod, block sparsity, pack_gqa, split-KV, fp8,
backward) raise ``NotImplementedError`` with the reason — never silently
dropped.

Kernels run through the mars_hctlass_dsl codegen path (C++ → htcc → Mars
GPU); nothing routes to flash_attn/FA2 or vendor attention libraries.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

from ._bridge import Backend, BackendFeatureError, DType, LocalMarsRuntime
from .fa4_kernel import Fa4Forward, default_runtime_config

__all__ = ["flash_attn_func", "flash_attn_varlen_func",
           "flash_attn_qkvpacked_func", "resolve_window",
           "get_fa4_backend", "set_fa4_runtime"]

_LOG2E = 1.4426950408889634

# Module-level runtime/cache state (overridable for tests/benchmarks).
_STATE = {"runtime": None, "cache_dir": None, "backend": None}


def get_fa4_backend() -> Backend:
    if _STATE["backend"] is None:
        _STATE["backend"] = Backend.mars("htcore1000")
    return _STATE["backend"]


def set_fa4_runtime(runtime: Optional[LocalMarsRuntime] = None,
                    cache_dir: Optional[str] = None,
                    backend: Optional[Backend] = None) -> None:
    """Override the compile runtime / on-disk cache dir / backend (testing)."""
    if runtime is not None:
        _STATE["runtime"] = runtime
    if cache_dir is not None:
        _STATE["cache_dir"] = cache_dir
    if backend is not None:
        _STATE["backend"] = backend


def _runtime() -> LocalMarsRuntime:
    if _STATE["runtime"] is None:
        _STATE["runtime"] = LocalMarsRuntime(default_runtime_config())
    return _STATE["runtime"]


# ----------------------------------------------------------------------
# Feature gates (FA4 API surface → Mars support)
# ----------------------------------------------------------------------

_UNSUPPORTED = {
    "qv": "MLA-style absorbed-MQA `qv` requires a separate V head-dim path "
          "(head_dim_v != head_dim); not in the current codegen",
    "learnable_sink": "learnable sink adds a per-head softmax logit; not in "
                      "the current codegen",
    "num_splits": "split-KV (num_splits > 1) is not implemented; the kernel "
                  "runs unsplit (num_splits=1). flash_attn_combine is "
                  "available for externally split partials",
    "pack_gqa": "pack_gqa head packing is not implemented; native GQA "
                "(Hq != Hkv with Hq % Hkv == 0) is supported without packing",
    "score_mod": "custom score_mod is not implemented (softcap covers the "
                 "upstream softcap score-mod path)",
    "score_mod_bwd": "backward is not implemented (forward-only package)",
    "mask_mod": "custom mask_mod is not implemented (causal/window cover "
                "the built-in masks)",
    "aux_tensors": "aux_tensors/aux_scalars (FlexAttention) are not implemented",
    "block_sparse_tensors": "block sparsity is not implemented",
    "config": "explicit kernel `config` selection is not exposed; tile "
              "config is chosen internally (FA4_TILE_M/FA4_TILE_N/FA4_NUM_WARPS"
              "/FA4_STAGES env overrides for benchmarking)",
    "scales": "low-precision (fp8/MXFP8) dequant scales are not supported "
              "(fp8 MMA is gated off on Mars GPUs)",
}


def _gate(name: str, value) -> None:
    if value is not None and value is not False:
        raise NotImplementedError(
            f"flash_attn_4_mars: '{name}' is not supported on Mars "
            f"({_UNSUPPORTED[name]})")


def _tile_overrides() -> Tuple[int, int, int, Optional[int]]:
    import os
    tile_m = int(os.environ.get("FA4_TILE_M", "64"))
    tile_n = int(os.environ.get("FA4_TILE_N", "64"))
    num_warps = int(os.environ.get("FA4_NUM_WARPS", "4"))
    stages = os.environ.get("FA4_STAGES")
    return tile_m, tile_n, num_warps, (int(stages) if stages else None)


# ----------------------------------------------------------------------
# Window resolution (mirrors FA4 interface._resolve_causal_local_window)
# ----------------------------------------------------------------------

def resolve_window(causal: bool,
                   window_size: Tuple[Optional[int], Optional[int]]
                   ) -> Tuple[bool, bool, Optional[int], Optional[int]]:
    """Return (causal, local, left, right) in FA4 canonical form.

    None or -1 on a side means unbounded; causal=True replaces the right
    side with 0; (None, 0) resolves to causal even when causal=False.
    """
    left, right = window_size
    if left == -1:
        left = None
    if right == -1:
        right = None
    if causal:
        right = 0
    if left is not None or right is not None:
        if left is None and right == 0:
            return True, False, None, None
        return False, True, left, right
    return False, False, None, None


def _clamp_window(causal: bool, local: bool,
                  left: Optional[int], right: Optional[int],
                  sq: int, sk: int):
    """Clamp/expand window sides to values that cannot wrap or over-mask
    (FA4 _clamp_local_window analog; unbounded -> max-visibility sides)."""
    if not local:
        return 0, 0
    if left is None:
        left = sk          # gc >= gr + off - sk: never masks (gr < sq)
    else:
        left = max(min(left, sk), -sq)
    if right is None:
        right = sq         # gc <= gr + off + sq: never masks
    else:
        right = max(min(right, sq), -sk)
    return int(left), int(right)


# ----------------------------------------------------------------------
# Validation
# ----------------------------------------------------------------------

def _validate_dense(q, k, v):
    import torch
    for name, t in (("q", q), ("k", k), ("v", v)):
        if t.dim() != 4:
            raise ValueError(f"fa4: {name} must be 4-D [B, S, H, D], got "
                             f"{t.dim()}-D")
        if not t.is_cuda:
            raise ValueError(f"fa4: {name} must be on a Mars GPU (CUDA-like) "
                             f"device")
        if t.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError(f"fa4: {name} dtype {t.dtype} unsupported "
                             f"(fp16/bf16 only; fp32/fp8 have no MMA atom)")
        if t.stride(-1) != 1:
            raise ValueError(f"fa4: {name} last dim must be contiguous")
    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError("fa4: q/k/v must share one dtype")
    B, Sq, Hq, Dq = q.shape
    _, Sk, Hkv, Dv = k.shape
    if v.shape != (B, Sk, Hkv, Dq):
        raise ValueError(f"fa4: v shape {tuple(v.shape)} incompatible with "
                         f"q/k (expected [{B}, {Sk}, {Hkv}, {Dq}])")
    if Dq % 16 != 0:
        raise ValueError(f"fa4: head_dim {Dq} must be a multiple of 16 "
                         f"(MMA K granularity)")
    if Hq % Hkv != 0:
        raise ValueError(f"fa4: Hq {Hq} must be divisible by Hkv {Hkv} "
                         f"(GQA mapping)")
    if Dv != Dq:
        raise ValueError("fa4: head_dim_v != head_dim is not supported "
                         "(see qv gate)")
    return B, Sq, Sk, Hq, Hkv, Dq


# ----------------------------------------------------------------------
# Kernel selection / cache
# ----------------------------------------------------------------------

_KERNEL_CACHE = {}


def _get_kernel(dtype: str, head_dim: int, is_causal: bool, is_local: bool,
                softcap: bool, lse: bool) -> Fa4Forward:
    import os
    key = (dtype, head_dim, is_causal, is_local, softcap, lse)
    kern = _KERNEL_CACHE.get(key)
    if kern is None:
        tile_m, tile_n, num_warps, stages = _tile_overrides()
        spec = Fa4Forward(get_fa4_backend(), dtype=dtype, head_dim=head_dim,
                          tile_m=tile_m, tile_n=tile_n, num_warps=num_warps,
                          is_causal=is_causal, is_local=is_local,
                          softcap=softcap, lse=lse, stages=stages)
        kern = spec.build(runtime=_runtime(), cache_dir=_STATE["cache_dir"])
        _KERNEL_CACHE[key] = kern
    return kern


# ----------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------

def flash_attn_func(q, k, v, qv=None, gather_kv_indices=None,
                    softmax_scale: Optional[float] = None, causal: bool = False,
                    window_size: Tuple[Optional[int], Optional[int]] = (None, None),
                    learnable_sink=None, softcap: float = 0.0, num_splits: int = 1,
                    pack_gqa=None, deterministic: bool = False,
                    score_mod=None, score_mod_bwd=None, mask_mod=None,
                    aux_tensors=None, aux_scalars=None,
                    block_sparse_tensors=None, block_sparse_tensors_bwd=None,
                    return_lse: bool = False, gather_bwd_recompute_p: bool = False,
                    gather_bwd_token_chunk=None, config=None, scales=None):
    """FA4-compatible attention forward on Mars GPU.

    Args (FA4 subset): q/k/v [B, S, H, D] fp16/bf16 (last dim contiguous;
    k/v may carry a different seqlen for cross-attention); softmax_scale
    (default 1/sqrt(D)); causal; window_size (left, right) with FA4
    semantics (query i sees keys [i + sk - sq - left, i + sk - sq + right];
    None/-1 = unbounded; (-1, 0) == causal); softcap (>0: scores become
    softcap*tanh(scale*qk/softcap)); return_lse (natural-log logsumexp,
    fp32 [B, H, S], -inf for fully-masked rows).

    GQA: Hkv < Hq with Hq % Hkv == 0 maps q-head h to kv-head (h*Hkv)//Hq.

    Returns: out [B, S, H, D] (same dtype), or (out, lse) when return_lse.

    Unsupported FA4 arguments raise NotImplementedError with reasons (qv,
    learnable_sink, score_mod/mask_mod, block sparsity, pack_gqa,
    num_splits>1, fp8 scales, ...). `deterministic` is accepted as a
    forward no-op (it only affects backward, which does not exist here).
    """
    import torch
    _gate("qv", qv)
    _gate("gather_kv_indices", gather_kv_indices)
    _gate("learnable_sink", learnable_sink)
    _gate("score_mod", score_mod)
    _gate("score_mod_bwd", score_mod_bwd)
    _gate("mask_mod", mask_mod)
    _gate("aux_tensors", aux_tensors)
    _gate("aux_scalars", aux_scalars)
    _gate("block_sparse_tensors", block_sparse_tensors)
    _gate("block_sparse_tensors_bwd", block_sparse_tensors_bwd)
    _gate("config", config)
    _gate("scales", scales)
    _gate("gather_bwd_recompute_p", gather_bwd_recompute_p)
    _gate("gather_bwd_token_chunk", gather_bwd_token_chunk)
    if pack_gqa:
        _gate("pack_gqa", pack_gqa)
    if num_splits != 1:
        _gate("num_splits", num_splits)

    B, Sq, Sk, Hq, Hkv, D = _validate_dense(q, k, v)
    is_causal, is_local, wleft, wright = resolve_window(causal, window_size)
    win_left, win_right = _clamp_window(is_causal, is_local, wleft, wright,
                                        Sq, Sk)
    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(D)
    scale_log2 = float(softmax_scale) * _LOG2E

    out = torch.empty_like(q)
    if Sq == 0:
        out.zero_()  # FA4: empty sequences produce zeroed output
        lse = (torch.empty(B, Hq, 0, device=q.device, dtype=torch.float32)
               if return_lse else None)
        return (out, lse) if return_lse else out

    lse = None
    if return_lse:
        lse = torch.empty(B, Hq, Sq, device=q.device, dtype=torch.float32)

    kern = _get_kernel(str(q.dtype).split(".")[-1], D, is_causal, is_local,
                       softcap != 0.0, return_lse)
    q_str = (q.stride(0), q.stride(2), q.stride(1))
    k_str = (k.stride(0), k.stride(2), k.stride(1))
    v_str = (v.stride(0), v.stride(2), v.stride(1))
    o_str = (out.stride(0), out.stride(2), out.stride(1))
    kern.launch(q, k, v, out, lse, None, None, B, Sq, Sk, Hq, Hkv, 0,
                q_str, k_str, v_str, o_str, scale_log2,
                float(softcap) if softcap else 0.0, win_left, win_right)
    if return_lse:
        return out, lse
    return out


def flash_attn_varlen_func(q, k, v, cu_seqlens_q=None, cu_seqlens_k=None,
                           max_seqlen_q: Optional[int] = None,
                           max_seqlen_k: Optional[int] = None,
                           softmax_scale: Optional[float] = None,
                           causal: bool = False,
                           window_size: Tuple[Optional[int], Optional[int]] = (None, None),
                           softcap: float = 0.0, return_lse: bool = False,
                           qv=None, learnable_sink=None, num_splits: int = 1,
                           pack_gqa=None, deterministic: bool = False,
                           score_mod=None, mask_mod=None, page_table=None,
                           seqused_q=None, seqused_k=None, config=None,
                           scales=None, **gated):
    """FA4-compatible varlen attention forward on Mars GPU.

    q [total_q, Hq, D], k/v [total_k, Hkv, D]; cu_seqlens_q/k int32
    [B+1] device tensors; max_seqlen_q/k required for grid sizing. Same
    window/softcap/GQA/LSE semantics as flash_attn_func (window offset per
    batch: query i of batch b sees keys [cu_q[b]+i + sk_b - sq_b - left, ...]).

    Returns out [total_q, Hq, D], or (out, lse [Hq, total_q]) with return_lse.
    """
    import torch
    for name in ("qv", "learnable_sink", "score_mod", "mask_mod", "page_table",
                 "seqused_q", "seqused_k", "config", "scales"):
        _gate(name, locals()[name])
    if pack_gqa:
        _gate("pack_gqa", pack_gqa)
    if num_splits != 1:
        _gate("num_splits", num_splits)
    for name, val in gated.items():
        if val is not None:
            raise NotImplementedError(
                f"flash_attn_4_mars: varlen '{name}' is not supported")

    for name, t in (("q", q), ("k", k), ("v", v)):
        if t.dim() != 3:
            raise ValueError(f"fa4 varlen: {name} must be 3-D "
                             f"[total, H, D], got {t.dim()}-D")
        if not t.is_cuda:
            raise ValueError(f"fa4 varlen: {name} must be on a Mars GPU")
        if t.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError(f"fa4 varlen: {name} dtype {t.dtype} unsupported")
        if t.stride(-1) != 1:
            raise ValueError(f"fa4 varlen: {name} last dim must be contiguous")
    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError("fa4 varlen: q/k/v must share one dtype")
    total_q, Hq, D = q.shape
    total_k, Hkv, _ = k.shape
    if cu_seqlens_q is None or cu_seqlens_k is None:
        raise ValueError("fa4 varlen: cu_seqlens_q/cu_seqlens_k are required")
    if cu_seqlens_q.dtype != torch.int32 or cu_seqlens_k.dtype != torch.int32:
        raise ValueError("fa4 varlen: cu_seqlens must be int32")
    if max_seqlen_q is None or max_seqlen_k is None:
        raise ValueError("fa4 varlen: max_seqlen_q/max_seqlen_k are required")
    if D % 16 != 0:
        raise ValueError(f"fa4 varlen: head_dim {D} must be a multiple of 16")
    if Hq % Hkv != 0:
        raise ValueError(f"fa4 varlen: Hq {Hq} must be divisible by Hkv {Hkv}")
    B = cu_seqlens_q.shape[0] - 1

    is_causal, is_local, wleft, wright = resolve_window(causal, window_size)
    win_left, win_right = _clamp_window(is_causal, is_local, wleft, wright,
                                        max_seqlen_q, max_seqlen_k)
    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(D)
    scale_log2 = float(softmax_scale) * _LOG2E

    out = torch.empty_like(q)
    lse = None
    if return_lse:
        lse = torch.empty(Hq, total_q, device=q.device, dtype=torch.float32)
    if total_q == 0:
        out.zero_()  # FA4: empty input produces zeroed output
        return (out, lse) if return_lse else out

    kern = _get_kernel(str(q.dtype).split(".")[-1], D, is_causal, is_local,
                       softcap != 0.0, return_lse)
    # varlen strides: (batch unused, head, row=token)
    q_str = (0, q.stride(1), q.stride(0))
    k_str = (0, k.stride(1), k.stride(0))
    v_str = (0, v.stride(1), v.stride(0))
    o_str = (0, out.stride(1), out.stride(0))
    kern.launch(q, k, v, out, lse, cu_seqlens_q, cu_seqlens_k, B,
                max_seqlen_q, max_seqlen_k, Hq, Hkv, total_q,
                q_str, k_str, v_str, o_str, scale_log2,
                float(softcap) if softcap else 0.0, win_left, win_right)
    if return_lse:
        return out, lse
    return out


def flash_attn_qkvpacked_func(qkv, softmax_scale: Optional[float] = None,
                              causal: bool = False,
                              window_size: Tuple[Optional[int], Optional[int]] = (None, None),
                              softcap: float = 0.0, return_lse: bool = False,
                              deterministic: bool = False):
    """FA4-compatible packed-QKV forward: qkv [B, S, 3, H, D] fp16/bf16.

    Unpacked via strided views (no copy) and routed to flash_attn_func.
    """
    if qkv.dim() != 5 or qkv.shape[2] != 3:
        raise ValueError(f"fa4 qkvpacked: qkv must be [B, S, 3, H, D], got "
                         f"{tuple(qkv.shape)}")
    if qkv.stride(-1) != 1:
        raise ValueError("fa4 qkvpacked: last dim must be contiguous")
    q = qkv[:, :, 0]
    k = qkv[:, :, 1]
    v = qkv[:, :, 2]
    return flash_attn_func(q, k, v, softmax_scale=softmax_scale, causal=causal,
                           window_size=window_size, softcap=softcap,
                           return_lse=return_lse, deterministic=deterministic)