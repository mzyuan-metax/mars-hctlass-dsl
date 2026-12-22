"""mars_hctlass_dsl.kernels — DSL kernel specs (CuTeDSL-flavored surface).

Each kernel: declarative config -> backend feature gates -> codegen ->
compile -> callable on torch tensors.  This mirrors how FA4's
FlashAttentionForwardSm80 is parameterized (dtype, tile sizes, stages,
num_threads) but lowers to C++/htcc instead of MLIR/PTX.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

from ..backend import Backend, BackendFeatureError, get_backend
from ..codegen import emit_attention_fwd_cu, emit_gemm_nt_cu
from ..dsl import DType, KernelSpec, TiledMMASpec, can_implement_attention
from ..runtime import LocalMarsRuntime, load_launcher

__all__ = ["GemmNT", "AttentionForward", "CompiledKernel"]


class CompiledKernel:
    """A compiled .so + launcher, callable with torch tensors."""

    def __init__(self, lib, launcher, so_path: str, meta: dict):
        self._lib = lib
        self._fn = launcher
        self.so_path = so_path
        self.meta = meta

    def __call__(self, *args_torch, stream: Optional[int] = None):
        raise NotImplementedError  # subclasses implement tensor marshalling


@dataclass
class GemmNT(KernelSpec):
    """C[M,N] = A[M,K] * B[N,K]^T   (fp16/bf16 in, fp32 acc, fp16/bf16 out).

    The 'hello world' of the DSL: exercises TiledMMA + gmem/smem tiled copies
    + cute::gemm + hand-coded C-fragment epilogue through the backend traits.
    """

    tile_m: int = 64
    tile_n: int = 64
    tile_k: int = 32
    num_warps: int = 4
    dtype: str = DType.Float16

    def __post_init__(self):
        super().__post_init__()
        self.config = {
            "dtype": self.dtype,
            "num_threads": self.num_warps * self.backend.warp_size,
            "smem_bytes": 2 * self.tile_m * self.tile_k * 2,  # approx (A+B tiles)
        }
        self.validate()
        # backend tile gates
        if self.tile_k % 16 != 0:
            raise BackendFeatureError("tile_k must be multiple of 16")
        if self.tile_m % (16 * self.num_warps) != 0:
            raise BackendFeatureError("tile_m must be multiple of 16*num_warps")

    def build(self, runtime: LocalMarsRuntime, prefix: str = "mhd_g_") -> "GemmNTHandle":
        cu = emit_gemm_nt_cu(self.backend, self.dtype, self.tile_m, self.tile_n,
                             self.tile_k, self.num_warps, prefix=prefix)
        so = runtime.build(cu, tag=prefix + "gemm")
        lib, fn = load_launcher(so, prefix + "run_gemm_nt")
        fn.restype = __import__("ctypes").c_int
        fn.argtypes = ([__import__("ctypes").c_void_p] * 3 +
                       [__import__("ctypes").c_int] * 6 +
                       [__import__("ctypes").c_void_p])
        return GemmNTHandle(lib, fn, so, self)


class GemmNTHandle(CompiledKernel):
    def __init__(self, lib, fn, so_path, spec: GemmNT):
        super().__init__(lib, fn, so_path, {"kernel": "gemm_nt", **spec.config,
                                            "tiles": (spec.tile_m, spec.tile_n, spec.tile_k),
                                            "warps": spec.num_warps})
        self.spec = spec

    def __call__(self, A, B, stream: Optional[int] = None):
        """A: [M,K] tensor, B: [N,K] tensor -> C: [M,N] (same dtype)."""
        import torch
        M, K = A.shape
        N, K2 = B.shape
        assert K == K2 and A.stride(-1) == 1 and B.stride(-1) == 1
        C = torch.empty(M, N, device=A.device, dtype=A.dtype)
        rc = self._fn(A.data_ptr(), B.data_ptr(), C.data_ptr(),
                      M, N, K, K, K, N,
                      stream if stream is not None else LocalMarsRuntime.torch_stream())
        torch.cuda.synchronize()
        if rc != 0:
            raise RuntimeError(f"gemm launch error rc={rc}")
        return C


@dataclass
class AttentionForward(KernelSpec):
    """O = softmax(Q K^T / sqrt(D)) V  — minimal FA forward (FA2-class model).

    Mirrors FA4 FlashAttentionForwardSm80's parameter surface (dtype, tile_m,
    tile_n, num_threads/warps, is_causal) with Mars-appropriate limits.
    FA4 SM90-only features (TMA/wgmma/cluster/mbarrier) are rejected by the
    backend gates, not silently dropped.
    """

    head_dim: int = 64
    tile_m: int = 64
    tile_n: int = 64
    num_warps: int = 4
    dtype: str = DType.Float16
    is_causal: bool = False

    def __post_init__(self):
        super().__post_init__()
        ok, why = can_implement_attention(
            self.backend, self.dtype, self.head_dim,
            self.tile_m, self.tile_n, self.num_warps, self.is_causal)
        if not ok:
            raise BackendFeatureError(f"AttentionForward not implementable: {why}")
        # smem: Q + K + P + VT tiles
        smem = (self.tile_m * self.head_dim + 2 * self.tile_n * self.head_dim
                + self.tile_m * self.tile_n) * 2
        self.config = {
            "dtype": self.dtype,
            "head_dim": self.head_dim,
            "is_causal": self.is_causal,
            "num_threads": self.num_warps * self.backend.warp_size,
            "smem_bytes": smem,
        }
        self.validate()

    def build(self, runtime: LocalMarsRuntime, prefix: str = "mhd_a_") -> "AttentionForwardHandle":
        cu = emit_attention_fwd_cu(self.backend, self.dtype, self.tile_m,
                                   self.tile_n, self.head_dim, self.num_warps,
                                   self.is_causal, prefix=prefix)
        so = runtime.build(cu, tag=prefix + ("causal_" if self.is_causal else "") + "attn")
        lib, fn = load_launcher(so, prefix + "run_attn_fwd")
        import ctypes
        fn.restype = ctypes.c_int
        fn.argtypes = ([ctypes.c_void_p] * 4 + [ctypes.c_int, ctypes.c_int,
                                                ctypes.c_float, ctypes.c_void_p])
        return AttentionForwardHandle(lib, fn, so, self)


class AttentionForwardHandle(CompiledKernel):
    def __init__(self, lib, fn, so_path, spec: AttentionForward):
        super().__init__(lib, fn, so_path, {"kernel": "attn_fwd", **spec.config})
        self.spec = spec

    def __call__(self, Q, K, V, stream: Optional[int] = None):
        """Q,K,V: [B,H,S,D] contiguous -> O: [B,H,S,D]."""
        import torch
        B, H, S, D = Q.shape
        assert K.shape == Q.shape and V.shape == Q.shape
        assert Q.stride(-1) == 1 and K.stride(-1) == 1 and V.stride(-1) == 1
        O = torch.empty_like(Q)
        scale_log2 = (1.0 / math.sqrt(D)) * math.log2(math.e)
        rc = self._fn(Q.data_ptr(), K.data_ptr(), V.data_ptr(), O.data_ptr(),
                      S, B * H, scale_log2,
                      stream if stream is not None else LocalMarsRuntime.torch_stream())
        torch.cuda.synchronize()
        if rc != 0:
            raise RuntimeError(f"attn launch error rc={rc}")
        return O