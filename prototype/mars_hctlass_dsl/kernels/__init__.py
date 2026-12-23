"""mars_hctlass_dsl.kernels — DSL kernel specs (CuTeDSL-flavored surface).

Each kernel: declarative config -> backend feature gates -> codegen ->
compile -> callable on torch tensors.  This mirrors how FA4's
FlashAttentionForwardSm80 is parameterized (dtype, tile sizes, stages,
num_threads) but lowers to C++/htcc instead of MLIR/PTX.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Tuple

from ..backend import Backend, BackendFeatureError, get_backend
from ..codegen import emit_attention_fwd_cu, emit_gemm_nt_cu
from ..dsl import DType, KernelSpec, TiledMMASpec, can_implement_attention
from ..runtime import LocalMarsRuntime, load_launcher

__all__ = ["GemmNT", "GemmNTHandle", "AttentionForward",
           "AttentionForwardHandle", "CompiledKernel"]

# element size / 128-bit-load width per input dtype (bytes; elems per load)
_DTYPE_BYTES = {"float16": 2, "bfloat16": 2, "float32": 4}
_DTYPE_ELEMS_PER_128BIT = {"float16": 8, "bfloat16": 8, "float32": 4}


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

    Config space of the current codegen (see docs/API_COVERAGE.md):
    ``tile_m == tile_n == 16*num_warps`` and ``tile_k == 32`` for 16-bit
    dtypes (TiledMMA M-band layout + gmem tiled-copy exact-tiling invariant);
    anything else raises BackendFeatureError instead of miscompiling.
    """

    tile_m: int = 64
    tile_n: int = 64
    tile_k: int = 32
    num_warps: int = 4
    dtype: str = DType.Float16

    def __post_init__(self):
        super().__post_init__()
        # dtype must have an fp32-accumulate MMA atom on this backend
        # (raises BackendFeatureError otherwise, e.g. fp8 / fp32 inputs)
        self.backend.mma_atom(self.dtype, "float32")
        eb = _DTYPE_BYTES.get(self.dtype.lower(), 2)
        self.config = {
            "dtype": self.dtype,
            "num_threads": self.num_warps * self.backend.warp_size,
            "smem_bytes": (self.tile_m + self.tile_n) * self.tile_k * eb,
        }
        self.validate()
        # tile gates for the current codegen (TiledMMA M-band layout +
        # gmem tiled-copy exact tiling; see docs/API_COVERAGE.md §gates)
        if self.tile_k % 16 != 0:
            raise BackendFeatureError("tile_k must be multiple of 16")
        if self.tile_m != 16 * self.num_warps:
            raise BackendFeatureError(
                f"tile_m must equal 16*num_warps (TiledMMA M-atom layout; "
                f"got tile_m={self.tile_m}, num_warps={self.num_warps})")
        elems_per_load = _DTYPE_ELEMS_PER_128BIT.get(self.dtype.lower(), 8)
        rows = (self.num_warps * self.backend.warp_size * elems_per_load) // self.tile_k
        if rows != self.tile_m or rows != self.tile_n:
            raise BackendFeatureError(
                f"tile geometry not expressible by the current gmem tiled "
                f"copy: row coverage {rows} != tile_m={self.tile_m} / "
                f"tile_n={self.tile_n} (need tile_m == tile_n == "
                f"num_warps*warp_size*{elems_per_load}/tile_k; rectangular "
                f"tiles / other K steps are roadmap)")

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

    Config space of the current codegen: ``tile_m == 16*num_warps`` (one
    16-row M-band per warp), ``tile_n``/``head_dim`` any multiple of 16 that
    fits the smem budget; ``requested_features`` lets callers probe extra
    backend features (each unavailable one raises BackendFeatureError).
    """

    head_dim: int = 64
    tile_m: int = 64
    tile_n: int = 64
    num_warps: int = 4
    dtype: str = DType.Float16
    is_causal: bool = False
    requested_features: Tuple[str, ...] = ()

    def __post_init__(self):
        super().__post_init__()
        ok, why = can_implement_attention(
            self.backend, self.dtype, self.head_dim,
            self.tile_m, self.tile_n, self.num_warps, self.is_causal,
            requested_features=self.requested_features)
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
