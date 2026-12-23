"""mars-hctlass-dsl: a CuTeDSL-flavored DSL that lowers FlashAttention-style
kernels onto Mars HTHPCC via hctlass + SDK cute, compiled by htcc.

Quick start (on a Mars machine):

    from mars_hctlass_dsl import Backend, GemmNT, AttentionForward
    from mars_hctlass_dsl.runtime import LocalMarsRuntime, MarsCompileConfig

    be = Backend.mars(arch="htcore1000")
    rt = LocalMarsRuntime(MarsCompileConfig(
        include_dirs=["/opt/hpcc/include", "/opt/hpcc/include/hcr"]))

    gemm = GemmNT(backend=be, tile_m=64, tile_n=64, tile_k=32, num_warps=4)
    handle = gemm.build(rt)          # codegen -> htcc -> .so
    C = handle(A, B)                 # torch tensors on Mars

    attn = AttentionForward(backend=be, head_dim=64, is_causal=False)
    ah = attn.build(rt)
    O = ah(Q, K, V)

Backend feature gates raise BackendFeatureError for hardware the target lacks
(TMA/wgmma/cluster/mbarrier on Mars) — FA4's SM90 path is rejected at build
time, not miscompiled.
"""
from .backend import (Backend, BackendFeatureError, MarsBackend,
                      NvidiaCuteBackend, get_backend)
from .dsl import DType, KernelSpec, TiledCopySpec, TiledMMASpec, Tensor, \
    can_implement_attention
from .codegen import emit_attention_fwd_cu, emit_gemm_nt_cu
from .runtime import (CompileError, LocalMarsRuntime, MarsCompileConfig,
                      RemoteMarsRuntime, compile_local, load_launcher)
from .kernels import (AttentionForward, AttentionForwardHandle, CompiledKernel,
                      GemmNT, GemmNTHandle)

__version__ = "0.2.0"

__all__ = [
    "Backend", "MarsBackend", "NvidiaCuteBackend", "get_backend",
    "BackendFeatureError", "CompileError",
    "DType", "Tensor", "TiledMMASpec", "TiledCopySpec", "KernelSpec",
    "can_implement_attention",
    "emit_gemm_nt_cu", "emit_attention_fwd_cu",
    "MarsCompileConfig", "LocalMarsRuntime", "RemoteMarsRuntime",
    "compile_local", "load_launcher",
    "GemmNT", "GemmNTHandle", "AttentionForward", "AttentionForwardHandle",
    "CompiledKernel",
]
