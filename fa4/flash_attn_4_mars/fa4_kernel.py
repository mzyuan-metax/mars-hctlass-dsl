"""fa4_kernel — FA4-forward kernel spec, compile cache, and launch handle.

One compiled artifact per (dtype, tile config, feature flags) key; the kernel
handles both dense and varlen inputs at runtime (device cu_seqlens == null
selects the dense path), so dense/varlen share one binary.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
from dataclasses import dataclass
from typing import Optional

from ._bridge import (Backend, BackendFeatureError, DType, LocalMarsRuntime,
                      MarsCompileConfig, load_launcher)
from .fa4_codegen import emit_fa4_fwd_cu, fa4_check_geometry, fa4_smem_bytes

__all__ = ["Fa4Forward", "Fa4ForwardHandle", "default_runtime_config"]

_PREFIX = "fa4_"


def default_runtime_config() -> MarsCompileConfig:
    """Mars HTHPCC compile config for the fa4 kernels (SDK headers)."""
    return MarsCompileConfig(
        include_dirs=["/opt/hpcc/include", "/opt/hpcc/include/hcr"],
        opt="-O2",
    )


@dataclass(frozen=True)
class Fa4FwdKey:
    dtype: str
    tile_m: int
    tile_n: int
    head_dim: int
    num_warps: int
    is_causal: bool
    is_local: bool
    softcap: bool
    lse: bool
    stages: int

    def cache_tag(self) -> str:
        return (f"fa4_{self.dtype}_m{self.tile_m}_n{self.tile_n}_d{self.head_dim}"
                f"_w{self.num_warps}_{'causal' if self.is_causal else 'dense'}"
                f"{'_local' if self.is_local else ''}"
                f"{'_sc' if self.softcap else ''}_{'lse' if self.lse else ''}"
                f"_s{self.stages}")


class Fa4Forward:
    """FA4 forward kernel spec: config + feature gates + build (cached).

    Config space (see fa4_check_geometry / DESIGN.md):
      * ``tile_m == 16 * num_warps`` (TiledMMA M-band layout).
      * ``head_dim``/``tile_n`` multiples of 16; KV/Q chunk divisibility.
      * ``stages`` ∈ {1, 2} chosen so Q + stages*(K + V^T) smem ≤ 64 KB
        (P lives in registers — no P smem buffer).
    """

    def __init__(self, backend: Backend, dtype: str = DType.Float16,
                 head_dim: int = 64, tile_m: int = 64, tile_n: int = 64,
                 num_warps: int = 4, is_causal: bool = False,
                 is_local: bool = False, softcap: bool = False,
                 lse: bool = False, stages: Optional[int] = None):
        self.backend = backend
        self.dtype = dtype.lower()
        self.head_dim = head_dim
        self.tile_m = tile_m
        self.tile_n = tile_n
        self.num_warps = num_warps
        self.is_causal = is_causal
        self.is_local = is_local
        self.softcap = softcap
        self.lse = lse
        # dtype must have an fp32-accumulate MMA atom (fp8/fp32 rejected)
        backend.mma_atom(self.dtype, "float32")
        if stages is None:
            # auto: 2-stage ring when it fits the 64 KB smem budget
            stages = 2 if fa4_smem_bytes(tile_m, tile_n, head_dim, 2) \
                <= backend.max_smem_bytes else 1
        self.stages = stages
        fa4_check_geometry(tile_m, tile_n, head_dim, num_warps, stages,
                           backend.max_smem_bytes)
        self.key = Fa4FwdKey(self.dtype, tile_m, tile_n, head_dim, num_warps,
                             is_causal, is_local, softcap, lse, stages)

    @property
    def smem_bytes(self) -> int:
        return fa4_smem_bytes(self.tile_m, self.tile_n, self.head_dim,
                              self.stages)

    def build(self, runtime: Optional[LocalMarsRuntime] = None,
              cache_dir: Optional[str] = None) -> "Fa4ForwardHandle":
        """Codegen → htcc → .so → launcher handle (in-mem + on-disk cache)."""
        runtime = runtime or LocalMarsRuntime(default_runtime_config())
        cu = emit_fa4_fwd_cu(self.backend, self.dtype, self.tile_m,
                             self.tile_n, self.head_dim, self.num_warps,
                             self.is_causal, self.is_local, self.softcap,
                             self.lse, self.stages, prefix=_PREFIX)
        tag = self.key.cache_tag()
        so_path = _disk_cache_path(cache_dir, tag, cu)
        if so_path is None or not os.path.exists(so_path):
            so_path = runtime.build(cu, tag=tag)
            if cache_dir:
                _write_disk_cache(cache_dir, tag, cu, so_path)
        lib, fn = load_launcher(so_path, _PREFIX + "fwd")
        fn.restype = ctypes.c_int
        # C: 7 ptrs + 6 ints (B,Sq,Sk,Hq,Hkv,total_q) + 12 longs (strides)
        #    + 2 floats (scale_log2, softcap) + 2 ints (win) + ptr (stream)
        fn.argtypes = ([ctypes.c_void_p] * 7 + [ctypes.c_int] * 6 +
                       [ctypes.c_long] * 12 + [ctypes.c_float] * 2 +
                       [ctypes.c_int] * 2 + [ctypes.c_void_p])
        return Fa4ForwardHandle(lib, fn, so_path, self)


class Fa4ForwardHandle:
    """Compiled FA4 fwd kernel; launches on torch tensors / streams."""

    def __init__(self, lib, fn, so_path: str, spec: Fa4Forward):
        self._lib = lib
        self._fn = fn
        self.so_path = so_path
        self.spec = spec

    def launch(self, q, k, v, o, lse, cu_q, cu_k, B, Sq, Sk, Hq, Hkv,
               total_q, q_strides, k_strides, v_strides, o_strides,
               scale_log2, softcap, win_left, win_right, stream=None):
        """Raw launch. Strides are (batch, head, row) element strides per
        tensor; ``lse``/``cu_q``/``cu_k`` may be None (dense / no-LSE)."""
        import torch
        if stream is None:
            stream = torch.cuda.current_stream().cuda_stream
        rc = self._fn(
            q.data_ptr(), k.data_ptr(), v.data_ptr(), o.data_ptr(),
            lse.data_ptr() if lse is not None else None,
            cu_q.data_ptr() if cu_q is not None else None,
            cu_k.data_ptr() if cu_k is not None else None,
            B, Sq, Sk, Hq, Hkv, total_q,
            *q_strides, *k_strides, *v_strides, *o_strides,
            scale_log2, softcap,
            win_left, win_right, stream)
        if rc != 0:
            raise RuntimeError(f"fa4_fwd launch error rc={rc}")
        return rc


# ---- on-disk compile cache (avoids htcc re-runs across processes) ----

def _cache_root(cache_dir: Optional[str]) -> Optional[str]:
    if cache_dir is None:
        cache_dir = os.environ.get("FA4_MARS_CACHE")
    if cache_dir is None:
        return None
    os.makedirs(cache_dir, exist_ok=True)
    return cache_dir


def _disk_cache_path(cache_dir: Optional[str], tag: str, cu_src: str):
    root = _cache_root(cache_dir)
    if root is None:
        return None
    digest = hashlib.sha256(cu_src.encode()).hexdigest()[:16]
    return os.path.join(root, f"{tag}_{digest}.so")


def _write_disk_cache(cache_dir: Optional[str], tag: str, cu_src: str,
                      so_path: str) -> None:
    root = _cache_root(cache_dir)
    if root is None:
        return
    dst = _disk_cache_path(root, tag, cu_src)
    if dst is None or os.path.exists(dst):
        return
    # copy into the cache (runtime.build may have written elsewhere)
    import shutil
    tmp = dst + f".tmp{os.getpid()}"
    shutil.copyfile(so_path, tmp)
    os.replace(tmp, dst)
    # also keep the source next to it for debugging
    with open(dst + ".cu", "w") as f:
        f.write(cu_src)
