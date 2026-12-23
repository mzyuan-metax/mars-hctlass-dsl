"""mars_hctlass_dsl.dsl — CuTeDSL-flavored kernel surface.

Host-side descriptors + kernel spec base with backend feature gates.
Naming deliberately mirrors nvidia-cutlass-dsl (``cute.Tensor``,
``make_tiled_mma``-style specs, ``can_implement``) so FA4-style kernel code
reads the same; lowering target is C++/htcc instead of MLIR/PTX.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence, Tuple

from .backend import Backend, BackendFeatureError, MmaAtomSpec

__all__ = ["DType", "Tensor", "TiledMMASpec", "TiledCopySpec", "KernelSpec",
           "can_implement_attention"]


class DType:
    Float16 = "float16"
    BFloat16 = "bfloat16"
    Float32 = "float32"


@dataclass
class Tensor:
    """Host-side tensor descriptor (CuTeDSL cute.Tensor analog).

    `ptr` is a device pointer (int) or None (filled at launch from torch).
    Shape/strides are in elements.
    """

    shape: Tuple[int, ...]
    strides: Tuple[int, ...]
    dtype: str = DType.Float16
    ptr: Optional[int] = None
    name: str = "t"

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def is_contiguous_last(self) -> bool:
        return self.strides[-1] == 1


@dataclass
class TiledMMASpec:
    """make_tiled_mma analog: atom + warp tiling + value layout."""

    atom: MmaAtomSpec
    warp_layout: Tuple[int, int, int] = (1, 1, 1)  # atoms along (M, N, K)

    @property
    def tile_mnk(self) -> Tuple[int, int, int]:
        m, n, k = self.atom.shape
        wm, wn, wk = self.warp_layout
        return (m * wm, n * wn, k * wk)

    def cxx(self) -> str:
        """C++ TiledMMA type string (SDK cute)."""
        wm, wn, wk = self.warp_layout
        return (f"TiledMMA<{self.atom.name}, "
                f"Layout<Shape<Int<{wm}>, Int<{wn}>, Int<{wk}>>>, "
                f"Layout<Shape<_1, _1, _1>>>")


@dataclass
class TiledCopySpec:
    """make_tiled_copy analog for gmem<->smem staging."""

    atom_cxx: str                      # e.g. "Copy_Atom<UniversalCopy<uint128_t>, hctlass::half_t>"
    threads_per_row: int               # gmem copy thread layout
    elems_per_thread: int              # val layout width


@dataclass
class KernelSpec:
    """Base class for DSL kernels: holds backend + validated config."""

    backend: Backend
    config: dict = field(default_factory=dict)

    def __post_init__(self):
        self._validated = False

    def validate(self) -> None:
        """Run backend feature gates over the config.  Idempotent."""
        if getattr(self, "_validated", False):
            return
        be = self.backend
        be.check_dtype(self.config.get("dtype", DType.Float16))
        # backend HW-feature gates (raise BackendFeatureError on violation)
        for feat in self.config.get("requested_features", ()):
            be.require(feat)
        # tile sanity vs backend limits
        smem = self.config.get("smem_bytes")
        if smem is not None and smem > be.max_smem_bytes:
            raise BackendFeatureError(
                f"smem usage {smem}B exceeds backend limit {be.max_smem_bytes}B")
        nthr = self.config.get("num_threads")
        if nthr is not None and nthr > be.max_threads_per_block:
            raise BackendFeatureError(
                f"threads {nthr} exceeds backend limit {be.max_threads_per_block}")
        self._validated = True


def _unsupported_reason(backend: Backend, feature: str) -> str:
    """Why `feature` is not implementable (hardware vs roadmap vs unknown)."""
    caps = backend.capabilities()
    if feature in caps and not caps[feature]:
        return (f"{feature}: not available on {backend.name} ({backend.arch}) "
                f"hardware/SDK")
    if backend.is_roadmap(feature):
        return (f"{feature}: algorithmically expressible on {backend.name}, "
                f"not implemented in the current codegen (roadmap)")
    return f"{feature}: not implementable on {backend.name}"


def can_implement_attention(backend: Backend, dtype: str, head_dim: int,
                            tile_m: int, tile_n: int, num_warps: int,
                            is_causal: bool = False, varlen: bool = False,
                            paged_kv: bool = False,
                            requested_features: Sequence[str] = ()) -> Tuple[bool, str]:
    """FA4-style can_implement gate, evaluated against backend traits.

    Returns ``(ok, reason)``.  Acceptance reflects what the DSL can actually
    build today: hardware capability flags document the ISA delta, but a
    feature is only accepted when the backend's current codegen emits it
    (``Backend.codegen_features``).  Algorithmic roadmap features (varlen,
    paged KV, dropout, ...) are rejected with the roadmap reason instead of
    being silently accepted.
    """
    if dtype.lower() not in backend.supported_dtypes:
        return False, (f"dtype {dtype} unsupported by {backend.name} "
                       f"(supported: {backend.supported_dtypes})")
    # input dtype must have an fp32-accumulate MMA atom (storage dtype alone
    # is not enough: e.g. fp32/fp8 have no MMA atom on Mars GPUs)
    try:
        backend.mma_atom(dtype, "float32")
    except BackendFeatureError:
        return False, (f"dtype {dtype}: no fp32-accumulate MMA atom on "
                       f"{backend.name} (MMA inputs: fp16/bf16)")
    if head_dim % 16 != 0:
        return False, (f"head_dim {head_dim} must be a multiple of 16 "
                       f"(MMA K granularity)")
    if tile_m % 16 != 0 or tile_n % 16 != 0:
        return False, "tile sizes must be multiples of 16 (MMA M/N granularity)"
    if num_warps * backend.warp_size > backend.max_threads_per_block:
        return False, (f"{num_warps} warps x {backend.warp_size} lanes exceeds "
                       f"{backend.max_threads_per_block} threads/block")
    if tile_m != 16 * num_warps:
        return False, (f"tile_m must equal 16*num_warps (TiledMMA M-atom "
                       f"layout; got tile_m={tile_m}, num_warps={num_warps})")
    # smem budget: Q + K + V(+P) tiles, fp16
    smem_est = 2 * (tile_m * head_dim + 2 * tile_n * head_dim + tile_m * tile_n)
    if smem_est > backend.max_smem_bytes:
        return False, f"smem estimate {smem_est}B > {backend.max_smem_bytes}B"
    if is_causal and not backend.can_implement("causal"):
        return False, _unsupported_reason(backend, "causal")
    if varlen and not backend.can_implement("varlen"):
        return False, _unsupported_reason(backend, "varlen")
    if paged_kv and not backend.can_implement("paged_kv"):
        return False, _unsupported_reason(backend, "paged_kv")
    for feat in requested_features:
        if not backend.can_implement(feat):
            return False, _unsupported_reason(backend, feat)
    return True, "ok"
