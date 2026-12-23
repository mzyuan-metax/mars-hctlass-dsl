"""mars_hctlass_dsl.backend — backend trait layer.

The CuTeDSL-style kernel surface never hardcodes ISA details; it queries a
``Backend`` trait object (the mars-hctlass-dsl equivalent of CK's
``MfmaSelector``/``mfma_type`` pattern and CUTLASS's arch-tag dispatch).

Two backends ship:
  * ``MarsBackend``      — Mars HTHPCC (htcore1000/htcore1500) via hctlass + SDK cute.
  * ``NvidiaCuteBackend``— reference stub documenting what the real CuTeDSL backend
                           offers (SM80 mma.sync / SM90 wgmma+TMA), used to show the
                           feature delta and to keep kernel code backend-agnostic.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

__all__ = [
    "BackendFeatureError",
    "MmaAtomSpec",
    "Backend",
    "MarsBackend",
    "NvidiaCuteBackend",
    "get_backend",
]


class BackendFeatureError(RuntimeError):
    """Raised when a kernel spec requests a feature the backend cannot provide.

    Honest failure beats silent miscompile: e.g. asking the Mars backend for TMA
    or wgmma is a hard error here (FA4's SM90 path simply does not exist on htcore).
    """


@dataclass(frozen=True)
class MmaAtomSpec:
    """One ISA-level matrix instruction (CK ``MfmaInstr``-style catalog entry)."""

    name: str                  # C++ atom type name in SDK cute (or intrinsic wrapper)
    shape: Tuple[int, int, int]  # (M, N, K)
    elem_a: str
    elem_b: str
    elem_acc: str
    warp_size: int             # lanes consuming one atom invocation
    frag_a_vals: int           # values per lane in the A fragment
    frag_b_vals: int
    frag_c_vals: int
    # fragment lane maps (decoded; see DESIGN.md §2.5).  For HPCC 16x16x16:
    #   A: lane t holds A[4*(t//warp_group)+v, t%16]      (4 rows x 1 k-col)
    #   B: lane t holds B[k=t%16, n=4*(t//warp_group)+v]  (B stored [N,K] row-major)
    #   C: lane t holds C[m=t%16, n=4*(t//warp_group)+v]  (fp32)
    c_row_expr: str = "t % 16"
    c_col_expr: str = "4 * (t // 16) + v"
    row_reduce_shuffles: Tuple[int, ...] = ()  # xor offsets for row-stat reduce

    @property
    def is_64_lane(self) -> bool:
        return self.warp_size == 64


class Backend:
    """Abstract backend trait.  Subclasses fill the tables below."""

    name: str = "abstract"
    arch: str = "unknown"

    # --- hardware facts ---
    warp_size: int = 0
    max_smem_bytes: int = 0
    max_threads_per_block: int = 0
    sm_count: int = 0

    # --- hardware feature flags (ISA delta; reported by capabilities()) ---
    has_tma: bool = False
    has_wgmma: bool = False
    has_mbarrier: bool = False
    has_cluster: bool = False
    has_cp_async: bool = False
    has_pdl: bool = False
    has_fp8: bool = False

    # --- DSL codegen acceptance gate ---
    # Features the *current* codegen path can actually emit for this backend.
    # can_implement() accepts exactly these.  Hardware capability flags above
    # document the ISA delta but do not imply DSL support (e.g. the Nvidia
    # reference stub has wgmma in hardware but ships no codegen here).
    codegen_features: Tuple[str, ...] = ()

    # Algorithmic concepts that may be expressible on this hardware but are
    # not implemented in the current codegen.  Planning/documentation only:
    # rejected by can_implement/require with a roadmap reason instead of
    # being silently accepted.
    roadmap_features: Tuple[str, ...] = ()

    # --- pipeline models this backend can express ---
    pipeline_kinds: Tuple[str, ...] = ()

    # --- atom catalogs ---
    mma_atoms: Dict[Tuple[str, str], MmaAtomSpec] = {}

    # gmem->smem and smem->reg copy atoms, per input dtype (C++ type strings)
    copy_atom_gmem: Dict[str, str] = {}
    copy_atom_smem: Dict[str, str] = {}

    supported_dtypes: Tuple[str, ...] = ()

    # ------------------------------------------------------------------
    def require(self, feature: str) -> None:
        """Gate: raise BackendFeatureError if `feature` is unavailable."""
        if not self.can_implement(feature):
            hint = ""
            if self.is_roadmap(feature):
                hint = (" [roadmap: algorithmically expressible on this "
                        "backend, not implemented in the current codegen]")
            raise BackendFeatureError(
                f"backend '{self.name}' ({self.arch}) does not support '{feature}' "
                f"(codegen-supported: {sorted(self.codegen_features)}; "
                f"hardware caps: {self.capabilities()}){hint}"
            )

    def is_roadmap(self, feature: str) -> bool:
        """True if `feature` is planned/algorithmic but not yet codegen'd."""
        return feature in self.roadmap_features

    def capabilities(self) -> Dict[str, bool]:
        return {
            "tma": self.has_tma,
            "wgmma": self.has_wgmma,
            "mbarrier": self.has_mbarrier,
            "cluster": self.has_cluster,
            "cp_async": self.has_cp_async,
            "pdl": self.has_pdl,
            "fp8": self.has_fp8,
        }

    def can_implement(self, feature: str) -> bool:
        """True iff the current DSL codegen can emit `feature` on this backend.

        Hardware flags (capabilities()) document the ISA delta; acceptance
        requires the feature to be in codegen_features.
        """
        return feature in self.codegen_features

    def mma_atom(self, dtype_in: str, dtype_acc: str = "float32") -> MmaAtomSpec:
        key = (dtype_in.lower(), dtype_acc.lower())
        if key not in self.mma_atoms:
            raise BackendFeatureError(
                f"backend '{self.name}': no MMA atom for ({dtype_in}, {dtype_acc})"
            )
        return self.mma_atoms[key]

    def gmem_copy_atom(self, dtype: str) -> str:
        return self.copy_atom_gmem[dtype.lower()]

    def smem_copy_atom(self, dtype: str) -> str:
        return self.copy_atom_smem[dtype.lower()]

    def check_dtype(self, dtype: str) -> None:
        if dtype.lower() not in self.supported_dtypes:
            raise BackendFeatureError(
                f"backend '{self.name}': dtype '{dtype}' not supported "
                f"(supported: {self.supported_dtypes})"
            )


class MarsBackend(Backend):
    """Mars HTHPCC backend: htcore warp (64 lanes) + 16x16x16 wmma + hctlass/cute.

    No wgmma / TMA / cluster / mbarrier / PDL; cp.async is a synchronous stub
    (hctlass: "not support cp_async now"), so the pipeline model is
    smem-multistage + __syncthreads (+ register prefetch), i.e. FA2-class.

    DSL codegen today emits: NT-GEMM (dense) and attention forward
    (dense + causal).  Algorithmic features beyond that (varlen, paged KV,
    dropout, ...) are roadmap items: rejected with a reason, never silently
    accepted.
    """

    name = "mars-hctlass"

    # features the current codegen path emits (acceptance gate)
    codegen_features: Tuple[str, ...] = ("dense", "causal")

    # algorithmic concepts the FA-style algorithm could express on htcore
    # (planning only).  roadmap_features is derived below = ALGORITHMIC_FEATURES
    # minus codegen_features (class-body genexps can't see class names).
    ALGORITHMIC_FEATURES = ("causal", "local", "varlen", "paged_kv", "dropout",
                            "softcap", "pack_gqa", "split_kv")

    def __init__(self, arch: str = "htcore1000"):
        if arch not in ("htcore1000", "htcore1500"):
            raise ValueError(f"unknown Mars arch '{arch}' (htcore1000|htcore1500)")
        self.arch = arch
        self.warp_size = 64
        self.max_smem_bytes = 64 * 1024
        self.max_threads_per_block = 1024
        self.sm_count = 104
        # feature flags: all Hopper-class features absent
        self.has_tma = False
        self.has_wgmma = False
        self.has_mbarrier = False
        self.has_cluster = False
        self.has_cp_async = False   # HPCC_CP_ASYNC_CACHEGLOBAL is a sync stub
        self.has_pdl = False
        self.has_fp8 = arch in ("htcore1600",)  # fp8 MMA needs newer gen; Mars GPU=no
        self.pipeline_kinds = ("smem_multistage_sync", "register_prefetch")
        self.supported_dtypes = ("float16", "bfloat16", "float32")

        # instance-level catalogs (do not mutate class attrs)
        self.copy_atom_gmem = {}
        self.copy_atom_smem = {}
        self.mma_atoms = {}

        hpcc = "HPCC_16x16x16"
        self.mma_atoms = {
            ("float16", "float32"): MmaAtomSpec(
                name=f"{hpcc}_F32F16F16F32", shape=(16, 16, 16),
                elem_a="hctlass::half_t", elem_b="hctlass::half_t", elem_acc="float",
                warp_size=64, frag_a_vals=4, frag_b_vals=4, frag_c_vals=4,
                row_reduce_shuffles=(48, 32, 16)),
            ("bfloat16", "float32"): MmaAtomSpec(
                name=f"{hpcc}_F32BF16BF16F32", shape=(16, 16, 16),
                elem_a="hctlass::bfloat16_t", elem_b="hctlass::bfloat16_t",
                elem_acc="float",
                warp_size=64, frag_a_vals=4, frag_b_vals=4, frag_c_vals=4,
                row_reduce_shuffles=(48, 32, 16)),
        }
        # NOTE: the SDK also exposes K=32 atoms (HPCC_16x16x32_F32F16F16F32 /
        # _F32BF16BF16F32); not wired into codegen (roadmap).
        # 128-bit (8 x fp16) gmem loads; 64-bit (4 x fp16) smem loads — the
        # exact atoms the proven flash-attention-mars kernels use.
        for dt, ct in (("float16", "hctlass::half_t"), ("bfloat16", "hpcc_bfloat16")):
            self.copy_atom_gmem[dt] = f"Copy_Atom<UniversalCopy<uint128_t>, {ct}>"
            self.copy_atom_smem[dt] = f"Copy_Atom<UniversalCopy<uint64_t>, {ct}>"
        self.copy_atom_gmem["float32"] = "Copy_Atom<UniversalCopy<uint128_t>, float>"
        self.copy_atom_smem["float32"] = "Copy_Atom<UniversalCopy<uint64_t>, float>"

# roadmap = algorithmic features not covered by the current codegen
MarsBackend.roadmap_features = tuple(
    f for f in MarsBackend.ALGORITHMIC_FEATURES
    if f not in MarsBackend.codegen_features)


class NvidiaCuteBackend(Backend):
    """Reference stub of the real CuTeDSL backend (NOT used to compile for Mars).

    Documents the feature delta: SM80 gives mma.sync(16x8x16)+cp.async+named
    barriers; SM90 adds wgmma+TMA+mbarrier+clusters.  Kernel code written
    against Backend traits can in principle target both; on Mars only the
    SM80-shaped (FA2-class) subset survives.

    The stub documents the ISA delta via capabilities(); it ships no codegen,
    so can_implement() (the codegen acceptance gate) is empty by design.
    """

    # reference stub: no codegen path here (see docs/API_COVERAGE.md)
    codegen_features: Tuple[str, ...] = ()
    roadmap_features: Tuple[str, ...] = ()

    def __init__(self, arch: str = "sm90"):
        self.arch = arch
        self.warp_size = 32
        self.max_smem_bytes = 227 * 1024 if arch == "sm90" else 160 * 1024
        self.max_threads_per_block = 1024
        self.sm_count = 132 if arch == "sm90" else 108
        self.has_tma = arch == "sm90"
        self.has_wgmma = arch == "sm90"
        self.has_mbarrier = True
        self.has_cluster = arch == "sm90"
        self.has_cp_async = True
        self.has_pdl = arch == "sm90"
        self.has_fp8 = arch == "sm90"
        self.pipeline_kinds = ("cp_async_multistage", "tma_warp_specialized",
                               "umma_warp_specialized")
        self.supported_dtypes = ("float16", "bfloat16", "float8_e4m3", "float8_e5m2")
        self.mma_atoms = {
            ("float16", "float32"): MmaAtomSpec(
                name="SM80_16x8x16_F32F16F16F32_TN", shape=(16, 8, 16),
                elem_a="half_t", elem_b="half_t", elem_acc="float",
                warp_size=32, frag_a_vals=4, frag_b_vals=2, frag_c_vals=4,
                row_reduce_shuffles=(16, 8, 4, 2, 1)),
        }
        self.copy_atom_gmem = {"float16": "Copy_Atom<SM80_CP_ASYNC_CACHEGLOBAL<uint128_t>, half_t>"}
        self.copy_atom_smem = {"float16": "Copy_Atom<DefaultCopy, half_t>"}


_BACKENDS = {
    "mars": lambda arch: MarsBackend(arch),
    "nvidia-cute": lambda arch: NvidiaCuteBackend(arch),
}


# Convenience constructors (CuTeDSL-flavored: Backend.mars(...))
Backend.mars = staticmethod(lambda arch="htcore1000": MarsBackend(arch))
Backend.nvidia_cute = staticmethod(lambda arch="sm90": NvidiaCuteBackend(arch))


def get_backend(name: str = "mars", arch: Optional[str] = None) -> Backend:
    if name not in _BACKENDS:
        raise ValueError(f"unknown backend '{name}' (have: {sorted(_BACKENDS)})")
    return _BACKENDS[name](arch) if arch else _BACKENDS[name](
        "htcore1000" if name == "mars" else "sm90")
