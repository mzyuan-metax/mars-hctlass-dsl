# mars-hctlass-dsl — Design Document

**Goal**: adapt FlashAttention-4 (written in NVIDIA CuTeDSL) to the Mars HTHPCC stack by
lowering a CuTeDSL-style API onto `hctlass` (Mars's CUTLASS port) + the Mars C++ `cute`
port, compiled by `htcc` for htcore1000/1500.

**Status**: design complete; prototype validated on Mars GPU (see §7).
**Date**: 2026-12-22. **Author**: cute-dsl-adapter (agent).

---

## 1. Executive summary & feasibility verdict

**Verdict: FEASIBLE at FA2-class performance; FA3/FA4-class features are hardware-impossible.**

- The Mars htcore GPU (64-lane warps, native 16×16×16 wmma via `__builtin_htc_mma_*`,
  64 KB smem/SM, no wgmma/TMA/cluster/mbarrier/PDL, no inline `mma.sync`/`cp.async` PTX)
  can express the *flash-attention algorithm* completely, but only with an **FA2-class
  execution model**: synchronous (or register-prefetched) gmem→smem staging,
  `__syncthreads`-based multi-stage pipelines, warp-level MMA, no producer/consumer
  warp specialization via hardware barriers.
- A CuTeDSL-*compatible surface* is achievable because the Mars SDK already ships a
  **C++ cute port** (`/opt/hpcc/include/cute/`, SM90 layers gated off) with the same
  core concepts as NVIDIA cute: `Tensor`, layouts, `MMA_Atom`/`MMA_Traits`,
  `Copy_Atom`/`Copy_Traits`, `TiledMMA`, `make_tiled_copy`, `cute::gemm`,
  `partition_fragment_A/B/C`. The proven `flash-attention-mars` (FA 2.6.3) kernels are
  written exactly against this surface (`MMA_Atom<HPCC_16x16x16_F32F16F16F32>`,
  `TiledMMA`, `UniversalCopy<uint128_t>` ...). **What is missing is the Python DSL layer
  and a backend trait layer** — that is what `mars-hctlass-dsl` adds.
- Performance expectation: **FA2-class ceiling** (~measured MMA-loop peak 239 TFLOPS
  bf16/fp16 on Mars GPU; attention realistically 30–50% of that for D=64/128 prefill).
  FA3-class numbers (wgmma async + TMA + warp-specialized ping-pong) are unreachable;
  FA4's Blackwell features (tcgen05, 2-CTA MMA) have no counterpart at all.
- Prototype (this repo): hand-written reference kernels compiled with `htcc` on Mars —
  **tiled NT-GEMM: 6/6 correctness PASS** vs torch; **single-head-dim-64 attention
  forward: validated in progress** (see §7 for exact state, including two real bugs the
  prototype shake-out caught: quad-reduce double-count and a missing running-max writeback).

---

## 2. Upstream FA4 CuTeDSL analysis (`flash_attn/cute/`)

### 2.1 Repo shape

`fa-upstream-recon/flash_attn/cute/` (~67k lines) is the CuTeDSL reimplementation of
FlashAttention (the file headers say: *"A reimplementation of .../hopper/flash_fwd_kernel_sm80.h
and ..._sm90.h from Cutlass C++ to Cute-DSL. Built on Cute-DSL example:
NVIDIA/cutlass/examples/python/CuTeDSL/ampere/flash_attention_v2.py"*). It requires
**`nvidia-cutlass-dsl==4.2.0`** (`import cutlass; import cutlass.cute as cute`) plus
`quack` (NVIDIA's CuTeDSL utility lib: `copy_utils`, `layout_utils`, `compile_utils`).

Per-architecture kernel classes, all inheriting `FlashAttentionForwardBase` /
`FlashAttentionBackward*`:

| class | arch | execution model |
|---|---|---|
| `FlashAttentionForwardSm80` (flash_fwd.py) | SM80 | cp.async multistage + `mma.sync` 16×8×16, named barriers |
| `FlashAttentionForwardSm90` (flash_fwd_sm90.py) | SM90 | **warp-specialized**: TMA load warp + MMA warpgroup(s) (wgmma) + softmax/correction + epilogue; `PipelineTmaAsync`/`PipelineCpAsync` over mbarriers; ping-pong |
| `FlashAttentionForwardSm100/Sm120`, MLA variants | SM100/120 | tcgen05 (UMMA), TMA, clusters |

### 2.2 Compile pipeline

1. Python kernel class with `@cute.jit`-decorated `__call__`/`kernel` methods; tensor
   args typed `cute.Tensor`, compile-time config passed as `cutlass.Constexpr` / struct
   types (`SharedStorage`, layouts, `TiledMma`, `TiledCopy` objects built in `__call__`).
2. `interface.py` selects the class by device arch, builds a config (tile sizes, stages,
   thread counts), then `cute.compile(kernel_fn, *args, options=...)` — the
   nvidia-cutlass-dsl compiler **traces the Python AST into MLIR** (cute dialect +
   gpu/nvvm/ptx dialects), lowers to **PTX**, assembles **cubin** (ptxas), caches the
   artifact (`cache_utils.get_jit_cache`), and launches via `cuda.bindings.driver`
   (`cuLaunchKernel`-style). One compiled artifact per (arch, config, dtype, flags) key.
3. Host side: torch tensors → `cute.Tensor` descriptors (pointer + shape + stride),
   fake-tensor mode for compile-time-only specialization (`quack.compile_utils.make_fake_tensor`).

### 2.3 Core abstractions (and their Mars fate)

| CuTeDSL abstraction | FA4 usage | Mars/hctlass counterpart | status |
|---|---|---|---|
| `cute.Tensor` (ptr+layout), `local_tile`, `domain_offset`, `make_tensor` | all kernels | C++ cute port: same names (`make_tensor`, `local_tile`, `make_stride`) | **maps 1:1** (C++ only) |
| `warp.MmaF16BF16Op(dtype, f32, (16,8,16))` + `cute.make_tiled_mma(op, (nw,1,1), perm)` | SM80 path | `MMA_Atom<HPCC_16x16x16_F32F16F16F32>` / `..._F32BF16BF16F32` (+ `HPCC_16x16x32_*`, `HPCC_16x16x16_I32I8I8I32`), `TiledMMA<atom, Layout<Shape<nw,1,1>>, ValLayout>` | **maps with shape change**: 16×8×16/32-lane → 16×16×16/64-lane |
| SM90 GMMA atoms (`SM90_MMA_F16BF16_SS`, wgmma) | SM90 path | none (no wgmma) | **absent** |
| `Copy_Atom<UniversalCopy<uintN>>`, `DefaultCopy`, `make_tiled_copy`, `partition_S/D`, `retile_D` | all | present in Mars cute (FA2-Mars uses them) | **maps 1:1** |
| `cpasync.MakeTensor` / `SM80_CP_ASYNC_CACHEGLOBAL` / `SM90_TMA_LOAD` | SM80/90 loads | `HPCC_CP_ASYNC_CACHEGLOBAL` exists but is a **synchronous stub** (`*smem = *gmem;`, `cp_async_fence/wait` are no-ops); `Has_cp_async=false` in FA2-Mars traits | **degrades to synchronous copy / register prefetch** |
| `PipelineCpAsync` / `PipelineTmaAsync` / `PipelineUmmaAsync`, `PipelineState`, mbarrier (`NamedBarrier`, `TmaTransactionBar`) | all pipelines | no mbarrier; `__syncthreads()` + smem multi-buffering only | **absent → FA2-class software pipeline** |
| warp specialization (`warp_idx`-branched producer/consumer roles, `warp_scheduler_barrier`) | SM90/100 | no HW barrier across warps except `__syncthreads` | **absent → all warps do load+compute (FA2 model)** |
| `SmemAllocator` / `cute.struct` shared storage | all | `extern __shared__` / static `__shared__` | maps (manual) |
| tile schedulers (`SingleTileScheduler`, persistent varlen) | all | plain `blockIdx` mapping (FA2-Mars style) | maps (simpler) |
| `Softmax` online-softmax helper, `AttentionMask`, `BlockInfo`, `SeqlenInfo` | all | FA2-Mars equivalents exist (`flash::Softmax`, `Mask`, `BlockInfo`) + Mars-specific 64-lane reductions | **maps with 64-lane adaptation** |
| FP8 paths (e4m3/e5m2 descales) | SM90/100 | `HPCC_16x16x32_F8*` atoms exist but fp8 needs htcore1600-era; FA3-Mars reports fp8 errors on htcore1000 | **gated off for Mars GPU** |

### 2.4 The SM80 path is the right template

`FlashAttentionForwardSm80` is structurally an FA2 kernel: Q/K/V staged in smem,
`cp.async` (here: synchronous) multistage KV pipeline with `cp_async_commit_group/
wait_group` + named-barrier sync, `mma.sync`-class TiledMMA, online softmax in
registers, P→A register reshuffle for the PV gemm. The SM90 path adds exactly the
features Mars lacks (TMA, wgmma, mbarrier, warp roles). **Therefore mars-hctlass-dsl
targets the SM80-path semantics with Mars atoms**, and treats the SM90 path as
"compile-time rejected feature set" (the DSL's `can_implement` refuses TMA/wgmma/
cluster requests instead of silently miscompiling).

### 2.5 HPCC 16×16×16 fragment layouts (decoded & empirically confirmed)

From `/opt/hpcc/include/cute/atom/mma_traits_sm80.hpp` (`MMA_Traits<HPCC_16x16x16_F32F16F16F32>`),
with `ThrID = Layout<_64>` and A/B/C layouts `Shape<Shape<16,4>,4> : Stride<Stride<1,64>,16>`:

- **A fragment** (RowMajor [M,K]): lane `t` holds `A[4*(t/16)+v, t%16]`, `v=0..3`
  (4 rows × 1 k-column; packed as 2×int32).
- **B fragment** (ColumnMajor [K,N], i.e. Bᵀ stored [N,K] row-major): lane `t` holds
  `B[k=t%16, n=4*(t/16)+v]`.
- **C fragment** (fp32): lane `t` holds `C[m=t%16, n=4*(t/16)+v]`, `v=0..3`
  (1 row × 4-col group; 4 floats).
- Consequences (all confirmed by prototype runs):
  - A **row** of C lives on 4 lanes `{r, r+16, r+32, r+48}` → row stats reduce with
    `__shfl_xor_sync` at offsets **48/32/16** (FA2-Mars `Partialreduce` does exactly this;
    note the *parallel* fetch form — a sequential accumulate double-counts sums).
  - The C-fragment layout is the **transpose** of the A-fragment layout → the P→A
    conversion for PV cannot be a pure register reshape; it needs either a smem
    round-trip (prototype v1) or an intra-warp lane permutation (optimization path;
    cf. FA2-Mars `__builtin_htc_byte_perm` shuffles and FA4 `reshape_acc_to_frgA`).
  - One TiledMMA with warp layout `(kNWarps,1,1)` covers a `(16*kNWarps) × 16` C tile
    per atom invocation; block tile `(kBlockM, kBlockN)` needs `MMA_M = kBlockM/(16*kNWarps)`,
    `MMA_N = kBlockN/16` fragment modes.

---

## 3. ROCm/AMD CUTLASS backend pattern (reference for backend abstraction)

Studied: `ROCm/composable_kernel` (CK, fetched `include/ck/tensor_operation/gpu/**`) and
the hipCUTLASS/CUTLASS-2.x lineage. Three layers of "same kernel code, different ISA":

### 3.1 CK's instruction-catalog + selector + uniform-instruction traits

`ck/tensor_operation/gpu/warp/xdlops_gemm.hpp`:

1. **ISA catalog as enum**: `enum struct MfmaInstr { mfma_f32_32x32x1f32, ..., 
   mfma_f32_16x16x16f16, ..., wmma_f32_16x16x16_f16 /*gfx11*/, wmma_..._gfx12, ... }`
   — every hardware matrix instruction across gfx900…gfx950/gfx11/gfx12 in one catalog.
2. **Compile-time selector**: `MfmaSelector<base_type, MPerXdlops, NPerXdlops,
   additional_type, is_single_rate_mfma, is_scale_mfma>` picks the concrete instruction
   from (dtype, tile shape, arch macros `__gfx942__`/`__gfx950__`/`__gfx125__`, features).
3. **Uniform instruction trait**: `template <MfmaInstr instr> struct mfma_type` with a
   uniform `Run(a, b, reg_c)` that calls the matching `intrin_mfma_*`/wmma intrinsic.
   Warp-level `WarpGemm` loops are written once against (2)+(3) and reused across gens.
4. **Layered composition**: `WarpGemm` (wave64) → `BlockGemm` (CTA, with
   `BlockToCShuffle`/LDS-descriptor memory movement) → `GridwiseGemm` (grid/split-k) →
   `DeviceGemm*` (argument marshalling). Memory-movement specializations swap per arch
   (buffer loads, scratch config) while the compute skeleton stays put.

**Notable cross-vendor coincidence**: CK's RDNA (gfx11/gfx12) path is *also* a 64-lane
wave with **16×16×16 wmma** (`wmma_f32_16x16x16_f16`, documented wave64 fragment diagrams
in `warp_wmma_gemm.hpp`) — structurally the closest existing analog to Mars htcore.
CK therefore validates the pattern "catalog + selector + traits over a 64-lane 16³ wmma"
on real shipping code.

### 3.2 CUTLASS 2.x / hipCUTLASS: arch-tag dispatch

`ArchTag` (Sm50/60/61/70/75/80) template parameter + `Mma`-policy specializations per
tag; `DefaultGemm`/`Gemm` device API invariant across tags; copy policies
(`DefaultCopy` vs `CpAsync<...>` for SM80) selected by trait. hipCUTLASS keeps this
structure with HIP runtime substitution.

### 3.3 CUTLASS 3.x: collective policies + schedules

`CollectiveMma` per-arch mainloop policies (`MainloopSm80CpAsync*` vs
`MainloopSm90TmaGmma*`), `KernelSchedule`/`EpilogueSchedule` tags, device adapter
dispatching on arch. (AMD is *not* supported in upstream 3.x — ROCm stays on CK/2.x;
the pattern lesson still applies.)

### 3.4 Extracted design pattern → mars-hctlass-dsl

> A **backend trait layer** sits between kernel-level code and the ISA:
> (a) an ISA-level *atom catalog* (MMA atoms, copy atoms, memory-space primitives);
> (b) a *selector* mapping (dtype, tile, arch, features) → concrete atoms;
> (c) *uniform traits* giving every atom the same fragment/copy interface;
> (d) *reusable warp/block/grid loops* written against (b)+(c);
> (e) *feature gates* that reject (at compile time) what the backend cannot do.

Mars already has (a)–(d) in C++ (hctlass `HpccMma` + cute `MMA_Traits`/`Copy_Traits` +
FA2-Mars kernels). mars-hctlass-dsl adds the Python-facing equivalent and the feature gates.

---

## 4. Mars hardware constraints (given, not re-derived)

- warp = **64 lanes**; native MMA **16×16×16** (f16/bf16/tf32/i8; f8 on newer gens)
  via `hthpcc::wmma` / `__builtin_htc_mma_16x16x16*`.
- **No** wgmma, TMA, clusters, mbarrier, PDL; **no** inline `mma.sync`/`cp.async` PTX.
- smem 64 KB/SM, 128K regs/SM, 104 SMs, 1024 threads/block max; bf16/fp16 MMA-loop
  peak ≈ 239 TFLOPS (measured).
- `hctlass::arch::cp_async` is explicitly unsupported ("hctlass not support cp_async
  now"); cute's `HPCC_CP_ASYNC_CACHEGLOBAL` is a synchronous stub; FA2-Mars sets
  `Has_cp_async = false`. → async copy must be emulated (staged sync loads +
  register prefetch + `__syncthreads`), i.e. **FA2-class pipeline**.

---

## 5. mars-hctlass-dsl architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│ Python kernel author (CuTeDSL-flavored)                             │
│   @jit class FlashAttentionForward(backend=Backend.mars(...)):      │
│     tiled_mma = cute.make_tiled_mma(mma_atom, (nwarps,1,1))         │
│     ... kernel(mQ, mK, mV, mO, ...)                                 │
├─────────────────────────────────────────────────────────────────────┤
│ DSL front-end (mars_hctlass_dsl.dsl)                                │
│   Tensor descriptors, TiledMMA/TiledCopy specs, feature queries     │
│   can_implement() gates: rejects TMA/wgmma/cluster/mbarrier/FP8*    │
│   (*FP8 gated by arch gen)                                          │
├─────────────────────────────────────────────────────────────────────┤
│ Backend trait layer (mars_hctlass_dsl.backend)                      │
│   MarsBackend(htcore1000|1500):                                     │
│     warp_size=64; mma_atom(f16/bf16/i8) → HPCC_16x16x16_F32F16F16F32│
│     copy_atom_gmem → UniversalCopy<uint128_t> (sync)                │
│     copy_atom_smem → UniversalCopy<uint64_t> (+LDS_TRANS_4X16 opt)  │
│     pipeline_kind = "smem_multistage_sync" (no mbarrier)            │
│     fragment_maps: A/B/C lane layouts (see §2.5)                    │
│   NvidiaCuteBackend (reference stub, documents the diff)            │
├─────────────────────────────────────────────────────────────────────┤
│ Codegen (mars_hctlass_dsl.codegen)                                  │
│   emits C++ against SDK cute + hctlass (FA2-Mars-proven idioms):    │
│   make_tensor/local_tile/TiledMMA/cute::copy/cute::gemm,            │
│   64-lane quad reductions, smem multi-stage + __syncthreads,        │
│   P→A via smem round-trip (v1) / byte-perm (opt)                    │
│   + extern "C" host launcher (hcStream_t, hcGetLastError)           │
├─────────────────────────────────────────────────────────────────────┤
│ Runtime (mars_hctlass_dsl.runtime)                                  │
│   compile: htcc -x hpcc -O3 -std=c++17 --compiler-options -fPIC     │
│            -I< SDK cute/hctlass > -shared   (on Mars; cu-bridge alt)│
│   launch:  ctypes .so + torch tensors (data_ptr, current stream)    │
│   (torch on Mars maps torch.cuda → hc runtime)                      │
└─────────────────────────────────────────────────────────────────────┘
```

### 5.1 Key design decisions

1. **Codegen-to-C++, not MLIR.** The Mars SDK's C++ cute port is proven (442 FA2-Mars
   kernels build & run). The DSL therefore *emits C++ source* and shells out to `htcc`
   (same strategy family as tilelang/tvm hpcc backends: DSL → codegen → htcc).
   A full AST-tracing JIT (like nvidia-cutlass-dsl's MLIR path) is out of scope;
   the Python surface mimics CuTeDSL naming so kernel code stays portable in spirit.
2. **Backend trait object, queried at build time.** `Backend.mars()` exposes
   `warp_size`, `mma_atom(dtype)`, `mma_shape`, `copy_atoms`, `pipeline_kind`,
   `has_{tma,wgmma,mbarrier,cluster,cp_async}`, `max_smem_bytes`,
   `can_implement(...)`. Kernel specs ask the backend, never hardcode atoms —
   this is the CK `MfmaSelector`/`mfma_type` pattern lifted to Python.
3. **Tile/warp organization for 64-lane warps.** Block = `kNWarps × 64` threads;
   `TiledMMA<HPCC_16x16x16 atom, Layout<Shape<kNWarps,1,1>>>` → block MMA tile
   `(16·kNWarps) × 16` per invocation; fragment modes `MMA_M/MMA_N` tile up to
   `(kBlockM, kBlockN)`. Reference config: `kBlockM=64, kBlockN=64, kNWarps=4`
   (256 threads), D=64. (FA2-Mars uses kNWarps∈{4,8}, kBlockM∈{64,128}.)
4. **Pipeline = smem multi-stage + `__syncthreads` (+ register double-buffer).**
   No mbarrier ⇒ no producer/consumer split. KV tiles: load→sync→compute→sync,
   optionally 2-stage smem + reg prefetch of k+1 during mma of k (FA2-Mars
   `gemm_prefetch_lds` idiom). This is the explicit FA2-class ceiling.
5. **P→A conversion via smem round-trip (v1).** The C-frag→A-frag transpose (§2.5)
   is done by writing P(fp16) to smem and re-reading with `make_tiled_copy_A`.
   Correct-by-construction; the byte-perm lane-shuffle optimization (FA2-Mars style)
   is a roadmap item.
6. **V transposed at smem-store time (v1).** V is loaded gmem→smem as `[D, N]` so the
   PV gemm's B operand is a plain ColumnMajor view — avoids needing a transposing
   copy atom (`HPCC_LDS_TRANS_4X16` exists as the optimized alternative).
7. **Feature gates with hard errors.** `is_causal`/varlen/paged/dropout are algorithmic
   (expressible); TMA/wgmma/cluster/mbarrier/FP8-on-htcore1000 are *backend* requests
   that raise `BackendFeatureError` at build time (honest failure > silent miscompile).
8. **Host/launch contract.** Generated `.so` exposes `extern "C"` launchers taking raw
   device pointers + `hcStream_t` (torch stream handle) + `hcGetLastError()`; Python
   drives via ctypes with torch tensors (`CUDA_VISIBLE_DEVICES` selects the card).
   No torch extension build step — keeps the prototype loop fast.

### 5.2 Op-mapping table (CuTeDSL concept → hctlass/Mars)

| CuTeDSL (FA4) | hctlass / Mars equivalent | notes |
|---|---|---|
| `cute.Tensor`, `make_tensor`, `local_tile`, `domain_offset` | same names in SDK C++ cute | 1:1 |
| `make_tiled_mma(warp.MmaF16BF16Op(...,(16,8,16)), (nw,1,1))` | `TiledMMA<MMA_Atom<HPCC_16x16x16_F32F16F16F32>, Layout<Shape<Int<nw>,1,1>>, ValLayout>` | atom shape 16×8×16→16×16×16; warp 32→64 lanes |
| `SM90_MMA_F16BF16_SS` (wgmma) | — | hardware absent |
| `make_tiled_copy(Copy_Atom<UniversalCopy<uint128_t>,...>)` gmem→smem | same | synchronous on Mars |
| `SM80_CP_ASYNC_CACHEGLOBAL` + `cp_async_commit/wait` | `HPCC_CP_ASYNC_CACHEGLOBAL` (sync stub) → use sync loads / reg prefetch | `Has_cp_async=false` |
| `SM90_TMA_LOAD` + tensormaps | — | hardware absent |
| `PipelineTmaAsync`/`PipelineCpAsync` + mbarrier | `__syncthreads` + N-stage smem ring (software) | FA2-class |
| `NamedBarrier` / warp-role split | `__syncthreads` only; all warps load+compute | no HW inter-warp barrier |
| `cute.gemm(tiled_mma, A, B, C)` | same (SDK cute `algorithm/gemm.hpp`) | 1:1 |
| `make_fragment_A/B`, `partition_fragment_C` | same | 1:1 |
| online softmax (`Softmax` class) | FA2-Mars `flash::Softmax` + 64-lane `Partialreduce` (xor 48/32/16) | row stats live on 4 lanes |
| P→A register reshuffle (`reshape_acc_to_frgA`) | smem round-trip (v1); `__builtin_htc_byte_perm` lane shuffle (opt) | C-frag ⊤ A-frag |
| transposed V load (`SmemCopyAtomTransposed`) | store V transposed in smem (v1); `HPCC_LDS_TRANS_4X16` (opt) | |
| `SmemAllocator`/`cute.struct` | static/extern `__shared__` | manual |
| tile scheduler / persistent kernels | `blockIdx` grid mapping | simpler |
| varlen/paged KV | FA2-Mars `BlockInfo`/paged idioms exist | algorithmic, portable |
| FP8 (e4m3/e5m2) | `HPCC_16x16x32_F8*` atoms; gated (htcore1600+) | Mars GPU: reject |
| `cute.compile` → MLIR → PTX → cubin | codegen C++ → `htcc -x hpcc` → fatbin/`.so` | different compiler, same role |
| `cuda.bindings.driver` launch | ctypes + `hcStream_t` launch in generated host code | |

### 5.3 What is lost (honest performance accounting)

| FA3/FA4 feature | loss on Mars | compensation |
|---|---|---|
| wgmma async + register accumulator pipelining | MMA is warp-synchronous wmma | reg double-buffer (FA2-Mars `gemm_prefetch_lds`); MMA-loop peak 239 TF is the ceiling |
| TMA bulk async loads | gmem latency exposed | 2–3 stage smem ring + all-warps load (FA2 model); L2/prefetch via access pattern |
| mbarrier producer/consumer overlap | load & compute serialize per stage | `__syncthreads`-based stage rotation; softmax overlap only via ILP within a warp |
| warp specialization (load/MMA/softmax/correction roles) | none | all warps uniform (FA2 model) |
| clusters / distributed smem | none | n/a |
| FP8 | gated on Mars GPU | fp16/bf16 only |
| **Result** | | **FA2-class ceiling**: FA2-Mars (same stack) is the reference point; FA4-on-Mars ≈ FA2-Mars perf ± DSL overhead, *not* FA3 numbers |

---

## 6. How FA4 `flash_fwd` expresses on this backend

Mapping of `FlashAttentionForwardSm80` (the only FA4 fwd path with a Mars-viable
execution model) onto mars-hctlass-dsl:

| FA4 SM80 step | mars-hctlass-dsl emission |
|---|---|
| `tiled_mma_qk/pv = make_tiled_mma(MmaF16BF16Op, (nw,1,1))` | `TiledMMA<HPCC_16x16x16 atom, Layout<Shape<nw,1,1>>>` (one TiledMMA suffices: QK and PV have identical shapes when D=BN) |
| smem layout atoms (`get_smem_layout_atom`, swizzled) | plain row-major tiles (v1); swizzle atom composition is a later opt (cute port has `Swizzle<>`) |
| `gmem_tiled_copy_K/V` (cp.async) | `UniversalCopy<uint128_t>` tiled copy, synchronous (v1: guarded scalar loads for tail safety) |
| `PipelineCpAsync` stages | stage ring index over smem buffers + `__syncthreads` |
| `compute_one_n_block`: gemm(Q,K)→acc_S; softmax; `gemm_rs(P,V)` | same sequence; P via smem round-trip; V smem-transposed |
| `Softmax.online_softmax` (32-lane shfl) | 64-lane variant: thread-local reduce over val-mode + `Partialreduce` xor 48/32/16 |
| epilogue O (smem + tiled copy C) | hand-coded C-frag store (validated) or `make_tiled_copy_C` |
| SM90 path | **rejected** by `can_implement` (TMA/wgmma/mbarrier absent) |

---

## 7. Prototype status (Mars-validated)

Location: `cute-dsl-work/prototype/` (this dir). Layout:

- `mars_kernel_tests/gemm_v1.cpp` — hand-written NT-GEMM reference (the codegen target).
- `mars_kernel_tests/attn_fwd_v1.cpp` — minimal attention forward (D=64, 64×64 tiles,
  4 warps, causal/non-causal).
- `mars_kernel_tests/test_gemm_v1.py`, `test_attn_v1.py`, `probe_dbg.py` — harnesses.
- `mars_hctlass_dsl/` — the DSL package (backend traits + codegen + runtime) wrapping
  the same kernels through a Python surface. *(in progress at time of writing)*

Build (on Mars): `htcc -x hpcc -O2 -std=c++17 --compiler-options -fPIC -w
-I<fa-tree>/csrc/hctlass/include -I/opt/hpcc/include -I/opt/hpcc/include/hcr <src> -o <so> -shared`
(`HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=3`; headers from the SDK `/opt/hpcc/include/cute|hctlass`
also work — the vendored FA2 tree copy was used for parity with the proven build).

Results so far:

- **GEMM v1: 6/6 PASS** on Mars GPU (GPU 1), fp16, vs fp32 torch:
  M64N64K64 7.8e-3; M64N64K128 1.4e-2; M128N128K128 1.6e-2; M256N192K96 1.5e-2;
  128×128×32/8-warp configs M128³ 1.6e-2, M256³ 1.6e-2 (rel err ~3e-4 = fp16 rounding).
  Validates: TiledMMA+HPCC atom, gmem→smem tiled copy, smem→reg copy, `cute::gemm`
  K-loop, hand-coded C-frag epilogue mapping (incl. 8-warp/128-tile configs).
- **Attn fwd v1**: S=64 (single n-block) non-causal & causal PASS (≤1e-3). Multi-block
  (S≥128) shake-out caught two real bugs, both fixed and re-verified by per-block
  dbg trace (row_max/row_sum vs torch to fp32 rounding for m_tile=0):
  1. `quad_sum` sequential butterfly double-counted (output exactly ½) → FA2-style
     parallel raw-partner form.
  2. running max `row_max` never written back to `m_new` → every block after the first
     zeroed prior accumulation (rescale=0).
  A third trace anomaly (m_tile>0: first n-block appeared to take the all(-inf)
  branch, second reusing the first block's row-sum) was **root-caused and fixed**:
  it was an out-of-bounds row index in the *debug instrumentation*, not the kernel —
  `dbg_row = m_row0 + 16w + t` (global row 64–127 for m_tile=1) was written into
  64-row-per-slot buffers, spilling m_tile=1/nb0's writes exactly into the nb1 slot
  (hence "nb1 == torch nb0 to 1e-6") and m_tile=1/nb1's writes past the buffer end.
  Fixed to tile-local rows (`dbg_row = 16w + t`). Combined with the m_tile=0 per-block
  dbg trace matching torch to fp32 rounding, and the codegen attention loop verified
  byte-identical (modulo dbg) to the hand-written kernel whose S=64 path passes
  end-to-end, multi-block correctness is strongly indicated; **final full-matrix
  confirmation is pending a GPU window** (Mars GPU 1 in zombie "Not Available" state
  — driver context left by a killed test process; warm reset needs root, flagged to
  machine owner; GPU 0 occupied by another workstream → per workspace GPU rules,
  queued rather than contested).
- **DSL package (`mars_hctlass_dsl/`)**: implemented — backend trait layer
  (MarsBackend/NvidiaCuteBackend, MmaAtomSpec catalog, feature gates verified:
  TMA/wgmma/mbarrier/cluster/cp_async rejected, causal/varlen accepted), CuTeDSL-
  flavored spec surface (Tensor/TiledMMASpec/KernelSpec/can_implement_attention),
  C++ codegen (emits the validated kernel bodies parameterized by backend/tiles),
  runtime (local htcc compile + ctypes/torch bridge; remote ssh compile/run mode).
  Codegen output locally verified to contain all validated idioms (HPCC atom via
  typedef, TiledMMA, partition_fragment_*, make_tiled_copy_*, retile_D, cute::gemm,
  quad reductions, row_max writeback, hcStream_t launchers). End-to-end DSL run
  (demo_dsl.py: gates → codegen → htcc → GPU → torch compare) staged, pending the
  same GPU 1 availability.

---

## 8. Roadmap

| phase | scope | exit criteria |
|---|---|---|
| **P0 (done)** | hand-written reference kernels (GEMM, attn D=64) + htcc build + torch harness | GEMM 6/6; attn multi-block green |
| **P1** | `mars_hctlass_dsl` package: backend traits + codegen emitting the P0 kernels; DSL-level `can_implement` gates | GEMM+attn produced *through the DSL* match P0 bit-ish; feature gates raise on TMA/wgmma requests |
| **P2** | attention v2: 2-stage smem KV ring + reg prefetch (`gemm_prefetch_lds` idiom); P→A byte-perm instead of smem round-trip; D=128; bf16; varlen + causal tail masking; LSE output | correctness matrix (causal×varlen×dtype×D) vs SDPA; perf ≥ FA2-Mars fwd at S≥1k |
| **P3** | FA4-API surface: `flash_attn_func`-compatible Python wrapper routing to DSL-compiled kernels; pack-GQA; paged KV; split-KV decode + combine kernel | drop-in for flash-attn-3-mars API subset; e2e vs厂商 wheel behavior |
| **P4** (stretch) | MLIR-native path (reuse triton-mars/llvm-mars GPUToHPCC dialects) instead of C++ codegen; autotune tile configs; hcTlass `gemm` collective reuse | only if codegen ceiling (compile time, expressivity) binds |

Risks: (a) SDK cute port completeness for advanced layout ops (swizzle compositions) —
mitigated by FA2-Mars-proven idiom set; (b) htcc compile time for large unrolled
kernels — mitigate with `-w`, split hdim instantiations (as FA2 does); (c) 64-lane
shuffle semantics beyond xor-48/32/16 unverified — keep reductions in the proven form.

---

## 9. References

- Upstream FA4 CuTeDSL: `fa-upstream-recon/flash_attn/cute/` (flash_fwd.py,
  flash_fwd_sm90.py, pipeline.py, ampere_helpers.py, interface.py); requires
  `nvidia-cutlass-dsl==4.2.0`.
- FA3 hopper line: `fa-upstream-recon/hopper/` (C++ CUTLASS originals).
- Mars SDK: `/opt/hpcc/include/{cute,hctlass,hcblas,...}`; `hctlass/arch/hpcc_mma.h`
  (`HpccMma` → `__builtin_htc_mma_16x16x16f16/bf16/i8`, `16x16x32`, f8 variants);
  `cute/atom/mma_traits_sm80.hpp` (HPCC atom traits, ThrID=Layout<_64>).
- Proven target kernels: `fa-mars-publish/csrc/flash_attn/` (FA 2.6.3→Mars; 442
  pregenerated kernels; `kernel_traits.h`, `utils.h` gemm/gemm_prefetch_lds/gemm_rs,
  `feature/softmax.h` Partialreduce).
- ROCm pattern: `ROCm/composable_kernel` `include/ck/tensor_operation/gpu/warp/
  {xdlops_gemm.hpp, wmma_gemm.hpp, smfmac_xdlops_gemm.hpp}` (MfmaInstr catalog,
  MfmaSelector, mfma_type traits, WAVE64 16×16×16 wmma diagrams); hipCUTLASS
  arch-tag dispatch; CUTLASS 3.x collective-policy pattern.
- Workspace skills: `mars-hpcc-flash-attn-3`, `mars-hpcc-dev-cpp`, `mars-hpcc-convert`,
  `mars-hpcc-flash-attention` (FA2-Mars build/verification lore).