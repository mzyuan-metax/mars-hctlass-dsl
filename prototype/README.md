# mars-hctlass-dsl prototype

Adapts the FlashAttention-4 (CuTeDSL) programming model to Mars HTHPCC by lowering a
CuTeDSL-flavored Python surface onto `hctlass` + the Mars SDK C++ `cute` port, compiled
by `htcc`. Full design: [`../DESIGN.md`](../DESIGN.md).

## Layout

```
mars_hctlass_dsl/
  backend.py    # backend trait layer: MarsBackend (Mars GPU), NvidiaCuteBackend
                #   reference stub; MmaAtomSpec catalog; two-tier gates
                #   (hardware capabilities vs codegen_features acceptance)
  dsl.py        # CuTeDSL-flavored surface: Tensor, TiledMMASpec, TiledCopySpec,
                #   KernelSpec, can_implement_attention (bool, reason gates)
  codegen.py    # C++ emitter (emits the Mars-validated kernel bodies, parameterized
                #   by backend/tiles/dtype; hpcc 16x16x16 atoms, 64-lane quad reduces)
  runtime.py    # LocalMarsRuntime (htcc + ctypes/torch) / RemoteMarsRuntime (ssh)
  kernels/      # GemmNT, AttentionForward specs + torch-callable handles
mars_kernel_tests/
  gemm_v1.cpp        # hand-written reference NT-GEMM (validated 6/6 on Mars GPU)
  attn_fwd_v1.cpp    # hand-written reference attention fwd (D=64; causal/non-causal)
  test_gemm_v1.py / test_attn_v1.py   # v1 harnesses (run ON Mars)
  test_gates.py      # feature-gate suite, 105 checks (runs anywhere, no GPU)
  test_dsl_configs.py # extended DSL configs: 8w GEMM / D=128 / BN=128 / BM=128
  probe_dbg.py       # debug instrumentation probe (historical)
demo_dsl.py          # end-to-end: gates -> codegen -> htcc -> GPU -> torch compare
bench_dsl.py         # performance bench: GEMM/attention TFLOPS vs hcBLAS + peak
```

## Build & run (on Mars)

Hand-written references:

```bash
source /etc/profile.d/hpcc.sh
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=3
V=/opt/hpcc/include/hctlass   # or use /opt/hpcc/include
htcc -x hpcc -O2 -std=c++17 --compiler-options -fPIC -w \
    -I$V -I/opt/hpcc/include -I/opt/hpcc/include/hcr \
    mars_kernel_tests/gemm_v1.cpp -o libgemm_v1.so -shared
CUDA_VISIBLE_DEVICES=1 $FA_VENV/bin/python mars_kernel_tests/test_gemm_v1.py
```

DSL end-to-end (compiles generated code through the same path):

```bash
CUDA_VISIBLE_DEVICES=1 $FA_VENV/bin/python demo_dsl.py
```

## Validated results (Mars GPU, fp16/bf16 vs fp32 torch)

- **GEMM v1: 6/6 PASS** — M64N64K64 … M256N256K256, 4-warp 64×64×32 and 8-warp
  128×128×32 configs; max|diff| ≤ 1.6e-2 (rel ~3e-4, fp16 rounding).
- **Attention fwd v1: full matrix 8/8 PASS** — D=64, S=64/128/192/256, causal +
  non-causal (≤1e-3 vs fp32). Bring-up caught two kernel bugs (quad-sum
  double-count; missing running-max writeback), both fixed & re-verified.
- **DSL end-to-end (`demo_dsl.py`): 18/18 PASS** — gate matrix (7 hardware
  rejections + dense/causal acceptance + 6 roadmap rejections + 10
  can_implement cases) + GEMM fp16/bf16 (M128³) + attention fp16/bf16
  (D=64, S=64–256, causal+non-causal, ≤2e-2). E2E bring-up caught three codegen
  bugs missed by static inspection (traits template-param members; const-float
  + device-memcpy scale; self-referential P copy initializer) — all fixed.
- **Extended DSL configs (`test_dsl_configs.py`): 12/12 PASS** — GEMM
  128×128×32/8w; attention D=128 (≤1.0e-3), BN=128 (≤8.8e-4), BM=128/8w
  (≤7.4e-4).
- **Gate suite (`test_gates.py`): 105/105 PASS** — local + Mars (no GPU needed).

## Known limits (honest)

- FA2-class execution model only: no wgmma/TMA/cluster/mbarrier on htcore; the DSL
  rejects those features at build time (BackendFeatureError) rather than miscompiling.
- v1 attention uses guarded scalar smem loads + single-buffer staging (correctness
  first); multi-stage smem ring + register prefetch + byte-perm P→A are roadmap (P2).
- head_dim: multiples of 16 (D=64 and D=128 validated; smem-budget permitting).
- varlen / paged-KV / dropout / softcap / pack-GQA / split-KV / local-window /
  LSE / backward: **not implemented** — the gates reject them with roadmap reasons
  (mars/reports/API_COVERAGE.md §3.2), they are never silently accepted.
- GEMM tiles: current codegen requires `tile_m == tile_n == 16*num_warps`,
  `tile_k == 32` (gmem-copy exact tiling) and M/N/K multiple-of-tile (no tail
  predication); rectangular tiles / other K steps / tail handling are roadmap.
