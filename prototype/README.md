# mars-hctlass-dsl prototype

Adapts the FlashAttention-4 (CuTeDSL) programming model to Mars HTHPCC by lowering a
CuTeDSL-flavored Python surface onto `hctlass` + the Mars SDK C++ `cute` port, compiled
by `htcc`. Full design: [`../DESIGN.md`](../DESIGN.md).

## Layout

```
mars_hctlass_dsl/
  backend.py    # backend trait layer: MarsBackend (Mars GPU), NvidiaCuteBackend
                #   reference stub; MmaAtomSpec catalog; BackendFeatureError gates
  dsl.py        # CuTeDSL-flavored surface: Tensor, TiledMMASpec, TiledCopySpec,
                #   KernelSpec, can_implement_attention
  codegen.py    # C++ emitter (emits the Mars-validated kernel bodies, parameterized
                #   by backend/tiles/dtype; hpcc 16x16x16 atoms, 64-lane quad reduces)
  runtime.py    # LocalMarsRuntime (htcc + ctypes/torch) / RemoteMarsRuntime (ssh)
  kernels/      # GemmNT, AttentionForward specs + torch-callable handles
mars_kernel_tests/
  gemm_v1.cpp        # hand-written reference NT-GEMM (validated 6/6 on Mars GPU)
  attn_fwd_v1.cpp    # hand-written reference attention fwd (D=64; causal/non-causal)
  test_gemm_v1.py / test_attn_v1.py / probe_dbg.py   # harnesses (run ON Mars)
demo_dsl.py          # end-to-end: gates -> codegen -> htcc -> GPU -> torch compare
mars-ssh.sh          # flaky-SSH-tolerant Mars control channel
gen_out/             # locally generated .cu samples (codegen output)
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

## Validated results (Mars GPU, GPU 1, fp16 vs fp32 torch)

- **GEMM v1: 6/6 PASS** — M64N64K64 … M256N256K256, 4-warp 64×64×32 and 8-warp
  128×128×32 configs; max|diff| ≤ 1.6e-2 (rel ~3e-4, fp16 rounding).
- **Attention fwd v1**: S=64 causal & non-causal PASS (≤1e-3). Multi-block (S≥128):
  two kernel bugs found & fixed during bring-up (quad-sum double-count; missing
  running-max writeback). A remaining "m_tile>0" trace anomaly was root-caused to an
  out-of-bounds row index in the *debug instrumentation* (global vs tile-local rows;
  fixed) — not the kernel. Multi-block correctness strongly indicated (m_tile=0 per-block
  dbg trace matches torch to fp32 rounding; codegen loop byte-identical to the validated
  hand-written kernel); full-matrix confirmation pending a GPU window (GPU 1 zombie
  "Not Available" — root reset flagged to machine owner; GPU 0 occupied by another
  workstream; queued per workspace GPU rules).
- **DSL package**: local checks green — feature gates (TMA/wgmma/mbarrier/cluster/
  cp_async rejected; causal/varlen accepted; fp8 rejected on Mars GPU; oversized
  blocks and head_dim%16≠0 rejected), codegen output verified logically identical to
  the validated hand-written kernels. End-to-end GPU run pending the same window.

## Known limits (honest)

- FA2-class execution model only: no wgmma/TMA/cluster/mbarrier on htcore; the DSL
  rejects those features at build time (BackendFeatureError) rather than miscompiling.
- v1 attention uses guarded scalar smem loads + single-buffer staging (correctness
  first); multi-stage smem ring + register prefetch + byte-perm P→A are roadmap (P2).
- head_dim: multiples of 16 (D=64 validated; D=128 staged, smem-budget permitting).
- No LSE output / varlen / paged-KV / dropout in the prototype (algorithmic roadmap P2/P3).