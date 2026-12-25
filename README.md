[中文版](README_CN.md)

# mars-hctlass-dsl

## 1. Overview

`mars-hctlass-dsl` is a kernel DSL design and prototype for the **Mars HTHPCC
(hpcc)** compute stack: tile-level GEMM / flash-attention kernels are expressed
in a CuTeDSL-style Python interface, lowered through a **backend trait layer**
onto the Mars SDK's `hctlass` (CUTLASS port) + C++ `cute` port, and compiled by
`htcc` into kernels running on Mars GPU (64-lane warp, native 16×16×16 MMA).

This repository is the design and runnable prototype for **adapting
FlashAttention-4 (CuTeDSL implementation) to the Mars stack**: it analyzes the
upstream CuTeDSL compilation pipeline, extracts the backend abstraction pattern
from ROCm composable_kernel, and gives a feasible landing architecture under
Mars hardware constraints. See [DESIGN.md](DESIGN.md) for the full design.

> Design references: [Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention)
> (`flash_attn/cute/`, CuTeDSL) and the backend trait pattern of
> [ROCm/composable_kernel](https://github.com/ROCm/composable_kernel). This
> repository is original design and prototype code.

### Versions

| Branch | Version | Highlights |
|---|---|---|
| `main` | prototype (P0/P1) | Design + runnable prototype: backend trait layer + GEMM/attention codegen + real-GPU verification |

> Version line and release identifiers (incl. SDK version) live in
> [AGENTS.md](AGENTS.md); this section records upstream versions only — no SDK
> version numbers appear anywhere in the README.

## 2. Features

**Implemented / verified**:
- **Backend trait layer** (`MarsBackend`): warp=64, MMA atom catalog, copy atoms,
  `pipeline=smem_multistage_sync`; **two-layer gating** — hardware capability
  (`capabilities()`) and codegen acceptance surface (`codegen_features`);
  compile-time honest rejection of TMA / wgmma / mbarrier / cluster / cp_async /
  fp8 (raises `BackendFeatureError`, never silently miscompiles); algorithm
  roadmap features (varlen / paged_kv / ...) rejected with reasons.
- **C++ codegen**: emits kernel source against SDK `cute`+`hctlass`, compiled
  via `htcc -x hpcc` into `.so`, launched through ctypes + torch stream;
  measured codegen overhead vs hand-written kernel ≈ 0 (±3%).
- **Reference kernels (real-GPU verified)**: tiled NT-GEMM **6/6 correct**
  (vs fp32 torch, rel ~3e-4); attention forward (D=64, causal + non-causal,
  S=64–256 incl. multi-block) **8/8 full matrix**.
- **DSL end-to-end (real-GPU verified)**: `demo_dsl.py` full chain **18/18**;
  extended configs **12/12**; gate suite `test_gates.py` **105/105** (local +
  real GPU).
- **API coverage doc**: [mars/reports/API_COVERAGE.md](mars/reports/API_COVERAGE.md)
  — **24 public APIs** (signature-level notes + parameter constraints +
  hctlass/cute mapping); unsupported list with reasons + feature matrix +
  capability gate table.
- **FA4 API package `fa4/` (real-machine verified)**: `flash_attn_4_mars` —
  FlashAttention-4 public API (`flash_attn_func` / `flash_attn_varlen_func` /
  `flash_attn_qkvpacked_func` / `flash_attn_combine`) as an **independent kernel
  implementation** on Mars GPU (hctlass/cute + htcc; no FA2/vendor routing):
  fp16/bf16, D=64/128, causal (KV block skip), sliding window, softcap, GQA,
  LSE, varlen; P→A register reinterpretation + Q residency + vectorized loads +
  2-stage KV ring prefetch. Real GPU **47/47 PASS**; best **7.79 TFLOPS**
  (B1 H8 S2048 D64 dense fp16). See [fa4/README.md](fa4/README.md),
  [mars/reports/FA4_API_COVERAGE.md](mars/reports/FA4_API_COVERAGE.md),
  [mars/reports/FA4_PERFORMANCE.md](mars/reports/FA4_PERFORMANCE.md).
- Full design doc: CuTeDSL pipeline analysis, ROCm backend pattern, op mapping
  table (19 entries), capability loss accounting, roadmap.

**Capability boundaries (honest statement)**:
- Performance ceiling is **FA2-class** (Mars lacks wgmma async pipelines / TMA /
  mbarrier / warp-specialization / cluster); FA3/FA4-class features are
  **not implementable** on Mars hardware (per-item accounting in DESIGN.md
  §1, §5).
- Measured (v1 correctness-first baseline; details in
  [mars/reports/PERFORMANCE.md](mars/reports/PERFORMANCE.md)): GEMM best
  **21.9 / 22.1 TFLOPS** (fp16 / bf16, 4096³); attention D=64 best
  **3.5–3.6 TFLOPS** (the FA2-class 30–50% band needs P2 pipeline work).
- bf16 / D=128 / larger tiles verified; varlen / paged_kv / backward / LSE etc.
  not implemented (gates reject with reasons; roadmap in DESIGN.md §8).

## 3. Functionality

Core capabilities:
- DSL description → gate checks → C++ codegen → `htcc` compile → GPU load →
  torch comparison end-to-end chain
- Local (`LocalMarsRuntime`) and ssh control-channel (`RemoteMarsRuntime`, no
  hard-coded endpoints) dual runtime
- Feature gate matrix (hardware capability × codegen acceptance × kernel spec,
  three layers, fail-fast)

**Test coverage** (what exists is tested; per-item data in
[AGENTS.md](AGENTS.md) §3):

| Category | Coverage | List |
|---|---|---|
| Function API | 24/50 | [api-coverage.md](mars/reports/api-coverage.md) |
| Operators | 2/11 | [ops-coverage.md](mars/reports/ops-coverage.md) |
| FA4 API subpackage | see FA4_API_COVERAGE (4 supported APIs + 13 gate-rejected classes) | [FA4_API_COVERAGE.md](mars/reports/FA4_API_COVERAGE.md) |

> CLI / service API / Web UI: not applicable (DSL library + prototype; no such
> surfaces). Unsupported items and reasons (hardware gating / roadmap /
> deliberate cuts) in the list files and
> [API_COVERAGE.md](mars/reports/API_COVERAGE.md) §3.

## 4. Prompt

Install-and-run prompt (env detection → source → build → install → demo):
see [mars/PROMPT.md](mars/PROMPT.md). The full prompt lives there (not inlined
here).

## 5. Build

Prototype kernels compile with `htcc` (Mars HTHPCC SDK). The DSL package itself
is pure Python (codegen emits C++, handed to `htcc`; the demo flow automates
this):

```bash
# generate kernel source (DSL → C++), then:
htcc -x hpcc -O2 -std=c++17 --compiler-options -fPIC -w \
    -I<SDK cute/hctlass include> src.cpp -o lib.so -shared
```

End-to-end demo (codegen → htcc → GPU → torch comparison): `prototype/demo_dsl.py`.

## 6. Verify

```bash
bash mars/tests/run_all.sh             # one-click runner (GPU1 + flock)
python3 mars/tests/test_gates.py       # gate suite 105/105 (no GPU needed)
python3 prototype/demo_dsl.py          # end-to-end 18/18 (Mars GPU needed)
```

Test conditions: `test_gates.py` runs locally; the rest need Mars GPU + HTHPCC
SDK. Test code is mirrored in `mars/tests/` (source: `prototype/mars_kernel_tests/`,
one-click reproducible); per-item data in [AGENTS.md](AGENTS.md) §3, coverage
lists in [mars/reports/](mars/reports/).

## 7. Run (Demo)

```bash
# local (on the Mars machine): DSL → codegen → htcc → launch → torch compare
python3 prototype/demo_dsl.py

# performance measurement (GEMM/attention TFLOPS + hcBLAS comparison):
python3 prototype/bench_dsl.py --bf16

# or control-channel mode (drive the Mars machine over ssh from a dev box):
#   RemoteMarsRuntime(host=..., ...)  # host from caller or MARS_HOST
```

**Performance summary** (real-machine measurements):

![attn_peak_comparison](mars/reports/charts/attn_peak_comparison.svg)

1. **DSL GEMM best 21.9 TFLOPS** (fp16) / **22.1** (bf16), 4096³, 128×128×32/8w
   — **9.2%** of the MMA peak 239 (hcBLAS same shape 192–195)
2. **DSL attention D=64 best 3.5–3.6 TFLOPS** (non-causal) — v1 correctness-first baseline
3. **DSL codegen vs hand-written kernel ±3%** (codegen overhead ≈ 0)
4. **FA4 subpackage best 7.79 TFLOPS** (B1 H8 S2048 D64 dense fp16); real GPU **47/47 PASS**
5. **The FA2-class 30–50% band** is the P2 pipeline goal, not current measurement (no exaggeration)

Method and per-item data: [mars/reports/PERFORMANCE.md](mars/reports/PERFORMANCE.md) ·
[mars/reports/FA4_PERFORMANCE.md](mars/reports/FA4_PERFORMANCE.md). More charts:
[forward speed vs seqlen](mars/reports/charts/attn_forward_vs_seqlen.svg) ·
[FA3 version comparison](mars/reports/charts/fa3_versions_comparison.svg).

## 8. Requirements

**Hardware**: Mars GPU (demo / real-GPU tests; `test_gates.py` needs no GPU).

**Software floor**: HTHPCC SDK ≥ 3.10.2.6 (minimum constraint; exact build
version in [AGENTS.md](AGENTS.md)); Python ≥ 3.10.

**Key dependencies** (exact versions in the dependency file; installer
`mars/scripts/install_deps.sh`):

| Dependency | Version | Notes |
|---|---|---|
| torch | 2.13 (Mars HTHPCC build) | comparison reference + stream launch |
| htcc / cute / hctlass (SDK components) | with HTHPCC SDK | codegen output toolchain + C++ libs |
| [flash-attention-mars](https://github.com/mzyuan-metax/flash-attention-mars) | 2.6.3 | related repo: codegen idiom reference (442 FA2-Mars kernels same source) |

Dependency file: [mars/DEPS.md](mars/DEPS.md); installer:
[mars/scripts/install_deps.sh](mars/scripts/install_deps.sh) (offline-aware).

## 9. Release

Design + prototype stage (P0/P1). Version and release notes in
[Releases](../../releases) (if applicable). License: [LICENSE](LICENSE)
(BSD-3-Clause). Design references upstream work:

```bibtex
@inproceedings{dao2022flashattention,
  title   {FlashAttention: Fast and Memory-Efficient Exact Attention with {IO}-Awareness},
  author  {Dao, Tri and Fu, Daniel Y. and Ermon, Stefano and Rudra, Atri and R{é}, Christopher},
  booktitle = NeurIPS, year = {2022}
}
```

## Disclaimer

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
