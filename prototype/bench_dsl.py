#!/usr/bin/env python3
"""bench_dsl.py — performance bench for DSL-compiled kernels (run ON Mars).

Measures achieved TFLOPS for kernels built *through the DSL* (gates ->
codegen -> htcc -> .so -> ctypes launch):

  * NT-GEMM: 64x64x32/4w and 128x128x32/8w, fp16 (+ bf16 with --bf16),
    M=N=K in {512, 1024, 2048, 4096}; torch.matmul (hcBLAS) as the library
    reference point.
  * Attention fwd (D=64): 64x64/4w, fp16 (+ bf16 with --bf16),
    S in {512, 1024, 2048}; B*H=8 (S=2048: B*H=4); causal + non-causal.

FLOP conventions: GEMM 2*M*N*K; attention non-causal 4*B*H*S^2*D, causal
2*B*H*S^2*D (half the MMA work).  Peak reference: ~239 TFLOPS bf16/fp16
MMA-loop peak on the Mars GPU (measured; DESIGN.md §4) — end-to-end kernels
land below it (single-stage sync pipeline, FA2-class execution model).

Timing: torch.cuda.Event when available, else perf_counter + synchronize.
Results: stdout table + bench_results.json (path: $MHD_BENCH_OUT or cwd).

Usage (on Mars):
    CUDA_VISIBLE_DEVICES=<free-card> $FA_VENV/bin/python bench_dsl.py [--bf16]
"""
import argparse
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mars_hctlass_dsl import (AttentionForward, Backend, GemmNT)
from mars_hctlass_dsl.runtime import LocalMarsRuntime, MarsCompileConfig

PEAK_TFLOPS = 239.0  # bf16/fp16 MMA-loop peak, Mars GPU (measured; DESIGN.md §4)
SDK_INC = ["/opt/hpcc/include", "/opt/hpcc/include/hcr"]


def time_fn(fn, warmup, iters):
    """Mean wall time (s) of fn(); cuda events when available."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    try:
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) / 1000.0 / iters
    except Exception:
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / iters


def bench_gemm(rt, be, dtype, results):
    tdtype = torch.float16 if dtype == "float16" else torch.bfloat16
    cfgs = [(64, 64, 32, 4), (128, 128, 32, 8)]
    sizes = [(512, 20), (1024, 10), (2048, 5), (4096, 3)]
    for (tm, tn, tk, nw) in cfgs:
        spec = GemmNT(backend=be, tile_m=tm, tile_n=tn, tile_k=tk,
                      num_warps=nw, dtype=dtype)
        h = spec.build(rt, prefix=f"bg_{dtype[:2]}_{tm}x{tn}x{tk}_{nw}w_")
        for (sz, iters) in sizes:
            torch.manual_seed(0)
            A = torch.randn(sz, sz, device="cuda", dtype=tdtype)
            B = torch.randn(sz, sz, device="cuda", dtype=tdtype)
            # correctness vs fp32 (relative; fp16 K-accumulation rounding)
            C = h(A, B)
            ref = A.float() @ B.float().T
            rel = ((C.float() - ref).abs().max() / ref.abs().max()).item()
            # kernel timing
            t = time_fn(lambda: h(A, B), warmup=2, iters=iters)
            tflops = 2.0 * sz * sz * sz / t / 1e12
            # hcBLAS reference timing (fp16/bf16 matmul)
            tr = time_fn(lambda: torch.matmul(A, B.T), warmup=2, iters=iters)
            tflops_ref = 2.0 * sz * sz * sz / tr / 1e12
            row = {"kernel": "gemm_nt", "dtype": dtype,
                   "tile": f"{tm}x{tn}x{tk}", "warps": nw, "M": sz, "N": sz, "K": sz,
                   "time_ms": round(t * 1e3, 3), "tflops": round(tflops, 2),
                   "pct_of_peak": round(100 * tflops / PEAK_TFLOPS, 1),
                   "hblas_time_ms": round(tr * 1e3, 3),
                   "hblas_tflops": round(tflops_ref, 2),
                   "rel_err": round(rel, 6)}
            results.append(row)
            print(f"  GEMM {dtype} {tm}x{tn}x{tk}/{nw}w M{sz}: "
                  f"{t*1e3:8.3f} ms  {tflops:6.2f} TFLOPS "
                  f"({100*tflops/PEAK_TFLOPS:4.1f}% peak)  "
                  f"hcBLAS {tflops_ref:6.2f} TFLOPS  rel={rel:.2e}")
        del h


def bench_attn(rt, be, dtype, results):
    tdtype = torch.float16 if dtype == "float16" else torch.bfloat16
    D = 64
    shapes = [(512, 8, 10), (1024, 8, 5), (2048, 4, 3)]  # (S, B*H, iters)
    for causal in (False, True):
        spec = AttentionForward(backend=be, head_dim=D, tile_m=64, tile_n=64,
                                num_warps=4, dtype=dtype, is_causal=causal)
        h = spec.build(rt, prefix=f"ba_{dtype[:2]}_{'c' if causal else 'n'}_")
        for (S, bh, iters) in shapes:
            torch.manual_seed(0)
            Q = torch.randn(1, bh, S, D, device="cuda", dtype=tdtype)
            K = torch.randn(1, bh, S, D, device="cuda", dtype=tdtype)
            V = torch.randn(1, bh, S, D, device="cuda", dtype=tdtype)
            # correctness vs fp32 (one shape per dtype/causal: S=512 handled here;
            # full correctness matrix lives in demo_dsl.py / test_dsl_configs.py)
            if S == 512:
                O = h(Q, K, V)
                qf, kf, vf = Q.float(), K.float(), V.float()
                sc = qf @ kf.transpose(-1, -2) / math.sqrt(D)
                if causal:
                    m = torch.triu(torch.ones(S, S, device="cuda", dtype=torch.bool), 1)
                    sc = sc.masked_fill(m, float("-inf"))
                ref = torch.softmax(sc, -1) @ vf
                dmax = (O.float() - ref).abs().max().item()
            else:
                dmax = float("nan")
            t = time_fn(lambda: h(Q, K, V), warmup=2, iters=iters)
            # true FLOPs: non-causal 4*BHS^2D; causal ~half (2*BHS^2D)
            flops = (2.0 if causal else 4.0) * bh * S * S * D
            tflops = flops / t / 1e12
            row = {"kernel": "attn_fwd", "dtype": dtype, "causal": causal,
                   "tile": "64x64", "head_dim": D, "S": S, "BxH": bh,
                   "time_ms": round(t * 1e3, 3), "tflops": round(tflops, 2),
                   "pct_of_peak": round(100 * tflops / PEAK_TFLOPS, 1),
                   "max_abs_diff_S512": (round(dmax, 6) if S == 512 else None)}
            results.append(row)
            print(f"  ATTN {dtype} causal={int(causal)} S{S} BH{bh}: "
                  f"{t*1e3:8.3f} ms  {tflops:6.2f} TFLOPS "
                  f"({100*tflops/PEAK_TFLOPS:4.1f}% peak)"
                  + (f"  diff={dmax:.2e}" if S == 512 else ""))
        del h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bf16", action="store_true", help="also bench bf16 configs")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print("FATAL: no cuda"); return 2
    print(f"device: {torch.cuda.get_device_name(0)}  peak ref: {PEAK_TFLOPS} TFLOPS")

    be = Backend.mars(arch="htcore1000")
    rt = LocalMarsRuntime(MarsCompileConfig(include_dirs=SDK_INC))
    work = os.path.expanduser(
        os.environ.get("MHD_WORKDIR", "~/cute-dsl-proto/bench_work"))
    os.makedirs(work, exist_ok=True)
    rt.workdir = work

    results = []
    dtypes = ["float16"] + (["bfloat16"] if args.bf16 else [])
    for dtype in dtypes:
        print(f"\n== GEMM ({dtype}) ==")
        bench_gemm(rt, be, dtype, results)
        print(f"\n== Attention fwd ({dtype}, D=64) ==")
        bench_attn(rt, be, dtype, results)

    out = os.environ.get("MHD_BENCH_OUT",
                         os.path.join(work, "bench_results.json"))
    with open(out, "w") as f:
        json.dump({"peak_tflops_ref": PEAK_TFLOPS, "results": results}, f, indent=1)
    print(f"\n{len(results)} rows -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
