#!/usr/bin/env python3
"""test_dsl_configs.py — extended DSL config validation (run ON Mars).

Configs beyond the demo_dsl.py baseline (64x64 D=64 fp16/bf16).  The gate
matrix these configs sit behind is documented in mars/reports/API_COVERAGE.md:

  GEMM  128x128x32, 8 warps, fp16     (large tile; mirrors hand gemm_v1 8w)
  Attn  64x64  D=128, 4 warps, fp16   (head_dim 128, smem 56KB)
  Attn  64x128 D=64,  4 warps, fp16   (wide KV tile)
  Attn  128x64 D=64,  8 warps, fp16   (tall Q tile, 8 warps)

Correctness vs fp32 torch references (same tolerances as the v1 harnesses).
Run:  CUDA_VISIBLE_DEVICES=<free-card> $FA_VENV/bin/python test_dsl_configs.py
"""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from mars_hctlass_dsl import AttentionForward, Backend, GemmNT
from mars_hctlass_dsl.runtime import LocalMarsRuntime, MarsCompileConfig

SDK_INC = ["/opt/hpcc/include", "/opt/hpcc/include/hcr"]
RESULTS = []


def check(label, ok, extra=""):
    RESULTS.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {label} {extra}")


def gemm_case(rt, be, tm, tn, tk, nw, dtype, M, N, K):
    tdtype = torch.float16 if dtype == "float16" else torch.bfloat16
    spec = GemmNT(backend=be, tile_m=tm, tile_n=tn, tile_k=tk, num_warps=nw,
                  dtype=dtype)
    h = spec.build(rt, prefix=f"tc_g{tm}x{tn}x{tk}_{nw}w_")
    torch.manual_seed(0)
    A = torch.randn(M, K, device="cuda", dtype=tdtype)
    B = torch.randn(N, K, device="cuda", dtype=tdtype)
    C = h(A, B)
    ref = A.float() @ B.float().T
    d = (C.float() - ref).abs().max().item()
    check(f"GEMM {dtype} {tm}x{tn}x{tk}/{nw}w M{M} N{N} K{K}", d < 5e-2,
          f"max|diff|={d:.4e}")


def attn_case(rt, be, tm, tn, hd, nw, dtype, Bb, H, S, causal):
    tdtype = torch.float16 if dtype == "float16" else torch.bfloat16
    spec = AttentionForward(backend=be, head_dim=hd, tile_m=tm, tile_n=tn,
                            num_warps=nw, dtype=dtype, is_causal=causal)
    h = spec.build(rt, prefix=f"tc_a{tm}x{tn}_d{hd}_{nw}w_{'c' if causal else 'n'}_")
    torch.manual_seed(0)
    Q = torch.randn(Bb, H, S, hd, device="cuda", dtype=tdtype)
    Kk = torch.randn(Bb, H, S, hd, device="cuda", dtype=tdtype)
    Vv = torch.randn(Bb, H, S, hd, device="cuda", dtype=tdtype)
    O = h(Q, Kk, Vv)
    qf, kf, vf = Q.float(), Kk.float(), Vv.float()
    sc = qf @ kf.transpose(-1, -2) / math.sqrt(hd)
    if causal:
        m = torch.triu(torch.ones(S, S, device="cuda", dtype=torch.bool), 1)
        sc = sc.masked_fill(m, float("-inf"))
    ref = torch.softmax(sc, -1) @ vf
    d = (O.float() - ref).abs().max().item()
    check(f"ATTN {dtype} {tm}x{tn} D{hd}/{nw}w B{Bb} H{H} S{S} causal={causal}",
          d < 2e-2, f"max|diff|={d:.4e}")


def main():
    if not torch.cuda.is_available():
        print("FATAL: no cuda"); return 2
    print(f"device: {torch.cuda.get_device_name(0)}")
    be = Backend.mars(arch="htcore1000")
    rt = LocalMarsRuntime(MarsCompileConfig(include_dirs=SDK_INC))
    work = os.path.expanduser(
        os.environ.get("MHD_WORKDIR", "~/cute-dsl-proto/cfg_work"))
    os.makedirs(work, exist_ok=True)
    rt.workdir = work

    print("\n== GEMM large tile (8 warps) ==")
    gemm_case(rt, be, 128, 128, 32, 8, "float16", 128, 128, 128)
    gemm_case(rt, be, 128, 128, 32, 8, "float16", 256, 256, 384)

    print("\n== Attention head_dim=128 ==")
    for causal in (False, True):
        attn_case(rt, be, 64, 64, 128, 4, "float16", 1, 1, 128, causal)
        attn_case(rt, be, 64, 64, 128, 4, "float16", 1, 2, 256, causal)

    print("\n== Attention wide KV tile (BN=128) ==")
    for causal in (False, True):
        attn_case(rt, be, 64, 128, 64, 4, "float16", 1, 2, 192, causal)
        attn_case(rt, be, 64, 128, 64, 4, "float16", 1, 1, 256, causal)

    print("\n== Attention tall Q tile (BM=128, 8 warps) ==")
    for causal in (False, True):
        attn_case(rt, be, 128, 64, 64, 8, "float16", 1, 2, 256, causal)

    n = sum(RESULTS)
    print(f"\n{n}/{len(RESULTS)} extended-config checks PASS")
    return 0 if n == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
