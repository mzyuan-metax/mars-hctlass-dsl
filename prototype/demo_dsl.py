#!/usr/bin/env python3
"""demo_dsl.py — end-to-end mars-hctlass-dsl demo (run ON Mars).

Builds a tiled GEMM and an attention forward *through the DSL* (backend trait
gates -> C++ codegen -> htcc -> .so -> ctypes), runs them on the Mars GPU,
and checks correctness against fp32 torch references.

Usage (on Mars):
    export CUDA_VISIBLE_DEVICES=1
    $FA_VENV/bin/python demo_dsl.py
"""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mars_hctlass_dsl import (AttentionForward, Backend, BackendFeatureError,
                              GemmNT, MarsBackend)
from mars_hctlass_dsl.runtime import LocalMarsRuntime, MarsCompileConfig

# header roots: SDK cute/hctlass (preferred) — fall back to vendored FA2 tree
SDK_INC = ["/opt/hpcc/include", "/opt/hpcc/include/hcr"]
VENDORED = ["/opt/hpcc/include/hctlass"]


def pick_include_dirs():
    for inc in (SDK_INC, VENDORED):
        if all(os.path.isdir(p) for p in inc):
            # need cute/ + hctlass/ under one of the roots
            roots = ["/opt/hpcc/include",
                     "/opt/hpcc/include/hctlass"]
            for r in roots:
                if os.path.isdir(os.path.join(r, "cute")) and \
                   os.path.isdir(os.path.join(r, "hctlass")):
                    return [r, "/opt/hpcc/include/hcr"]
    return SDK_INC


def main():
    if not torch.cuda.is_available():
        print("FATAL: no cuda"); return 2
    print(f"device: {torch.cuda.get_device_name(0)}")

    be = Backend.mars(arch="htcore1000")
    print(f"backend: {be.name}/{be.arch}  warp={be.warp_size} "
          f"smem={be.max_smem_bytes}B caps={be.capabilities()}")

    # --- feature gates: FA4 SM90 requests must be rejected on Mars ---
    for feat in ("tma", "wgmma", "mbarrier", "cluster"):
        try:
            be.require(feat)
            print(f"  UNEXPECTED: {feat} accepted!"); return 1
        except BackendFeatureError:
            print(f"  gate OK: '{feat}' rejected (BackendFeatureError)")
    # algorithmic features must be accepted
    for feat in ("causal", "varlen", "paged_kv"):
        be.require(feat)
    print("  gate OK: 'causal/varlen/paged_kv' accepted (algorithmic)")

    rt = LocalMarsRuntime(MarsCompileConfig(include_dirs=pick_include_dirs()))
    print(f"include dirs: {rt.cfg.include_dirs}")
    work = os.environ.get("MHD_WORKDIR", "~/cute-dsl-proto/dsl_work")
    os.makedirs(work, exist_ok=True)
    rt.workdir = work

    # ---------------- GEMM through the DSL ----------------
    print("\n== GEMM (DSL) ==")
    gemm_spec = GemmNT(backend=be, tile_m=64, tile_n=64, tile_k=32, num_warps=4,
                       dtype="float16")
    g = gemm_spec.build(rt, prefix="dg_")
    print(f"  built: {g.so_path}  meta={g.meta}")
    torch.manual_seed(0)
    M = N = K = 128
    A = torch.randn(M, K, device="cuda", dtype=torch.float16)
    B = torch.randn(N, K, device="cuda", dtype=torch.float16)
    C = g(A, B)
    ref = A.float() @ B.float().T
    dgemm = (C.float() - ref).abs().max().item()
    print(f"  M{M} N{N} K{K}: max|diff|={dgemm:.4e} {'PASS' if dgemm < 5e-2 else 'FAIL'}")

    # ---------------- Attention forward through the DSL ----------------
    print("\n== Attention forward (DSL) ==")
    results = [dgemm < 5e-2]
    for causal in (False, True):
        spec = AttentionForward(backend=be, head_dim=64, tile_m=64, tile_n=64,
                                num_warps=4, dtype="float16", is_causal=causal)
        h = spec.build(rt, prefix=("da_c_" if causal else "da_"))
        print(f"  built: {h.so_path}  meta={h.meta}")
        for (Bb, H, S) in [(1, 1, 64), (1, 2, 128), (2, 2, 192), (1, 4, 256)]:
            torch.manual_seed(0)
            Q = torch.randn(Bb, H, S, 64, device="cuda", dtype=torch.float16)
            Kk = torch.randn(Bb, H, S, 64, device="cuda", dtype=torch.float16)
            Vv = torch.randn(Bb, H, S, 64, device="cuda", dtype=torch.float16)
            O = h(Q, Kk, Vv)
            qf, kf, vf = Q.float(), Kk.float(), Vv.float()
            sc = qf @ kf.transpose(-1, -2) / math.sqrt(64)
            if causal:
                m = torch.triu(torch.ones(S, S, device="cuda", dtype=torch.bool), 1)
                sc = sc.masked_fill(m, float("-inf"))
            ref = torch.softmax(sc, -1) @ vf
            d = (O.float() - ref).abs().max().item()
            ok = d < 2e-2
            results.append(ok)
            print(f"  B{Bb} H{H} S{S} causal={causal}: max|diff|={d:.4e} "
                  f"{'PASS' if ok else 'FAIL'}")

    n = sum(results)
    print(f"\n{n}/{len(results)} DSL pipeline checks PASS")
    return 0 if n == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())