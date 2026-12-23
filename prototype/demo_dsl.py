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
                              GemmNT, MarsBackend, can_implement_attention)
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

    # --- feature gates: FA4 SM90 hardware requests must be rejected on Mars ---
    for feat in ("tma", "wgmma", "mbarrier", "cluster", "cp_async", "pdl", "fp8"):
        try:
            be.require(feat)
            print(f"  UNEXPECTED: {feat} accepted!"); return 1
        except BackendFeatureError:
            print(f"  gate OK: '{feat}' rejected (BackendFeatureError)")
    # causal is in the current codegen (dense+causal); accepted
    for feat in ("dense", "causal"):
        be.require(feat)
    print("  gate OK: 'dense/causal' accepted (current codegen)")
    # algorithmic roadmap features must be rejected WITH a roadmap reason
    for feat in ("varlen", "paged_kv", "dropout", "softcap", "pack_gqa", "split_kv"):
        try:
            be.require(feat)
            print(f"  UNEXPECTED: {feat} accepted!"); return 1
        except BackendFeatureError as e:
            assert "roadmap" in str(e), f"missing roadmap reason for {feat}"
            print(f"  gate OK: '{feat}' rejected (roadmap reason present)")

    # --- can_implement_attention negative/positive matrix ---
    print("  can_implement_attention:")
    ci_cases = [
        ("baseline fp16 D64", dict(dtype="float16", head_dim=64, tile_m=64,
                                   tile_n=64, num_warps=4), True),
        ("fp8 dtype", dict(dtype="float8_e4m3", head_dim=64, tile_m=64,
                           tile_n=64, num_warps=4), False),
        ("head_dim=40", dict(dtype="float16", head_dim=40, tile_m=64,
                             tile_n=64, num_warps=4), False),
        ("tile_m=48", dict(dtype="float16", head_dim=64, tile_m=48,
                           tile_n=64, num_warps=4), False),
        ("tile_m!=16*warps", dict(dtype="float16", head_dim=64, tile_m=128,
                                  tile_n=64, num_warps=4), False),
        ("17 warps", dict(dtype="float16", head_dim=64, tile_m=64, tile_n=64,
                          num_warps=17), False),
        ("varlen", dict(dtype="float16", head_dim=64, tile_m=64, tile_n=64,
                        num_warps=4, varlen=True), False),
        ("paged_kv", dict(dtype="float16", head_dim=64, tile_m=64, tile_n=64,
                          num_warps=4, paged_kv=True), False),
        ("tma request", dict(dtype="float16", head_dim=64, tile_m=64,
                             tile_n=64, num_warps=4,
                             requested_features=("tma",)), False),
        ("causal request", dict(dtype="float16", head_dim=64, tile_m=64,
                                tile_n=64, num_warps=4, is_causal=True,
                                requested_features=("causal",)), True),
    ]
    for label, kw, expect_ok in ci_cases:
        ok, why = can_implement_attention(be, **kw)
        status = "OK" if ok == expect_ok else "UNEXPECTED"
        print(f"    {label}: ok={ok} ({why}) {status}")
        if ok != expect_ok:
            return 1

    rt = LocalMarsRuntime(MarsCompileConfig(include_dirs=pick_include_dirs()))
    print(f"include dirs: {rt.cfg.include_dirs}")
    work = os.environ.get("MHD_WORKDIR", "~/cute-dsl-proto/dsl_work")
    os.makedirs(work, exist_ok=True)
    rt.workdir = work

    # ---------------- GEMM through the DSL (fp16 + bf16) ----------------
    print("\n== GEMM (DSL) ==")
    results = []
    for dtype, tdtype in (("float16", torch.float16), ("bfloat16", torch.bfloat16)):
        gemm_spec = GemmNT(backend=be, tile_m=64, tile_n=64, tile_k=32, num_warps=4,
                           dtype=dtype)
        g = gemm_spec.build(rt, prefix=("dg16_" if dtype == "float16" else "dgbf_"))
        print(f"  built[{dtype}]: {g.so_path}  meta={g.meta}")
        torch.manual_seed(0)
        M = N = K = 128
        A = torch.randn(M, K, device="cuda", dtype=tdtype)
        B = torch.randn(N, K, device="cuda", dtype=tdtype)
        C = g(A, B)
        ref = A.float() @ B.float().T
        dgemm = (C.float() - ref).abs().max().item()
        rel = dgemm / max(ref.abs().max().item(), 1e-6)
        # bf16 has an 8-bit mantissa: output rounding is ~2^-8 relative, so
        # the fp16-style absolute bound is too tight — use relative error.
        ok = (dgemm < 5e-2) if dtype == "float16" else (rel < 2e-2)
        results.append(ok)
        print(f"  {dtype} M{M} N{N} K{K}: max|diff|={dgemm:.4e} rel={rel:.4e} "
              f"{'PASS' if ok else 'FAIL'}")

    # ---------------- Attention forward through the DSL ----------------
    print("\n== Attention forward (DSL) ==")
    for dtype, tdtype in (("float16", torch.float16), ("bfloat16", torch.bfloat16)):
        pfx = "da16" if dtype == "float16" else "dabf"
        for causal in (False, True):
            spec = AttentionForward(backend=be, head_dim=64, tile_m=64, tile_n=64,
                                    num_warps=4, dtype=dtype, is_causal=causal)
            h = spec.build(rt, prefix=(f"{pfx}_c_" if causal else f"{pfx}_"))
            print(f"  built[{dtype} causal={causal}]: {h.so_path}  meta={h.meta}")
            for (Bb, H, S) in [(1, 1, 64), (1, 2, 128), (2, 2, 192), (1, 4, 256)]:
                torch.manual_seed(0)
                Q = torch.randn(Bb, H, S, 64, device="cuda", dtype=tdtype)
                Kk = torch.randn(Bb, H, S, 64, device="cuda", dtype=tdtype)
                Vv = torch.randn(Bb, H, S, 64, device="cuda", dtype=tdtype)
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
                print(f"  {dtype} B{Bb} H{H} S{S} causal={causal}: max|diff|={d:.4e} "
                      f"{'PASS' if ok else 'FAIL'}")

    n = sum(results)
    print(f"\n{n}/{len(results)} DSL pipeline checks PASS")
    return 0 if n == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
