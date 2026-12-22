#!/usr/bin/env python3
"""Correctness harness for gemm_v1 (mars-hctlass-dsl prototype kernel).

C[M,N] = A[M,K] * B[N,K]^T   (fp16 in/out, fp32 accumulate)
Run on Mars:  CUDA_VISIBLE_DEVICES=1 python3 test_gemm_v1.py
"""
import ctypes
import os
import sys

import torch

LIB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libgemm_v1.so")


def load_lib():
    lib = ctypes.CDLL(LIB)
    for fn in ("run_gemm_nt_64x64x32_4w", "run_gemm_nt_128x128x32_8w"):
        f = getattr(lib, fn)
        f.restype = ctypes.c_int
        f.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 6 + [ctypes.c_void_p]
    return lib


def run_case(lib, fn_name, M, N, K, dtype=torch.float16, iters=3):
    torch.manual_seed(0)
    A = torch.randn(M, K, device="cuda", dtype=dtype)
    B = torch.randn(N, K, device="cuda", dtype=dtype)  # [N, K]: C = A @ B.T
    C = torch.zeros(M, N, device="cuda", dtype=dtype)

    fn = getattr(lib, fn_name)
    stream = torch.cuda.current_stream().cuda_stream
    rc = fn(A.data_ptr(), B.data_ptr(), C.data_ptr(), M, N, K, K, K, N, stream)
    torch.cuda.synchronize()
    if rc != 0:
        print(f"  [{fn_name} M{M} N{N} K{K}] kernel launch error rc={rc}")
        return False

    ref = (A.float() @ B.float().T)
    diff = (C.float() - ref).abs()
    max_abs = diff.max().item()
    rel = max_abs / max(ref.abs().max().item(), 1e-6)
    ok = max_abs < 5e-2  # fp16 rounding tolerance for K up to a few hundred
    print(f"  [{fn_name} M{M} N{N} K{K}] max|diff|={max_abs:.4e} rel={rel:.4e} {'PASS' if ok else 'FAIL'}")
    if not ok:
        # diagnostic: is it a transpose or a lane-permutation?
        t_diff = (C.float() - ref.T).abs().max().item() if C.shape == ref.T.shape else float("nan")
        print(f"    diag: max|diff vs C^T|={t_diff:.4e}")
        d = diff[0, :8]
        print(f"    row0 first8 kernel: {C[0, :8].float().tolist()}")
        print(f"    row0 first8 ref   : {ref[0, :8].tolist()}")
    return ok


def main():
    if not torch.cuda.is_available():
        print("no cuda"); sys.exit(2)
    lib = load_lib()
    print(f"device: {torch.cuda.get_device_name(0)}")
    results = []
    # 64x64x32_4w: block tile 64x64, K-step 32, 4 warps (256 threads)
    results.append(run_case(lib, "run_gemm_nt_64x64x32_4w", 64, 64, 64))
    results.append(run_case(lib, "run_gemm_nt_64x64x32_4w", 64, 64, 128))
    results.append(run_case(lib, "run_gemm_nt_64x64x32_4w", 128, 128, 128))
    results.append(run_case(lib, "run_gemm_nt_64x64x32_4w", 256, 192, 96))
    # 128x128x32_8w: block tile 128x128, 8 warps (512 threads)
    results.append(run_case(lib, "run_gemm_nt_128x128x32_8w", 128, 128, 128))
    results.append(run_case(lib, "run_gemm_nt_128x128x32_8w", 256, 256, 256))
    n_pass = sum(results)
    print(f"\n{n_pass}/{len(results)} cases PASS")
    sys.exit(0 if n_pass == len(results) else 1)


if __name__ == "__main__":
    main()