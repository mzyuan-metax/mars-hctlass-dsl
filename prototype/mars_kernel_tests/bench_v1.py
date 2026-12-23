#!/usr/bin/env python3
"""bench_v1.py — time the hand-written v1 reference kernels (run ON Mars).

Same shapes as bench_dsl.py's DSL-built configs, to quantify DSL codegen
overhead (hand-written .so vs codegen-emitted .so, same kernel bodies):

  libgemm_v1.so : run_gemm_nt_64x64x32_4w, run_gemm_nt_128x128x32_8w
  libattn_v1.so : run_attn_fwd_64x64_d64_4w[_causal]

Timing: launches are issued back-to-back with a single synchronize at the
end (raw kernel time).  The DSL handles additionally synchronize per call
(user-facing contract); at the sizes benched here that overhead is <5%.

The .so files are located via $MHD_V1_LIBDIR, else this dir, else
~/cute-dsl-proto (where the prototype build leaves them).

Run:  CUDA_VISIBLE_DEVICES=<free-card> $FA_VENV/bin/python bench_v1.py
"""
import ctypes
import math
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))


def find_libdir():
    cands = [os.environ.get("MHD_V1_LIBDIR"), HERE,
             os.path.join(HERE, ".."), os.path.expanduser("~/cute-dsl-proto")]
    for d in cands:
        if d and os.path.exists(os.path.join(d, "libgemm_v1.so")):
            return d
    raise SystemExit("libgemm_v1.so not found (set MHD_V1_LIBDIR)")


def bench_gemm(lib, fn_name, M, N, K, iters):
    fn = getattr(lib, fn_name)
    fn.restype = ctypes.c_int
    fn.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 6 + [ctypes.c_void_p]
    torch.manual_seed(0)
    A = torch.randn(M, K, device="cuda", dtype=torch.float16)
    B = torch.randn(N, K, device="cuda", dtype=torch.float16)
    C = torch.zeros(M, N, device="cuda", dtype=torch.float16)
    stream = torch.cuda.current_stream().cuda_stream
    args = (A.data_ptr(), B.data_ptr(), C.data_ptr(), M, N, K, K, K, N, stream)
    for _ in range(2):
        fn(*args)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn(*args)
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / iters
    tf = 2.0 * M * N * K / dt / 1e12
    print(f"  GEMM-v1  {fn_name} M{M} N{N} K{K}: {dt*1e3:8.3f} ms  {tf:6.2f} TFLOPS")
    return tf


def bench_attn(lib, fn_name, Bb, H, S, D, iters):
    fn = getattr(lib, fn_name)
    fn.restype = ctypes.c_int
    fn.argtypes = ([ctypes.c_void_p] * 4 + [ctypes.c_int, ctypes.c_int,
                 ctypes.c_float, ctypes.c_void_p, ctypes.c_void_p,
                 ctypes.c_void_p])
    torch.manual_seed(0)
    Q = torch.randn(Bb, H, S, D, device="cuda", dtype=torch.float16)
    K = torch.randn(Bb, H, S, D, device="cuda", dtype=torch.float16)
    V = torch.randn(Bb, H, S, D, device="cuda", dtype=torch.float16)
    O = torch.zeros(Bb, H, S, D, device="cuda", dtype=torch.float16)
    scale_log2 = (1.0 / math.sqrt(D)) * math.log2(math.e)
    stream = torch.cuda.current_stream().cuda_stream
    args = (Q.data_ptr(), K.data_ptr(), V.data_ptr(), O.data_ptr(),
            S, Bb * H, scale_log2, stream, None, None)
    for _ in range(2):
        fn(*args)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn(*args)
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / iters
    causal = fn_name.endswith("_causal")
    flops = (2.0 if causal else 4.0) * Bb * H * S * S * D
    tf = flops / dt / 1e12
    print(f"  ATTN-v1  {fn_name} S{S} BH{Bb*H}: {dt*1e3:8.3f} ms  {tf:6.2f} TFLOPS")
    return tf


def main():
    if not torch.cuda.is_available():
        print("FATAL: no cuda"); return 2
    libdir = find_libdir()
    print(f"libdir: {libdir}   device: {torch.cuda.get_device_name(0)}")
    lib = ctypes.CDLL(os.path.join(libdir, "libgemm_v1.so"))
    liba = ctypes.CDLL(os.path.join(libdir, "libattn_v1.so"))

    print("\n== GEMM v1 (hand-written; compare bench_dsl.py DSL rows) ==")
    bench_gemm(lib, "run_gemm_nt_128x128x32_8w", 2048, 2048, 2048, 5)
    bench_gemm(lib, "run_gemm_nt_128x128x32_8w", 4096, 4096, 4096, 3)
    bench_gemm(lib, "run_gemm_nt_64x64x32_4w", 2048, 2048, 2048, 5)
    bench_gemm(lib, "run_gemm_nt_64x64x32_4w", 4096, 4096, 4096, 3)

    print("\n== Attention v1 (hand-written, D=64) ==")
    bench_attn(liba, "run_attn_fwd_64x64_d64_4w", 1, 8, 1024, 64, 8)
    bench_attn(liba, "run_attn_fwd_64x64_d64_4w", 1, 4, 2048, 64, 5)
    bench_attn(liba, "run_attn_fwd_64x64_d64_4w_causal", 1, 8, 1024, 64, 8)
    bench_attn(liba, "run_attn_fwd_64x64_d64_4w_causal", 1, 4, 2048, 64, 5)
    return 0


if __name__ == "__main__":
    sys.exit(main())
