#!/usr/bin/env python3
"""Correctness harness for attn_fwd_v1 (mars-hctlass-dsl prototype).

O = softmax(Q K^T / sqrt(D)) V   fp16, compared against fp32 torch SDPA.
Run on Mars:  CUDA_VISIBLE_DEVICES=1 python3 test_attn_v1.py
"""
import ctypes
import math
import os
import sys

import torch

LIB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libattn_v1.so")


def load_lib():
    lib = ctypes.CDLL(LIB)
    for fn in ("run_attn_fwd_64x64_d64_4w", "run_attn_fwd_64x64_d64_4w_causal"):
        f = getattr(lib, fn)
        f.restype = ctypes.c_int
        f.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int, ctypes.c_int,
                                             ctypes.c_float, ctypes.c_void_p,
                                             ctypes.c_void_p, ctypes.c_void_p]
    return lib


def run_case(lib, fn_name, B, H, S, D, causal, dtype=torch.float16):
    torch.manual_seed(0)
    Q = torch.randn(B, H, S, D, device="cuda", dtype=dtype)
    K = torch.randn(B, H, S, D, device="cuda", dtype=dtype)
    V = torch.randn(B, H, S, D, device="cuda", dtype=dtype)
    O = torch.zeros(B, H, S, D, device="cuda", dtype=dtype)

    scale = 1.0 / math.sqrt(D)
    scale_log2 = scale * math.log2(math.e)

    fn = getattr(lib, fn_name)
    stream = torch.cuda.current_stream().cuda_stream
    rc = fn(Q.data_ptr(), K.data_ptr(), V.data_ptr(), O.data_ptr(),
            S, B * H, scale_log2, stream, None, None)
    torch.cuda.synchronize()
    if rc != 0:
        print(f"  [{fn_name} B{B} H{H} S{S} causal={causal}] launch error rc={rc}")
        return False

    # fp32 reference
    qf, kf, vf = Q.float(), K.float(), V.float()
    scores = qf @ kf.transpose(-1, -2) * scale
    if causal:
        mask = torch.triu(torch.ones(S, S, device="cuda", dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
    ref = torch.softmax(scores, dim=-1) @ vf

    diff = (O.float() - ref).abs()
    max_abs = diff.max().item()
    ok = max_abs < 2e-2
    print(f"  [{fn_name} B{B} H{H} S{S} D{D} causal={causal}] "
          f"max|diff|={max_abs:.4e} {'PASS' if ok else 'FAIL'}")
    if not ok:
        print(f"    kernel[0,0,:4,:4]:\n{O[0, 0, :4, :4].float().cpu()}")
        print(f"    ref   [0,0,:4,:4]:\n{ref[0, 0, :4, :4].cpu()}")
    return ok


def main():
    if not torch.cuda.is_available():
        print("no cuda"); sys.exit(2)
    lib = load_lib()
    print(f"device: {torch.cuda.get_device_name(0)}")
    D = 64
    results = []
    for causal in (False, True):
        fn = "run_attn_fwd_64x64_d64_4w_causal" if causal else "run_attn_fwd_64x64_d64_4w"
        for (B, H, S) in [(1, 1, 64), (1, 2, 128), (2, 2, 192), (1, 4, 256)]:
            results.append(run_case(lib, fn, B, H, S, D, causal))
    n_pass = sum(results)
    print(f"\n{n_pass}/{len(results)} cases PASS")
    sys.exit(0 if n_pass == len(results) else 1)


if __name__ == "__main__":
    main()