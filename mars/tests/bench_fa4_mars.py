#!/usr/bin/env python
"""FA4-on-Mars forward TFLOPS benchmark (real machine).

Measures flash_attn_4_mars forward throughput on a representative shape set
and compares against flash_attn (FA2-Mars) on the same shapes. Both run the
real kernels on the same GPU; numbers are wall-clock medians over repeats.

Run ON a Mars machine (GPU must be free; check `ht-smi` first):

    CUDA_VISIBLE_DEVICES=<free> python mars/tests/bench_fa4_mars.py [--quick]

TFLOPS convention: effective forward FLOPs = 4*B*H*S^2*D for non-causal and
2*B*H*S^2*D for causal (half the tiles are causally masked; both kernels
skip fully-masked KV blocks, so causal time reflects the reduced work).
"""
import argparse
import math
import os
import statistics
import sys
import time

import torch

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_REPO, "fa4"))

os.environ.setdefault("FA4_MARS_CACHE", os.path.expanduser("~/fa4-mars/cache"))

from flash_attn_4_mars import flash_attn_func  # noqa: E402


def _bench(fn, warmup=3, iters=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def _tflops(B, H, S, D, causal):
    flops = (2.0 if causal else 4.0) * B * H * S * S * D
    return flops


def bench_shape(B, H, S, D, dtype, causal, use_fa2, tag):
    dev = "cuda"
    torch.manual_seed(0)
    q = torch.randn(B, S, H, D, device=dev, dtype=dtype)
    k = torch.randn(B, S, H, D, device=dev, dtype=dtype)
    v = torch.randn(B, S, H, D, device=dev, dtype=dtype)
    scale = 1.0 / math.sqrt(D)
    flops = _tflops(B, H, S, D, causal)

    results = {}
    t = _bench(lambda: flash_attn_func(q, k, v, softmax_scale=scale,
                                       causal=causal))
    results["fa4"] = flops / t / 1e12
    if use_fa2:
        from flash_attn import flash_attn_func as fa2_func
        t2 = _bench(lambda: fa2_func(q, k, v, softmax_scale=scale,
                                     causal=causal))
        results["fa2"] = flops / t2 / 1e12
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="smaller shape set")
    ap.add_argument("--no-fa2", action="store_true",
                    help="skip the FA2 comparison")
    ap.add_argument("--bf16", action="store_true", help="also run bf16")
    args = ap.parse_args()

    assert torch.cuda.is_available()
    print(f"torch {torch.__version__}  device Mars GPU")
    print(f"FA4 cache: {os.environ.get('FA4_MARS_CACHE')}")
    print(f"tile env: M={os.environ.get('FA4_TILE_M', '64')} "
          f"N={os.environ.get('FA4_TILE_N', '64')} "
          f"W={os.environ.get('FA4_NUM_WARPS', '4')} "
          f"S={os.environ.get('FA4_STAGES', 'auto')}")

    use_fa2 = not args.no_fa2
    shapes = []
    seqs = (1024, 2048, 4096) if not args.quick else (1024, 2048)
    for D in (64, 128):
        for S in seqs:
            for causal in (False, True):
                shapes.append((1, 8, S, D, torch.float16, causal))
    if args.bf16:
        for D in (64, 128):
            shapes.append((1, 8, 2048, D, torch.bfloat16, False))
            shapes.append((1, 8, 2048, D, torch.bfloat16, True))

    hdr = f"{'shape':<28} {'fa4 TFLOPS':>11}" + (" {'fa2 TFLOPS':>11} {'fa4/fa2':>8}" if use_fa2 else "")
    print("\n" + hdr)
    print("-" * len(hdr))
    rows = []
    for (B, H, S, D, dtype, causal) in shapes:
        name = f"B{B} H{H} S{S} D{D} {'causal' if causal else 'dense'} {str(dtype).split('.')[-1]}"
        try:
            r = bench_shape(B, H, S, D, dtype, causal, use_fa2, name)
        except Exception as e:
            print(f"{name:<28} ERROR: {str(e)[:60]}")
            continue
        line = f"{name:<28} {r['fa4']:>11.2f}"
        if use_fa2 and "fa2" in r:
            line += f" {r['fa2']:>11.2f} {r['fa4'] / r['fa2']:>8.2f}"
        print(line, flush=True)
        rows.append((name, r))

    # summary
    if rows:
        best = max(rows, key=lambda x: x[1]["fa4"])
        print(f"\nbest fa4: {best[0]} -> {best[1]['fa4']:.2f} TFLOPS")
        if use_fa2:
            fa2s = [r["fa2"] for _, r in rows if "fa2" in r]
            if fa2s:
                print(f"fa2 range: {min(fa2s):.2f} - {max(fa2s):.2f} TFLOPS")


if __name__ == "__main__":
    main()