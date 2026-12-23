#!/usr/bin/env python
"""FA4-on-Mars real-machine correctness gate.

Validates flash_attn_4_mars (real hctlass/cute kernels on Mars GPU via the
mars_hctlass_dsl codegen path — no FA2/vendor routing) against an fp32
reference across the supported feature matrix.

Run ON a Mars machine (GPU must be free; check `ht-smi` first):

    CUDA_VISIBLE_DEVICES=<free> python mars/tests/test_fa4_mars.py [--smoke]

--smoke runs the bring-up subset (D=64 fp16 dense/causal only).
Compile cache: $FA4_MARS_CACHE (default ~/fa4-mars/cache).
"""
import argparse
import math
import os
import sys
import time

import torch

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_REPO, "fa4"))

os.environ.setdefault("FA4_MARS_CACHE",
                      os.path.expanduser("~/fa4-mars/cache"))

from flash_attn_4_mars import (flash_attn_combine, flash_attn_func,  # noqa: E402
                               flash_attn_qkvpacked_func,
                               flash_attn_varlen_func, resolve_window)

# Tolerances (measured baselines in fa4/README.md / mars/reports/):
#   fp16: observed max|diff| ~3e-4 (D=64/128) -> gate 5e-3
#   bf16: 8-bit mantissa output rounding -> relative gate 2e-2
#   LSE:  fp32, observed ~5e-7 -> gate 1e-3
TOL_FP16 = 5e-3
TOL_BF16_REL = 2e-2
TOL_LSE = 1e-3

_PASS, _FAIL = [], []


def _log(ok, name, detail):
    (_PASS if ok else _FAIL).append(name)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


# ----------------------------------------------------------------------
# fp32 reference
# ----------------------------------------------------------------------

def ref_attn(q, k, v, scale, causal=False, win=None, softcap=0.0):
    """q [B,Sq,H,D], k/v [B,Sk,H,D] (GQA: k/v may have fewer heads).
    Returns (o, lse) fp32, natural-log lse."""
    B, Sq, H, D = q.shape
    Sk = k.shape[1]
    Hkv = k.shape[2]
    qf = q.float()
    s = torch.zeros(B, H, Sq, Sk, device=q.device, dtype=torch.float32)
    for h in range(H):
        hkv = (h * Hkv) // H
        sh = torch.matmul(qf[:, :, h, :], k.float()[:, :, hkv, :].transpose(-1, -2))
        s[:, h] = sh * scale
    if softcap > 0:
        s = softcap * torch.tanh(s / softcap)
    if causal or win is not None:
        qi = torch.arange(Sq, device=q.device)[:, None]
        ki = torch.arange(Sk, device=q.device)[None, :]
        off = Sk - Sq
        mask = torch.zeros(Sq, Sk, device=q.device, dtype=torch.bool)
        if causal:
            mask = ki <= qi + off
        if win is not None:
            wl, wr = win
            lo = qi + off - (wl if wl is not None else Sq + Sk)
            hi = qi + off + (wr if wr is not None else Sq + Sk)
            wmask = (ki >= lo) & (ki <= hi)
            mask = mask & wmask if causal else wmask
        s = s.masked_fill(~mask[None, None], float("-inf"))
    lse = torch.logsumexp(s, dim=-1)
    p = torch.softmax(s, dim=-1)
    p = torch.nan_to_num(p, nan=0.0)
    o = torch.zeros(B, Sq, H, D, device=q.device, dtype=torch.float32)
    for h in range(H):
        hkv = (h * Hkv) // H
        o[:, :, h, :] = torch.matmul(p[:, h], v.float()[:, :, hkv, :])
    return o, lse


# ----------------------------------------------------------------------
# dense cases
# ----------------------------------------------------------------------

def run_case(name, B, H, S, D, dtype, causal=False, win=None, softcap=0.0,
             lse=False, gqa=False, cross_k=None, seed=0):
    torch.manual_seed(seed)
    Sk = cross_k if cross_k is not None else S
    Hkv = max(1, H // 4) if gqa else H
    dev = "cuda"
    q = torch.randn(B, S, H, D, device=dev, dtype=dtype)
    k = torch.randn(B, Sk, Hkv, D, device=dev, dtype=dtype)
    v = torch.randn(B, Sk, Hkv, D, device=dev, dtype=dtype)
    scale = 1.0 / math.sqrt(D)
    t0 = time.time()
    res = flash_attn_func(q, k, v, softmax_scale=scale, causal=causal,
                          window_size=win if win is not None else (None, None),
                          softcap=softcap, return_lse=lse)
    torch.cuda.synchronize()
    dt = time.time() - t0
    o, lse_out = (res if lse else (res, None))
    # resolve window exactly as FA4 (the kernel path does), then reference
    is_c_r, is_l_r, wl, wr = resolve_window(
        causal, win if win is not None else (None, None))
    o_ref, lse_ref = ref_attn(q, k, v, scale, causal=is_c_r,
                              win=(wl, wr) if is_l_r else None,
                              softcap=softcap)
    d_o = (o.float() - o_ref).abs().max().item()
    ok = d_o <= (TOL_BF16_REL * max(1.0, o_ref.abs().max().item())
                 if dtype == torch.bfloat16 else TOL_FP16)
    detail = f"max|diff O|={d_o:.3e} ({dt*1e3:.0f} ms)"
    if lse:
        d_lse = (lse_out - lse_ref).abs().max().item()
        ok = ok and d_lse <= TOL_LSE
        detail += f" max|diff LSE|={d_lse:.3e}"
    _log(ok, name, detail)


def run_gqa_case(name, B, H, Hkv, S, D, dtype, causal=False, seed=0):
    torch.manual_seed(seed)
    dev = "cuda"
    q = torch.randn(B, S, H, D, device=dev, dtype=dtype)
    k = torch.randn(B, S, Hkv, D, device=dev, dtype=dtype)
    v = torch.randn(B, S, Hkv, D, device=dev, dtype=dtype)
    scale = 1.0 / math.sqrt(D)
    o = flash_attn_func(q, k, v, softmax_scale=scale, causal=causal)
    torch.cuda.synchronize()
    o_ref, _ = ref_attn(q, k, v, scale, causal=causal)
    d_o = (o.float() - o_ref).abs().max().item()
    ok = d_o <= (TOL_BF16_REL if dtype == torch.bfloat16 else TOL_FP16)
    _log(ok, name, f"GQA Hq={H} Hkv={Hkv} max|diff O|={d_o:.3e}")


def run_varlen_case(name, lengths, D, dtype, causal=False, lse=False,
                    gqa=False, softcap=0.0, seed=0):
    torch.manual_seed(seed)
    dev = "cuda"
    B = len(lengths)
    total_q = sum(lengths)
    H = 4
    Hkv = max(1, H // 2) if gqa else H
    q = torch.randn(total_q, H, D, device=dev, dtype=dtype)
    k = torch.randn(total_q, Hkv, D, device=dev, dtype=dtype)
    v = torch.randn(total_q, Hkv, D, device=dev, dtype=dtype)
    cu = torch.tensor([0] + list(torch.cumsum(torch.tensor(lengths), 0)),
                      device=dev, dtype=torch.int32)
    max_s = max(lengths)
    scale = 1.0 / math.sqrt(D)
    res = flash_attn_varlen_func(q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu,
                                 max_seqlen_q=max_s, max_seqlen_k=max_s,
                                 softmax_scale=scale, causal=causal,
                                 softcap=softcap, return_lse=lse)
    torch.cuda.synchronize()
    o, lse_out = (res if lse else (res, None))
    # reference: per-batch dense
    o_ref = torch.zeros_like(o, dtype=torch.float32)
    lse_ref = torch.zeros(H, total_q, device=dev, dtype=torch.float32)
    for b, L in enumerate(lengths):
        lo = sum(lengths[:b])
        qb4 = q[lo:lo + L][None]  # [1, L, H, D] (ref_attn expects [B,S,H,D])
        kb4 = k[lo:lo + L][None]
        vb4 = v[lo:lo + L][None]
        ob, lb = ref_attn(qb4, kb4, vb4, scale, causal=causal,
                          softcap=softcap)
        o_ref[lo:lo + L] = ob[0]
        if lse:
            lse_ref[:, lo:lo + L] = lb[0]  # lb is [B, H, S] -> lb[0] = [H, L]
    d_o = (o.float() - o_ref).abs().max().item()
    ok = d_o <= (TOL_BF16_REL if dtype == torch.bfloat16 else TOL_FP16)
    detail = f"lengths={lengths} max|diff O|={d_o:.3e}"
    if lse:
        d_lse = (lse_out - lse_ref).abs().max().item()
        ok = ok and d_lse <= TOL_LSE
        detail += f" max|diff LSE|={d_lse:.3e}"
    _log(ok, name, detail)


def run_qkvpacked_case(name, B, H, S, D, dtype, causal=False, seed=0):
    torch.manual_seed(seed)
    dev = "cuda"
    qkv = torch.randn(B, S, 3, H, D, device=dev, dtype=dtype)
    scale = 1.0 / math.sqrt(D)
    o = flash_attn_qkvpacked_func(qkv, softmax_scale=scale, causal=causal)
    torch.cuda.synchronize()
    q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
    o_ref, _ = ref_attn(q, k, v, scale, causal=causal)
    d_o = (o.float() - o_ref).abs().max().item()
    ok = d_o <= (TOL_BF16_REL if dtype == torch.bfloat16 else TOL_FP16)
    _log(ok, name, f"max|diff O|={d_o:.3e}")


def run_combine_case(name, seed=0):
    """Synthetic split-KV combine check (fp32 partials, exact splits)."""
    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    B, H, D, ns = 2, 2, 32, 3
    S = 63                      # divisible: 3 x 21
    chunk = S // ns
    q = torch.randn(B, S, H, D, device=dev)
    k = torch.randn(B, S, H, D, device=dev)
    v = torch.randn(B, S, H, D, device=dev)
    scale = 1.0 / math.sqrt(D)
    # split KV into ns chunks; per-chunk normalized partial + lse
    out_partial, lse_partial = [], []
    for i in range(ns):
        lo, hi = i * chunk, (i + 1) * chunk
        s = torch.einsum("bqhd,bkhd->bhqk", q.float(), k.float()[:, lo:hi]) * scale
        lse_i = torch.logsumexp(s, dim=-1)          # (B, H, chunk)
        p = torch.softmax(s, dim=-1)
        o_i = torch.einsum("bhqk,bkhd->bqhd", p, v.float()[:, lo:hi])
        out_partial.append(o_i)
        lse_partial.append(lse_i.transpose(1, 2))   # (B, chunk, H)
    op = torch.stack(out_partial)                   # (ns, B, S, H, D)
    lp = torch.stack(lse_partial)                   # (ns, B, S, H)
    o_c, lse_c = flash_attn_combine(op, lp, return_lse=True)
    # reference full attention
    s_full = torch.einsum("bqhd,bkhd->bhqk", q.float(), k.float()) * scale
    lse_ref = torch.logsumexp(s_full, dim=-1)       # (B, H, S)
    o_ref = torch.einsum("bhqk,bkhd->bqhd", torch.softmax(s_full, dim=-1),
                         v.float())
    d_o = (o_c.float() - o_ref).abs().max().item()
    # lse_c is (B, H, S) (FA4 convention: transposed view over (B, S, H))
    d_lse = (lse_c.float() - lse_ref).abs().max().item()
    ok = d_o < 1e-4 and d_lse < 1e-3
    _log(ok, name, f"max|diff O|={d_o:.3e} max|diff LSE|={d_lse:.3e}")


def run_gate_cases():
    """Unsupported-feature gates must raise with a reason."""
    from flash_attn_4_mars import interface as iface
    dev = "cuda"
    q = torch.randn(1, 64, 4, 64, device=dev, dtype=torch.float16)
    gates = [
        ("qv", lambda: flash_attn_func(q, q, q, qv=torch.randn(1, 64, 1, 64, device=dev, dtype=torch.float16))),
        ("learnable_sink", lambda: flash_attn_func(q, q, q, learnable_sink=torch.zeros(4, device=dev))),
        ("num_splits", lambda: flash_attn_func(q, q, q, num_splits=2)),
        ("pack_gqa", lambda: flash_attn_func(q, q, q, pack_gqa=True)),
        ("score_mod", lambda: flash_attn_func(q, q, q, score_mod=lambda *a: a)),
        ("mask_mod", lambda: flash_attn_func(q, q, q, mask_mod=lambda *a: True)),
        ("fp32 dtype", lambda: flash_attn_func(q.float(), q.float(), q.float())),
    ]
    ok_all = True
    for name, fn in gates:
        try:
            fn()
            _log(False, f"gate:{name}", "did NOT raise")
            ok_all = False
        except (NotImplementedError, ValueError) as e:
            _log(True, f"gate:{name}", f"raised: {str(e)[:80]}")
    # deterministic accepted (forward no-op)
    try:
        flash_attn_func(q, q, q, deterministic=True)
        _log(True, "gate:deterministic", "accepted (forward no-op)")
    except Exception as e:
        _log(False, "gate:deterministic", f"unexpectedly raised: {e}")
        ok_all = False
    return ok_all


# ----------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help="bring-up subset only")
    args = ap.parse_args()

    assert torch.cuda.is_available(), "Mars GPU required"
    print(f"torch {torch.__version__}  device Mars GPU")
    t_start = time.time()

    f16, bf16 = torch.float16, torch.bfloat16

    if args.smoke:
        # bring-up: first compile + minimal dense checks
        run_case("smoke D64 fp16 dense S=64", 1, 4, 64, 64, f16)
        run_case("smoke D64 fp16 causal S=128", 1, 4, 128, 64, f16, causal=True)
        run_case("smoke D64 fp16 dense S=192 (tail)", 1, 2, 192, 64, f16)
    else:
        # --- dense fp16 D=64 ---
        run_case("D64 fp16 dense (1,4,64)", 1, 4, 64, 64, f16)
        run_case("D64 fp16 dense (2,2,128)", 2, 2, 128, 64, f16)
        run_case("D64 fp16 dense (1,8,256)", 1, 8, 256, 64, f16)
        run_case("D64 fp16 dense (1,2,512)", 1, 2, 512, 64, f16)
        run_case("D64 fp16 dense (2,4,1024)", 2, 4, 1024, 64, f16)
        run_case("D64 fp16 causal (1,4,256)", 1, 4, 256, 64, f16, causal=True)
        run_case("D64 fp16 causal (2,2,1024)", 2, 2, 1024, 64, f16, causal=True)
        run_case("D64 fp16 dense S=100 (tail)", 1, 2, 100, 64, f16)
        run_case("D64 fp16 causal S=100 (tail)", 1, 2, 100, 64, f16, causal=True)
        run_case("D64 fp16 dense S=192 (tail)", 1, 2, 192, 64, f16)
        # --- dense fp16 D=128 ---
        run_case("D128 fp16 dense (1,4,256)", 1, 4, 256, 128, f16)
        run_case("D128 fp16 causal (1,2,512)", 1, 2, 512, 128, f16, causal=True)
        # --- bf16 ---
        run_case("D64 bf16 dense (1,4,256)", 1, 4, 256, 64, bf16)
        run_case("D64 bf16 causal (1,4,256)", 1, 4, 256, 64, bf16, causal=True)
        run_case("D128 bf16 dense (1,2,256)", 1, 2, 256, 128, bf16)
        # --- LSE ---
        run_case("D64 fp16 dense +LSE (1,4,256)", 1, 4, 256, 64, f16, lse=True)
        run_case("D64 fp16 causal +LSE (1,4,256)", 1, 4, 256, 64, f16,
                 causal=True, lse=True)
        run_case("D128 fp16 dense +LSE (1,2,256)", 1, 2, 256, 128, f16, lse=True)
        # --- sliding window ---
        run_case("D64 fp16 win=(64,None) (1,4,256)", 1, 4, 256, 64, f16,
                 win=(64, None))
        run_case("D64 fp16 win=(None,32) (1,4,256)", 1, 4, 256, 64, f16,
                 win=(None, 32))
        run_case("D64 fp16 win=(64,32) (1,4,256)", 1, 4, 256, 64, f16,
                 win=(64, 32))
        run_case("D64 fp16 win=(0,0) diag (1,2,128)", 1, 2, 128, 64, f16,
                 win=(0, 0))
        run_case("D64 fp16 win=(-1,0)==causal (1,4,256)", 1, 4, 256, 64, f16,
                 win=(-1, 0))
        # --- softcap ---
        run_case("D64 fp16 softcap=15 dense (1,4,256)", 1, 4, 256, 64, f16,
                 softcap=15.0)
        run_case("D64 fp16 softcap=50 causal (1,4,256)", 1, 4, 256, 64, f16,
                 causal=True, softcap=50.0)
        run_case("D128 fp16 softcap=30 dense (1,2,256)", 1, 2, 256, 128, f16,
                 softcap=30.0)
        # --- GQA ---
        run_gqa_case("D64 fp16 GQA Hq=8 Hkv=2 dense", 1, 8, 2, 256, 64, f16)
        run_gqa_case("D64 fp16 GQA Hq=8 Hkv=2 causal", 1, 8, 2, 256, 64, f16,
                     causal=True)
        # --- cross attention (Sq != Sk) ---
        run_case("D64 fp16 cross Sq=128 Sk=256", 1, 4, 128, 64, f16,
                 cross_k=256)
        run_case("D64 fp16 cross causal Sq=128 Sk=256", 1, 4, 128, 64, f16,
                 causal=True, cross_k=256)
        # --- qkvpacked ---
        run_qkvpacked_case("D64 fp16 qkvpacked (1,4,256)", 1, 4, 256, 64, f16)
        run_qkvpacked_case("D64 fp16 qkvpacked causal (1,4,128)", 1, 4, 128,
                           64, f16, causal=True)
        # --- varlen ---
        run_varlen_case("D64 fp16 varlen [37,128,256]", [37, 128, 256], 64, f16)
        run_varlen_case("D64 fp16 varlen causal [64,192,100]", [64, 192, 100],
                        64, f16, causal=True)
        run_varlen_case("D128 fp16 varlen [128,256]", [128, 256], 128, f16)
        run_varlen_case("D64 fp16 varlen +LSE [37,128]", [37, 128], 64, f16,
                        lse=True)
        run_varlen_case("D64 fp16 varlen GQA [100,200]", [100, 200], 64, f16,
                        gqa=True)
        run_varlen_case("D64 fp16 varlen softcap=15 [64,128]", [64, 128], 64,
                        f16, softcap=15.0)
        # --- combine (CPU-ok) ---
        run_combine_case("combine split-KV merge (3 splits)")
        # --- gates ---
        run_gate_cases()

    n_pass, n_fail = len(_PASS), len(_FAIL)
    print(f"\n{n_pass}/{n_pass + n_fail} PASS "
          f"({time.time() - t_start:.0f}s)")
    if _FAIL:
        print("FAILED:", ", ".join(_FAIL))
    sys.exit(0 if n_fail == 0 else 1)


if __name__ == "__main__":
    main()