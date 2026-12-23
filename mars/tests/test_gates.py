#!/usr/bin/env python3
"""test_gates.py — DSL feature-gate test suite (runs anywhere; NO GPU needed).

Verifies the backend trait gates + can_implement_attention / KernelSpec
negative & positive paths documented in docs/API_COVERAGE.md:

  * Mars hardware gates: tma/wgmma/mbarrier/cluster/cp_async/pdl/fp8 rejected
    with BackendFeatureError (never silently accepted).
  * Algorithmic roadmap features (varlen/paged_kv/dropout/softcap/pack_gqa/
    split_kv/local): rejected WITH a roadmap reason (not in current codegen).
  * Current codegen features (dense/causal): accepted.
  * can_implement_attention: dtype/head_dim/tile/thread/M-band/smem gates.
  * GemmNT / AttentionForward construction gates.
  * Codegen dtype gates (clean BackendFeatureError, not KeyError).
  * NvidiaCuteBackend reference stub: hardware capability delta only.

Run:  python3 test_gates.py     (exit 0 = all pass)
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from mars_hctlass_dsl import (AttentionForward, Backend, BackendFeatureError,
                              GemmNT, MarsBackend, NvidiaCuteBackend,
                              can_implement_attention, emit_attention_fwd_cu,
                              emit_gemm_nt_cu, get_backend)

PASS = 0
FAIL = 0


def check(cond, label):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  ok   {label}")
    else:
        FAIL += 1
        print(f"  FAIL {label}")


def raises(fn, label, contains=None, exc=BackendFeatureError):
    """Assert fn() raises `exc` (optionally with substring in the message)."""
    global PASS, FAIL
    try:
        fn()
    except exc as e:
        if contains is not None and contains not in str(e):
            FAIL += 1
            print(f"  FAIL {label} (error missing '{contains}': {e})")
        else:
            PASS += 1
            print(f"  ok   {label}")
        return
    except Exception as e:  # wrong exception type
        FAIL += 1
        print(f"  FAIL {label} (raised {type(e).__name__}: {e})")
        return
    FAIL += 1
    print(f"  FAIL {label} (no exception raised)")


be = MarsBackend(arch="htcore1000")
be15 = MarsBackend(arch="htcore1500")

print("== Mars hardware feature gates (reject) ==")
for feat in ("tma", "wgmma", "mbarrier", "cluster", "cp_async", "pdl", "fp8"):
    check(not be.can_implement(feat), f"can_implement('{feat}') == False")
    check(be.capabilities()[feat] is False, f"capabilities['{feat}'] is False")
    raises(lambda f=feat: be.require(f), f"require('{feat}') raises BackendFeatureError")
# fp8 also rejected on the second arch (no constructible Mars arch has fp8)
check(not be15.can_implement("fp8"), "fp8 rejected on htcore1500 too")
raises(lambda: be15.require("fp8"), "htcore1500 require('fp8') raises")

print("== Mars codegen features (accept) ==")
for feat in ("dense", "causal"):
    check(be.can_implement(feat), f"can_implement('{feat}') == True")
    be.require(feat)  # must not raise
    print(f"  ok   require('{feat}') accepted")

print("== Mars algorithmic roadmap features (reject with reason) ==")
for feat in ("varlen", "paged_kv", "dropout", "softcap", "pack_gqa", "split_kv", "local"):
    check(not be.can_implement(feat), f"can_implement('{feat}') == False")
    check(be.is_roadmap(feat), f"is_roadmap('{feat}') == True")
    raises(lambda f=feat: be.require(f), f"require('{feat}') raises w/ roadmap hint",
           contains="roadmap")

print("== Backend construction / registry ==")
raises(lambda: MarsBackend(arch="bogus"), "MarsBackend(arch='bogus') raises ValueError",
       exc=ValueError)
check(get_backend("mars").name == "mars-hctlass", "get_backend('mars')")
check(get_backend("nvidia-cute").arch == "sm90", "get_backend('nvidia-cute') default sm90")
raises(lambda: get_backend("nope"), "get_backend('nope') raises ValueError",
       exc=ValueError)

print("== can_implement_attention matrix ==")
BASE = dict(dtype="float16", head_dim=64, tile_m=64, tile_n=64, num_warps=4)
ok, why = can_implement_attention(be, **BASE)
check(ok, f"baseline accepted ({why})")
ok, why = can_implement_attention(be, is_causal=True, **BASE)
check(ok, "causal accepted")
cases = [
    (dict(BASE, dtype="float8_e4m3"), "fp8 dtype", "unsupported"),
    (dict(BASE, dtype="float32"), "fp32 dtype (no MMA atom)", "MMA atom"),
    (dict(BASE, head_dim=40), "head_dim=40", "multiple of 16"),
    (dict(BASE, head_dim=80), "head_dim=80 (gate-legal, %16)", None),  # gate passes
    (dict(BASE, tile_m=48), "tile_m=48 (not 16*num_warps)", "16*num_warps"),
    (dict(BASE, tile_n=32), "tile_n=32 (gate-legal, %16)", None),  # gate passes
    (dict(BASE, num_warps=17), "17 warps (>1024 threads)", "threads/block"),
    (dict(BASE, varlen=True), "varlen", "roadmap"),
    (dict(BASE, paged_kv=True), "paged_kv", "roadmap"),
    (dict(BASE, requested_features=("tma",)), "requested tma", "not available"),
    (dict(BASE, requested_features=("wgmma", "mbarrier")), "requested wgmma+mbarrier", "not available"),
    (dict(BASE, requested_features=("causal",)), "requested causal", None),  # accepted
    (dict(BASE, tile_m=256, tile_n=256, num_warps=16), "smem overflow (256x256 D64, 16 warps)", "smem estimate"),
]
for kw, label, needle in cases:
    ok, why = can_implement_attention(be, **kw)
    if needle is None:
        check(ok, f"{label}: accepted")
    else:
        check(not ok and needle in why, f"{label}: rejected w/ '{needle}' ({why})")

print("== GemmNT construction gates ==")
g = GemmNT(backend=be, tile_m=64, tile_n=64, tile_k=32, num_warps=4, dtype="float16")
check(g.config["smem_bytes"] == (64 + 64) * 32 * 2, "GemmNT smem estimate (A+B tiles)")
raises(lambda: GemmNT(backend=be, tile_m=64, tile_n=64, tile_k=24, num_warps=4),
       "tile_k=24 rejected", contains="multiple of 16")
raises(lambda: GemmNT(backend=be, tile_m=128, tile_n=64, tile_k=32, num_warps=4),
       "tile_m=128 w/ 4 warps rejected (M-band)", contains="16*num_warps")
raises(lambda: GemmNT(backend=be, tile_m=64, tile_n=128, tile_k=32, num_warps=4),
       "rectangular 64x128 rejected (gmem copy tiling)", contains="gmem tiled")
# the 8-warp 128x128 config is the validated large-tile config:
g8 = GemmNT(backend=be, tile_m=128, tile_n=128, tile_k=32, num_warps=8, dtype="float16")
check(g8.config["num_threads"] == 512, "GemmNT 8-warp config accepted (128x128x32)")
gbf = GemmNT(backend=be, tile_m=64, tile_n=64, tile_k=32, num_warps=4, dtype="bfloat16")
check(gbf.config["dtype"] == "bfloat16", "GemmNT bf16 config accepted")
raises(lambda: GemmNT(backend=be, dtype="float8_e4m3"), "fp8 dtype rejected (no MMA atom)")
raises(lambda: GemmNT(backend=be, dtype="float32"), "fp32 dtype rejected (no MMA atom)")
raises(lambda: GemmNT(backend=be, tile_m=1024, tile_n=1024, tile_k=32, num_warps=64),
       "thread-count overflow rejected")

print("== AttentionForward construction gates ==")
a = AttentionForward(backend=be, head_dim=64, tile_m=64, tile_n=64, num_warps=4,
                     dtype="float16", is_causal=False)
check(a.config["num_threads"] == 256, "AttentionForward baseline accepted")
raises(lambda: AttentionForward(backend=be, requested_features=("tma",)),
       "AttentionForward requested tma rejected", contains="tma")
raises(lambda: AttentionForward(backend=be, requested_features=("wgmma",)),
       "AttentionForward requested wgmma rejected")
raises(lambda: AttentionForward(backend=be, head_dim=40), "AttentionForward head_dim=40 rejected")
raises(lambda: AttentionForward(backend=be, dtype="float8_e4m3"), "AttentionForward fp8 rejected")
a_d128 = AttentionForward(backend=be, head_dim=128, tile_m=64, tile_n=64, num_warps=4)
check(a_d128.config["smem_bytes"] <= be.max_smem_bytes, "AttentionForward D=128 smem within budget")
a_bn128 = AttentionForward(backend=be, head_dim=64, tile_m=64, tile_n=128, num_warps=4)
check(a_bn128.config["smem_bytes"] <= be.max_smem_bytes, "AttentionForward BN=128 smem within budget")
raises(lambda: AttentionForward(backend=be, head_dim=64, tile_m=64, tile_n=256, num_warps=4),
       "AttentionForward BN=256 smem overflow rejected", contains="smem")

print("== Codegen dtype gates ==")
raises(lambda: emit_gemm_nt_cu(be, dtype="float32"), "emit_gemm_nt_cu fp32 rejected")
raises(lambda: emit_gemm_nt_cu(be, dtype="float8_e4m3"), "emit_gemm_nt_cu fp8 rejected")
raises(lambda: emit_attention_fwd_cu(be, dtype="float8_e5m2"), "emit_attention_fwd_cu fp8 rejected")
raises(lambda: emit_gemm_nt_cu(NvidiaCuteBackend(), dtype="float16"),
       "emit on Nvidia stub raises NotImplementedError", exc=NotImplementedError)
src16 = emit_gemm_nt_cu(be, dtype="float16")
srcbf = emit_gemm_nt_cu(be, dtype="bfloat16")
check("HPCC_16x16x16_F32F16F16F32" in src16, "gemm fp16 uses f16 atom")
check("HPCC_16x16x16_F32BF16BF16F32" in srcbf, "gemm bf16 uses bf16 atom")
check("hctlass::bfloat16_t" in srcbf, "gemm bf16 element type")
check('extern "C"' in src16 and "hcGetLastError" in src16, "gemm launcher contract")
src_a = emit_attention_fwd_cu(be, dtype="float16", is_causal=True)
check("quad_max" in src_a and "quad_sum" in src_a, "attn 64-lane quad reductions")
check("constexpr bool kIs_causal" in src_a and "4, true>" in src_a,
      "attn causal template arg instantiated")

print("== NvidiaCuteBackend reference stub (hardware delta only) ==")
nv90 = NvidiaCuteBackend(arch="sm90")
nv80 = NvidiaCuteBackend(arch="sm80")
for feat in ("tma", "wgmma", "cluster", "pdl", "fp8", "mbarrier", "cp_async"):
    check(nv90.capabilities()[feat] is True, f"sm90 caps['{feat}'] True")
check(nv80.capabilities()["tma"] is False, "sm80 caps['tma'] False")
check(nv80.capabilities()["wgmma"] is False, "sm80 caps['wgmma'] False")
check(nv80.capabilities()["cp_async"] is True, "sm80 caps['cp_async'] True")
# stub ships no codegen: can_implement (codegen gate) is empty by design
check(nv90.codegen_features == (), "sm90 stub codegen_features empty")
check(not nv90.can_implement("tma"), "stub can_implement('tma') False (no codegen)")
check(nv90.warp_size == 32 and be.warp_size == 64, "warp size delta 32 vs 64")

print(f"\n{PASS}/{PASS + FAIL} gate checks PASS")
sys.exit(0 if FAIL == 0 else 1)
