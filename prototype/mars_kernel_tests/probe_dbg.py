#!/usr/bin/env python3
"""Debug probe: trace row_max/row_sum per n_block vs torch-computed expectation."""
import ctypes, math, torch

lib = ctypes.CDLL("./libattn_v1.so")
fn = lib.run_attn_fwd_64x64_d64_4w
fn.restype = ctypes.c_int
fn.argtypes = [ctypes.c_void_p]*4 + [ctypes.c_int, ctypes.c_int,
                                   ctypes.c_float, ctypes.c_void_p,
                                   ctypes.c_void_p, ctypes.c_void_p]

torch.manual_seed(0)
B, H, S, D = 1, 1, 128, 64
BN = 64
NB = S // BN
Q = torch.randn(B, H, S, D, device="cuda", dtype=torch.float16)
K = torch.randn(B, H, S, D, device="cuda", dtype=torch.float16)
V = torch.randn(B, H, S, D, device="cuda", dtype=torch.float16)
O = torch.zeros(B, H, S, D, device="cuda", dtype=torch.float16)
scale = 1.0 / math.sqrt(D)
s2 = scale * math.log2(math.e)

dbg = torch.zeros(B * 2 * NB * 128, device="cuda", dtype=torch.float32)
dbg2 = torch.zeros(B * 2 * NB * 8, device="cuda", dtype=torch.float32)
rc = fn(Q.data_ptr(), K.data_ptr(), V.data_ptr(), O.data_ptr(),
        S, B * H, s2, torch.cuda.current_stream().cuda_stream,
        dbg.data_ptr(), dbg2.data_ptr())
torch.cuda.synchronize()
print("rc", rc)

# torch expectation: raw scores (no scale), per-row max/sum per block
raw = (Q.float() @ K.float().transpose(-1, -2)).cpu()  # [B,H,S,S]
dbg = dbg.view(B, 2, NB, 64, 2).cpu()  # [bh][m_tile][n_block][row][2]
dbg2 = dbg2.view(B, 2, NB, 8).cpu()

print("== dbg2 checkpoints (smemK0, smemQ0, accS000, branch, smemP0, smemVT0) ==")
for mt in range(2):
    for nb in range(NB):
        d = dbg2[0, mt, nb]
        exp_k = K.float().cpu()[0, 0, nb * 64, 0].item()
        exp_q = Q.float().cpu()[0, 0, mt * 64, 0].item()
        exp_s = raw[0, 0, mt * 64, nb * 64].item()
        exp_v = V.float().cpu()[0, 0, nb * 64, 0].item()
        print(f"mt{mt} nb{nb}: smemK0={d[0].item():+.4f}(exp {exp_k:+.4f}) "
              f"smemQ0={d[1].item():+.4f}(exp {exp_q:+.4f}) "
              f"accS000={d[2].item():+.4f}(exp {exp_s:+.4f}) "
              f"branch={d[3].item():.0f} smemP0={d[4].item():+.4f} smemVT0={d[5].item():+.4f}(expV {exp_v:+.4f})")

mismatch = 0
for bh in range(B):
    for mt in range(2):
        rows = slice(mt * 64, (mt + 1) * 64)
        m_prev = torch.full((64,), float("-inf"))
        l_prev = torch.zeros(64)
        for nb in range(NB):
            sb = raw[bh, 0, rows, nb * 64:(nb + 1) * 64]  # [64, 64] raw
            bmax = sb.max(dim=-1).values
            m_new = torch.maximum(m_prev, bmax)
            p = torch.exp((sb - m_new.unsqueeze(1)) * scale)
            rsum = p.sum(dim=-1)
            rescale = torch.exp((m_prev - m_new) * scale)
            rescale = torch.where(m_prev == float("-inf"), torch.zeros(64), rescale)
            l_new = l_prev * rescale + rsum
            k_rm = dbg[bh, mt, nb, :, 0]
            k_ls = dbg[bh, mt, nb, :, 1]
            d_rm = (k_rm - m_new).abs().max().item()
            d_ls = (k_ls - l_new).abs().max().item()
            flag = "OK " if (d_rm < 1e-2 and d_ls < 1e-1) else "BAD"
            if flag == "BAD":
                mismatch += 1
            print(f"{flag} bh{bh} mt{mt} nb{nb}: d_row_max={d_rm:.3e} d_row_sum={d_ls:.3e}"
                  f"  (kernel l={k_ls[:3].tolist()} ref l={l_new[:3].tolist()})")
            m_prev, l_prev = m_new, l_new
print("mismatches:", mismatch)