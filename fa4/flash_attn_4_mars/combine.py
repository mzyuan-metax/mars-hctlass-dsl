"""combine — flash_attn_combine with upstream FA4 semantics (pure torch).

Merges split-KV partial outputs + partial LSEs into one output. The Mars
kernel runs unsplit (num_splits=1), but this utility is provided for
externally split computations and matches the upstream contract:

  * out_partial: (num_splits, B, S, H, D) dense | (num_splits, total_q, H, D)
    varlen — per-split **normalized** outputs.
  * lse_partial: (ns, B, S, H) dense | (ns, H, total_q) varlen — per-split
    natural-log logsumexp (fp32).
  * merge per row: m = max_s lse_s;  S = Σ exp(lse_s - m);
    lse = m + log S;  out = Σ exp(lse_s - lse) · out_s.
  * rows whose LSEs are all -inf: out = 0, lse = -inf.

Returned lse follows the FA4 convention: dense (B, H, S) — a transposed view
over (B, S, H) physical memory like the upstream kernel — or varlen
(H, total_q).
"""
from __future__ import annotations

from typing import Optional, Tuple

__all__ = ["flash_attn_combine"]

_NINF = float("-inf")


def flash_attn_combine(out_partial, lse_partial, out=None, out_dtype=None,
                       cu_seqlens=None, seqused=None, virtual_batch_idx=None,
                       return_lse: bool = True):
    import torch

    assert out_partial.dim() in (4, 5), \
        "out_partial must have 4 (varlen) or 5 (dense) dimensions"
    is_varlen = out_partial.dim() == 4
    # upstream FA4 contract: lse_partial is (ns, B, S, H) for dense (one rank
    # less than out_partial) and (ns, H, total_q) for varlen.
    assert lse_partial.dim() == (3 if is_varlen else 4), \
        "lse_partial must be (ns,B,S,H) dense / (ns,H,total_q) varlen"
    device = out_partial.device
    if out_dtype is None:
        out_dtype = out_partial.dtype

    if is_varlen:
        num_splits, total_q, num_heads, head_size = out_partial.shape
        batch_size, seqlen = 1, total_q
    else:
        (num_splits, batch_size, seqlen, num_heads,
         head_size) = out_partial.shape

    # ---- LSE merge (fp32) ----
    lp = lse_partial.float()
    m = lp.amax(dim=0)                                    # per-row max
    # Safe shift: all--inf rows get m_safe = 0; every split LSE is -inf
    # there, so exp(-inf - 0) = 0 and the row stays zeroed/-inf below.
    m_safe = torch.where(m == _NINF, torch.zeros_like(m), m)
    w = torch.exp(lp - m_safe.unsqueeze(0))               # (ns, ...)
    s = w.sum(dim=0)                                      # per-row sum
    s_safe = torch.where(s > 0, s, torch.ones_like(s))
    wn = w / s_safe.unsqueeze(0)                          # normalized weights
    lse = torch.where(s > 0, m + torch.log(s_safe),
                      torch.full_like(m, _NINF))

    # ---- weighted sum of partial outputs ----
    op = out_partial.float()
    if is_varlen:
        # wn (ns, H, Q); op (ns, Q, H, D) -> acc (Q, H, D)
        # explicit broadcast-sum (works on the Mars torch einsum impl, which
        # does not preserve the requested output-axis permutation)
        acc = (wn.permute(0, 2, 1).unsqueeze(-1) * op).sum(dim=0)
        if out is None:
            out = torch.empty(total_q, num_heads, head_size,
                              dtype=out_dtype, device=device)
        out.copy_(acc.to(out_dtype))
        lse_out = lse                                     # (H, total_q)
    else:
        # wn (ns, B, S, H); op (ns, B, S, H, D) -> acc (B, S, H, D)
        # explicit broadcast-sum (see varlen note: Mars torch einsum reorders
        # output axes, so avoid it here)
        acc = (wn.unsqueeze(-1) * op).sum(dim=0)
        if out is None:
            out = torch.empty(batch_size, seqlen, num_heads, head_size,
                              dtype=out_dtype, device=device)
        out.copy_(acc.to(out_dtype))
        lse_out = lse.transpose(-1, -2)                   # (B, H, S) view

    # ---- seqused masking: rows >= seqused[b] are invalid ----
    if seqused is not None:
        su = seqused.to(device=device)
        if is_varlen:
            if cu_seqlens is None:
                raise ValueError("seqused with varlen partials requires "
                                 "cu_seqlens")
            cu = cu_seqlens.to(device=device, dtype=torch.long)
            for b in range(cu.shape[0] - 1):
                lo, hi = int(cu[b]), int(cu[b + 1])
                used = int(su[b]) if su.dim() == 1 else int(su[b].reshape(-1)[0])
                if used < hi - lo:
                    out[lo + used:hi].zero_()
                    lse_out[:, lo + used:hi] = _NINF
        else:
            su2 = su.reshape(batch_size, -1)[:, 0] if su.dim() > 1 else su
            mask = torch.arange(seqlen, device=device)[None, :] >= su2[:, None]
            out[mask.unsqueeze(-1).unsqueeze(-1)].zero_()
            lse_out.masked_fill_(mask.unsqueeze(1), _NINF)  # (B,1,S) on (B,H,S)

    # ---- virtual batch reorder (virtual order -> real order) ----
    if virtual_batch_idx is not None:
        if is_varlen:
            raise NotImplementedError(
                "flash_attn_4_mars: virtual_batch_idx with varlen partials "
                "is not supported")
        vbi = virtual_batch_idx.to(device=device, dtype=torch.long)
        real_out = torch.empty_like(out)
        real_out[vbi] = out
        out = real_out
        if return_lse:
            real_lse = torch.empty_like(lse_out)
            real_lse[vbi] = lse_out
            lse_out = real_lse

    return (out, lse_out) if return_lse else (out, None)