"""scheduler — get_scheduler_metadata (documented stub).

FA4's varlen/persistent tile schedulers need split-KV scheduling metadata
(num_splits > 1, tile cumsums, block lists). The Mars kernel runs unsplit
(num_splits = 1) with a plain blockIdx mapping, so there is no scheduler
metadata to produce. This stub documents the gap instead of fabricating
tensors (honest failure beats silent misbehavior).
"""
from __future__ import annotations

__all__ = ["get_scheduler_metadata"]


def get_scheduler_metadata(*args, **kwargs):
    raise NotImplementedError(
        "flash_attn_4_mars: get_scheduler_metadata is a stub — split-KV "
        "scheduling (num_splits > 1) and persistent varlen tile schedulers "
        "are not implemented on Mars. The kernel runs unsplit "
        "(num_splits=1) with a direct blockIdx mapping; flash_attn_combine "
        "is available for externally split partials. See fa4/README.md "
        "(API coverage).")