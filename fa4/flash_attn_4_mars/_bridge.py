"""_bridge — locate and re-export the mars_hctlass_dsl prototype package.

The fa4 package reuses the DSL's backend traits and compile/launch runtime
(``mars_hctlass_dsl``, living at ``<repo>/prototype/``). This shim makes the
import work regardless of how the package is loaded (no install step needed):
the repo's ``prototype/`` dir is prepended to ``sys.path`` on first import.
"""
from __future__ import annotations

import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PROTO_DIR = os.path.join(_REPO_ROOT, "prototype")
if os.path.isdir(_PROTO_DIR) and _PROTO_DIR not in sys.path:
    sys.path.insert(0, _PROTO_DIR)

try:
    from mars_hctlass_dsl.backend import (Backend, BackendFeatureError,
                                          MarsBackend)
    from mars_hctlass_dsl.dsl import DType
    from mars_hctlass_dsl.runtime import (CompileError, LocalMarsRuntime,
                                          MarsCompileConfig, load_launcher)
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        f"flash_attn_4_mars requires the mars_hctlass_dsl prototype package "
        f"(expected at {_PROTO_DIR}): {exc}") from exc

__all__ = [
    "Backend", "BackendFeatureError", "MarsBackend", "DType",
    "CompileError", "LocalMarsRuntime", "MarsCompileConfig", "load_launcher",
    "REPO_ROOT", "PROTO_DIR",
]

REPO_ROOT = _REPO_ROOT
PROTO_DIR = _PROTO_DIR