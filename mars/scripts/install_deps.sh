#!/usr/bin/env bash
# mars-hctlass-dsl 依赖安装（离线感知）。
# 用法: bash mars/scripts/install_deps.sh [wheelhouse_dir]
# 有本地 wheelhouse 时离线安装（--no-index --find-links），否则回退包索引。
# 依赖清单单一事实源：mars/DEPS.md（torch 需 Mars HTHPCC 构建；htcc/cute/hctlass 随 SDK）。
set -euo pipefail
WHEELHOUSE="${1:-${WHEELHOUSE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/wheelhouse}}"
PYTHON="${PYTHON:-python3}"
if [ -d "$WHEELHOUSE" ] && [ -n "$(ls -A "$WHEELHOUSE" 2>/dev/null)" ]; then
  echo "[install_deps] offline install from wheelhouse: $WHEELHOUSE"
  "$PYTHON" -m pip install --no-index --find-links "$WHEELHOUSE" torch
else
  echo "[install_deps] no wheelhouse found; falling back to package index"
  "$PYTHON" -m pip install torch
fi
if ! "$PYTHON" -c "import torch" 2>/dev/null; then
  echo "[install_deps] WARNING: torch not importable — install the Mars HTHPCC torch build first (see mars/DEPS.md)." >&2
fi
command -v htcc >/dev/null 2>&1 || echo "[install_deps] WARNING: htcc not in PATH — kernel compilation needs the HTHPCC SDK." >&2
echo "[install_deps] done."
