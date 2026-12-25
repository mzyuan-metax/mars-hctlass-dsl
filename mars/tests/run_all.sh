#!/usr/bin/env bash
# mars-hctlass-dsl functional test runner (one-click).
#
# Usage:
#   bash mars/tests/run_all.sh              # gates + GPU suites (GPU1 + flock)
#   DSL_TEST_GPU=0 bash mars/tests/run_all.sh
#   DSL_SKIP_GPU=1 bash mars/tests/run_all.sh   # gates only (GPU-free machine)
#
# Steps (each under timeout; SUMLINE per step; exit 0 = all pass):
#   1 env     probe: python/torch import + GPU visibility + ht-smi
#   2 gates   feature-gate suite (test_gates.py, 105 checks, GPU-free)
#   3 configs DSL config-space suite (test_dsl_configs.py)
#   4 gemm    tiled NT-GEMM vs fp32 torch (test_gemm_v1.py)
#   5 attn    attention fwd full matrix vs reference (test_attn_v1.py)
#
# The package lives at prototype/mars_hctlass_dsl (mars/tests is the
# reproducible copy; its ".." relative depth needs PYTHONPATH=$REPO/prototype,
# which this runner exports). Reference kernels compile via `htcc -x hpcc`.
#
# GPU discipline: CUDA_VISIBLE_DEVICES default 1; flock-serialized on
# $DSL_TEST_LOCK (default /home/test/.gpu-test.lock); ht-smi post-check.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"

# repo-root self-check (relative depth guard)
if [ ! -d "$REPO/prototype/mars_hctlass_dsl" ] || [ ! -d "$REPO/mars/tests" ]; then
    echo "run_all.sh: repo-root self-check FAILED (looked in $REPO)" >&2
    exit 4
fi

# GPU lock (re-exec under flock)
LOCK="${DSL_TEST_LOCK:-/home/test/.gpu-test.lock}"
if [ -z "${DSL_TEST_LOCKED:-}" ] && [ -e "$(dirname "$LOCK")" ] && command -v flock >/dev/null 2>&1; then
    export DSL_TEST_LOCKED=1
    exec flock -w "${DSL_TEST_LOCK_TIMEOUT:-7200}" "$LOCK" bash "$0" "$@"
fi

# environment (htcc compile path + SDK runtime libs)
export HPCC_PATH="${HPCC_PATH:-/opt/hpcc}"
[ -f /etc/profile.d/hpcc.sh ] && . /etc/profile.d/hpcc.sh || true
export PATH="$HPCC_PATH/htgpu_llvm/bin:$HPCC_PATH/bin:$PATH"
export LD_LIBRARY_PATH="$HPCC_PATH/ompi/lib:$HPCC_PATH/lib64:$HPCC_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CUDA_VISIBLE_DEVICES="${DSL_TEST_GPU:-1}"
export PYTHONPATH="$REPO/prototype${PYTHONPATH:+:$PYTHONPATH}"
STEP_TIMEOUT="${DSL_STEP_TIMEOUT:-1800}"

PY="${DSL_PYTHON:-}"
if [ -z "$PY" ]; then
    for cand in "$HOME/fa-venv/bin/python" python3; do
        [ -n "$cand" ] && command -v "$cand" >/dev/null 2>&1 && { PY="$cand"; break; }
    done
fi
[ -n "$PY" ] || { echo "FATAL: no python interpreter found" >&2; exit 4; }

REPORT="${DSL_REPORT:-/tmp/dsl-functional-$(date +%Y%m%d-%H%M%S)-$$.log}"
declare -a RESULTS=(); RC_ALL=0

echo "=== mars-hctlass-dsl functional test runner ==="
echo "repo: $REPO | python: $PY | gpu: $CUDA_VISIBLE_DEVICES | report: $REPORT"

run_step() {  # run_step <name> <cmd...>
    local name="$1"; shift
    echo; echo "===== $name ====="
    timeout "$STEP_TIMEOUT" "$@" 2>&1 | tee -a "$REPORT"
    local rc=${PIPESTATUS[0]}
    echo "SUMLINE $name rc=$rc" | tee -a "$REPORT"
    RESULTS+=("$name:$rc")
    [ "$rc" -ne 0 ] && RC_ALL=1
}

# step 1: env probe
echo; echo "===== env ====="
ht-smi 2>/dev/null | tail -6 || true
(cd /tmp && PYTHONPATH="$REPO/prototype" "$PY" - <<'EOF' 2>&1 | tee -a "$REPORT"
import mars_hctlass_dsl
print("dsl import OK:", mars_hctlass_dsl.__name__)
try:
    import torch
    print("torch:", torch.__version__, "| cuda:", torch.cuda.is_available())
except ImportError:
    print("torch: not present (gates-only run)")
EOF
)

# step 1b: build reference kernels if missing (htcc; sources in prototype/)
if [ "${DSL_SKIP_GPU:-0}" != "1" ]; then
    for k in gemm_v1 attn_fwd_v1; do
        lib="$HERE/lib${k}.so"
        [ "$k" = "attn_fwd_v1" ] && lib="$HERE/libattn_v1.so"
        if [ ! -f "$lib" ]; then
            src="$REPO/prototype/mars_kernel_tests/$k.cpp"
            if [ -f "$src" ] && command -v htcc >/dev/null 2>&1; then
                echo; echo "===== build $lib (htcc) ====="
                HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=3 htcc -x hpcc -O2 -std=c++17 \
                    --compiler-options -fPIC -w \
                    -I"$HPCC_PATH/include/hctlass" -I"$HPCC_PATH/include" \
                    -I"$HPCC_PATH/include/hcr" \
                    "$src" -o "$lib" -shared 2>&1 | tee -a "$REPORT"
            fi
        fi
    done
fi

# step 2: gates (GPU-free)
run_step gates "$PY" "$HERE/test_gates.py"

if [ "${DSL_SKIP_GPU:-0}" != "1" ]; then
    run_step configs "$PY" "$HERE/test_dsl_configs.py"
    run_step gemm    "$PY" "$HERE/test_gemm_v1.py"
    run_step attn    "$PY" "$HERE/test_attn_v1.py"
else
    echo; echo "===== configs/gemm/attn: SKIPPED (DSL_SKIP_GPU=1) ====="
fi

echo; echo "===== summary ====="
printf '%s\n' "${RESULTS[@]}" | tee -a "$REPORT"
echo; echo "== ht-smi (post-run; Process section must show no leftover) =="
ht-smi 2>/dev/null | tail -6 || true

if [ "$RC_ALL" -eq 0 ]; then
    echo "RESULT: ALL PASS"; exit 0
else
    echo "RESULT: FAILURES PRESENT"; exit 1
fi
