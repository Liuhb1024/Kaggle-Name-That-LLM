#!/usr/bin/env bash
# Single-command server entry for the opus085 CRJ candidate (C3). Reuses the completed A1 run.
set -euo pipefail
umask 077
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD/src"
export KAGGLEHUB_CACHE="$PWD/artifacts/v31-asset-cache"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
# Same fold-assignment guard as A1: NumPy 2.2 AVX2 argsort changes equal-size group order.
if [[ "$(uname -m)" == x86_64 ]]; then
  export NPY_DISABLE_CPU_FEATURES="${NPY_DISABLE_CPU_FEATURES:+$NPY_DISABLE_CPU_FEATURES,}AVX2"
fi
# A resident parent allocator once starved the V31 child during A1 packaging.
export PYTORCH_NO_CUDA_MEMORY_CACHING=1
gpu_python=../.venv-gpu-check/bin/python
args=("$@")
want_commit=""
a1_root=""
dry_run=0
while (($#)); do
  case "$1" in
    --commit) want_commit=${2:?missing commit}; shift 2 ;;
    --python) gpu_python=${2:?missing Python path}; shift 2 ;;
    --a1-root) a1_root=${2:?missing A1 run root}; shift 2 ;;
    --run-root) shift 2 ;;
    --resume) shift ;;
    --dry-run) dry_run=1; shift ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done
[[ "$want_commit" =~ ^[0-9a-f]{40}$ ]] || { echo 'Supply --commit with a full SHA' >&2; exit 2; }
if ((dry_run)); then
  exec python3 -S -m ntl_member.crj_plan
fi
[[ -n "$a1_root" && -f "$a1_root/completed.json" ]] || { echo 'Supply the completed A1 run root' >&2; exit 2; }
[[ "$(git rev-parse HEAD)" == "$want_commit" ]] || { echo 'Switch to the requested SHA first' >&2; exit 1; }
if [[ -n "$(git status --porcelain --untracked-files=all -- . ':(exclude)reports/opus085-crj-v1/*')" ]]; then
  echo 'Uncommitted project files; run from a clean checkout' >&2; exit 1
fi
[[ -x "$gpu_python" ]] || { echo 'Missing dedicated CUDA Python' >&2; exit 1; }
"$gpu_python" - <<'PY'
import sys
from importlib.metadata import version
if sys.prefix == sys.base_prefix or version("torch") != "2.12.1+cu126":
    sys.exit("Expected the existing dedicated GPU environment with torch 2.12.1+cu126")
PY
"$gpu_python" - <<'PY'
import importlib.metadata as m
from pathlib import Path
for line in Path("requirements-v31-gpu.txt").read_text().splitlines():
    pkg, pin = line.split("==")
    if m.version(pkg) != pin:
        raise SystemExit(f"GPU environment differs from requirements-v31-gpu.txt: {pkg}")
PY
"$gpu_python" -m pip check
uv_bin=$(command -v uv || true)
[[ -n "$uv_bin" ]] || uv_bin="$PWD/artifacts/member-tools/bin/uv"
[[ -x "$uv_bin" ]] || { echo 'Missing uv; run the A1 entry once or install uv 0.11.12' >&2; exit 1; }
export UV_PROJECT_ENVIRONMENT="$PWD/artifacts/member-cpu-venv"
"$uv_bin" sync --locked --no-dev
exec "$uv_bin" run --offline --locked --no-dev python -m ntl_member.crj_pipeline --python "$gpu_python" "${args[@]}"
