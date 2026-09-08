#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ -z "${CUDA_HOME:-}" ]]; then
  if [[ -d /usr/local/cuda-11.8 ]]; then
    CUDA_HOME=/usr/local/cuda-11.8
  elif command -v nvcc >/dev/null 2>&1; then
    CUDA_HOME="$(cd "$(dirname "$(command -v nvcc)")/.." && pwd)"
  else
    echo "Set CUDA_HOME to a CUDA 11.8 toolkit containing nvcc." >&2
    exit 1
  fi
fi

export PATH="${CUDA_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
export CC="${CC:-$(command -v gcc-11 || command -v gcc)}"
export CXX="${CXX:-$(command -v g++-11 || command -v g++)}"
export CUDAHOSTCXX="${CUDAHOSTCXX:-${CXX}}"
export MAX_JOBS="${MAX_JOBS:-8}"

python -m pip install --no-build-isolation --no-deps \
  "${ROOT}/3dgs/submodules/diff-gaussian-rasterization"
python -m pip install --no-build-isolation --no-deps \
  "${ROOT}/3dgs/submodules/simple-knn"
python -m pip install --no-build-isolation --no-deps \
  "${ROOT}/3dgs/submodules/fused-ssim"
python -m pip install --no-build-isolation --no-deps \
  "${ROOT}/pqgs/submodules/langsplat-rasterization"
python -m pip install --no-build-isolation --no-deps \
  "${ROOT}/pqgs/submodules/segment-anything-langsplat"

python - <<'PY'
import diff_gaussian_rasterization as base
import pqgs_diff_gaussian_rasterization as pqgs

assert "antialiasing" in base.GaussianRasterizationSettings._fields
assert "include_feature" in pqgs.GaussianRasterizationSettings._fields
assert "f_count" in pqgs.GaussianRasterizationSettings._fields
print("3DGS and PQGS rasterizers installed.")
PY
