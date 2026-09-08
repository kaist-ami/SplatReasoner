#!/usr/bin/env bash

set -euo pipefail

VLM_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RELEASE_ROOT="$(cd "${VLM_ROOT}/.." && pwd)"
DATA_ROOT="${SPLATREASONER_DATA_ROOT:-${RELEASE_ROOT}/data}"
OUTPUT_ROOT="${SPLATREASONER_OUTPUT_ROOT:-${RELEASE_ROOT}/outputs}"
PYTHON_BIN="${PYTHON:-python}"

export PYTHONPATH="${VLM_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-4}"

if [[ -z "${OPENAI_API_KEY:-}" ]]; then
  KEY_LOADER="${SPLATREASONER_KEY_LOADER:-${RELEASE_ROOT}/key/load_key.sh}"
  if [[ ! -f "${KEY_LOADER}" ]]; then
    echo "Missing OpenAI key loader: ${KEY_LOADER}" >&2
    exit 1
  fi
  # shellcheck source=/dev/null
  source "${KEY_LOADER}"
fi

if [[ -z "${OPENAI_API_KEY:-}" ]]; then
  echo "Set OPENAI_API_KEY or provide key/load_key.sh." >&2
  exit 1
fi
