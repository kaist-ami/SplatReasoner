#!/usr/bin/env bash

set -euo pipefail

EVAL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RELEASE_ROOT="$(cd "${EVAL_ROOT}/.." && pwd)"
DATA_ROOT="${SPLATREASONER_DATA_ROOT:-${RELEASE_ROOT}/data}"
OUTPUT_ROOT="${SPLATREASONER_OUTPUT_ROOT:-${RELEASE_ROOT}/outputs}"
PYTHON_BIN="${PYTHON:-python}"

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

RESULTS="${1:-${OUTPUT_ROOT}/eqa/answers/verified/gpt_answer.json}"
RUN_NAME="${2:-verified}"
DATASET="${DATA_ROOT}/annotations/open-eqa-v0.json"
MANIFEST="${DATA_ROOT}/manifests/scenes.json"
METRICS_DIR="${OUTPUT_ROOT}/eqa/metrics"
RESULT_STEM="$(basename "${RESULTS}" .json)"
METRICS_PATH="${METRICS_DIR}/${RESULT_STEM}-metrics-${RUN_NAME}.json"

"${PYTHON_BIN}" "${EVAL_ROOT}/evaluate_predictions.py" \
  --results "${RESULTS}" \
  --dataset "${DATASET}" \
  --manifest "${MANIFEST}" \
  --output_directory "${METRICS_DIR}" \
  --output_name "${RUN_NAME}"

"${PYTHON_BIN}" "${EVAL_ROOT}/summarize_scores.py" \
  --dataset "${DATASET}" \
  --manifest "${MANIFEST}" \
  --pred_path "${METRICS_PATH}"
