#!/usr/bin/env bash

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh"

exec "${PYTHON_BIN}" "${VLM_ROOT}/openeqa/verification.py" \
  --lower_bound_path "${OUTPUT_ROOT}/eqa/answers/no_novel" \
  --novel_path "${OUTPUT_ROOT}/eqa/answers/novel" \
  --output_directory "${OUTPUT_ROOT}/eqa/answers/verified" \
  --dataset "${DATA_ROOT}/annotations/all_infos.json" \
  --manifest "${DATA_ROOT}/manifests/scenes.json" \
  "$@"
