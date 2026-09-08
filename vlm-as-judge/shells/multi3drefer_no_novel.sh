#!/usr/bin/env bash

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh"

exec "${PYTHON_BIN}" "${VLM_ROOT}/openeqa/select_multi3drefer_views.py" \
  --dataset "${DATA_ROOT}/annotations/multi3drefer_selected_classes.json" \
  --manifest "${DATA_ROOT}/manifests/scenes.json" \
  --frames_directory "${OUTPUT_ROOT}/views/multi3drefer/no_novel" \
  --output_directory "${OUTPUT_ROOT}/grounding/multi3drefer/no_novel" \
  --output gpt_answer.json \
  "$@"
