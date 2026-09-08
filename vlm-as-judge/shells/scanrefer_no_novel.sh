#!/usr/bin/env bash

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh"

exec "${PYTHON_BIN}" "${VLM_ROOT}/openeqa/select_grounding_views.py" \
  --dataset "${DATA_ROOT}/annotations/scanrefer_questions.json" \
  --manifest "${DATA_ROOT}/manifests/scenes.json" \
  --scene-set scanrefer \
  --frames_directory "${OUTPUT_ROOT}/views/scanrefer/no_novel" \
  --output_directory "${OUTPUT_ROOT}/grounding/scanrefer/no_novel" \
  --output gpt_answer.json \
  "$@"
