#!/usr/bin/env bash

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh"

exec "${PYTHON_BIN}" "${VLM_ROOT}/openeqa/select_grounding_views.py" \
  --dataset "${DATA_ROOT}/annotations/fine_grained_questions_simple.json" \
  --manifest "${DATA_ROOT}/manifests/scenes.json" \
  --scene-set referring_segmentation \
  --frames_directory "${OUTPUT_ROOT}/views/referring_segmentation/no_novel" \
  --output_directory "${OUTPUT_ROOT}/grounding/referring_segmentation/no_novel" \
  --output gpt_answer.json \
  "$@"
