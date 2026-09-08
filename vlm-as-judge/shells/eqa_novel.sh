#!/usr/bin/env bash

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh"

exec "${PYTHON_BIN}" "${VLM_ROOT}/openeqa/answer_eqa_novel.py" \
  --dataset "${DATA_ROOT}/annotations/emeqa_questions-full_3d-mem.json" \
  --category_path "${DATA_ROOT}/annotations/selected_classes_full_snapshot.json" \
  --manifest "${DATA_ROOT}/manifests/scenes.json" \
  --frames_directory "${OUTPUT_ROOT}/views/eqa/novel" \
  --output_directory "${OUTPUT_ROOT}/eqa/answers/novel" \
  --output gpt_answer.json \
  "$@"
