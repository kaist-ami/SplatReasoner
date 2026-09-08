#!/usr/bin/env bash

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh"

exec "${PYTHON_BIN}" "${VLM_ROOT}/run_prefiltering_snapshot.py" \
  --questions "${DATA_ROOT}/annotations/emeqa_questions-full.json" \
  --manifest "${DATA_ROOT}/manifests/scenes.json" \
  --snapshots-root "${DATA_ROOT}/snapshots" \
  --output "${DATA_ROOT}/annotations/selected_classes_full_snapshot.json" \
  "$@"
