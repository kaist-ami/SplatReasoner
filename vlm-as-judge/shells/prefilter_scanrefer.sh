#!/usr/bin/env bash

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh"

exec "${PYTHON_BIN}" "${VLM_ROOT}/run_prefiltering_scanrefer.py" \
  --questions "${DATA_ROOT}/annotations/scanrefer_val.json" \
  --classes "${DATA_ROOT}/annotations/scanrefer_classes_val.txt" \
  --manifest "${DATA_ROOT}/manifests/scenes.json" \
  --output "${DATA_ROOT}/annotations/selected_classes_scanrefer.json" \
  "$@"
