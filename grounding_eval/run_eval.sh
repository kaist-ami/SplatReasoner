#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${ROOT}/pqgs${PYTHONPATH:+:${PYTHONPATH}}"
PYTHON="${PYTHON:-python}"

case "${1:-}" in
  distill)
    shift
    exec "${PYTHON}" "${ROOT}/grounding_eval/labeling_gaussians_bbox_optimized.py" "$@"
    ;;
  referring-segmentation)
    shift
    exec "${PYTHON}" "${ROOT}/grounding_eval/referring_segmentation/evaluate.py" "$@"
    ;;
  scanrefer)
    shift
    exec "${PYTHON}" "${ROOT}/grounding_eval/evaluate_scanrefer.py" "$@"
    ;;
  multi3drefer)
    shift
    exec "${PYTHON}" "${ROOT}/grounding_eval/evaluate_multi3drefer.py" "$@"
    ;;
  *)
    echo "usage: $0 {distill|referring-segmentation|scanrefer|multi3drefer} [args...]" >&2
    exit 2
    ;;
esac
