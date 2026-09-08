#!/usr/bin/env bash
set -euo pipefail

dataset="${1:?dataset is required}"
shift
if [[ "$#" -eq 0 ]]; then
  echo "At least one scene:frame partition is required." >&2
  exit 2
fi

pids=()
gpu=0
for partition in "$@"; do
  IFS=: read -r scene_partition frame_partition frame_partitions <<<"${partition}"
  frame_partitions="${frame_partitions:-2}"
  python runs/extract_features.py "${dataset}" \
    --partition "${scene_partition}" \
    --num-partitions 10 \
    --frame-partition "${frame_partition}" \
    --num-frame-partitions "${frame_partitions}" \
    --gpu "${gpu}" &
  pids+=("$!")
  gpu=$((gpu + 1))
done

status=0
for pid in "${pids[@]}"; do
  wait "${pid}" || status=1
done
exit "${status}"
