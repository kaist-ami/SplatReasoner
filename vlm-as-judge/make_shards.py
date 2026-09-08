#!/usr/bin/env python3
"""Filter an annotation JSON by the release manifest and split it."""

import argparse
import json
from pathlib import Path

from openeqa.utils.release_utils import filter_by_manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--scene-set", required=True)
    parser.add_argument("--num-shards", type=int, default=4)
    parser.add_argument("--key", default="question_id")
    args = parser.parse_args()

    if args.num_shards < 1:
        raise ValueError("--num-shards must be positive")
    with args.input.open("r") as handle:
        records = json.load(handle)
    if isinstance(records, dict):
        records = list(records.values())
    records = filter_by_manifest(records, args.manifest, args.scene_set)
    records = sorted(records, key=lambda item: str(item[args.key]))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index in range(args.num_shards):
        shard = records[index::args.num_shards]
        path = args.output_dir / f"shard_{index:02d}.json"
        with path.open("w") as handle:
            json.dump(shard, handle, indent=2)
        print(f"{path}: {len(shard)}")


if __name__ == "__main__":
    main()
