#!/usr/bin/env python3
"""Merge JSON-list outputs from independent VLM shards."""

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--key", default="question_id")
    args = parser.parse_args()

    merged = {}
    for path in args.inputs:
        with path.open("r") as handle:
            records = json.load(handle)
        for record in records:
            merged[record[args.key]] = record

    args.output.parent.mkdir(parents=True, exist_ok=True)
    records = sorted(merged.values(), key=lambda item: str(item[args.key]))
    with args.output.open("w") as handle:
        json.dump(records, handle, indent=2)
    print(f"Merged {len(records)} records into {args.output}")


if __name__ == "__main__":
    main()
