#!/usr/bin/env python3
"""Extract image features for manifest-selected scenes.

Usage: python runs/extract_features.py scanrefer --gpu 0
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from _common import (
    PROJECT_ROOT,
    add_runtime_arguments,
    eqa_scene_records,
    grounding_scene_ids,
    load_manifest,
    process_environment,
    run_command,
    select_partition,
    source_root,
)


def _parse_args(argv: Optional[Sequence[str]]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("hm3d", "scannet", "scanrefer"))
    add_runtime_arguments(parser)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument(
        "--sam-checkpoint",
        type=Path,
    )
    parser.add_argument("--resolution", type=int, default=-1)
    parser.add_argument("--frame-partition", type=int, default=0)
    parser.add_argument("--num-frame-partitions", type=int, default=1)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args(argv)


def _partition_complete(
    scene_path: Path, frame_partition: int, num_frame_partitions: int
) -> bool:
    transforms_path = scene_path / "transforms_train.json"
    if not transforms_path.is_file():
        return False
    with transforms_path.open("r") as handle:
        transforms = json.load(handle)
    stems = sorted(
        {Path(frame["file_path"]).name for frame in transforms["frames"]}
    )[frame_partition::num_frame_partitions]
    feature_root = scene_path / "language_features"
    return all(
        (feature_root / f"{stem}_f.npy").is_file()
        and (feature_root / f"{stem}_s.npy").is_file()
        for stem in stems
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    manifest = load_manifest(args.manifest)

    if args.dataset in ("hm3d", "scannet"):
        scenes = [episode for _, episode in eqa_scene_records(manifest, args.dataset)]
    else:
        scenes = grounding_scene_ids(manifest, "scanrefer")
    scenes = select_partition(
        scenes,
        args.partition,
        args.num_partitions,
        key=lambda scene: scene,
    )

    root = (args.source_root or source_root(args.data_root, args.dataset)).resolve()
    log_root = (
        args.output_root / "logs" / "features" / args.dataset
    ).resolve()
    script = (
        PROJECT_ROOT / "preprocessing.py"
        if args.dataset == "hm3d"
        else PROJECT_ROOT / "preprocessing_scannet.py"
    )
    sam_checkpoint = (
        args.sam_checkpoint
        or args.data_root / "assets" / "sam_vit_h_4b8939.pth"
    ).resolve()
    env = process_environment(args.gpu, threads=2)

    failures = 0
    for scene in scenes:
        scene_path = root / scene
        success_marker = log_root / (
            f"{scene}.frames-{args.frame_partition}-"
            f"of-{args.num_frame_partitions}.success"
        )
        if (
            success_marker.exists()
            and not args.force
            and _partition_complete(
                scene_path,
                args.frame_partition,
                args.num_frame_partitions,
            )
        ):
            print(f"[skip] {scene}: feature extraction already completed")
            continue

        command = [
            sys.executable,
            str(script),
            "--dataset_path",
            str(scene_path),
            "--sam_ckpt_path",
            str(sam_checkpoint),
            "--resolution",
            str(args.resolution),
            "--frame_partition",
            str(args.frame_partition),
            "--num_frame_partitions",
            str(args.num_frame_partitions),
            "--done_log",
            str(log_root / f"{scene}.done.log"),
            "--error_log",
            str(log_root / f"{scene}.error.log"),
        ]
        if args.force:
            command.append("--force")
        succeeded = run_command(
            command,
            env,
            args.dry_run,
            required_paths=(scene_path, sam_checkpoint),
        )
        if not succeeded:
            failures += 1
        elif not args.dry_run and _partition_complete(
            scene_path,
            args.frame_partition,
            args.num_frame_partitions,
        ):
            log_root.mkdir(parents=True, exist_ok=True)
            success_marker.write_text("ok\n", encoding="utf-8")
        elif not args.dry_run:
            print(f"[error] incomplete feature outputs for {scene}")
            failures += 1

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
