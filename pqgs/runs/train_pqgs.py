#!/usr/bin/env python3
"""Train discrete EQA or continuous grounding PQGS models.

Usage: python runs/train_pqgs.py image scanrefer --gpu 0
"""

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

from _common import (
    PROJECT_ROOT,
    add_runtime_arguments,
    eqa_scene_records,
    free_port,
    grounding_scene_ids,
    load_manifest,
    model_root,
    process_environment,
    run_command,
    select_partition,
    source_root,
)


def _parse_args(argv: Optional[Sequence[str]]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("representation", choices=("label", "image"))
    parser.add_argument("dataset", choices=("hm3d", "scannet", "scanrefer"))
    add_runtime_arguments(parser)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--model-root", type=Path)
    parser.add_argument("--pq-index", type=Path)
    parser.add_argument("--autoencoder-root", type=Path)
    parser.add_argument("--yolo-checkpoint", type=Path)
    parser.add_argument("--sam-label-checkpoint", type=Path)
    parser.add_argument("--port", type=int)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args(argv)


def _scenes(args: argparse.Namespace, manifest):
    if args.representation == "label":
        if args.dataset not in ("hm3d", "scannet"):
            raise ValueError("label PQGS is only defined for HM3D and ScanNet EQA")
        return [episode for _, episode in eqa_scene_records(manifest, args.dataset)]

    if args.dataset == "hm3d":
        raise ValueError("image PQGS is only defined for ScanNet grounding")
    if args.dataset == "scanrefer":
        return grounding_scene_ids(manifest, "scanrefer")

    episodes = dict(eqa_scene_records(manifest, "scannet"))
    return [
        episodes[scene_id]
        for scene_id in grounding_scene_ids(manifest, "referring_segmentation")
    ]


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    manifest = load_manifest(args.manifest)
    scenes = select_partition(
        _scenes(args, manifest),
        args.partition,
        args.num_partitions,
        key=lambda scene: scene,
    )
    sources = (args.source_root or source_root(args.data_root, args.dataset)).resolve()
    models = (args.model_root or model_root(args.output_root, args.dataset)).resolve()
    env = process_environment(args.gpu, threads=4)
    port = args.port if args.port is not None else free_port()
    config = PROJECT_ROOT / "cfg" / "render_aeqa.yaml"
    assets = args.data_root / "assets"
    pq_index = (
        args.pq_index or assets / "index_1105_128_1024.faiss"
    ).resolve()
    autoencoder_root = (
        args.autoencoder_root or assets / "scannet"
    ).resolve()
    yolo_checkpoint = (
        args.yolo_checkpoint or assets / "yolov8x-world.pt"
    ).resolve()
    sam_label_checkpoint = (
        args.sam_label_checkpoint or assets / "sam_l.pt"
    ).resolve()

    failures = 0
    for scene in scenes:
        scene_path = sources / scene
        base_model = models / scene
        base_checkpoint = base_model / "chkpnt30000.pth"

        if args.representation == "label":
            topk = 1
            final_model = base_model / f"pqgs_label_200_feature1_topk{topk}"
            command = [
                sys.executable,
                str(PROJECT_ROOT / "train_label.py"),
                "-s",
                str(scene_path),
                "-m",
                str(base_model / "pqgs_label_200"),
                "-l",
                "language_features_dim3",
                "--feature_level",
                "1",
                "--start_checkpoint",
                str(base_checkpoint),
                "--port",
                str(port),
                "--topk",
                str(topk),
                "--resolution",
                "1",
                "-cf",
                str(config),
                "--yolo_checkpoint",
                str(yolo_checkpoint),
                "--sam_checkpoint",
                str(sam_label_checkpoint),
            ]
            required_paths = (
                scene_path,
                base_checkpoint,
                config,
                yolo_checkpoint,
                sam_label_checkpoint,
            )
        else:
            final_model = (
                base_model / "pqgs_image_1_pq_openclip_fix_topk45_weight_128"
            )
            command = [
                sys.executable,
                str(PROJECT_ROOT / "train.py"),
                "-s",
                str(scene_path),
                "-m",
                str(base_model / "pqgs_image"),
                "-l",
                "language_features_dim3",
                "--feature_level",
                "1",
                "--start_checkpoint",
                str(base_checkpoint),
                "--name_extra",
                "pq_openclip_fix",
                "--ae_ckpt_dir",
                str(autoencoder_root),
                "--use_pq",
                "--pq_index",
                str(pq_index),
                "--port",
                str(port),
                "--topk",
                "45",
                "--resolution",
                "1",
            ]
            required_paths = (scene_path, base_checkpoint, pq_index)

        checkpoint = final_model / "chkpnt0.pth"
        if checkpoint.exists() and not args.force:
            print(f"[skip] {scene}: {checkpoint} exists")
            continue
        if not run_command(command, env, args.dry_run, required_paths):
            failures += 1

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
