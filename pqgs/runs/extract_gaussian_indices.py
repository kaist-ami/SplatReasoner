#!/usr/bin/env python3
"""Extract selected-view Gaussian indices for grounding outputs.

Usage: python runs/extract_gaussian_indices.py scanrefer no-novel --gpu 0
"""

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from _common import (
    PROJECT_ROOT,
    add_runtime_arguments,
    eqa_scene_records,
    grounding_scene_ids,
    load_json,
    load_manifest,
    process_environment,
    run_command,
    select_partition,
)


ANNOTATION_FILES = {
    "referring-segmentation": "fine_grained_questions_simple.json",
    "scanrefer": "scanrefer_questions.json",
}
TASK_OUTPUT_NAMES = {
    "referring-segmentation": "referring_segmentation",
    "scanrefer": "scanrefer",
}
VIEW_OUTPUT_NAMES = {
    "no-novel": "no_novel",
}


def _parse_args(argv: Optional[Sequence[str]]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "task", choices=("referring-segmentation", "scanrefer")
    )
    parser.add_argument("view", choices=("no-novel",))
    add_runtime_arguments(parser, include_assets=True)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--models-root", type=Path)
    parser.add_argument("--candidate-dir", type=Path)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args(argv)


def _selection_records(data: Any) -> List[Dict[str, Any]]:
    if isinstance(data, dict):
        return list(data.values())
    return list(data)


def _scene_name(record: Dict[str, Any]) -> Optional[str]:
    return record.get("scene_name") or record.get("episode_scene")


def _default_selection(args: argparse.Namespace) -> Path:
    return (
        args.output_root
        / "grounding"
        / TASK_OUTPUT_NAMES[args.task]
        / "no_novel"
        / "select_indexes.json"
    )


def _annotation_lookup(
    annotations: List[Dict[str, Any]],
    allowed_scenes: set,
) -> Dict[Tuple[str, str], Dict[str, Any]]:
    lookup = {}
    for record in annotations:
        scene = record["episode_scene"]
        if scene in allowed_scenes:
            lookup[(record["target_id"], scene)] = record
    return lookup


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)

    manifest = load_manifest(args.manifest)
    manifest_key = (
        "referring_segmentation"
        if args.task == "referring-segmentation"
        else "scanrefer"
    )
    allowed_scenes = set(grounding_scene_ids(manifest, manifest_key))
    annotations_path = (
        args.annotations
        or args.data_root / "annotations" / ANNOTATION_FILES[args.task]
    )
    annotations = load_json(annotations_path)
    lookup = _annotation_lookup(annotations, allowed_scenes)

    selection_path = args.selection or _default_selection(args)
    selections = [
        record
        for record in _selection_records(load_json(selection_path))
        if _scene_name(record) in allowed_scenes
    ]
    selections = select_partition(
        selections,
        args.partition,
        args.num_partitions,
        key=lambda record: record["target_id"],
    )

    candidate_dir = (
        args.candidate_dir
        or args.output_root
        / "views"
        / TASK_OUTPUT_NAMES[args.task]
        / VIEW_OUTPUT_NAMES[args.view]
    ).resolve()
    models_root = (args.models_root or args.output_root / "3dgs").resolve()
    config = PROJECT_ROOT / "cfg" / "render_aeqa.yaml"
    renderer = PROJECT_ROOT / "fine_grained_selection.py"
    scannet_episodes = dict(eqa_scene_records(manifest, "scannet"))
    env = process_environment(args.gpu, threads=4)
    pq_index = (
        args.pq_index
        or args.data_root / "assets" / "index_1105_128_1024.faiss"
    ).resolve()
    negative_text_features = (
        args.negative_text_features
        or args.data_root / "assets" / "text_negative.npy"
    ).resolve()

    extraction_flag = "--save_frustum"
    marker_name = "_INDEX_SUCCESS"
    cam_ids_name = "cam_ids.json"

    failures = 0
    for selection in selections:
        target_id = selection["target_id"]
        scene = _scene_name(selection)
        record = lookup.get((target_id, scene))
        if record is None:
            print(f"[error] no annotation for {target_id} in {scene}")
            failures += 1
            continue

        if args.task == "referring-segmentation":
            episode = scannet_episodes[scene]
            source = (
                args.source_root or args.data_root / "frames" / "scannet-v0"
            ).resolve() / episode
            model = models_root / "scannet" / episode
            question_history = episode
        else:
            source = (
                args.source_root
                or args.data_root / "raw" / "scanrefer" / "data"
            ).resolve() / scene
            model = models_root / "scanrefer" / scene
            question_history = record["question_history"]

        output_subdir = "gaussians"
        expected_output = (
            candidate_dir
            / target_id
            / output_subdir
            / "instance_all_indexes.npy"
        )
        marker = candidate_dir / target_id / marker_name
        if marker.exists() and expected_output.exists() and not args.force:
            print(f"[skip] {target_id}: Gaussian indices already extracted")
            continue

        selected_index = selection.get("index")
        if selected_index is None:
            if not args.dry_run:
                expected_output.parent.mkdir(parents=True, exist_ok=True)
                np.save(expected_output, np.empty(0, dtype=np.int64))
                marker.parent.mkdir(parents=True, exist_ok=True)
                marker.write_text("empty selection\n", encoding="utf-8")
            print(f"[empty] {target_id}: no camera selected")
            continue
        command = [
            sys.executable,
            str(renderer),
            "-s",
            str(source),
            "-m",
            str(model),
            "--semantic_model",
            "sam",
            "--feature_level",
            "1",
            "-l",
            "language_features_dim3",
            "--resolution",
            "1",
            "-cf",
            str(config),
            "--img_label",
            *[str(label) for label in record["selected_classes"]],
            "--question_id",
            target_id,
            "--question_history",
            question_history,
            "--save_dir",
            str(candidate_dir),
            "--skip_test",
            "--semantic_type",
            "embedding",
            "--embedding_type",
            "clip",
            "--thr",
            "0.5",
            "--save_cam_index",
            str(selected_index),
            extraction_flag,
            "--feature_version",
            "arxiv",
            "--save_gaussian_format",
            "all",
            "--search_version",
            "pq_search",
            "--pq_index",
            str(pq_index),
            "--negative_text_features",
            str(negative_text_features),
        ]
        semantic_checkpoint = (
            model
            / "pqgs_image_1_pq_openclip_fix_topk45_weight_128"
            / "chkpnt0.pth"
        )
        cam_ids = candidate_dir / target_id / "cams" / cam_ids_name
        required_paths = (
            source,
            semantic_checkpoint,
            config,
            pq_index,
            negative_text_features,
            cam_ids,
        )
        succeeded = run_command(command, env, args.dry_run, required_paths)
        if not succeeded:
            failures += 1
        elif not args.dry_run:
            marker.write_text("ok\n", encoding="utf-8")

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
