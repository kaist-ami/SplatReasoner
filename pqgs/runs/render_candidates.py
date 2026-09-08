#!/usr/bin/env python3
"""Render candidate views for release EQA and grounding tasks.

Usage: python runs/render_candidates.py eqa novel --gpu 0
"""

import argparse
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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


TASKS = ("eqa", "referring-segmentation", "scanrefer", "multi3drefer")
TASK_OUTPUT_NAMES = {
    "eqa": "eqa",
    "referring-segmentation": "referring_segmentation",
    "scanrefer": "scanrefer",
    "multi3drefer": "multi3drefer",
}
VIEW_OUTPUT_NAMES = {
    "novel": "novel",
    "no-novel": "no_novel",
}
ANNOTATION_FILES = {
    "eqa": "selected_classes_full_snapshot.json",
    "referring-segmentation": "fine_grained_questions_simple.json",
    "scanrefer": "scanrefer_questions.json",
    "multi3drefer": "multi3drefer_selected_classes.json",
}


def _parse_args(argv: Optional[Sequence[str]]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("view", choices=("novel", "no-novel"))
    add_runtime_arguments(parser, include_assets=True)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--models-root", type=Path)
    parser.add_argument("--save-dir", type=Path)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args(argv)


def _annotation_items(data: Any) -> List[Tuple[str, Dict[str, Any]]]:
    if isinstance(data, dict):
        return [
            (record.get("question_id", key), record)
            for key, record in data.items()
        ]
    return [(record["target_id"], record) for record in data]


def _filter_items(
    task: str,
    items: List[Tuple[str, Dict[str, Any]]],
    manifest: Dict[str, Any],
) -> List[Tuple[str, Dict[str, Any]]]:
    if task == "eqa":
        allowed = {
            episode
            for dataset in ("hm3d", "scannet")
            for _, episode in eqa_scene_records(manifest, dataset)
        }
        return [
            item
            for item in items
            if Path(item[1]["episode_history"]).name in allowed
        ]

    manifest_key = (
        "referring_segmentation"
        if task == "referring-segmentation"
        else task
    )
    allowed = set(grounding_scene_ids(manifest, manifest_key))
    scene_field = "scene_id" if task == "multi3drefer" else "episode_scene"
    return [item for item in items if item[1][scene_field] in allowed]


def _scene_context(
    task: str,
    record: Dict[str, Any],
    data_root: Path,
    output_root: Path,
    source_override: Optional[Path],
    models_override: Optional[Path],
) -> Tuple[str, str, Path, Path]:
    models_root = (models_override or output_root / "3dgs").resolve()
    if task == "eqa":
        episode = Path(record["episode_history"]).name
        dataset = "hm3d" if "hm3d" in record["episode_history"] else "scannet"
        frames_root = (source_override or data_root / "frames").resolve()
        source = frames_root / f"{dataset}-v0" / episode
        model = models_root / dataset / episode
        return dataset, episode, source, model

    if task == "referring-segmentation":
        episode = Path(record["question_history"]).name
        source = (
            source_override or data_root / "frames" / "scannet-v0"
        ).resolve() / episode
        model = models_root / "scannet" / episode
        return "scannet", episode, source, model

    scene = record["scene_id"] if task == "multi3drefer" else record["episode_scene"]
    source = (
        source_override or data_root / "raw" / "scanrefer" / "data"
    ).resolve() / scene
    model = models_root / "scanrefer" / scene
    return "scannet", scene, source, model


def _question_history(task: str, record: Dict[str, Any], scene: str) -> str:
    if task == "eqa":
        return scene
    if task == "referring-segmentation":
        return scene
    if task == "scanrefer":
        return record["question_history"]
    return record["target_id"]


def _task_flags(task: str, view: str) -> List[str]:
    if task == "eqa":
        flags = [
            "--semantic_type",
            "label",
            "--embedding_type",
            "clip",
            "--splatting",
            "--merge_act",
            "--hm3d_dbscan_dist_thresh",
            "3",
            "--scannet_dbscan_dist_thresh",
            "0.4",
            "--merge_dist_thresh",
            "1.1",
        ]
        if view == "novel":
            flags.extend(
                [
                    "--cam_perturb_save_all",
                    "--target_deg",
                    "20",
                    "--zoom_ratio",
                    "0.5",
                ]
            )
        return flags

    flags = [
        "--semantic_type",
        "embedding",
        "--embedding_type",
        "clip",
        "--thr",
        "0.5",
        "--splatting",
        "--merge_act",
        "--scannet_dbscan_dist_thresh",
        "1.0",
        "--save_camera",
        "--feature_version",
        "arxiv",
        "--search_version",
        "pq_search",
    ]
    if task == "referring-segmentation":
        flags.append("--save_gaussians")
    elif task == "scanrefer":
        flags.append("--save_drsplat")
    else:
        flags.extend(("--save_gaussians", "--save_drsplat"))
    return flags


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    if args.task != "eqa" and args.view != "no-novel":
        raise ValueError(f"{args.task} only supports initial view selection")

    manifest = load_manifest(args.manifest)
    annotations = (
        args.annotations
        or args.data_root / "annotations" / ANNOTATION_FILES[args.task]
    )
    items = _filter_items(
        args.task,
        _annotation_items(load_json(annotations)),
        manifest,
    )
    items = select_partition(
        items,
        args.partition,
        args.num_partitions,
        key=lambda item: item[0],
    )
    save_dir = (
        args.save_dir
        or args.output_root
        / "views"
        / TASK_OUTPUT_NAMES[args.task]
        / VIEW_OUTPUT_NAMES[args.view]
    ).resolve()
    config = PROJECT_ROOT / "cfg" / "render_aeqa.yaml"
    renderer = (
        PROJECT_ROOT / "render_multi3drefer.py"
        if args.task == "multi3drefer"
        else PROJECT_ROOT / "render_ours_camera_qa.py"
    )
    env = process_environment(args.gpu, threads=2 if args.task == "multi3drefer" else 4)
    pq_index = (
        args.pq_index
        or args.data_root / "assets" / "index_1105_128_1024.faiss"
    ).resolve()
    negative_text_features = (
        args.negative_text_features
        or args.data_root / "assets" / "text_negative.npy"
    ).resolve()

    failures = 0
    for question_id, record in items:
        dataset, scene, source, model = _scene_context(
            args.task,
            record,
            args.data_root,
            args.output_root,
            args.source_root,
            args.models_root,
        )
        success_marker = save_dir / question_id / "_SUCCESS"
        if success_marker.exists() and not args.force:
            print(f"[skip] {question_id}: candidate rendering already completed")
            continue
        if args.force and success_marker.parent.exists() and not args.dry_run:
            shutil.rmtree(success_marker.parent)

        labels = [str(label) for label in record["selected_classes"]]
        if not labels:
            print(f"[empty] {question_id}: no evidence category selected")
            if not args.dry_run:
                success_marker.parent.mkdir(parents=True, exist_ok=True)
                success_marker.write_text(
                    "empty evidence selection\n", encoding="utf-8"
                )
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
            *labels,
            "--question_id",
            question_id,
            "--question_history",
            _question_history(args.task, record, scene),
            "--save_dir",
            str(save_dir),
            "--skip_test",
            "--scene_type",
            dataset,
            "--pq_index",
            str(pq_index),
            "--negative_text_features",
            str(negative_text_features),
            *_task_flags(args.task, args.view),
        ]
        if args.task == "multi3drefer":
            command.extend(
                (
                    "--timing_log",
                    str(save_dir / f"timing-part-{args.partition}.json"),
                )
            )

        if args.task == "eqa":
            topk = 1
            command.extend(
                ("--pqgs_model_name", f"pqgs_label_200_feature1_topk{topk}")
            )
            semantic_checkpoint = model / f"pqgs_label_200_feature1_topk{topk}" / "chkpnt0.pth"
            required_paths = (source, semantic_checkpoint, config)
        else:
            semantic_checkpoint = (
                model
                / "pqgs_image_1_pq_openclip_fix_topk45_weight_128"
                / "chkpnt0.pth"
            )
            required_paths = (
                source,
                semantic_checkpoint,
                config,
                pq_index,
                negative_text_features,
            )

        succeeded = run_command(command, env, args.dry_run, required_paths)
        if not succeeded:
            failures += 1
        elif not args.dry_run:
            success_marker.parent.mkdir(parents=True, exist_ok=True)
            success_marker.write_text("ok\n", encoding="utf-8")

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
