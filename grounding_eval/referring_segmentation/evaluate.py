"""Evaluate referring-segmentation Gaussian activations on release scenes."""

from __future__ import annotations

import os
import sys

os.environ["MKL_NUM_THREADS"] = "4"
os.environ["NUMEXPR_NUM_THREADS"] = "4"
os.environ["OMP_NUM_THREADS"] = "4"

from argparse import ArgumentParser
from pathlib import Path

GROUNDING_EVAL_ROOT = Path(__file__).resolve().parent.parent
if str(GROUNDING_EVAL_ROOT) not in sys.path:
    sys.path.insert(0, str(GROUNDING_EVAL_ROOT))

import numpy as np
import torch
from plyfile import PlyData

from _common import (
    DATA_ROOT,
    DEFAULT_MANIFEST,
    OUTPUTS_ROOT,
    add_pqgs_to_path,
    load_json,
    load_scene_ids,
    prepare_output_dir,
    release_reference,
    summarize_benchmark,
    summarize_scene,
    write_json,
)

add_pqgs_to_path()

from arguments import ModelParams, get_combined_args  # noqa: E402
from gaussian_renderer import GaussianModel  # noqa: E402


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def calculate_localization_one(
    gt_mask: torch.Tensor,
    pred_mask: torch.Tensor,
    weight: torch.Tensor,
) -> tuple[torch.Tensor | int, torch.Tensor]:
    """Compute the copied evaluator's weighted IoU and dispersion."""
    gt_mask = gt_mask.cpu()
    pred_mask = pred_mask.cpu()
    weight = weight.cpu()
    intersection = pred_mask & gt_mask
    union = pred_mask | gt_mask
    intersection_sum = torch.sum(weight * intersection)
    union_sum = torch.sum(weight * union)
    iou = intersection_sum / union_sum if union_sum != 0 else 0
    dispersion = pred_mask.sum() / gt_mask.sum()
    return iou, dispersion


def find_opacity_mask(model_path: Path, gaussians: GaussianModel) -> np.ndarray:
    candidates = [
        model_path / "point_cloud" / "iteration_0" / "point_cloud.ply",
        model_path / "point_cloud.ply",
        *sorted(model_path.glob("point_cloud/iteration_*/point_cloud.ply")),
    ]
    ply_path = next((path for path in candidates if path.is_file()), None)
    if ply_path is not None:
        vertex_data = PlyData.read(str(ply_path))["vertex"].data
        return sigmoid(vertex_data["opacity"]) < 0.1
    return (
        gaussians.get_opacity.squeeze(-1).detach().cpu().numpy() < 0.1
    )


def parse_args():
    parser = ArgumentParser(description=__doc__)
    model_params = ModelParams(parser, sentinel=True)
    parser.add_argument(
        "--scene-id",
        "--scene_id",
        dest="scene_id",
        nargs="*",
        default=None,
        help="Optional subset of release referring-segmentation scenes.",
    )
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument(
        "--questions-json",
        default=str(
            DATA_ROOT / "annotations" / "fine_grained_questions_simple.json"
        ),
        help="Full question JSON; release scenes are filtered in memory.",
    )
    parser.add_argument(
        "--source-root",
        default=str(DATA_ROOT / "frames" / "scannet-v0"),
    )
    parser.add_argument(
        "--model-root",
        default=str(OUTPUTS_ROOT / "3dgs" / "scannet"),
    )
    parser.add_argument(
        "--model-subdir",
        default="pqgs_image_1_pq_openclip_fix_topk45_weight_128",
    )
    parser.add_argument("--checkpoint-name", default="chkpnt0.pth")
    parser.add_argument(
        "--ground-truth-root",
        default=str(
            DATA_ROOT
            / "ground_truth"
            / "labeled_gaussians_scannet200"
        ),
        help=(
            "Root containing either {episode}/gaussian_labels_scannet200.npy "
            "or {scene}/{object_id}_labels.npy."
        ),
    )
    parser.add_argument(
        "--activation-root",
        "--activation_results_root",
        dest="activation_root",
        default=str(
            OUTPUTS_ROOT / "views" / "referring_segmentation" / "no_novel"
        ),
    )
    parser.add_argument(
        "--target-dir",
        "--target_dir",
        dest="target_dir",
        default="",
    )
    parser.add_argument(
        "--activation-subdir",
        "--sub_dir",
        dest="activation_subdir",
        default="gaussians",
    )
    parser.add_argument(
        "--activation-filename",
        default="instance_all_indexes.npy",
    )
    parser.add_argument(
        "--output-dir",
        default=str(
            OUTPUTS_ROOT
            / "grounding"
            / "referring_segmentation"
            / "evaluation"
        ),
        help="Run output directory (JSON files are overwritten on rerun).",
    )
    args = get_combined_args(parser)
    if not hasattr(args, "scene_id"):
        args.scene_id = None
    return args, model_params


def scene_id_for_entry(entry: dict) -> str:
    if "episode_scene" in entry:
        return entry["episode_scene"]
    episode_name = Path(entry["question_history"]).name
    if "-scannet-" in episode_name:
        return episode_name.split("-scannet-", 1)[1]
    return episode_name


def main() -> None:
    args, model_params = parse_args()
    output_dir = prepare_output_dir(args.output_dir)
    scene_ids = load_scene_ids(
        args.manifest, "referring_segmentation", args.scene_id
    )
    selected_scenes = set(scene_ids)

    full_data = load_json(args.questions_json)
    indexed_data = [
        (index, entry)
        for index, entry in enumerate(full_data)
        if scene_id_for_entry(entry) in selected_scenes
    ]
    episode_by_scene: dict[str, str] = {}
    for _, entry in indexed_data:
        scene_id = scene_id_for_entry(entry)
        episode_name = Path(entry["question_history"]).name
        previous = episode_by_scene.setdefault(scene_id, episode_name)
        if previous != episode_name:
            raise ValueError(
                f"Multiple episode directories map to {scene_id}: "
                f"{previous}, {episode_name}"
            )

    per_query: list[dict] = []
    scene_summaries: list[dict] = []
    activation_base = Path(args.activation_root) / args.target_dir
    source_root = Path(args.source_root)
    model_root = Path(args.model_root)
    gt_root = Path(args.ground_truth_root)

    for scene_id in scene_ids:
        scene_entries = [
            item
            for item in indexed_data
            if scene_id_for_entry(item[1]) == scene_id
        ]
        if not scene_entries:
            continue
        if scene_id not in episode_by_scene:
            continue
        episode_name = episode_by_scene[scene_id]

        args.use_pq = True
        args.source_path = str(source_root / episode_name)
        args.model_path = str(
            model_root / episode_name / args.model_subdir
        )
        model = model_params.extract(args)
        model.sh_degree = 3
        model_path = Path(args.model_path)
        if not model_path.is_dir():
            raise FileNotFoundError(f"3DGS model directory not found: {model_path}")

        gaussians = GaussianModel(model.sh_degree)
        checkpoint = model_path / args.checkpoint_name
        model_state, _ = torch.load(checkpoint, weights_only=False)
        gaussians.restore(model_state, args, mode="test")
        num_gaussians = gaussians._xyz.shape[0]
        device = gaussians._xyz.device

        combined_gt_path = (
            gt_root / episode_name / "gaussian_labels_scannet200.npy"
        )
        instance_ids = None
        if combined_gt_path.is_file():
            labels_array = np.load(combined_gt_path)
            if labels_array.ndim != 2 or labels_array.shape[1] < 3:
                raise ValueError(
                    f"Expected (N, >=3) labels in {combined_gt_path}, "
                    f"got {labels_array.shape}"
                )
            if labels_array.shape[0] != num_gaussians:
                raise ValueError(
                    f"GT/model Gaussian mismatch for {episode_name}: "
                    f"{labels_array.shape[0]} vs {num_gaussians}"
                )
            instance_ids = torch.as_tensor(
                labels_array[:, 2].astype(np.int64),
                dtype=torch.int64,
                device=device,
            )
        ignored_pts = torch.as_tensor(
            find_opacity_mask(model_path, gaussians),
            dtype=torch.bool,
            device=device,
        )

        scales = gaussians.get_scaling.to(torch.float64)
        opacities = gaussians.get_opacity.to(torch.float64)
        volume = scales[:, 0] * scales[:, 1] * scales[:, 2]
        weight = volume * opacities.squeeze()
        weight_max = weight.max()
        weight = weight / weight_max
        values, indices = torch.sort(weight)
        keep_start = int(len(values) * 0.1)
        weight[indices[keep_start:]] = 1.0

        scene_ious: list[float] = []
        for source_index, entry in scene_entries:
            target_id = entry["target_id"]
            target_instance = int(target_id.split("_")[-2])
            activation_file = (
                activation_base
                / target_id
                / args.activation_subdir
                / args.activation_filename
            )
            pred_mask = torch.zeros(
                num_gaussians, dtype=torch.bool, device=device
            )
            activation_found = activation_file.is_file()
            activated_count = 0
            if activation_found:
                activated_indices = np.load(activation_file)
                if activated_indices.ndim > 1:
                    activated_indices = activated_indices.ravel()
                activated_indices = activated_indices.astype(
                    np.int64, copy=False
                )
                if activated_indices.size and (
                    activated_indices.min() < 0
                    or activated_indices.max() >= num_gaussians
                ):
                    raise IndexError(
                        f"Gaussian index outside [0, {num_gaussians}) "
                        f"in {activation_file}"
                    )
                pred_mask[activated_indices] = True
                activated_count = int(pred_mask.sum().item())
            else:
                print(f"Warning: Activation file not found: {activation_file}")

            if instance_ids is not None:
                query_gt_path = combined_gt_path
                gt_mask = instance_ids == target_instance
            else:
                query_gt_path = (
                    gt_root / scene_id / f"{target_instance}_labels.npy"
                )
                if not query_gt_path.is_file():
                    per_query.append(
                        {
                            "source_query_index": source_index,
                            "scene_id": scene_id,
                            "episode": episode_name,
                            "target_id": target_id,
                            "target_instance_id": target_instance,
                            "question": entry["question"],
                            "gaussian_index_file": release_reference(
                                activation_file
                            ),
                            "ground_truth_file": release_reference(
                                query_gt_path
                            ),
                            "status": "skipped",
                            "reason": "missing_ground_truth",
                        }
                    )
                    print(f"Warning: GT not found {query_gt_path}")
                    continue
                gt_labels = np.load(query_gt_path)
                if gt_labels.size != num_gaussians:
                    raise ValueError(
                        f"GT/model Gaussian mismatch for {scene_id} "
                        f"instance {target_instance}: "
                        f"{gt_labels.size} vs {num_gaussians}"
                    )
                gt_mask = torch.as_tensor(
                    gt_labels == 1,
                    dtype=torch.bool,
                    device=device,
                )
            gt_mask[ignored_pts] = False
            pred_mask[ignored_pts] = False
            iou, dispersion = calculate_localization_one(
                gt_mask, pred_mask, weight
            )
            iou_value = float(iou)
            dispersion_value = float(dispersion)
            scene_ious.append(iou_value)
            per_query.append(
                {
                    "source_query_index": source_index,
                    "scene_id": scene_id,
                    "episode": episode_name,
                    "target_id": target_id,
                    "target_instance_id": target_instance,
                    "question": entry["question"],
                    "gaussian_index_file": release_reference(
                        activation_file
                    ),
                    "activation_found": activation_found,
                    "activated_gaussians": activated_count,
                    "ground_truth_file": release_reference(query_gt_path),
                    "status": "evaluated",
                    "iou": iou_value,
                    "dispersion": dispersion_value,
                }
            )

        if scene_ious:
            summary = summarize_scene(scene_ious)
            summary.update(
                {"scene_id": scene_id, "episode": episode_name}
            )
            scene_summaries.append(summary)

    aggregate = summarize_benchmark(scene_summaries)
    metrics = {
        "benchmark": "referring_segmentation",
        "manifest": release_reference(args.manifest),
        "annotation_file": release_reference(args.questions_json),
        "selected_scene_ids": scene_ids,
        "scene_metrics": scene_summaries,
        "aggregate": aggregate,
    }
    write_json(output_dir / "per_query.json", per_query)
    write_json(output_dir / "metrics.json", metrics)

    print("\n==== Final Results (averaged over scenes) ====")
    if aggregate["mIoU"] is None:
        print("No queries were evaluated.")
    else:
        for key in ("mIoU", "Acc@2", "Acc@5", "Acc@8", "Acc@10", "Acc@15", "Acc@20"):
            print(f"{key}: {aggregate[key]:.4f}")
    print(f"Results: {output_dir}")


if __name__ == "__main__":
    main()
