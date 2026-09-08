"""Evaluate ScanRefer Gaussian localization on the release scene subset."""

from __future__ import annotations

import os

os.environ["MKL_NUM_THREADS"] = "4"
os.environ["NUMEXPR_NUM_THREADS"] = "4"
os.environ["OMP_NUM_THREADS"] = "4"

from argparse import ArgumentParser
from pathlib import Path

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


METHOD_CONFIG = {
    "refersplat": {
        "activation_root": OUTPUTS_ROOT
        / "grounding"
        / "scanrefer"
        / "activations"
        / "refersplat",
        "npy_subdir": "gaussians_refersplat",
        "npy_filename": "instance_index.npy",
        "mask_is_bool": True,
    },
    "ours": {
        "activation_root": OUTPUTS_ROOT
        / "views"
        / "scanrefer"
        / "no_novel",
        "npy_subdir": "gaussians",
        "npy_filename": "instance_all_indexes.npy",
        "mask_is_bool": False,
    },
    "drsplat": {
        "activation_root": OUTPUTS_ROOT
        / "views"
        / "scanrefer"
        / "no_novel",
        "npy_subdir": "gaussians_drsplat",
        "npy_filename": "instance_all_indexes.npy",
        "mask_is_bool": False,
    },
    "drsplat_question": {
        "activation_root": OUTPUTS_ROOT
        / "grounding"
        / "scanrefer"
        / "activations"
        / "drsplat_question",
        "npy_subdir": "gaussians_drsplat_question",
        "npy_filename": "instance_index.npy",
        "mask_is_bool": True,
    },
}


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


def activation_to_mask(
    activation_file: Path,
    mask_is_bool: bool,
    num_gaussians: int,
    device: torch.device,
) -> tuple[torch.Tensor, int]:
    activation = np.load(activation_file)
    if activation.ndim > 1:
        activation = activation.ravel()

    mask = torch.zeros(num_gaussians, dtype=torch.bool, device=device)
    if mask_is_bool:
        if activation.size != num_gaussians:
            raise ValueError(
                f"Boolean activation length mismatch in {activation_file}: "
                f"{activation.size} vs {num_gaussians}"
            )
        mask[:] = torch.as_tensor(activation, dtype=torch.bool, device=device)
    else:
        indices = activation.astype(np.int64, copy=False)
        if indices.size and (indices.min() < 0 or indices.max() >= num_gaussians):
            raise IndexError(
                f"Gaussian index outside [0, {num_gaussians}) in {activation_file}"
            )
        mask[indices] = True
    return mask, int(mask.sum().item())


def parse_args():
    parser = ArgumentParser(description=__doc__)
    model_params = ModelParams(parser, sentinel=True)
    parser.add_argument(
        "--method",
        choices=sorted(METHOD_CONFIG),
        required=True,
        help="Activation method to evaluate.",
    )
    parser.add_argument(
        "--scene-id",
        "--scene_id",
        dest="scene_id",
        nargs="*",
        default=None,
        help="Optional subset of the release ScanRefer scenes.",
    )
    parser.add_argument(
        "--filtering",
        action="store_true",
        help="Compatibility flag; copied weight filtering remains always enabled.",
    )
    parser.add_argument(
        "--manifest",
        default=str(DEFAULT_MANIFEST),
        help="Release scene manifest.",
    )
    parser.add_argument(
        "--scanrefer-json",
        "--scanrefer_json",
        dest="scanrefer_json",
        default=str(DATA_ROOT / "annotations" / "ScanRefer_filtered_val.json"),
        help="Full ScanRefer validation JSON; release scenes are filtered in memory.",
    )
    parser.add_argument(
        "--labeled-gaussians-root",
        "--labeled_gaussians_root",
        dest="labeled_gaussians_root",
        default=str(DATA_ROOT / "ground_truth" / "labeled_gaussians_scanrefer"),
        help="GT root containing {scene}/{object_id}_labels.npy.",
    )
    parser.add_argument(
        "--source-root",
        "--source_root",
        dest="source_root",
        default=str(DATA_ROOT / "raw" / "scanrefer" / "data"),
        help="ScanRefer scene source root.",
    )
    parser.add_argument(
        "--model-root",
        "--model_root",
        dest="model_root",
        default=str(OUTPUTS_ROOT / "3dgs" / "scanrefer"),
        help="Root containing one 3DGS directory per scene.",
    )
    parser.add_argument(
        "--model-subdir",
        "--model_subdir",
        dest="model_subdir",
        default="pqgs_image_1_pq_openclip_fix_topk45_weight_128",
        help="Checkpoint subdirectory below each scene; use an empty string for none.",
    )
    parser.add_argument(
        "--checkpoint-name",
        "--checkpoint_name",
        dest="checkpoint_name",
        default="chkpnt0.pth",
    )
    parser.add_argument(
        "--activation-root",
        "--activation_results_path",
        dest="activation_root",
        default=None,
        help="Override the selected method's Gaussian activation root.",
    )
    parser.add_argument(
        "--activation-subdir",
        default=None,
        help="Override the selected method's per-query Gaussian subdirectory.",
    )
    parser.add_argument(
        "--activation-filename",
        default=None,
        help="Override the selected method's activation .npy filename.",
    )
    parser.add_argument(
        "--activation-format",
        choices=("indices", "mask"),
        default=None,
        help="Override whether activation files contain indices or full bool masks.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Exact run output directory (JSON files are overwritten on rerun).",
    )
    args = get_combined_args(parser)
    for name in (
        "scene_id",
        "activation_root",
        "activation_subdir",
        "activation_filename",
        "activation_format",
        "output_dir",
    ):
        if not hasattr(args, name):
            setattr(args, name, None)
    return args, model_params


def main() -> None:
    args, model_params = parse_args()
    method_config = METHOD_CONFIG[args.method]
    activation_root = Path(
        args.activation_root or method_config["activation_root"]
    )
    activation_subdir = args.activation_subdir or method_config["npy_subdir"]
    activation_filename = (
        args.activation_filename or method_config["npy_filename"]
    )
    mask_is_bool = (
        method_config["mask_is_bool"]
        if args.activation_format is None
        else args.activation_format == "mask"
    )
    output_dir = prepare_output_dir(
        args.output_dir
        or OUTPUTS_ROOT
        / "grounding"
        / "scanrefer"
        / "evaluation"
        / args.method
    )

    scene_ids = load_scene_ids(args.manifest, "scanrefer", args.scene_id)
    selected_scenes = set(scene_ids)
    full_data = load_json(args.scanrefer_json)
    data = [
        (index, entry)
        for index, entry in enumerate(full_data)
        if entry["scene_id"] in selected_scenes
    ]
    entries_by_scene = {
        scene_id: [item for item in data if item[1]["scene_id"] == scene_id]
        for scene_id in scene_ids
    }

    per_query: list[dict] = []
    scene_summaries: list[dict] = []
    source_root = Path(args.source_root)
    model_root = Path(args.model_root)
    gt_root = Path(args.labeled_gaussians_root)

    for scene_id in scene_ids:
        scene_entries = entries_by_scene[scene_id]
        if not scene_entries:
            continue

        args.use_pq = True
        args.source_path = str(source_root / scene_id)
        args.model_path = str(model_root / scene_id / args.model_subdir)
        model = model_params.extract(args)
        model.sh_degree = getattr(model, "sh_degree", 3)
        model_path = Path(args.model_path)
        if not model_path.is_dir():
            raise FileNotFoundError(f"3DGS model directory not found: {model_path}")

        checkpoint = model_path / args.checkpoint_name
        gaussians = GaussianModel(model.sh_degree)
        model_state, _ = torch.load(checkpoint, weights_only=False)
        if len(model_state) == 13:
            gaussians.restore_eval(model_state)
        elif len(model_state) == 12:
            gaussians.restore_eval(model_state + (None,))
        else:
            raise ValueError(
                f"Unexpected checkpoint format in {checkpoint}: "
                f"{len(model_state)} elements"
            )

        num_gaussians = gaussians._xyz.shape[0]
        device = gaussians._xyz.device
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
            object_id = int(entry["object_id"])
            ann_id = entry["ann_id"]
            category = entry["object_name"]
            query_dir = (
                activation_root
                / f"{scene_id}_{category}_{object_id:03d}_{ann_id}"
            )
            activation_file = (
                query_dir / activation_subdir / activation_filename
            )
            if not activation_file.is_file():
                activation_file = (
                    query_dir / "gaussians_drsplat" / activation_filename
                )
            if not activation_file.is_file():
                raise FileNotFoundError(
                    "Activation file not found for "
                    f"{scene_id} object_id={object_id} ann_id={ann_id}"
                )

            pred_mask, activated_count = activation_to_mask(
                activation_file, mask_is_bool, num_gaussians, device
            )
            gt_path = gt_root / scene_id / f"{entry['object_id']}_labels.npy"
            record = {
                "source_query_index": source_index,
                "scene_id": scene_id,
                "object_id": entry["object_id"],
                "ann_id": ann_id,
                "object_name": category,
                "gaussian_index_file": release_reference(activation_file),
                "activation_format": "mask" if mask_is_bool else "indices",
                "activated_gaussians": activated_count,
                "ground_truth_file": release_reference(gt_path),
            }
            if not gt_path.is_file():
                record.update({"status": "skipped", "reason": "missing_ground_truth"})
                per_query.append(record)
                print(f"Warning: GT not found {gt_path}, skip")
                continue

            gt_labels = np.load(gt_path)
            if gt_labels.size != num_gaussians:
                record.update(
                    {
                        "status": "skipped",
                        "reason": "ground_truth_shape_mismatch",
                        "ground_truth_gaussians": int(gt_labels.size),
                        "model_gaussians": int(num_gaussians),
                    }
                )
                per_query.append(record)
                print(
                    f"Warning: GT shape mismatch {scene_id} "
                    f"object_id={object_id} ({gt_labels.size} vs {num_gaussians}), skip"
                )
                continue

            gt_mask = torch.as_tensor(
                gt_labels == 1, dtype=torch.bool, device=device
            )
            gt_mask[ignored_pts] = False
            pred_mask[ignored_pts] = False
            if gt_mask.sum() == 0:
                record.update({"status": "skipped", "reason": "empty_ground_truth"})
                per_query.append(record)
                print(
                    f"Warning: empty GT for {scene_id} object_id={object_id}, skip"
                )
                continue

            iou, dispersion = calculate_localization_one(
                gt_mask, pred_mask, weight
            )
            iou_value = float(iou)
            dispersion_value = float(dispersion)
            scene_ious.append(iou_value)
            record.update(
                {
                    "status": "evaluated",
                    "iou": iou_value,
                    "dispersion": dispersion_value,
                }
            )
            per_query.append(record)

        if scene_ious:
            summary = summarize_scene(scene_ious)
            summary["scene_id"] = scene_id
            scene_summaries.append(summary)

    aggregate = summarize_benchmark(scene_summaries)
    metrics = {
        "benchmark": "scanrefer",
        "method": args.method,
        "manifest": release_reference(args.manifest),
        "annotation_file": release_reference(args.scanrefer_json),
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
