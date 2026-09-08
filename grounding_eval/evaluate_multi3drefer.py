"""Evaluate Multi3DRefer Gaussian localization on release scenes."""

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
from scipy.optimize import linear_sum_assignment
from scipy.spatial import distance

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


OURS_ACTIVATION_ROOT = (
    OUTPUTS_ROOT
    / "views"
    / "multi3drefer"
    / "no_novel"
)

METHOD_CONFIG = {
    "refersplat": {
        "activation_root": OUTPUTS_ROOT
        / "grounding"
        / "multi3drefer"
        / "activations"
        / "refersplat",
        "npy_subdir": "gaussians_refersplat",
        "npy_filename": "instance_index.npy",
        "mask_is_bool": True,
    },
    "ours": {
        "activation_root": OURS_ACTIVATION_ROOT,
        "npy_subdir": "gaussians_frustum",
        "npy_filename": "instance_*_indexes.npy",
        "mask_is_bool": False,
    },
    "drsplat": {
        "activation_root": OURS_ACTIVATION_ROOT,
        "npy_subdir": "gaussians_drsplat",
        "npy_filename": "instance_all_indexes.npy",
        "mask_is_bool": False,
    },
    "drsplat_question": {
        "activation_root": OUTPUTS_ROOT
        / "grounding"
        / "multi3drefer"
        / "activations"
        / "drsplat_question",
        "npy_subdir": "gaussians_drsplat_question",
        "npy_filename": "instance_index.npy",
        "mask_is_bool": False,
    },
}


def hungarian_matching_to_gt_shape(
    pred: torch.Tensor, gt: torch.Tensor
) -> np.ndarray:
    """Match predictions to GT and return rows ordered like GT."""
    prediction_count, gaussian_count = pred.shape
    gt_count, _ = gt.shape
    pred_array = pred.cpu().numpy()
    gt_array = gt.cpu().numpy()
    matched_output = np.zeros((gt_count, gaussian_count), dtype=bool)
    if prediction_count == 0 or gt_count == 0:
        return matched_output

    cost_matrix = distance.cdist(pred_array, gt_array, metric="cityblock")
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    matched_output[col_ind] = pred_array[row_ind]
    return matched_output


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


def query_ids(entry: dict) -> tuple[str, str]:
    object_ids = entry["object_ids"]
    if len(object_ids) > 1:
        object_id_text = ",".join(str(object_id) for object_id in object_ids)
    elif len(object_ids) == 1:
        object_id_text = str(object_ids[0])
    else:
        object_id_text = "None"
    ours_id = (
        f"{entry['scene_id']}_{entry['ann_id']}_"
        f"{entry['object_name']}_{entry['eval_type']}"
    )
    baseline_id = (
        f"{entry['scene_id']}_{entry['object_name']}_"
        f"{object_id_text}_{entry['ann_id']}"
    )
    return ours_id, baseline_id


def activation_to_mask(
    activation_file: Path,
    mask_is_bool: bool,
    num_gaussians: int,
    device: torch.device,
) -> torch.Tensor:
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
    return mask


def load_prediction_masks(
    entry: dict,
    method: str,
    activation_root: Path,
    activation_subdir: str,
    activation_filename: str,
    mask_is_bool: bool,
    fallback_root: Path,
    num_gaussians: int,
    device: torch.device,
) -> tuple[torch.Tensor, list[Path], list[str]]:
    """Resolve activation files and load them into one mask per prediction."""
    ours_id, baseline_id = query_ids(entry)
    files: list[Path] = []
    formats: list[bool] = []

    if method == "ours":
        files = sorted(
            (activation_root / ours_id / activation_subdir).glob(
                activation_filename
            )
        )
        formats = [mask_is_bool] * len(files)
        if not files:
            drsplat_file = (
                activation_root
                / ours_id
                / "gaussians_drsplat"
                / "instance_all_indexes.npy"
            )
            if drsplat_file.is_file():
                files = [drsplat_file]
                formats = [False]
            else:
                fallback = METHOD_CONFIG["drsplat_question"]
                fallback_file = (
                    fallback_root
                    / baseline_id
                    / fallback["npy_subdir"]
                    / fallback["npy_filename"]
                )
                if fallback_file.is_file():
                    files = [fallback_file]
                    formats = [fallback["mask_is_bool"]]
    elif method == "drsplat":
        activation_file = (
            activation_root
            / ours_id
            / activation_subdir
            / activation_filename
        )
        if activation_file.is_file():
            files = [activation_file]
            formats = [mask_is_bool]
        else:
            fallback = METHOD_CONFIG["drsplat_question"]
            fallback_file = (
                fallback_root
                / baseline_id
                / fallback["npy_subdir"]
                / fallback["npy_filename"]
            )
            if fallback_file.is_file():
                files = [fallback_file]
                formats = [fallback["mask_is_bool"]]
    else:
        activation_file = (
            activation_root
            / baseline_id
            / activation_subdir
            / activation_filename
        )
        if activation_file.is_file():
            files = [activation_file]
            formats = [mask_is_bool]

    if not files:
        raise FileNotFoundError(
            "Activation file not found for "
            f"{entry['scene_id']} object_ids={entry['object_ids']} "
            f"ann_id={entry['ann_id']}"
        )

    masks = [
        activation_to_mask(path, file_format, num_gaussians, device)
        for path, file_format in zip(files, formats)
    ]
    return (
        torch.stack(masks),
        files,
        ["mask" if value else "indices" for value in formats],
    )


def parse_args():
    parser = ArgumentParser(description=__doc__)
    model_params = ModelParams(parser, sentinel=True)
    parser.add_argument("--method", choices=sorted(METHOD_CONFIG), required=True)
    parser.add_argument(
        "--eval-type",
        "--eval_type",
        dest="eval_type",
        choices=("mt", "st", "all"),
        default="st",
    )
    parser.add_argument(
        "--scene-id",
        "--scene_id",
        dest="scene_id",
        nargs="*",
        default=None,
        help="Optional subset of release Multi3DRefer scenes.",
    )
    parser.add_argument(
        "--filtering",
        action="store_true",
        help="Compatibility flag; copied weight filtering remains always enabled.",
    )
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument(
        "--multi3drefer-json",
        "--scanrefer_json",
        dest="multi3drefer_json",
        default=str(DATA_ROOT / "annotations" / "multi3drefer_val.json"),
        help="Full Multi3DRefer val JSON; release scenes are filtered in memory.",
    )
    parser.add_argument(
        "--labeled-gaussians-root",
        "--labeled_gaussians_root",
        dest="labeled_gaussians_root",
        default=str(DATA_ROOT / "ground_truth" / "labeled_gaussians_scanrefer"),
    )
    parser.add_argument(
        "--source-root",
        "--source_root",
        dest="source_root",
        default=str(DATA_ROOT / "raw" / "scanrefer" / "data"),
    )
    parser.add_argument(
        "--model-root",
        "--model_root",
        dest="model_root",
        default=str(OUTPUTS_ROOT / "3dgs" / "scanrefer"),
    )
    parser.add_argument(
        "--model-subdir",
        "--model_subdir",
        dest="model_subdir",
        default="pqgs_image_1_pq_openclip_fix_topk45_weight_128",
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
        help="Override the selected method's activation root.",
    )
    parser.add_argument(
        "--fallback-activation-root",
        default=None,
        help="DrSplat-question fallback root for ours/drsplat.",
    )
    parser.add_argument("--activation-subdir", default=None)
    parser.add_argument("--activation-filename", default=None)
    parser.add_argument(
        "--activation-format", choices=("indices", "mask"), default=None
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
        "fallback_activation_root",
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
    fallback_root = Path(
        args.fallback_activation_root
        or METHOD_CONFIG["drsplat_question"]["activation_root"]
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
        / "multi3drefer"
        / "evaluation"
        / f"{args.method}_{args.eval_type}"
    )

    scene_ids = load_scene_ids(args.manifest, "multi3drefer", args.scene_id)
    selected_scenes = set(scene_ids)
    full_data = load_json(args.multi3drefer_json)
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
        if args.eval_type == "mt":
            scene_entries = [
                item for item in scene_entries if len(item[1]["object_ids"]) > 1
            ]
        elif args.eval_type == "st":
            scene_entries = [
                item for item in scene_entries if len(item[1]["object_ids"]) == 1
            ]
        else:
            scene_entries = [
                item for item in scene_entries if len(item[1]["object_ids"]) >= 1
            ]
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
        ignored_np = find_opacity_mask(model_path, gaussians)
        ignored_device = torch.as_tensor(
            ignored_np, dtype=torch.bool, device=device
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
            pred_bool, activation_files, activation_formats = (
                load_prediction_masks(
                    entry,
                    args.method,
                    activation_root,
                    activation_subdir,
                    activation_filename,
                    mask_is_bool,
                    fallback_root,
                    num_gaussians,
                    device,
                )
            )
            gt_paths = [
                gt_root / scene_id / f"{object_id}_labels.npy"
                for object_id in entry["object_ids"]
            ]
            record = {
                "source_query_index": source_index,
                "scene_id": scene_id,
                "object_ids": entry["object_ids"],
                "ann_id": entry["ann_id"],
                "object_name": entry["object_name"],
                "eval_type": entry["eval_type"],
                "gaussian_index_files": [
                    release_reference(path) for path in activation_files
                ],
                "activation_formats": activation_formats,
                "prediction_gaussian_counts": [
                    int(mask.sum().item()) for mask in pred_bool
                ],
                "ground_truth_files": [
                    release_reference(path) for path in gt_paths
                ],
            }
            missing_gt = [path for path in gt_paths if not path.is_file()]
            if missing_gt:
                record.update(
                    {
                        "status": "skipped",
                        "reason": "missing_ground_truth",
                        "missing_ground_truth_files": [
                            release_reference(path) for path in missing_gt
                        ],
                    }
                )
                per_query.append(record)
                print(
                    "Warning: missing GT, skip: "
                    + ", ".join(str(path) for path in missing_gt)
                )
                continue

            gt_mask = torch.as_tensor(
                np.stack([np.load(path) for path in gt_paths])
            )
            if gt_mask.shape[1] != num_gaussians:
                record.update(
                    {
                        "status": "skipped",
                        "reason": "ground_truth_shape_mismatch",
                        "ground_truth_gaussians": int(gt_mask.shape[1]),
                        "model_gaussians": int(num_gaussians),
                    }
                )
                per_query.append(record)
                continue

            gt_mask[:, ignored_np] = False
            pred_bool[:, ignored_device] = False
            matched_pred_bool = torch.as_tensor(
                hungarian_matching_to_gt_shape(pred_bool, gt_mask)
            )
            num_pred = pred_bool.shape[0]
            query_ious = []
            query_dispersions = []
            for object_index in range(gt_mask.shape[0]):
                # Preserve the copied Multi3DRefer evaluator exactly: it uses
                # one scalar from the filtered weight vector per GT object.
                weight_i = weight[object_index]
                iou, dispersion = calculate_localization_one(
                    gt_mask[object_index],
                    matched_pred_bool[object_index],
                    weight_i,
                )
                query_ious.append(iou)
                query_dispersions.append(dispersion)

            denominator = max(gt_mask.shape[0], num_pred)
            iou_value = float(sum(query_ious) / denominator)
            dispersion_value = float(sum(query_dispersions) / denominator)
            scene_ious.append(iou_value)
            record.update(
                {
                    "status": "evaluated",
                    "matched_prediction_gaussian_counts": [
                        int(mask.sum().item()) for mask in matched_pred_bool
                    ],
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
        "benchmark": "multi3drefer",
        "method": args.method,
        "eval_type": args.eval_type,
        "manifest": release_reference(args.manifest),
        "annotation_file": release_reference(args.multi3drefer_json),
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
