"""Distill ScanNet object masks onto release 3D Gaussian models."""

from __future__ import annotations

import os

os.environ["MKL_NUM_THREADS"] = "24"
os.environ["NUMEXPR_NUM_THREADS"] = "24"
os.environ["OMP_NUM_THREADS"] = "24"

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from plyfile import PlyData
from tqdm import tqdm

from _common import (
    DATA_ROOT,
    DEFAULT_MANIFEST,
    OUTPUTS_ROOT,
    add_pqgs_to_path,
    load_json,
    load_scene_ids,
    prepare_output_dir,
    release_reference,
    write_json,
)

add_pqgs_to_path()

from arguments import (  # noqa: E402
    ModelParams,
    PipelineParams,
    get_combined_args,
)
from gaussian_renderer import GaussianModel  # noqa: E402


def compute_cov_3d(
    scale: torch.Tensor, rotation: torch.Tensor, mod: float = 1
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute 3D covariance matrices from Gaussian scale and rotation."""
    count = scale.shape[0]
    scaling = torch.zeros(
        (count, 3, 3), dtype=scale.dtype, device=scale.device
    )
    scaling[:, 0, 0] = mod * scale[:, 0]
    scaling[:, 1, 1] = mod * scale[:, 1]
    scaling[:, 2, 2] = mod * scale[:, 2]

    r, x, y, z = (
        rotation[:, 0],
        rotation[:, 1],
        rotation[:, 2],
        rotation[:, 3],
    )
    rotation_matrix = torch.zeros(
        (count, 3, 3), dtype=rotation.dtype, device=rotation.device
    )
    rotation_matrix[:, 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    rotation_matrix[:, 0, 1] = 2.0 * (x * y - r * z)
    rotation_matrix[:, 0, 2] = 2.0 * (x * z + r * y)
    rotation_matrix[:, 1, 0] = 2.0 * (x * y + r * z)
    rotation_matrix[:, 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    rotation_matrix[:, 1, 2] = 2.0 * (y * z - r * x)
    rotation_matrix[:, 2, 0] = 2.0 * (x * z - r * y)
    rotation_matrix[:, 2, 1] = 2.0 * (y * z + r * x)
    rotation_matrix[:, 2, 2] = 1.0 - 2.0 * (x * x + y * y)

    transform = torch.bmm(scaling, rotation_matrix)
    covariance = torch.bmm(transform.transpose(1, 2), transform)
    covariance_upper = torch.zeros(
        (count, 6), dtype=covariance.dtype, device=covariance.device
    )
    covariance_upper[:, 0] = covariance[:, 0, 0]
    covariance_upper[:, 1] = covariance[:, 0, 1]
    covariance_upper[:, 2] = covariance[:, 0, 2]
    covariance_upper[:, 3] = covariance[:, 1, 1]
    covariance_upper[:, 4] = covariance[:, 1, 2]
    covariance_upper[:, 5] = covariance[:, 2, 2]
    return covariance_upper, covariance


def read_labels_from_ply(file_path: Path) -> tuple[np.ndarray, np.ndarray]:
    ply_data = PlyData.read(str(file_path))
    vertex_data = ply_data["vertex"].data
    points = np.vstack(
        [vertex_data["x"], vertex_data["y"], vertex_data["z"]]
    ).T
    return points, vertex_data["label"]


def collect_scene_objects(
    annotations: list[dict], selected_scene_ids: set[str]
) -> dict[str, list[dict]]:
    """Support referring-segmentation, ScanRefer, and Multi3DRefer records."""
    scene_objects = {scene_id: [] for scene_id in selected_scene_ids}
    for item in annotations:
        scene_id = item.get("scene_id") or item.get("episode_scene")
        if scene_id not in selected_scene_ids:
            continue
        if "object_id" in item:
            object_ids = [item["object_id"]]
        elif "object_ids" in item:
            object_ids = item["object_ids"]
        else:
            object_ids = [int(item["target_id"].split("_")[-2])]
        object_name = item.get("object_name")
        if object_name is None:
            object_name = item.get("selected_classes", ["unknown"])[0]
        for object_id in object_ids:
            scene_objects[scene_id].append(
                {
                    "object_id": object_id,
                    "object_name": object_name,
                    "ann_id": item.get("ann_id"),
                }
            )
    return scene_objects


def get_object_segments(
    scans_root: Path, scene_id: str, object_id: str | int
) -> list[int] | None:
    aggregation_path = (
        scans_root / scene_id / f"{scene_id}.aggregation.json"
    )
    if not aggregation_path.is_file():
        raise FileNotFoundError(
            f"Aggregation file not found: {aggregation_path}"
        )
    aggregation = load_json(aggregation_path)
    target_segments = None
    for group in aggregation["segGroups"]:
        if int(group["objectId"]) == int(object_id):
            target_segments = group["segments"]
    return target_segments


def get_point_mask_from_segments(
    scans_root: Path, scene_id: str, target_segments: list[int]
) -> np.ndarray | None:
    segments_path = (
        scans_root
        / scene_id
        / f"{scene_id}_vh_clean_2.0.010000.segs.json"
    )
    if not segments_path.is_file():
        return None
    segment_data = load_json(segments_path)
    return np.isin(np.asarray(segment_data["segIndices"]), target_segments)


def filter_gaussians_near_points(
    gs_positions: torch.Tensor,
    target_points: torch.Tensor,
    radius: float = 0.1,
    chunk_size: int | None = None,
) -> torch.Tensor:
    """Find Gaussians within radius, optionally chunking the cdist."""
    if len(target_points) == 0:
        return torch.zeros(
            len(gs_positions),
            dtype=torch.bool,
            device=gs_positions.device,
        )
    count = gs_positions.shape[0]
    if chunk_size is not None and count > chunk_size:
        mask = torch.zeros(
            count, dtype=torch.bool, device=gs_positions.device
        )
        for start in range(0, count, chunk_size):
            end = min(start + chunk_size, count)
            distances = torch.cdist(
                gs_positions[start:end], target_points
            )
            mask[start:end] = torch.min(distances, dim=1)[0] <= radius
            del distances
        return mask
    distances = torch.cdist(gs_positions, target_points)
    return torch.min(distances, dim=1)[0] <= radius


def parse_args():
    parser = ArgumentParser(description=__doc__)
    model_params = ModelParams(parser, sentinel=True)
    PipelineParams(parser)
    parser.add_argument(
        "--task",
        choices=("referring_segmentation", "scanrefer", "multi3drefer"),
        default="scanrefer",
        help="Manifest scene list and default annotation file to use.",
    )
    parser.add_argument(
        "--scene-id",
        "--scene_id",
        dest="scene_id",
        nargs="*",
        default=None,
        help="Optional subset of the selected task's release scenes.",
    )
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument(
        "--annotations-json",
        "--scanrefer_json",
        dest="annotations_json",
        default=None,
        help="Full ScanRefer or Multi3DRefer JSON; scenes are filtered in memory.",
    )
    parser.add_argument(
        "--scans-root",
        "--scans_root",
        dest="scans_root",
        default=None,
    )
    parser.add_argument(
        "--source-root",
        default=None,
    )
    parser.add_argument(
        "--model-root",
        default=None,
    )
    parser.add_argument(
        "--model-subdir",
        default="",
        help="Optional subdirectory below each scene model directory.",
    )
    parser.add_argument("--checkpoint-name", default="chkpnt30000.pth")
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        dest="output_dir",
        default=None,
    )
    parser.add_argument("--radius", type=float, default=0.1)
    parser.add_argument("--chunk-size", "--chunk_size", dest="chunk_size", type=int, default=20000)
    return get_combined_args(parser), model_params


def process_scene(
    scene_id: str,
    objects: list[dict],
    args,
    model_params: ModelParams,
    scans_root: Path,
    output_dir: Path,
) -> list[dict]:
    model_scene = getattr(args, "scene_name_map", {}).get(scene_id, scene_id)
    args.source_path = str(Path(args.source_root) / model_scene)
    args.model_path = str(
        Path(args.model_root) / model_scene / args.model_subdir
    )
    model_path = Path(args.model_path)
    if not model_path.is_dir():
        raise FileNotFoundError(f"3DGS model directory not found: {model_path}")

    model = model_params.extract(args)
    model.sh_degree = getattr(model, "sh_degree", 3)
    gaussians = GaussianModel(model.sh_degree)
    checkpoint = model_path / args.checkpoint_name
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

    gt_ply = (
        scans_root / scene_id / f"{scene_id}_vh_clean_2.labels.ply"
    )
    points, _ = read_labels_from_ply(gt_ply)
    points = torch.as_tensor(points, dtype=torch.float64)

    epsilon = 1e-6
    gs_positions = gaussians.get_xyz.clone().detach().cpu().to(torch.float64)
    gs_scales = (
        gaussians.get_scaling.clone().detach().cpu().to(torch.float64)
    )
    gs_rotation = (
        gaussians.get_rotation.clone().detach().cpu().to(torch.float64)
    )
    gs_scales += epsilon
    _, covariance = compute_cov_3d(gs_scales, gs_rotation)
    inverse_covariance = torch.linalg.inv(covariance)
    valid_gaussians = torch.linalg.cholesky_ex(covariance).info.eq(0)
    print(
        f"{scene_id}: valid Gaussians "
        f"{valid_gaussians.sum()}/{len(valid_gaussians)}"
    )

    original_features_dc = gaussians._features_dc.clone()
    original_features_rest = gaussians._features_rest.clone()
    original_opacity = gaussians._opacity.clone()
    processed_object_ids: set[int] = set()
    outputs: list[dict] = []
    scene_output = output_dir / scene_id
    scene_output.mkdir(parents=True, exist_ok=True)

    for object_info in tqdm(objects, desc=f"Distilling {scene_id}"):
        object_id = int(object_info["object_id"])
        if object_id in processed_object_ids:
            continue
        processed_object_ids.add(object_id)

        gaussians._features_dc = original_features_dc.clone()
        gaussians._features_rest = original_features_rest.clone()
        gaussians._opacity = original_opacity.clone()
        allocation = torch.zeros(
            (len(gs_positions), 2), dtype=torch.float64
        )

        target_segments = get_object_segments(
            scans_root, scene_id, object_id
        )
        if target_segments is None:
            print(
                f"Warning: no segments for {scene_id} object_id={object_id}"
            )
            continue
        point_mask = get_point_mask_from_segments(
            scans_root, scene_id, target_segments
        )
        if point_mask is None:
            print(
                f"Warning: no point mask for {scene_id} object_id={object_id}"
            )
            continue
        point_mask_torch = torch.from_numpy(point_mask)
        target_points = points[point_mask_torch]
        if len(target_points) == 0:
            print(
                f"Warning: no target points for {scene_id} object_id={object_id}"
            )
            continue

        chunk_size = args.chunk_size if len(gs_positions) > 30000 else None
        near_mask = filter_gaussians_near_points(
            gs_positions,
            target_points,
            radius=args.radius,
            chunk_size=chunk_size,
        )
        near_mask &= valid_gaussians
        if near_mask.sum() == 0:
            print(
                f"Warning: no nearby Gaussians for {scene_id} "
                f"object_id={object_id}"
            )
            continue

        nearby_positions = gs_positions[near_mask]
        nearby_inverse_covariance = inverse_covariance[near_mask]
        for point in target_points:
            difference = nearby_positions - point
            quadratic = torch.sum(
                difference.unsqueeze(1)
                @ nearby_inverse_covariance
                @ difference.unsqueeze(-1),
                dim=(1, 2),
            )
            allocation[near_mask, 1] += torch.exp(-0.5 * quadratic)

        background_points = points[~point_mask_torch]
        if len(background_points) > 0:
            background_distances = torch.cdist(
                target_points, background_points
            )
            nearby_background = background_points[
                torch.any(
                    background_distances < args.radius * 2, dim=0
                )
            ]
            if len(nearby_background) > 0:
                max_background = min(
                    len(nearby_background), len(target_points) * 2
                )
                sample = torch.randperm(len(nearby_background))[
                    :max_background
                ]
                for point in nearby_background[sample]:
                    difference = nearby_positions - point
                    quadratic = torch.sum(
                        difference.unsqueeze(1)
                        @ nearby_inverse_covariance
                        @ difference.unsqueeze(-1),
                        dim=(1, 2),
                    )
                    allocation[near_mask, 0] += torch.exp(
                        -0.5 * quadratic
                    )

        gaussian_labels = torch.zeros(
            len(gs_positions), dtype=torch.long
        )
        gaussian_labels[near_mask] = torch.argmax(
            allocation[near_mask], dim=1
        )

        offset = 0.5
        sh_c0 = 0.28209479177387814
        object_color = torch.tensor(
            [230, 44, 12], dtype=torch.float64
        ) / 255
        gaussians._features_dc = gaussians._features_dc.detach()
        gaussians._features_rest = gaussians._features_rest.detach()
        gaussians._opacity = gaussians._opacity.detach()
        gaussians._opacity[
            (~valid_gaussians).to(gaussians._opacity.device)
        ] = -10
        feature_device = gaussians._features_dc.device
        object_mask = (gaussian_labels == 1).to(feature_device)
        original_colors = (
            gaussians._features_dc[:, 0, :] * sh_c0 + offset
        ).clamp(0, 1)
        new_colors = original_colors.clone()
        new_colors[object_mask] = object_color.to(
            device=feature_device, dtype=new_colors.dtype
        )
        gaussians._features_dc[:, 0, :] = (
            new_colors - offset
        ) / sh_c0
        gaussians._features_rest[:, :, :] = 0

        label_path = scene_output / f"{object_id}_labels.npy"
        index_path = scene_output / f"{object_id}_indices.npy"
        ply_path = scene_output / f"{object_id}_point_cloud.ply"
        np.save(label_path, gaussian_labels.numpy())
        np.save(
            index_path,
            torch.where(gaussian_labels == 1)[0].numpy(),
        )
        gaussians.save_ply(str(ply_path))
        outputs.append(
            {
                "scene_id": scene_id,
                "object_id": object_id,
                "object_name": object_info["object_name"],
                "gaussian_labels_file": release_reference(label_path),
                "gaussian_indices_file": release_reference(index_path),
                "colored_gaussians_file": release_reference(ply_path),
                "object_gaussians": int(
                    (gaussian_labels == 1).sum().item()
                ),
                "total_gaussians": int(len(gaussian_labels)),
            }
        )
    return outputs


def main() -> None:
    args, model_params = parse_args()
    annotation_default = {
        "referring_segmentation": DATA_ROOT
        / "annotations"
        / "fine_grained_questions_simple.json",
        "scanrefer": DATA_ROOT
        / "annotations"
        / "ScanRefer_filtered_val.json",
        "multi3drefer": DATA_ROOT
        / "annotations"
        / "multi3drefer_val.json",
    }
    annotation_path = Path(
        getattr(args, "annotations_json", None)
        or annotation_default[args.task]
    )
    scene_ids = load_scene_ids(
        args.manifest, args.task, getattr(args, "scene_id", None)
    )
    source_manifest = load_json(args.manifest)
    if args.task == "referring_segmentation":
        args.scene_name_map = {
            item["scene_id"]: Path(item["episode_history"]).name
            for item in source_manifest["eqa"]["scannet"]
        }
        args.source_root = getattr(args, "source_root", None) or str(
            DATA_ROOT / "frames" / "scannet-v0"
        )
        args.model_root = getattr(args, "model_root", None) or str(
            OUTPUTS_ROOT / "3dgs" / "scannet"
        )
        args.output_dir = getattr(args, "output_dir", None) or str(
            DATA_ROOT / "ground_truth" / "labeled_gaussians_scannet200"
        )
        scannet_root = DATA_ROOT / "raw" / "scannet"
        direct_scans = scannet_root / "scans"
        nested_scans = scannet_root / "datasets" / "scans"
        args.scans_root = getattr(args, "scans_root", None) or str(
            direct_scans if direct_scans.is_dir() else nested_scans
        )
    else:
        args.scene_name_map = {}
        args.source_root = getattr(args, "source_root", None) or str(
            DATA_ROOT / "raw" / "scanrefer" / "data"
        )
        args.model_root = getattr(args, "model_root", None) or str(
            OUTPUTS_ROOT / "3dgs" / "scanrefer"
        )
        args.output_dir = getattr(args, "output_dir", None) or str(
            DATA_ROOT / "ground_truth" / "labeled_gaussians_scanrefer"
        )
        args.scans_root = getattr(args, "scans_root", None) or str(
            DATA_ROOT / "raw" / "scanrefer" / "datasets" / "scans"
        )
    annotations = load_json(annotation_path)
    objects_by_scene = collect_scene_objects(
        annotations, set(scene_ids)
    )
    output_dir = prepare_output_dir(args.output_dir)
    scans_root = Path(args.scans_root)

    outputs: list[dict] = []
    for scene_id in scene_ids:
        objects = objects_by_scene.get(scene_id, [])
        if not objects:
            print(f"Warning: no annotations for release scene {scene_id}")
            continue
        outputs.extend(
            process_scene(
                scene_id,
                objects,
                args,
                model_params,
                scans_root,
                output_dir,
            )
        )

    manifest = {
        "task": args.task,
        "scene_ids": scene_ids,
        "source_manifest": release_reference(args.manifest),
        "annotation_file": release_reference(annotation_path),
        "objects": outputs,
    }
    write_json(
        output_dir / f"distillation_{args.task}.json",
        manifest,
    )
    print(
        f"Wrote {len(outputs)} distilled object records to {output_dir}"
    )


if __name__ == "__main__":
    main()
