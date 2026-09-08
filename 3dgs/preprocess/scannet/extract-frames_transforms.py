# Copyright (c) Meta Platforms, Inc. and affiliates.

# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import json
from pathlib import Path
from typing import Dict

import tqdm
from SensorData_transforms import SensorData

import os

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    release_root = Path(__file__).resolve().parents[3]
    parser.add_argument(
        "--manifest",
        type=Path,
        default=release_root / "data" / "manifests" / "scenes.json",
        help="release scene manifest",
    )
    parser.add_argument(
        "--scannet-root",
        type=Path,
        default=release_root / "data" / "raw" / "scannet",
        help="path containing scans/, scans_test/, or datasets/scans/",
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=release_root / "data" / "frames",
        help="generated frame output root",
    )
    parser.add_argument(
        "--scene",
        nargs="+",
        help="optional episode names or ScanNet scene IDs; defaults to manifest scenes",
    )
    parser.add_argument(
        "--rgb-only",
        action="store_true",
        help="only extract rgb frames (default: false)",
    )
    parser.add_argument(
        "--max-num-frames",
        type=int,
        default=600,
        help="maximum frames to extract from a scene (default: 600)",
    )
    parser.add_argument(
        "--frame-skip",
        type=int,
        default=10,
        help="frame interval used in transforms JSON (default: 10)",
    )
    args = parser.parse_args()
    args.output_directory.mkdir(parents=True, exist_ok=True)
    return args


def get_folder_to_scene(args: argparse.Namespace) -> Dict[str, str]:
    manifest = json.loads(args.manifest.read_text())
    requested = set(args.scene or [])
    scenes = {}
    matched = set()
    for item in manifest["eqa"]["scannet"]:
        folder = item["episode_history"]
        episode = Path(folder).name
        scene_id = item["scene_id"]
        if requested and episode not in requested and scene_id not in requested:
            continue
        scenes[folder] = scene_id
        matched.update(requested & {episode, scene_id})
    missing = requested - matched
    if missing:
        raise ValueError(f"Unknown ScanNet release scenes: {sorted(missing)}")
    return dict(sorted(scenes.items()))


def get_scene_path(args: argparse.Namespace, scene: str) -> Path:
    for folder in (
        Path("scans"),
        Path("scans_test"),
        Path("datasets") / "scans",
        Path("datasets") / "scans_test",
    ):
        scene_path = args.scannet_root / folder / scene / (scene + ".sens")
        if scene_path.exists():
            return scene_path
    raise ValueError("scene ({}) not found in {}".format(scene, args.scannet_root))


def extract_frames(
    scene_path: str, output_folder: Path, args: argparse.Namespace
) -> None:
    output_folder.mkdir(exist_ok=True, parents=True)
    output_folder = str(output_folder)

    print("Extracting frames to: {}".format(output_folder))
    sd = SensorData(scene_path)
    
    # save data
    cam_path = os.path.join(output_folder, "cam")
    depth_path = os.path.join(output_folder, "depth")
    image_path = os.path.join(output_folder, "images")

    if not os.path.exists(cam_path):
        os.makedirs(cam_path, exist_ok=True)
    if not os.path.exists(depth_path):
        os.makedirs(depth_path, exist_ok=True)
    if not os.path.exists(image_path):
        os.makedirs(image_path, exist_ok=True)
    

    sd.export_intrinsics(output_folder)
    sd.export_poses(cam_path, num_frames=args.max_num_frames)
    sd.export_depth_images(depth_path, num_frames=args.max_num_frames)
    sd.export_color_images(image_path, num_frames=args.max_num_frames)

    sd.export_colmap_intrinsics(output_folder)
    
    sd.export_transforms_poses(
        output_folder,
        frame_skip=args.frame_skip,
        num_frames=args.max_num_frames,
    )

    # file = open(os.path.join(output_folder, "points3D.txt"), "w")
    # file.close()

    print("Extracting frames to: {} done!".format(output_folder))


def main(args):
    folder_to_scene = get_folder_to_scene(args)
    for folder, scene in tqdm.tqdm(folder_to_scene.items()):
        output_folder = args.output_directory / folder
        scene_path = get_scene_path(args, scene)
        extract_frames(scene_path=scene_path, output_folder=output_folder, args=args)


if __name__ == "__main__":
    main(parse_args())
