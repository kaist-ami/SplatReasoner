# Copyright (c) Meta Platforms, Inc. and affiliates.

# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import json
import os
import pickle
from pathlib import Path

import habitat_sim
import numpy as np
import tqdm
from config import make_cfg
from PIL import Image

os.environ["MAGNUM_LOG"] = "quiet"
os.environ["HABITAT_SIM_LOG"] = "quiet"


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
        "--states-directory",
        type=Path,
        default=(
            release_root
            / "data"
            / "raw"
            / "open-eqa-hm3d-states"
            / "hm3d-v0"
        ),
        help="root containing {episode}/*.pkl OpenEQA agent states",
    )
    parser.add_argument(
        "--hm3d-root",
        type=Path,
        default=release_root / "data" / "raw" / "hm3d" / "val",
        help="path to the HM3D validation scene directories",
    )
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=release_root / "data" / "frames" / "hm3d-v0",
        help="generated frame output root",
    )
    parser.add_argument(
        "--scene",
        nargs="+",
        help="optional episode names or HM3D scene IDs; defaults to manifest scenes",
    )
    parser.add_argument(
        "--max-num-frames",
        type=int,
        default=None,
        help="optional maximum agent states rendered per episode",
    )
    parser.add_argument(
        "--rgb-only",
        action="store_true",
        help="only extract rgb frames (default: false)",
    )
    args = parser.parse_args()
    return args


def target_episodes(args: argparse.Namespace) -> list[str]:
    manifest = json.loads(args.manifest.read_text())
    records = manifest["eqa"]["hm3d"]
    requested = set(args.scene or [])
    episodes = []
    matched = set()
    for record in records:
        episode = Path(record["episode_history"]).name
        scene_id = record["scene_id"]
        if requested and episode not in requested and scene_id not in requested:
            continue
        episodes.append(episode)
        matched.update(requested & {episode, scene_id})
    missing = requested - matched
    if missing:
        raise ValueError(f"Unknown HM3D release scenes: {sorted(missing)}")
    return sorted(episodes)


def get_config(
    scene_id: str, sensor_position: float
) -> habitat_sim.simulator.Configuration:
    settings = {
        "scene_id": scene_id,
        "sensor_hfov": 90,
        "sensor_width": 1920,
        "sensor_height": 1080,
        "sensor_position": sensor_position,  # height only
    }
    return make_cfg(settings)


def load_sim(path: Path, hm3d_root: Path) -> habitat_sim.Simulator:
    data = pickle.load(path.open("rb"))
    scene_id = Path(data["scene_id"])
    if not scene_id.is_file():
        scene_id = hm3d_root / scene_id.parent.name / scene_id.name
    if not scene_id.is_file():
        raise FileNotFoundError(f"HM3D scene mesh not found: {scene_id}")
    agent_state = data["agent_state"]
    sensor_position = (
        agent_state.sensor_states["rgb"].position[1] - agent_state.position[1]
    )
    cfg = get_config(scene_id=str(scene_id), sensor_position=sensor_position)
    return habitat_sim.Simulator(cfg)


def save_intrinsics(path: Path, output_folder: Path) -> None:
    data = pickle.load(path.open("rb"))
    height, width = data["resolution"]
    hfov = np.deg2rad(data["hfov"])
    vfov = hfov * height / width
    K = np.array(
        [
            [width / np.tan(hfov / 2.0) / 2.0, 0.0, width / 2, 0.0],
            [0.0, height / np.tan(vfov / 2.0) / 2.0, height / 2, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    np.savetxt(output_folder / "intrinsic_color.txt", K, fmt="%.6f")
    np.savetxt(output_folder / "intrinsic_depth.txt", K, fmt="%.6f")


def save_pose(path: Path, sim: habitat_sim.Simulator, cam_path: Path) -> None:
    camera_pose_path = cam_path / f"{path.stem}.txt"
    camera_pose = sim._sensors["rgb"]._sensor_object.node.absolute_transformation()
    np.savetxt(camera_pose_path, camera_pose, fmt="%.6f")


def save_depth(path: Path, sim: habitat_sim.Simulator, depth_path: Path) -> None:
    obs = sim.get_sensor_observations()
    np.save(depth_path / f"{path.stem}.npy", obs["depth"])


def save_color(path: Path, sim: habitat_sim.Simulator, image_path: Path) -> None:
    obs = sim.get_sensor_observations()
    rgb_path = image_path / f"{path.stem}.png"
    Image.fromarray(obs["rgb"]).convert("RGB").save(rgb_path)


def save_transforms_intrinsic(path):
    data = pickle.load(path.open("rb"))
    height, width = data["resolution"]
    hfov = np.deg2rad(data["hfov"])
    vfov = hfov * height / width
    K = np.array(
        [
            [width / np.tan(hfov / 2.0) / 2.0, 0.0, width / 2, 0.0],
            [0.0, height / np.tan(vfov / 2.0) / 2.0, height / 2, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )

    fx = K[0, 0]
    fy = K[1, 1]
    cx = K[0, 2]
    cy = K[1, 2]

    return fx, fy, cx, cy, height, width, hfov

def save_transforms_pose(path: Path, sim: habitat_sim.Simulator) -> None:
    cam_name = str(path).split("/")[-1].split(".")[0]
    camera_pose = sim._sensors["rgb"]._sensor_object.node.absolute_transformation()  # column-major

    return camera_pose, cam_name


def extract_frames(
    states_folder: Path,
    output_folder: Path,
    args: argparse.Namespace,
) -> None:
    files = sorted(states_folder.glob("*.pkl"))
    if args.max_num_frames is not None:
        files = files[: args.max_num_frames]
    if not files:
        raise FileNotFoundError(f"No agent-state .pkl files found in {states_folder}")

    print(f"Extracting {len(files)} frames to: {output_folder}")
    output_folder.mkdir(parents=True, exist_ok=True)
    image_path = output_folder / "images"
    image_path.mkdir(exist_ok=True)
    cam_path = output_folder / "cam"
    depth_path = output_folder / "depth"
    if not args.rgb_only:
        cam_path.mkdir(exist_ok=True)
        depth_path.mkdir(exist_ok=True)
        save_intrinsics(files[0], output_folder)

    sim = load_sim(path=files[0], hm3d_root=args.hm3d_root)
    print("Processing {} agent positions...".format(len(files)))

    frames = []
    try:
        for idx, path in enumerate(files):
            data = pickle.load(path.open("rb"))
            agent = sim.get_agent(0)
            agent.set_state(data["agent_state"])

            if not args.rgb_only:
                save_pose(path, sim, cam_path)
                save_depth(path, sim, depth_path)
            save_color(path, sim, image_path)

            if idx == 0:
                fx, fy, cx, cy, height, width, hfov = save_transforms_intrinsic(path)
            cam_pose, cam_name = save_transforms_pose(path, sim)
            cam_pose = np.array([list(row) for row in cam_pose]).T

            rot_x_90 = np.array(
                [
                    [1, 0, 0, 0],
                    [0, 0, -1, 0],
                    [0, 1, 0, 0],
                    [0, 0, 0, 1],
                ],
                dtype=np.float64,
            )
            frames.append(
                {
                    "file_path": f"images/{cam_name}",
                    "transform_matrix": (rot_x_90 @ cam_pose).tolist(),
                }
            )
    finally:
        sim.close()

    transforms = {
        "camera_angle_x": float(hfov),
        "height": int(height),
        "width": int(width),
        "fl_x": float(fx),
        "fl_y": float(fy),
        "cx": float(cx),
        "cy": float(cy),
        "frames": frames,
    }
    for filename in ("transforms_train.json", "transforms_test.json"):
        with (output_folder / filename).open("w") as handle:
            json.dump(transforms, handle, indent=4)

    print(f"Extracting frames to: {output_folder} done!")


def main(args):
    episodes = target_episodes(args)
    for episode in tqdm.tqdm(episodes):
        extract_frames(
            args.states_directory / episode,
            args.output_directory / episode,
            args,
        )


if __name__ == "__main__":
    main(parse_args())
