#!/usr/bin/env python3
"""Train base 3DGS scenes selected by the release manifest.

Usage: python runs/reconstruct.py hm3d --gpu 0
"""

import argparse
import json
import os
import shlex
import socket
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RELEASE_ROOT = PROJECT_ROOT.parent
DEFAULT_DATA_ROOT = Path(
    os.environ.get("SPLATREASONER_DATA_ROOT", RELEASE_ROOT / "data")
)
DEFAULT_OUTPUT_ROOT = Path(
    os.environ.get("SPLATREASONER_OUTPUT_ROOT", RELEASE_ROOT / "outputs")
)
DEFAULT_MANIFEST = DEFAULT_DATA_ROOT / "manifests" / "scenes.json"


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("hm3d", "scannet", "scanrefer"))
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--model-root", type=Path)
    parser.add_argument("--partition", type=int, default=0)
    parser.add_argument("--num-partitions", type=int, default=1)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--port", type=int)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def _load_manifest(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if manifest.get("version") != 1:
        raise ValueError(f"unsupported scene manifest version: {manifest.get('version')}")
    return manifest


def _scene_names(manifest: Dict, dataset: str) -> List[str]:
    if dataset in ("hm3d", "scannet"):
        return sorted(
            Path(item["episode_history"]).name
            for item in manifest["eqa"][dataset]
        )
    return sorted(manifest["grounding"]["scanrefer"])


def _default_source_root(data_root: Path, dataset: str) -> Path:
    if dataset == "hm3d":
        return data_root / "frames" / "hm3d-v0"
    if dataset == "scannet":
        return data_root / "frames" / "scannet-v0"
    return data_root / "raw" / "scanrefer" / "data"


def _validate_partition(partition: int, count: int) -> None:
    if count < 1:
        raise ValueError("--num-partitions must be positive")
    if partition < 0 or partition >= count:
        raise ValueError("--partition must satisfy 0 <= partition < num-partitions")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("", 0))
        return int(listener.getsockname()[1])


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    _validate_partition(args.partition, args.num_partitions)

    manifest = _load_manifest(args.manifest.resolve())
    scenes = _scene_names(manifest, args.dataset)
    scenes = scenes[args.partition::args.num_partitions]
    source_root = (args.source_root or _default_source_root(args.data_root, args.dataset)).resolve()
    model_root = (
        args.model_root or args.output_root / "3dgs" / args.dataset
    ).resolve()
    port = args.port if args.port is not None else _free_port()

    env = os.environ.copy()
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": str(args.gpu),
            "OMP_NUM_THREADS": "4",
            "MKL_NUM_THREADS": "4",
            "NUMEXPR_NUM_THREADS": "4",
        }
    )

    failures = 0
    for scene in scenes:
        scene_path = source_root / scene
        model_path = model_root / scene
        checkpoint = model_path / "chkpnt30000.pth"
        if checkpoint.exists() and not args.force:
            print(f"[skip] {scene}: {checkpoint} exists")
            continue

        depth_dir = "depth" if args.dataset == "hm3d" else "depth_bilinear"
        command = [
            sys.executable,
            str(PROJECT_ROOT / "train.py"),
            "-s",
            str(scene_path),
            "-m",
            str(model_path),
            "-d",
            str(scene_path / depth_dir),
            "--port",
            str(port),
            "--disable_viewer",
        ]
        print(shlex.join(command))
        if args.dry_run:
            continue
        if not scene_path.is_dir():
            print(f"[error] missing scene directory: {scene_path}", file=sys.stderr)
            failures += 1
            continue
        try:
            subprocess.run(command, cwd=PROJECT_ROOT, env=env, check=True)
        except subprocess.CalledProcessError as error:
            print(f"[error] {scene}: exit {error.returncode}", file=sys.stderr)
            failures += 1

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
