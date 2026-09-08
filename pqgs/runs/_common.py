"""Shared manifest and path handling for release runners."""

import argparse
import json
import os
import shlex
import socket
import subprocess
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RELEASE_ROOT = PROJECT_ROOT.parent
DEFAULT_DATA_ROOT = Path(
    os.environ.get("SPLATREASONER_DATA_ROOT", RELEASE_ROOT / "data")
)
DEFAULT_OUTPUT_ROOT = Path(
    os.environ.get("SPLATREASONER_OUTPUT_ROOT", RELEASE_ROOT / "outputs")
)
DEFAULT_MANIFEST = DEFAULT_DATA_ROOT / "manifests" / "scenes.json"


def add_runtime_arguments(
    parser: argparse.ArgumentParser, include_assets: bool = False
) -> None:
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--partition", type=int, default=0)
    parser.add_argument("--num-partitions", type=int, default=1)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--dry-run", action="store_true")
    if include_assets:
        parser.add_argument("--pq-index", type=Path)
        parser.add_argument("--negative-text-features", type=Path)


def load_json(path: Path) -> Any:
    with path.resolve().open("r", encoding="utf-8") as handle:
        return json.load(handle)


def validate_partition(partition: int, count: int) -> None:
    if count < 1:
        raise ValueError("--num-partitions must be positive")
    if partition < 0 or partition >= count:
        raise ValueError("--partition must satisfy 0 <= partition < num-partitions")


def select_partition(
    items: Iterable[Any],
    partition: int,
    count: int,
    key,
) -> List[Any]:
    validate_partition(partition, count)
    return sorted(items, key=key)[partition::count]


def load_manifest(path: Path) -> Dict[str, Any]:
    manifest = load_json(path)
    if manifest.get("version") != 1:
        raise ValueError(f"unsupported scene manifest version: {manifest.get('version')}")
    return manifest


def eqa_scene_records(
    manifest: Dict[str, Any], dataset: str
) -> List[Tuple[str, str]]:
    return [
        (item["scene_id"], Path(item["episode_history"]).name)
        for item in manifest["eqa"][dataset]
    ]


def grounding_scene_ids(manifest: Dict[str, Any], task: str) -> List[str]:
    return list(manifest["grounding"][task])


def source_root(data_root: Path, dataset: str) -> Path:
    if dataset == "hm3d":
        return data_root / "frames" / "hm3d-v0"
    if dataset == "scannet":
        return data_root / "frames" / "scannet-v0"
    if dataset == "scanrefer":
        return data_root / "raw" / "scanrefer" / "data"
    raise ValueError(f"unknown dataset: {dataset}")


def model_root(output_root: Path, dataset: str) -> Path:
    return output_root / "3dgs" / dataset


def process_environment(gpu: str, threads: int) -> Dict[str, str]:
    env = os.environ.copy()
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": str(gpu),
            "OMP_NUM_THREADS": str(threads),
            "MKL_NUM_THREADS": str(threads),
            "NUMEXPR_NUM_THREADS": str(threads),
        }
    )
    return env


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("", 0))
        return int(listener.getsockname()[1])


def run_command(
    command: Sequence[str],
    env: Dict[str, str],
    dry_run: bool,
    required_paths: Sequence[Path] = (),
) -> bool:
    print(shlex.join(str(part) for part in command))
    if dry_run:
        return True
    missing = [path for path in required_paths if not path.exists()]
    if missing:
        for path in missing:
            print(f"[error] missing required path: {path}")
        return False
    try:
        subprocess.run(command, cwd=PROJECT_ROOT, env=env, check=True)
    except subprocess.CalledProcessError as error:
        print(f"[error] command exited with status {error.returncode}")
        return False
    return True
