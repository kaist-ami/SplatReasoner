"""Shared release-path and output helpers for grounding evaluation."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Iterable

import numpy as np


GROUNDING_EVAL_ROOT = Path(__file__).resolve().parent
RELEASE_ROOT = GROUNDING_EVAL_ROOT.parent
DATA_ROOT = Path(
    os.environ.get("SPLATREASONER_DATA_ROOT", RELEASE_ROOT / "data")
)
OUTPUTS_ROOT = Path(
    os.environ.get("SPLATREASONER_OUTPUT_ROOT", RELEASE_ROOT / "outputs")
)
PQGS_ROOT = RELEASE_ROOT / "pqgs"
DEFAULT_MANIFEST = DATA_ROOT / "manifests" / "scenes.json"

THRESHOLDS = {
    "Acc@2": 0.02,
    "Acc@5": 0.05,
    "Acc@8": 0.08,
    "Acc@10": 0.10,
    "Acc@15": 0.15,
    "Acc@20": 0.20,
}


def add_pqgs_to_path() -> None:
    """Make release-local pqgs modules importable."""
    pqgs = str(PQGS_ROOT)
    if pqgs not in sys.path:
        sys.path.insert(0, pqgs)


def load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_scene_ids(
    manifest_path: str | Path,
    benchmark: str,
    requested_scene_ids: Iterable[str] | None = None,
) -> list[str]:
    """Load a benchmark's release scenes and optionally narrow that list."""
    manifest = load_json(manifest_path)
    try:
        release_scene_ids = list(manifest["grounding"][benchmark])
    except KeyError as exc:
        raise KeyError(
            f"Manifest {manifest_path} has no grounding.{benchmark} scene list"
        ) from exc

    if requested_scene_ids:
        requested = list(dict.fromkeys(requested_scene_ids))
        unknown = sorted(set(requested) - set(release_scene_ids))
        if unknown:
            raise ValueError(
                f"Scenes are outside grounding.{benchmark} in {manifest_path}: "
                + ", ".join(unknown)
            )
        return [scene_id for scene_id in release_scene_ids if scene_id in requested]
    return release_scene_ids


def release_reference(path: str | Path) -> str:
    """Return a portable release-relative path when possible."""
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(RELEASE_ROOT.resolve()))
    except ValueError:
        return str(resolved)


def prepare_output_dir(path: str | Path) -> Path:
    """Create a dedicated run directory.

    Evaluators write complete JSON files with mode ``w``. Re-running the same
    command therefore replaces results instead of appending duplicates.
    """
    output_dir = Path(path)
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def write_json(path: str | Path, payload: Any) -> None:
    with Path(path).open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def summarize_scene(values: list[float]) -> dict[str, float | int]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        raise ValueError("Cannot summarize an empty scene")
    result: dict[str, float | int] = {
        "queries": int(array.size),
        "mIoU": float(np.mean(array)),
    }
    for name, threshold in THRESHOLDS.items():
        result[name] = float(np.sum(array > threshold) / array.size)
    return result


def summarize_benchmark(
    scene_summaries: list[dict[str, float | int]],
) -> dict[str, float | int]:
    """Average scene-level values, matching the copied evaluators."""
    if not scene_summaries:
        return {
            "evaluated_scenes": 0,
            "evaluated_queries": 0,
            "mIoU": None,
            **{name: None for name in THRESHOLDS},
        }

    result: dict[str, float | int] = {
        "evaluated_scenes": len(scene_summaries),
        "evaluated_queries": int(
            sum(int(summary["queries"]) for summary in scene_summaries)
        ),
        "mIoU": float(
            np.mean([float(summary["mIoU"]) for summary in scene_summaries])
        ),
    }
    for name in THRESHOLDS:
        result[name] = float(
            np.mean([float(summary[name]) for summary in scene_summaries])
        )
    return result
