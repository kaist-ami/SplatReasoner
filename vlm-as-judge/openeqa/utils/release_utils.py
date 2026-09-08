import json
import os
import re
from pathlib import Path
from typing import Iterable, Mapping, Set


VLM_ROOT = Path(__file__).resolve().parents[2]
RELEASE_ROOT = VLM_ROOT.parent
DATA_ROOT = Path(
    os.environ.get("SPLATREASONER_DATA_ROOT", RELEASE_ROOT / "data")
)
DEFAULT_MANIFEST = DATA_ROOT / "manifests" / "scenes.json"

_SCANNET_SCENE = re.compile(r"scene\d{4}_\d{2}")


def _add_scene_keys(keys: Set[str], value) -> None:
    if not isinstance(value, str) or not value:
        return

    keys.add(value)
    keys.add(value.rsplit("/", 1)[-1])

    match = _SCANNET_SCENE.search(value)
    if match:
        keys.add(match.group(0))

    for marker in ("-hm3d-", "-scannet-"):
        if marker in value:
            keys.add(value.split(marker, 1)[1])

    if "/" not in value and "-" in value:
        keys.add(value.split("-", 1)[1])


def scene_keys(item: Mapping) -> Set[str]:
    keys: Set[str] = set()
    for field in (
        "scene_id",
        "episode_scene",
        "episode_history",
        "question_history",
        "scene_name",
    ):
        _add_scene_keys(keys, item.get(field))
    return keys


def load_manifest_scene_keys(
    manifest_path: Path = DEFAULT_MANIFEST,
    scene_set: str = "eqa",
) -> Set[str]:
    with Path(manifest_path).open("r") as handle:
        manifest = json.load(handle)

    allowed: Set[str] = set()
    if scene_set == "eqa":
        records = list(manifest["eqa"]["hm3d"])
        records.extend(manifest["eqa"]["scannet"])
        for record in records:
            _add_scene_keys(allowed, record.get("scene_id"))
            _add_scene_keys(allowed, record.get("episode_history"))
        return allowed

    grounding = manifest["grounding"]
    if scene_set not in grounding:
        choices = ", ".join(["eqa", *sorted(grounding)])
        raise ValueError(f"Unknown manifest scene set {scene_set!r}; choose from {choices}")

    for scene_id in grounding[scene_set]:
        _add_scene_keys(allowed, scene_id)
    return allowed


def filter_by_manifest(
    items: Iterable[Mapping],
    manifest_path: Path = DEFAULT_MANIFEST,
    scene_set: str = "eqa",
):
    items = list(items)
    allowed = load_manifest_scene_keys(manifest_path, scene_set)
    filtered = [item for item in items if scene_keys(item) & allowed]
    print(
        f"manifest scene set {scene_set!r}: "
        f"keeping {len(filtered):,} of {len(items):,} annotations"
    )
    return filtered
