import json
import os
import re
from pathlib import Path
from typing import Iterable, Mapping, Set


EVAL_ROOT = Path(__file__).resolve().parent
RELEASE_ROOT = EVAL_ROOT.parent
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


def load_eqa_scene_keys(manifest_path: Path = DEFAULT_MANIFEST) -> Set[str]:
    with Path(manifest_path).open("r") as handle:
        manifest = json.load(handle)

    records = list(manifest["eqa"]["hm3d"])
    records.extend(manifest["eqa"]["scannet"])

    allowed: Set[str] = set()
    for record in records:
        _add_scene_keys(allowed, record.get("scene_id"))
        _add_scene_keys(allowed, record.get("episode_history"))
    return allowed


def filter_eqa_by_manifest(
    items: Iterable[Mapping],
    manifest_path: Path = DEFAULT_MANIFEST,
):
    items = list(items)
    allowed = load_eqa_scene_keys(manifest_path)
    filtered = []
    for item in items:
        keys: Set[str] = set()
        for field in ("scene_id", "episode_scene", "episode_history", "scene_name"):
            _add_scene_keys(keys, item.get(field))
        if keys & allowed:
            filtered.append(item)

    print(
        "manifest EQA scenes: "
        f"keeping {len(filtered):,} of {len(items):,} annotations"
    )
    return filtered
