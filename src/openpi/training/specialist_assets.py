"""Capture the resolved Specialist settings once and keep them with model weights."""

import json
from pathlib import Path
import yaml

VERSION = 1
SETTINGS = "dataset.yaml"
INFO = "meta/info.json"
WRIST = "observation.images.wrist"
CHANNELS = 3


def snapshot(root, info):
    if info.get("image") is None:
        if (root / SETTINGS).is_file() and yaml.safe_load((root / SETTINGS).read_text()).get("image") is not None:
            raise ValueError("Calibrated dataset missing image metadata")
        return None  # Legacy full-frame Workbench dataset.
    text = (root / SETTINGS).read_text()
    recipe = yaml.safe_load(text)
    image = recipe["image"]
    width, height = image["output_size"]
    t = recipe["trajectory"]
    fields = recipe["observation"]["state"]
    fields = [] if fields == "none" else fields
    expected = (
        (recipe["version"], VERSION),
        (image, info["image"]),
        ([height, width, CHANNELS], info["features"][WRIST]["shape"]),
        (t["fps"], info["fps"]),
        (t["chunk_size"], info["prediction_steps"]),
        (t["history_steps"], info["history_steps"]),
        (fields, info["observation_fields"]),
        (recipe["action"]["representation"], info["action_representation"]),
    )
    if any(actual != required for actual, required in expected):
        raise ValueError(f"Specialist settings inconsistent with {INFO} in {root}")
    return text, json.dumps(info, ensure_ascii=False)


def save(directory, data_config):
    payload = getattr(data_config, "specialist_snapshot", None)
    if payload is None:
        return
    if not data_config.asset_id or data_config.norm_stats is None:
        raise ValueError("Specialist checkpoint requires asset_id and normalization statistics")
    root = directory / data_config.asset_id
    text, raw = payload
    info = json.loads(raw)
    info["repo_id"] = data_config.asset_id
    (root / "meta").mkdir(parents=True, exist_ok=True)
    (root / INFO).write_text(json.dumps(info, ensure_ascii=False, indent=2))
    (root / SETTINGS).write_text(text)


def restore(checkpoint: Path):
    assets = checkpoint / "assets"
    candidates = list(assets.rglob(SETTINGS))
    if len(candidates) != 1:
        raise ValueError(f"Expected a single {SETTINGS} in {assets}")
    root = candidates[0].parent
    info = json.loads((root / INFO).read_text())
    if root.relative_to(assets).as_posix() != info["repo_id"] or not (root / "norm_stats.json").is_file():
        raise ValueError("Missing or inconsistent Specialist checkpoint assets")
    if snapshot(root, info) is None:
        raise ValueError("Missing image configuration")
    return root, info
