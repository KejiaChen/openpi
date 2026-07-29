"""Merge local CRISP LeRobot datasets into one re-indexed dataset.

Usage:
uv run scripts/merge_crisp_lerobot_datasets.py --overwrite
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

DEFAULT_SOURCE_DATASET_ROOT = Path("/home/tp2/Documents/CRISP/dataset/local")
DEFAULT_SOURCE_REPOS = tuple(f"panda_ps4_dual_d435_pick_square_{i}" for i in range(2, 7))
DEFAULT_OUTPUT_DATASET_ROOT = Path("/home/tp2/Documents/openpi/datasets/crisp")
DEFAULT_OUTPUT_REPO = "panda_pick_square_place_plate_50"
DEFAULT_TASK = "pick square and place to plate"


# The source datasets are already in LeRobot v2 format, so most of the work is
# preserving their files while fixing the indices that would otherwise collide.
def _read_json(path: Path) -> dict[str, Any]:
    with path.open() as f:
        return json.load(f)


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(data, f, indent=4)
        f.write("\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row))
            f.write("\n")


def _replace_column(table: pa.Table, name: str, values: list[int]) -> pa.Table:
    # Keep the original parquet schema/type for each rewritten column.
    field_index = table.schema.get_field_index(name)
    if field_index < 0:
        raise KeyError(f"Column {name!r} not found in parquet table")
    field = table.schema.field(field_index)
    return table.set_column(field_index, field, pa.array(values, type=field.type))


def _rewrite_episode_table(source_path: Path, output_path: Path, *, episode_index: int, global_start: int) -> int:
    table = pq.read_table(source_path)
    episode_len = table.num_rows
    frame_indices = list(range(episode_len))

    # Each source dataset starts its episodes at 0. In the merged dataset,
    # episode_index is global, frame_index restarts per episode, and index is
    # global across all frames. task_index is collapsed to the single new task.
    table = _replace_column(table, "episode_index", [episode_index] * episode_len)
    table = _replace_column(table, "frame_index", frame_indices)
    table = _replace_column(table, "index", [global_start + i for i in frame_indices])
    table = _replace_column(table, "task_index", [0] * episode_len)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, output_path)
    return episode_len


def _copy_episode_videos(
    source_repo: Path, output_repo: Path, *, old_episode_index: int, new_episode_index: int
) -> None:
    source_videos = source_repo / "videos" / "chunk-000"
    if not source_videos.exists():
        return

    # Video feature directory names are LeRobot feature keys, for example
    # observation.images.environment and observation.images.wrist.
    for video_dir in sorted(path for path in source_videos.iterdir() if path.is_dir()):
        source_video = video_dir / f"episode_{old_episode_index:06d}.mp4"
        if not source_video.exists():
            raise FileNotFoundError(f"Expected video file not found: {source_video}")

        output_video = output_repo / "videos" / "chunk-000" / video_dir.name / f"episode_{new_episode_index:06d}.mp4"
        output_video.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_video, output_video)


def _copy_crisp_meta(source_repo: Path, output_repo: Path, source_repos: tuple[str, ...], task: str) -> None:
    source_meta = source_repo / "meta" / "crisp_meta.json"
    if not source_meta.exists():
        return

    # Keep the original CRISP robot/camera/control metadata, and add a short
    # provenance note so the merged dataset can be traced back to its sources.
    crisp_meta = _read_json(source_meta)
    crisp_meta["merged_dataset"] = {
        "source_repos": list(source_repos),
        "task": task,
    }
    _write_json(output_repo / "meta" / "crisp_meta.json", crisp_meta)


def _update_episode_stats(
    stats_row: dict[str, Any], *, new_episode_index: int, global_start: int, episode_len: int
) -> dict[str, Any]:
    row = dict(stats_row)
    row["episode_index"] = new_episode_index

    stats = dict(row.get("stats", {}))
    if "episode_index" in stats:
        # These stats are not used for model normalization, but keeping them
        # consistent makes the merged LeRobot metadata easier to inspect.
        stats["episode_index"] = {
            "min": [new_episode_index],
            "max": [new_episode_index],
            "mean": [float(new_episode_index)],
            "std": [0.0],
            "count": [episode_len],
        }
    if "index" in stats:
        last_index = global_start + episode_len - 1
        stats["index"] = {
            "min": [global_start],
            "max": [last_index],
            "mean": [(global_start + last_index) / 2],
            "std": stats["index"].get("std", [0.0]),
            "count": [episode_len],
        }
    if "task_index" in stats:
        stats["task_index"] = {
            "min": [0],
            "max": [0],
            "mean": [0.0],
            "std": [0.0],
            "count": [episode_len],
        }
    row["stats"] = stats
    return row


def _validate_source_repos(dataset_root: Path, source_repos: tuple[str, ...]) -> None:
    missing = [repo for repo in source_repos if not (dataset_root / repo).exists()]
    if missing:
        raise FileNotFoundError(f"Missing source dataset(s): {missing}")

    # We only merge datasets with the same feature schema and fps. Mixing
    # different schemas would need an explicit conversion step, not just copying.
    reference_features = None
    reference_fps = None
    for repo in source_repos:
        info = _read_json(dataset_root / repo / "meta" / "info.json")
        features = info["features"]
        fps = info["fps"]
        if reference_features is None:
            reference_features = features
            reference_fps = fps
            continue
        if features != reference_features:
            raise ValueError(f"Feature metadata differs between datasets; first mismatch: {repo}")
        if fps != reference_fps:
            raise ValueError(f"FPS differs between datasets; first mismatch: {repo}")


def merge_datasets(
    *,
    source_data_root: Path,
    output_data_root: Path,
    source_repos: tuple[str, ...],
    output_repo: str,
    task: str,
    overwrite: bool,
) -> Path:
    _validate_source_repos(source_data_root, source_repos)

    output_path = output_data_root / output_repo
    if output_path.exists():
        if not overwrite:
            raise FileExistsError(f"Output dataset already exists: {output_path}. Pass --overwrite to replace it.")
        shutil.rmtree(output_path)

    first_repo = source_data_root / source_repos[0]
    info = _read_json(first_repo / "meta" / "info.json")

    episodes: list[dict[str, Any]] = []
    episode_stats: list[dict[str, Any]] = []
    total_frames = 0
    total_videos = 0
    new_episode_index = 0

    # Walk source repos in the requested order and append their episodes into one
    # chunk. The output keeps LeRobot's original data/videos/meta layout.
    for source_repo_name in source_repos:
        source_repo = source_data_root / source_repo_name
        source_info = _read_json(source_repo / "meta" / "info.json")
        source_episodes = _read_jsonl(source_repo / "meta" / "episodes.jsonl")
        source_stats = {row["episode_index"]: row for row in _read_jsonl(source_repo / "meta" / "episodes_stats.jsonl")}

        for source_episode in tqdm(source_episodes, desc=f"Merging {source_repo_name}", leave=False):
            old_episode_index = int(source_episode["episode_index"])
            source_parquet = source_repo / "data" / "chunk-000" / f"episode_{old_episode_index:06d}.parquet"
            output_parquet = output_path / "data" / "chunk-000" / f"episode_{new_episode_index:06d}.parquet"

            # Parquet rows contain the numeric indices used by the loader.
            # Rewriting them is the important part of making five independent
            # 0..9 episode datasets look like one 0..49 episode dataset.
            episode_len = _rewrite_episode_table(
                source_parquet,
                output_parquet,
                episode_index=new_episode_index,
                global_start=total_frames,
            )
            _copy_episode_videos(
                source_repo,
                output_path,
                old_episode_index=old_episode_index,
                new_episode_index=new_episode_index,
            )

            episodes.append(
                {
                    "episode_index": new_episode_index,
                    "tasks": [task],
                    "length": episode_len,
                }
            )
            episode_stats.append(
                _update_episode_stats(
                    source_stats[old_episode_index],
                    new_episode_index=new_episode_index,
                    global_start=total_frames,
                    episode_len=episode_len,
                )
            )

            total_frames += episode_len
            total_videos += int(source_info["total_videos"] / source_info["total_episodes"])
            new_episode_index += 1

    # Rebuild top-level metadata rather than copying it, because counts, split
    # ranges, task text, and per-episode lengths all changed after merging.
    info["total_episodes"] = len(episodes)
    info["total_frames"] = total_frames
    info["total_tasks"] = 1
    info["total_videos"] = total_videos
    info["total_chunks"] = 1
    info["splits"] = {"train": f"0:{len(episodes)}"}

    _write_json(output_path / "meta" / "info.json", info)
    _write_jsonl(output_path / "meta" / "tasks.jsonl", [{"task_index": 0, "task": task}])
    _write_jsonl(output_path / "meta" / "episodes.jsonl", episodes)
    _write_jsonl(output_path / "meta" / "episodes_stats.jsonl", episode_stats)
    _copy_crisp_meta(first_repo, output_path, source_repos, task)

    return output_path


def main(
    *,
    source_data_root: Path = DEFAULT_SOURCE_DATASET_ROOT,
    output_data_root: Path = DEFAULT_OUTPUT_DATASET_ROOT,
    output_repo: str = DEFAULT_OUTPUT_REPO,
    task: str = DEFAULT_TASK,
    overwrite: bool = False,
) -> None:
    output_path = merge_datasets(
        source_data_root=source_data_root,
        output_data_root=output_data_root,
        source_repos=DEFAULT_SOURCE_REPOS,
        output_repo=output_repo,
        task=task,
        overwrite=overwrite,
    )
    print(f"Wrote merged dataset to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dataset-root", type=Path, default=DEFAULT_SOURCE_DATASET_ROOT)
    parser.add_argument("--output-dataset-root", type=Path, default=DEFAULT_OUTPUT_DATASET_ROOT)
    parser.add_argument("--output-repo", default=DEFAULT_OUTPUT_REPO)
    parser.add_argument("--task", default=DEFAULT_TASK)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    main(
        source_data_root=args.source_dataset_root,
        output_data_root=args.output_dataset_root,
        output_repo=args.output_repo,
        task=args.task,
        overwrite=args.overwrite,
    )
