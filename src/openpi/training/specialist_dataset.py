"""Random-access windows from Specialist EE-relative or absolute-joint LeRobot v2.1 exports."""

from bisect import bisect_right
import dataclasses
from fractions import Fraction
import json
import operator
from pathlib import Path
from typing import Literal, SupportsIndex

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from openpi.policies.specialist_policy import wrist_slots

_WRIST = "observation.images.wrist"
_STATE = "observation.state.history"
_ACTION = "action.chunk"
_FPS = 30
_RGB_SHAPE = (128, 128, 3)


@dataclasses.dataclass(frozen=True)
class _Episode:
    video: Path
    states: np.ndarray
    actions: np.ndarray
    video_frames: int | None = None


def _read_windows(table: pa.Table, key: str, shape: tuple[int, int], path: Path) -> np.ndarray:
    column = table[key].combine_chunks()
    expected = pa.list_(pa.list_(pa.float32(), shape[1]), shape[0])
    if column.type != expected or column.null_count or column.values.null_count:
        raise ValueError(f"Expected {key} to contain {expected} at {path}")
    values = column.values.values.to_numpy(zero_copy_only=False).reshape(len(column), *shape)
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite {key} at {path}")
    return values


def _wrist_frames(path: Path, row: int, steps: int, image_shape: tuple, *, stride: int = 1, video_frames: int | None = None) -> list[np.ndarray]:
    # Fixed windows may reference a full 30 Hz MP4, including unused future frames.
    # Seek to a keyframe and decode forward in presentation order (including B-frames).
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        if video_frames is not None and (stream.frames != video_frames or stream.average_rate != _FPS):
            raise ValueError(f"Video does not match the frame mapping: {path}")
        start = (row - steps + 1) * stride
        first_time = Fraction(start, _FPS)
        container.seek(int(first_time / stream.time_base), stream=stream)
        images = []
        for frame in container.decode(stream):
            if frame.pts is None:
                break
            tick = frame.pts * frame.time_base * _FPS
            expected = start + len(images) * stride
            if tick < expected:
                continue
            if tick != expected:
                break
            image = frame.to_ndarray(format="rgb24")
            if image.shape != image_shape:
                raise ValueError(f"Expected {image_shape} RGB at {path}")
            images.append(image)
            if len(images) == steps:
                return images
    raise ValueError(f"Missing aligned wrist frames {start} through {row * stride} at {path}")


class SpecialistWindowDataset:
    """Return the requested wrist frames, state_history and future actions.

    The root is the exported ee_relative directory containing meta/, data/ and videos/.
    The first history_steps-1 rows supply context. Every later row owns a full action
    chunk in the dataset's action representation. RGB is HWC uint8. State and
    actions retain the export's float32 values. Video handles are local to each read.
    """

    def __init__(self, root: str | Path, *, split: Literal["train", "val"] = "train", action_horizon: int | None = None,
                 representation: str = "ee_relative"):
        root = Path(root).expanduser().resolve()
        info = json.loads((root / "meta/info.json").read_text())
        horizon = info.get("prediction_steps", 16)
        if type(horizon) is not int or horizon < 1 or (action_horizon is not None and action_horizon != horizon):
            raise ValueError(f"Dataset prediction_steps={horizon!r} incompatible with horizon={action_horizon} at {root}")
        if split not in ("train", "val"):
            raise ValueError(f"Unknown Specialist split: {split!r}")
        self._image_shape = _RGB_SHAPE
        self.history_steps = info.get("history_steps", 2) if representation == "workbench" else 2
        self._fields = tuple(wrist_slots(self.history_steps))
        self._prefix = self.history_steps - 1
        if representation == "workbench":
            if "export_settings" not in info or "action.chunk" not in info["features"]:
                raise ValueError(f"Expected workbench window dataset at {root}")
            width = info["features"]["action"]["shape"][0]
            state_width = info["features"].get("observation.state", {}).get("shape", [0])[0]
            self._image_shape = tuple(info["features"][_WRIST]["shape"])
            schema = {}
        elif representation == "ee_relative":
            width = 10
            schema = {"rotation_representation": "rot6d_first_two_rows"}
        elif representation == "joint_absolute":
            width = 8
            schema = {"joint_unit": "rad", "joint_names": [f"fr3_joint{i}" for i in range(1, 8)]}
        else:
            raise ValueError(f"Unknown action representation: {representation}")
        if representation != "workbench":
            state_width = width
        mapped = "video_stride" in info
        self._stride = info.get("video_stride", 1)
        if type(self._stride) is not int or self._stride < 1 or _FPS % self._stride:
            raise ValueError("Invalid source video stride")
        if mapped and (representation != "workbench" or info["features"][_WRIST]["info"]["video.fps"] != _FPS):
            raise ValueError("Expected fixed workbench windows from a 30 Hz video")
        fps = _FPS // self._stride
        for key, expected in {
            "codebase_version": "v2.1",
            "fps": fps,
            "source_speed": 1,
            "control_point": "fingertip_tcp",
            "action_representation": info["action_representation"] if representation == "workbench" else representation,
            **schema,
        }.items():
            if info.get(key) != expected:
                raise ValueError(f"Expected {key}={expected!r}, got {info.get(key)!r} at {root}")

        start, stop = map(int, info["splits"][split].split(":"))
        records = [json.loads(line) for line in (root / "meta/episodes.jsonl").read_text().splitlines() if line.strip()]
        records = sorted((record for record in records if record["split"] == split), key=lambda r: r["episode_index"])
        if [record["episode_index"] for record in records] != list(range(start, stop)):
            raise ValueError(f"Inconsistent {split} episode indices at {root}")

        self._episodes: list[_Episode] = []
        self._offsets = [0]
        for record in records:
            index = record["episode_index"]
            length = record["length"]
            fields = {"episode_index": index, "episode_chunk": index // info["chunks_size"], "video_key": _WRIST}
            path = root / info["data_path"].format(**fields)
            columns = ["episode_index", "frame_index", "timestamp", _ACTION]
            if mapped:
                columns.append("video_frame_index")
            if state_width:
                columns.append(_STATE)
            table = pq.read_table(path, columns=columns)
            rows = np.arange(length)
            if (length < self.history_steps or record["windows"] != length - self._prefix
                    or not np.array_equal(table["frame_index"], rows)):
                raise ValueError(f"Inconsistent window count or frame indices at {path}")
            if not (table["episode_index"].to_numpy() == index).all():
                raise ValueError(f"Inconsistent episode index at {path}")
            if mapped:
                samples = (record["video_frames"] + self._stride - 1) // self._stride
                if (samples != length + horizon
                        or not np.array_equal(table["video_frame_index"].to_numpy(), rows * self._stride)):
                    raise ValueError(f"Invalid fixed-window video mapping at {path}")
            if not np.allclose(table["timestamp"].to_numpy(), rows / fps, atol=1e-5, rtol=0):
                raise ValueError(f"Inconsistent frame timestamps at {path}")
            self._episodes.append(
                _Episode(
                    root / info["video_path"].format(**fields),
                    _read_windows(table, _STATE, (self.history_steps, state_width), path)
                    if state_width else np.empty((length, self.history_steps, 0), np.float32),
                    _read_windows(table, _ACTION, (horizon, width), path),
                    record["video_frames"] if mapped else None,
                )
            )
            self._offsets.append(self._offsets[-1] + length - self._prefix)

    def numeric_windows(self):
        """Yield the same training rows as __getitem__, without decoding unused images."""
        for episode in self._episodes:
            yield episode.states[self._prefix:], episode.actions[self._prefix:]

    def __len__(self) -> int:
        return self._offsets[-1]

    def __getitem__(self, index: SupportsIndex) -> dict[str, np.ndarray]:
        index = operator.index(index)
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        position = bisect_right(self._offsets, index) - 1
        episode = self._episodes[position]
        row = index - self._offsets[position] + self._prefix
        images = _wrist_frames(episode.video, row, self.history_steps, self._image_shape,
                               stride=self._stride, video_frames=episode.video_frames)
        return {
            **dict(zip(self._fields, images, strict=True)),
            "state_history": episode.states[row].copy(),
            "actions": episode.actions[row].copy(),
        }
