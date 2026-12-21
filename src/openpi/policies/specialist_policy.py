"""Input and output transforms for the Specialist pick-and-drop π0.5 policy."""

import dataclasses

import numpy as np


def wrist_slots(steps: int) -> dict[str, str]:
    """Map raw frames to model slots in time order. Preserve the original two-frame names."""
    if type(steps) is not int or steps < 1:
        raise ValueError(f"Invalid observation history_steps: {steps!r}")
    slots = {f"wrist_t_minus_{i}": f"history_wrist_{i}_rgb" for i in range(steps - 1, 1, -1)}
    if steps >= 2:
        slots["wrist_previous"] = "left_wrist_0_rgb"
    slots["wrist_current"] = "right_wrist_0_rgb"
    return slots


def model_image_keys(steps: int) -> tuple[str, ...]:
    slots = tuple(wrist_slots(steps).values())
    # Keep the masked base camera for compatibility with existing checkpoints.
    return ("base_0_rgb", *slots) if steps == 2 else slots


@dataclasses.dataclass(frozen=True)
class SpecialistInputs:
    """Map one raw fingertip-relative window to openpi's input format before normalization."""

    action_horizon: int = 16
    width: int = 10

    state_width: int | None = None
    image_shape: tuple[int, int, int] = (128, 128, 3)
    prompt: str = "pick up the object and drop it"
    history_steps: int = 2

    def __call__(self, data: dict) -> dict:
        images = {slot: np.asarray(data[field]) for field, slot in wrist_slots(self.history_steps).items()}
        for image in images.values():
            if image.dtype != np.uint8 or image.shape != self.image_shape:
                raise ValueError(f"Expected {self.image_shape} RGB uint8 wrist frame, got {image.shape} {image.dtype}")
        if self.history_steps == 2:
            images = {"base_0_rgb": np.zeros_like(images["right_wrist_0_rgb"]), **images}

        state_width = self.width if self.state_width is None else self.state_width
        shape = (self.history_steps, state_width)
        history = np.asarray(data["state_history"], dtype=np.float32) if state_width else np.empty(shape, np.float32)
        if history.shape != shape:
            raise ValueError(f"Expected state_history with shape {shape}, got {history.shape}")

        inputs = {
            "state": history.reshape(-1) if state_width else np.zeros(1, dtype=np.float32),
            "image": images,
            "image_mask": {slot: np.bool_(slot != "base_0_rgb") for slot in images},
            "prompt": self.prompt,
        }
        if "actions" in data:
            actions = np.asarray(data["actions"], dtype=np.float32)
            if actions.shape != (self.action_horizon, self.width):
                raise ValueError(f"Expected action shape ({self.action_horizon}, {self.width}), got {actions.shape}")
            inputs["actions"] = actions
        return inputs


@dataclasses.dataclass(frozen=True)
class SpecialistOutputs:
    """Extract the physical Specialist action coordinates after openpi unnormalizes the prediction."""

    action_horizon: int = 16
    width: int = 10

    def __call__(self, data: dict) -> dict:
        actions = np.asarray(data["actions"])
        if actions.shape != (self.action_horizon, 32):
            raise ValueError(f"Expected action shape ({self.action_horizon}, 32), got {actions.shape}")
        return {"actions": actions[:, :self.width]}
