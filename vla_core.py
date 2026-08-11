"""Shared dataset and tiny VLA model components."""

from __future__ import annotations

import os
import random
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


def configure_cache(cache_dir: str) -> None:
    cache_dir = str(Path(cache_dir).expanduser().resolve())
    mapping = {
        "HF_HOME": f"{cache_dir}/huggingface",
        "TRANSFORMERS_CACHE": f"{cache_dir}/huggingface/transformers",
        "TORCH_HOME": f"{cache_dir}/torch",
        "XDG_CACHE_HOME": cache_dir,
        "TMPDIR": f"{cache_dir}/tmp",
    }
    for key, value in mapping.items():
        # Force every cache location into the user-approved workspace, even when
        # the login shell inherited a HOME-based default.
        os.environ[key] = value
        Path(value).mkdir(parents=True, exist_ok=True)


def resolve_hdf5_path(path: str) -> Path:
    path_obj = Path(path).expanduser().resolve()
    if path_obj.is_file():
        return path_obj
    if not path_obj.is_dir():
        raise FileNotFoundError(f"Dataset path does not exist: {path_obj}")
    candidates = sorted(list(path_obj.glob("*.hdf5")) + list(path_obj.glob("*.h5")))
    if not candidates:
        raise FileNotFoundError(f"No .hdf5 or .h5 file found under {path_obj}")
    for preferred in ("image.hdf5", "image_abs.hdf5"):
        match = path_obj / preferred
        if match in candidates:
            return match
    return candidates[0]


def _natural_demo_sort(name: str) -> Tuple[str, int]:
    prefix, _, suffix = name.rpartition("_")
    return prefix, int(suffix) if suffix.isdigit() else -1


def inspect_robomimic(path: str, image_key: str = "auto", state_keys: Any = "auto") -> Dict[str, Any]:
    """Inspect a robomimic HDF5 file and infer observation/action fields."""
    hdf5_path = resolve_hdf5_path(path)
    with h5py.File(hdf5_path, "r") as handle:
        root = handle["data"] if "data" in handle else handle
        demo_names = sorted(
            [name for name in root.keys() if isinstance(root[name], h5py.Group)],
            key=_natural_demo_sort,
        )
        if not demo_names:
            raise ValueError(f"No trajectory groups found in {hdf5_path}")
        sample = root[demo_names[0]]
        if "actions" not in sample:
            raise KeyError(f"Trajectory {demo_names[0]} has no 'actions' dataset")
        obs = sample.get("obs") or sample.get("observations")
        if obs is None:
            raise KeyError("Trajectory has neither 'obs' nor 'observations' group")
        obs_keys = sorted(obs.keys())
        image_candidates = [
            key for key in obs_keys
            if isinstance(obs[key], h5py.Dataset)
            and obs[key].ndim == 4
            and (obs[key].shape[-1] in (1, 3, 4) or obs[key].shape[1] in (1, 3, 4))
        ]
        if image_key == "auto":
            preferred_images = ["agentview_image", "image", "rgb", "robot0_eye_in_hand_image"]
            selected_image = next((key for key in preferred_images if key in image_candidates), None)
            if selected_image is None and image_candidates:
                selected_image = image_candidates[0]
        else:
            if image_key not in obs:
                raise KeyError(f"Configured image_key '{image_key}' not found. Available: {obs_keys}")
            selected_image = image_key

        if state_keys == "auto" or state_keys is None:
            numeric = [
                key for key in obs_keys
                if key != selected_image
                and "image" not in key.lower()
                and isinstance(obs[key], h5py.Dataset)
                and obs[key].ndim >= 2
                and np.issubdtype(obs[key].dtype, np.number)
            ]
            robot_keys = [key for key in numeric if key.startswith("robot")]
            selected_states = robot_keys if robot_keys else numeric
        else:
            selected_states = list(state_keys)
            missing = [key for key in selected_states if key not in obs]
            if missing:
                raise KeyError(f"Configured state keys missing: {missing}. Available: {obs_keys}")

        lengths = [int(root[name]["actions"].shape[0]) for name in demo_names]
        state_dim = sum(int(np.prod(obs[key].shape[1:])) for key in selected_states)
        action_dim = int(np.prod(sample["actions"].shape[1:]))
        image_shape = list(obs[selected_image].shape[1:]) if selected_image else None
        return {
            "hdf5_path": str(hdf5_path),
            "root_keys": list(handle.keys()),
            "root_key": "data" if "data" in handle else "",
            "demo_names": demo_names,
            "trajectory_lengths": lengths,
            "obs_group": "obs" if "obs" in sample else "observations",
            "obs_keys": obs_keys,
            "image_candidates": image_candidates,
            "image_key": selected_image,
            "image_shape": image_shape,
            "state_keys": selected_states,
            "state_dim": state_dim,
            "action_dim": action_dim,
            "total_steps": sum(lengths),
        }


def print_dataset_info(info: Dict[str, Any]) -> None:
    print("\n=== Dataset information ===")
    print(f"HDF5 file: {info['hdf5_path']}")
    print(f"Dataset keys: {info['root_keys']}; trajectory root={info['root_key'] or '/'}; trajectories={len(info['demo_names'])}")
    print(f"Observation keys: {info['obs_keys']}")
    print(f"Image candidates: {info['image_candidates']}")
    if info["image_key"]:
        print(f"Selected image: {info['image_key']} {info['image_shape']}")
    else:
        print("Selected image: none (using low-dimensional state fallback)")
    print(f"Robot state keys: {info['state_keys']} (dim={info['state_dim']})")
    print(f"Actions: dim={info['action_dim']}; total steps={info['total_steps']}")
    print("===========================\n")


class ActionNormalizer:
    """Per-dimension action normalization shared by training and deployment."""

    action_names = ("dx", "dy", "dz", "dRx", "dRy", "dRz", "gripper")

    def __init__(
        self,
        mean: Sequence[float],
        std: Sequence[float],
        minimum: Sequence[float],
        maximum: Sequence[float],
        count: int,
        epsilon: float = 1e-6,
    ) -> None:
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)
        self.minimum = np.asarray(minimum, dtype=np.float32)
        self.maximum = np.asarray(maximum, dtype=np.float32)
        self.count = int(count)
        self.epsilon = float(epsilon)
        shapes = {array.shape for array in (self.mean, self.std, self.minimum, self.maximum)}
        if len(shapes) != 1 or self.mean.ndim != 1:
            raise ValueError(f"Action statistics must have one matching 1D shape, got {shapes}")
        if self.count <= 0 or not all(
            np.all(np.isfinite(array)) for array in (self.mean, self.std, self.minimum, self.maximum)
        ):
            raise ValueError("Invalid or empty action statistics")

    @property
    def action_dim(self) -> int:
        return int(self.mean.size)

    @classmethod
    def from_hdf5(cls, dataset_path: str, epsilon: float = 1e-6) -> "ActionNormalizer":
        """Stream every trajectory once without loading the image dataset into memory."""
        info = inspect_robomimic(dataset_path)
        action_dim = int(info["action_dim"])
        total = np.zeros(action_dim, dtype=np.float64)
        total_sq = np.zeros(action_dim, dtype=np.float64)
        minimum = np.full(action_dim, np.inf, dtype=np.float64)
        maximum = np.full(action_dim, -np.inf, dtype=np.float64)
        count = 0
        with h5py.File(info["hdf5_path"], "r") as handle:
            root = handle[info["root_key"]] if info["root_key"] else handle
            for demo_name in info["demo_names"]:
                actions = np.asarray(root[demo_name]["actions"], dtype=np.float64).reshape(-1, action_dim)
                if not np.all(np.isfinite(actions)):
                    raise ValueError(f"Non-finite action found in trajectory {demo_name}")
                total += actions.sum(axis=0)
                total_sq += np.square(actions).sum(axis=0)
                minimum = np.minimum(minimum, actions.min(axis=0))
                maximum = np.maximum(maximum, actions.max(axis=0))
                count += len(actions)
        mean = total / count
        variance = np.maximum(total_sq / count - np.square(mean), 0.0)
        return cls(mean, np.sqrt(variance), minimum, maximum, count, epsilon)

    def normalize(self, actions: Any) -> Any:
        """Apply (action - mean) / (std + epsilon) to NumPy or Torch data."""
        if torch.is_tensor(actions):
            mean = torch.as_tensor(self.mean, device=actions.device, dtype=actions.dtype)
            std = torch.as_tensor(self.std, device=actions.device, dtype=actions.dtype)
            return (actions - mean) / (std + self.epsilon)
        array = np.asarray(actions, dtype=np.float32)
        return (array - self.mean) / (self.std + self.epsilon)

    def denormalize(self, actions: Any) -> Any:
        """Restore physical OSC actions using action * (std + epsilon) + mean."""
        if torch.is_tensor(actions):
            mean = torch.as_tensor(self.mean, device=actions.device, dtype=actions.dtype)
            std = torch.as_tensor(self.std, device=actions.device, dtype=actions.dtype)
            return actions * (std + self.epsilon) + mean
        array = np.asarray(actions, dtype=np.float32)
        return array * (self.std + self.epsilon) + self.mean

    def clip_to_dataset_range(self, actions: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(actions), self.minimum, self.maximum)

    def to_dict(self) -> Dict[str, Any]:
        names = list(self.action_names[: self.action_dim])
        if len(names) < self.action_dim:
            names.extend(f"action_{index}" for index in range(len(names), self.action_dim))
        return {
            "action_names": names,
            "action_dim": self.action_dim,
            "count": self.count,
            "epsilon": self.epsilon,
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "min": self.minimum.tolist(),
            "max": self.maximum.tolist(),
            "normalization": "(action - mean) / (std + epsilon)",
        }

    def save(self, path: str | Path) -> None:
        output_path = Path(path).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "ActionNormalizer":
        input_path = Path(path).expanduser().resolve()
        with open(input_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return cls(
            payload["mean"], payload["std"], payload["min"], payload["max"],
            payload["count"], payload.get("epsilon", 1e-6),
        )

    def print_summary(self) -> None:
        print(f"Action statistics: count={self.count}, dim={self.action_dim}")
        names = self.to_dict()["action_names"]
        for index, name in enumerate(names):
            print(
                f"  {name:>7s}: min={self.minimum[index]:+.6f} "
                f"max={self.maximum[index]:+.6f} mean={self.mean[index]:+.6f} "
                f"std={self.std[index]:.6f}"
            )


class RobomimicVLADataset(Dataset):
    def __init__(
        self,
        dataset_path: str,
        action_horizon: int = 1,
        image_size: int = 84,
        image_key: str = "auto",
        state_keys: Any = "auto",
        instruction: str = "pick up the box",
        demo_names: Optional[Sequence[str]] = None,
        print_info: bool = True,
        augment_image: bool = False,
        brightness_range: Sequence[float] = (0.8, 1.2),
        crop_scale_min: float = 0.9,
    ) -> None:
        self.info = inspect_robomimic(dataset_path, image_key, state_keys)
        if demo_names is not None:
            allowed = set(demo_names)
            self.info["demo_names"] = [name for name in self.info["demo_names"] if name in allowed]
            length_by_name = dict(zip(inspect_robomimic(dataset_path, image_key, state_keys)["demo_names"], self.info["trajectory_lengths"]))
            self.info["trajectory_lengths"] = [length_by_name[name] for name in self.info["demo_names"]]
        self.action_horizon = int(action_horizon)
        self.image_size = int(image_size)
        self.instruction = instruction
        self.augment_image = bool(augment_image)
        self.brightness_range = tuple(float(value) for value in brightness_range)
        self.crop_scale_min = float(crop_scale_min)
        if len(self.brightness_range) != 2 or self.brightness_range[0] <= 0:
            raise ValueError(f"Invalid brightness range: {self.brightness_range}")
        if not 0.5 <= self.crop_scale_min <= 1.0:
            raise ValueError(f"crop_scale_min must be in [0.5, 1.0], got {self.crop_scale_min}")
        self.samples = [
            (demo, step)
            for demo, length in zip(self.info["demo_names"], self.info["trajectory_lengths"])
            for step in range(length)
        ]
        self._handle: Optional[h5py.File] = None
        if print_info:
            print_dataset_info(self.info)

    def __len__(self) -> int:
        return len(self.samples)

    def _file(self) -> h5py.File:
        if self._handle is None:
            self._handle = h5py.File(self.info["hdf5_path"], "r")
        return self._handle

    def _demo(self, name: str) -> h5py.Group:
        root = self._file()[self.info["root_key"]] if self.info["root_key"] else self._file()
        return root[name]

    def __getstate__(self) -> Dict[str, Any]:
        state = self.__dict__.copy()
        state["_handle"] = None
        return state

    def __del__(self) -> None:
        handle = getattr(self, "_handle", None)
        if handle is not None:
            try:
                handle.close()
            except Exception:
                pass

    def __getitem__(self, index: int) -> Dict[str, Any]:
        demo_name, step = self.samples[index]
        demo = self._demo(demo_name)
        obs = demo[self.info["obs_group"]]

        image_key = self.info["image_key"]
        if image_key:
            array = np.asarray(obs[image_key][step])
            if array.ndim != 3:
                raise ValueError(f"Expected a 3D image, got {array.shape}")
            if array.shape[-1] in (1, 3, 4):
                image = torch.from_numpy(array[..., :3].copy()).permute(2, 0, 1)
            else:
                image = torch.from_numpy(array[:3].copy())
            image = image.float().div(255.0).unsqueeze(0)
            image = F.interpolate(image, (self.image_size, self.image_size), mode="bilinear", align_corners=False)[0]
            if self.augment_image:
                brightness = torch.empty(1).uniform_(*self.brightness_range).item()
                image = (image * brightness).clamp(0.0, 1.0)
                min_crop = max(1, int(round(self.image_size * self.crop_scale_min)))
                crop_size = int(torch.randint(min_crop, self.image_size + 1, (1,)).item())
                max_offset = self.image_size - crop_size
                top = int(torch.randint(0, max_offset + 1, (1,)).item())
                left = int(torch.randint(0, max_offset + 1, (1,)).item())
                image = image[:, top : top + crop_size, left : left + crop_size]
                image = F.interpolate(
                    image.unsqueeze(0), (self.image_size, self.image_size),
                    mode="bilinear", align_corners=False,
                )[0]
            mean = image.new_tensor([0.485, 0.456, 0.406])[:, None, None]
            std = image.new_tensor([0.229, 0.224, 0.225])[:, None, None]
            image = (image - mean) / std
        else:
            image = torch.empty(0, dtype=torch.float32)

        state_parts = [np.asarray(obs[key][step], dtype=np.float32).reshape(-1) for key in self.info["state_keys"]]
        state = torch.from_numpy(np.concatenate(state_parts)) if state_parts else torch.empty(0)

        actions_ds = demo["actions"]
        end = min(step + self.action_horizon, len(actions_ds))
        actions = np.asarray(actions_ds[step:end], dtype=np.float32).reshape(end - step, -1)
        valid = len(actions)
        if valid < self.action_horizon:
            pad_value = actions[-1:] if valid else np.zeros((1, self.info["action_dim"]), np.float32)
            actions = np.concatenate([actions, np.repeat(pad_value, self.action_horizon - valid, axis=0)])
        mask = np.zeros(self.action_horizon, dtype=np.float32)
        mask[:valid] = 1.0
        return {
            "image": image,
            "state": state.float(),
            "instruction": self.instruction,
            "actions": torch.from_numpy(actions),
            "action_mask": torch.from_numpy(mask),
            "demo": demo_name,
            "step": step,
        }


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
