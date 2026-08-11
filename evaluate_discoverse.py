#!/usr/bin/env python3
"""Run the trained tiny VLA in a real DISCOVERSE closed loop and save MP4 video."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict

# Select Mesa's surfaceless EGL before importing MuJoCo. This is deterministic on
# the configured server and needs neither a desktop nor an Xvfb process.
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("EGL_PLATFORM", "surfaceless")
os.environ.setdefault(
    "__EGL_VENDOR_LIBRARY_FILENAMES", "/usr/share/glvnd/egl_vendor.d/50_mesa.json"
)
os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
os.environ["XDG_CACHE_HOME"] = "/mnt/mydata/gjy/cache"
os.environ["MPLCONFIGDIR"] = "/mnt/mydata/gjy/cache/matplotlib"
os.environ["TMPDIR"] = "/mnt/mydata/gjy/cache/tmp"
os.environ["TORCH_HOME"] = "/mnt/mydata/gjy/cache/torch"
os.environ["HF_HOME"] = "/mnt/mydata/gjy/cache/huggingface"
os.environ["TRANSFORMERS_CACHE"] = "/mnt/mydata/gjy/cache/huggingface/transformers"

import cv2
import numpy as np
import torch
import yaml

from discoverse_lift_env import DiscoverseLiftEnv, preprocess_image
from models.tiny_vla import TinyVLA
from vla_core import ActionNormalizer, configure_cache, seed_everything


PROJECT_DIR = Path(__file__).resolve().parent


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    required = [
        "checkpoint_dir", "logs_dir", "videos_dir", "discoverse_root",
        "discoverse_scene", "instruction",
    ]
    missing = [key for key in required if key not in config]
    if missing:
        raise KeyError(f"Missing evaluation config keys: {missing}")
    return config


def annotate_frame(frame_rgb: np.ndarray, step: int, observation: Dict[str, Any], instruction: str) -> np.ndarray:
    frame = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    lines = [
        f"instruction: {instruction}",
        f"step: {step}  box dz: {observation['box_height_delta']:+.3f} m",
        f"grasped: {observation['grasped']}  success: {observation['success']}",
    ]
    for index, line in enumerate(lines):
        cv2.putText(
            frame, line, (12, 28 + index * 26), cv2.FONT_HERSHEY_SIMPLEX,
            0.62, (255, 255, 255), 2, cv2.LINE_AA,
        )
    return frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(PROJECT_DIR / "config.yaml"))
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--episode", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    configure_cache(config.get("cache_dir", "/mnt/mydata/gjy/cache"))
    seed_everything(int(config.get("seed", 42)))
    checkpoint_path = Path(
        args.checkpoint or Path(config["checkpoint_dir"]) / "best_model.pt"
    ).expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}. Train first.")
    action_stats_path = checkpoint_path.parent / "action_stats.json"
    if not action_stats_path.is_file():
        raise FileNotFoundError(
            f"Action statistics not found: {action_stats_path}. Retrain with the updated train_vla.py."
        )
    action_normalizer = ActionNormalizer.load(action_stats_path)

    videos_dir = Path(config["videos_dir"]).expanduser().resolve()
    logs_dir = Path(config["logs_dir"]).expanduser().resolve()
    videos_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    video_path = videos_dir / f"episode_{args.episode:03d}.mp4"
    result_path = logs_dir / "evaluation_result.json"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_kwargs = dict(checkpoint["model_kwargs"])
    model_kwargs["language_backend"] = checkpoint.get(
        "language_backend", model_kwargs.get("language_backend", "auto")
    )
    model = TinyVLA(**model_kwargs).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    if model.action_dim != 7:
        raise ValueError(f"DISCOVERSE OSC adapter needs 7D actions, checkpoint has {model.action_dim}")
    if action_normalizer.action_dim != model.action_dim:
        raise ValueError(
            f"action_stats action_dim={action_normalizer.action_dim}, model action_dim={model.action_dim}"
        )
    expected_horizon = int(config.get("action_horizon", 1))
    if model.action_horizon != expected_horizon:
        raise ValueError(
            f"Checkpoint action_horizon={model.action_horizon}, config action_horizon={expected_horizon}. "
            "Retrain after changing action_horizon."
        )
    checkpoint_stats = checkpoint.get("action_stats")
    if checkpoint_stats is None:
        raise ValueError("Checkpoint has no action_stats metadata. Retrain with updated train_vla.py.")
    if not np.allclose(
        np.asarray(checkpoint_stats["mean"]), action_normalizer.mean, atol=1e-7
    ) or not np.allclose(
        np.asarray(checkpoint_stats["std"]), action_normalizer.std, atol=1e-7
    ):
        raise ValueError("Checkpoint action statistics do not match action_stats.json")

    instruction = str(config.get("instruction", "pick up the box"))
    max_steps = args.max_steps or int(config.get("max_episode_steps", 250))
    replan_interval = min(int(config.get("replan_interval", 1)), model.action_horizon)
    fps = int(config.get("video_fps", 20))
    frame_size = (int(config.get("render_width", 640)), int(config.get("render_height", 480)))
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, frame_size
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not open MP4 writer: {video_path}")

    start_time = time.perf_counter()
    success = False
    observation = None
    episode_steps = 0
    error = None
    print(f"DISCOVERSE closed loop: device={device}, checkpoint={checkpoint_path}")
    print(f"Instruction: {instruction!r}; max_steps={max_steps}; chunk={replan_interval}")
    print(f"Action stats: {action_stats_path} (dim={action_normalizer.action_dim})")
    print("environment action_dim: 7 [dx,dy,dz,dRx,dRy,dRz,gripper]")
    print(f"model action_dim: {model.action_dim}")
    try:
        with DiscoverseLiftEnv(config) as env:
            observation = env.reset()
            environment_state_dim = int(np.asarray(observation["state"]).size)
            print(f"environment state_dim: {environment_state_dim}")
            print(f"model state_dim: {model.state_dim}")
            if environment_state_dim != model.state_dim:
                raise ValueError(
                    f"State dimension mismatch: environment={environment_state_dim}, "
                    f"model={model.state_dim}"
                )
            writer.write(annotate_frame(observation["image"], 0, observation, instruction))
            while episode_steps < max_steps and not success:
                image = preprocess_image(observation["image"], int(config.get("image_size", 84)))
                state = torch.from_numpy(observation["state"])
                with torch.inference_mode():
                    normalized_action_chunk = model(
                        image.unsqueeze(0).to(device),
                        state.unsqueeze(0).to(device),
                        [instruction],
                    )[0].cpu().numpy()
                action_chunk = action_normalizer.denormalize(normalized_action_chunk)
                # Keep the controller inside the action support observed in training.
                action_chunk = action_normalizer.clip_to_dataset_range(action_chunk)

                for action in action_chunk[:replan_interval]:
                    if episode_steps >= max_steps:
                        break
                    # This is a genuine environment step: the wrapper converts the
                    # VLA's robomimic OSC action to DISCOVERSE Panda joint controls.
                    observation = env.step(action)
                    episode_steps += 1
                    writer.write(
                        annotate_frame(observation["image"], episode_steps, observation, instruction)
                    )
                    success = bool(observation["success"])
                    if episode_steps % 10 == 0 or success:
                        eef_position = env.data.site_xpos[env.endpoint_site_id].copy()
                        gripper_mode = "close" if float(action[6]) > 0.0 else "open"
                        print(
                            f"step={episode_steps:03d} dz={observation['box_height_delta']:+.3f} "
                            f"grasped={observation['grasped']} success={success}"
                        )
                        print(f"  eef_position={np.array2string(eef_position, precision=4)}")
                        print(
                            "  action_xyz="
                            f"{np.array2string(np.asarray(action[:3]), precision=4)} "
                            "action_rotation="
                            f"{np.array2string(np.asarray(action[3:6]), precision=4)}"
                        )
                        print(f"  gripper={float(action[6]):+.4f} ({gripper_mode})")
                    if success:
                        # Hold a short success tail so the lifted box is visible in the video.
                        for _ in range(max(1, fps // 2)):
                            writer.write(
                                annotate_frame(observation["image"], episode_steps, observation, instruction)
                            )
                        break
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        writer.release()
        runtime = time.perf_counter() - start_time
        result = {
            "success": success,
            "episode_steps": episode_steps,
            "runtime": runtime,
            "video_path": str(video_path),
            "checkpoint": str(checkpoint_path),
            "instruction": instruction,
            "initial_box_height": None if observation is None else float(
                observation["box_height"] - observation["box_height_delta"]
            ),
            "final_box_height": None if observation is None else float(observation["box_height"]),
            "box_height_delta": None if observation is None else float(observation["box_height_delta"]),
            "grasped": False if observation is None else bool(observation["grasped"]),
            "error": error,
        }
        with open(result_path, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2)
        print(json.dumps(result, indent=2))
        print(f"Video: {video_path}")
        print(f"Result: {result_path}")


if __name__ == "__main__":
    main()
