"""Minimal DISCOVERSE Panda Lift environment with robomimic-style 7D actions."""

from __future__ import annotations

import os
import importlib.util
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict

import mujoco
import numpy as np
import torch
import torch.nn.functional as F


PANDA_HOME = np.array(
    [0.0226651, 0.1555906, -0.03281871, -2.61935034, -0.00903905, 2.94009562, 0.79518504],
    dtype=np.float64,
)


def preprocess_image(image: np.ndarray, image_size: int) -> torch.Tensor:
    """Apply the exact resize and ImageNet normalization used by training."""
    array = np.asarray(image)
    if array.ndim != 3:
        raise ValueError(f"Expected HWC image, got {array.shape}")
    tensor = torch.from_numpy(array[..., :3].copy()).permute(2, 0, 1).float().div(255.0)
    tensor = F.interpolate(
        tensor.unsqueeze(0), (image_size, image_size), mode="bilinear", align_corners=False
    )[0]
    mean = tensor.new_tensor([0.485, 0.456, 0.406])[:, None, None]
    std = tensor.new_tensor([0.229, 0.224, 0.225])[:, None, None]
    return (tensor - mean) / std


class DiscoverseLiftEnv:
    """DISCOVERSE Panda scene whose step accepts robosuite OSC-format actions.

    Input action is [dx, dy, dz, dRx, dRy, dRz, gripper] in [-1, 1].
    A damped-least-squares Jacobian adapter converts it to the Panda's eight
    position actuators before stepping MuJoCo.
    """

    joint_names = [f"joint{i}" for i in range(1, 8)]

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        discoverse_root = Path(config["discoverse_root"]).expanduser().resolve()
        if not discoverse_root.is_dir():
            raise FileNotFoundError(f"DISCOVERSE root not found: {discoverse_root}")
        os.environ["DISCOVERSE_ROOT_DIR"] = str(discoverse_root)

        # Use the official DISCOVERSE robot/scene composition code and Panda assets.
        # Import make_env.py directly: importing discoverse.envs first executes its
        # __init__, which eagerly imports optional GUI / Gaussian-renderer packages
        # that this minimal MuJoCo environment does not use.
        from discoverse import DISCOVERSE_ASSETS_DIR

        make_env_path = discoverse_root / "discoverse/envs/make_env.py"
        spec = importlib.util.spec_from_file_location("discoverse_make_env_minimal", make_env_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load DISCOVERSE environment helpers: {make_env_path}")
        make_env_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(make_env_module)
        _convert_paths_to_absolute = make_env_module._convert_paths_to_absolute
        _merge_robot_and_pure_task = make_env_module._merge_robot_and_pure_task

        robot_xml = Path(DISCOVERSE_ASSETS_DIR) / "mjcf/manipulator/robot_panda.xml"
        scene_xml = Path(config["discoverse_scene"]).expanduser().resolve()
        if not scene_xml.is_file():
            raise FileNotFoundError(f"Lift scene not found: {scene_xml}")
        merged = _merge_robot_and_pure_task(str(robot_xml), str(scene_xml))
        _convert_paths_to_absolute(merged, str(DISCOVERSE_ASSETS_DIR))
        xml_string = ET.tostring(merged, encoding="unicode")
        self.model = mujoco.MjModel.from_xml_string(xml_string)
        self.model.opt.timestep = 0.002
        self.data = mujoco.MjData(self.model)

        self.width = int(config.get("render_width", 640))
        self.height = int(config.get("render_height", 480))
        self.camera_name = config.get("camera_name", "agentview")
        self.renderer = mujoco.Renderer(self.model, height=self.height, width=self.width)
        self.control_substeps = int(config.get("control_substeps", 25))
        self.translation_scale = float(config.get("translation_scale", 0.05))
        self.rotation_scale = float(config.get("rotation_scale", 0.25))
        self.ik_damping = float(config.get("ik_damping", 0.05))
        self.max_joint_delta = float(config.get("max_joint_delta", 0.15))
        self.success_height_delta = float(config.get("success_height_delta", 0.05))
        self.success_gripper_distance = float(config.get("success_gripper_distance", 0.12))

        self.joint_qpos_adr = np.array([self.model.joint(name).qposadr[0] for name in self.joint_names])
        self.joint_dof_adr = np.array([self.model.joint(name).dofadr[0] for name in self.joint_names])
        self.finger_qpos_adr = np.array(
            [self.model.joint(name).qposadr[0] for name in ("finger_joint1", "finger_joint2")]
        )
        self.finger_dof_adr = np.array(
            [self.model.joint(name).dofadr[0] for name in ("finger_joint1", "finger_joint2")]
        )
        self.endpoint_site_id = self.model.site("endpoint").id
        self.box_body_id = self.model.body("box").id
        self.initial_box_height = 0.0
        self.episode_steps = 0
        self._joint_target = PANDA_HOME.copy()

    def reset(self, render: bool = True) -> Dict[str, Any]:
        mujoco.mj_resetData(self.model, self.data)
        if self.model.nkey and mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "home") >= 0:
            mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key("home").id)
        self.data.qpos[self.joint_qpos_adr] = PANDA_HOME
        self.data.qpos[self.finger_qpos_adr] = 0.04
        self.data.ctrl[:7] = PANDA_HOME
        self.data.ctrl[7] = 0.04
        mujoco.mj_forward(self.model, self.data)
        # Let the box settle on the table while the robot holds its demonstration-like home pose.
        for _ in range(100):
            mujoco.mj_step(self.model, self.data)
        self.initial_box_height = float(self.data.xpos[self.box_body_id, 2])
        self.episode_steps = 0
        self._joint_target = PANDA_HOME.copy()
        return self.get_observation(render=render)

    def render(self) -> np.ndarray:
        self.renderer.update_scene(self.data, camera=self.camera_name)
        return self.renderer.render().copy()

    def _osc_to_joint_target(self, action: np.ndarray) -> np.ndarray:
        action = np.clip(np.asarray(action, dtype=np.float64).reshape(-1), -1.0, 1.0)
        if action.shape != (7,):
            raise ValueError(f"Expected 7D robomimic action, got shape {action.shape}")
        jac_pos = np.zeros((3, self.model.nv), dtype=np.float64)
        jac_rot = np.zeros((3, self.model.nv), dtype=np.float64)
        mujoco.mj_jacSite(self.model, self.data, jac_pos, jac_rot, self.endpoint_site_id)
        jacobian = np.vstack(
            [jac_pos[:, self.joint_dof_adr], jac_rot[:, self.joint_dof_adr]]
        )
        delta = np.concatenate(
            [action[:3] * self.translation_scale, action[3:6] * self.rotation_scale]
        )
        regularizer = (self.ik_damping ** 2) * np.eye(6)
        dq = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + regularizer, delta)
        dq = np.clip(dq, -self.max_joint_delta, self.max_joint_delta)
        limits = self.model.actuator_ctrlrange[:7]
        return np.clip(self._joint_target + dq, limits[:, 0], limits[:, 1])

    def step(self, action: np.ndarray, render: bool = True) -> Dict[str, Any]:
        """Convert one VLA action to Panda controls and advance one 20 Hz control period."""
        action = np.asarray(action, dtype=np.float64).reshape(-1)
        joint_target = self._osc_to_joint_target(action)
        self._joint_target = joint_target
        self.data.ctrl[:7] = joint_target
        # robosuite demonstration convention: -1=open and +1=close.
        self.data.ctrl[7] = 0.0 if action[6] > 0.0 else 0.04
        for _ in range(self.control_substeps):
            mujoco.mj_step(self.model, self.data)
        self.episode_steps += 1
        return self.get_observation(render=render)

    def robot_state(self) -> np.ndarray:
        jac_pos = np.zeros((3, self.model.nv), dtype=np.float64)
        jac_rot = np.zeros((3, self.model.nv), dtype=np.float64)
        mujoco.mj_jacSite(self.model, self.data, jac_pos, jac_rot, self.endpoint_site_id)
        eef_vel_lin = jac_pos @ self.data.qvel
        eef_vel_ang = jac_rot @ self.data.qvel
        rotation = self.data.site_xmat[self.endpoint_site_id].reshape(3, 3)
        quat_wxyz = np.empty(4, dtype=np.float64)
        mujoco.mju_mat2Quat(quat_wxyz, rotation.reshape(-1))
        quat_xyzw = quat_wxyz[[1, 2, 3, 0]]
        joint_pos = self.data.qpos[self.joint_qpos_adr].copy()
        joint_vel = self.data.qvel[self.joint_dof_adr].copy()
        finger_pos = float(self.data.qpos[self.finger_qpos_adr[0]])
        finger_vel = float(self.data.qvel[self.finger_dof_adr[0]])
        parts = [
            self.data.site_xpos[self.endpoint_site_id].copy(),
            quat_xyzw,
            eef_vel_ang,
            eef_vel_lin,
            np.array([finger_pos, -finger_pos]),
            np.array([finger_vel, -finger_vel]),
            joint_pos,
            np.cos(joint_pos),
            np.sin(joint_pos),
            joint_vel,
        ]
        state = np.concatenate(parts).astype(np.float32)
        if state.shape != (45,):
            raise RuntimeError(f"Expected 45D robomimic-compatible state, got {state.shape}")
        return state

    def is_grasped(self) -> bool:
        box_pos = self.data.xpos[self.box_body_id]
        eef_pos = self.data.site_xpos[self.endpoint_site_id]
        close_commanded = float(self.data.ctrl[7]) < 0.02
        return bool(close_commanded and np.linalg.norm(box_pos - eef_pos) < self.success_gripper_distance)

    def endpoint_position(self) -> np.ndarray:
        return self.data.site_xpos[self.endpoint_site_id].copy()

    def box_position(self) -> np.ndarray:
        return self.data.xpos[self.box_body_id].copy()

    def finger_positions(self) -> tuple[np.ndarray, np.ndarray]:
        """Return left/right finger body origins in world coordinates."""
        left = self.data.xpos[self.model.body("left_finger").id].copy()
        right = self.data.xpos[self.model.body("right_finger").id].copy()
        return left, right

    def is_success(self) -> bool:
        height = float(self.data.xpos[self.box_body_id, 2])
        return bool(self.is_grasped() and height > self.initial_box_height + self.success_height_delta)

    def get_observation(self, render: bool = True) -> Dict[str, Any]:
        box_height = float(self.data.xpos[self.box_body_id, 2])
        return {
            "image": self.render() if render else None,
            "state": self.robot_state(),
            "box_height": box_height,
            "box_height_delta": box_height - self.initial_box_height,
            "grasped": self.is_grasped(),
            "success": self.is_success(),
            "sim_time": float(self.data.time),
        }

    def close(self) -> None:
        self.renderer.close()

    def __enter__(self) -> "DiscoverseLiftEnv":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
