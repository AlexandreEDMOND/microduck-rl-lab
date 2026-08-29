"""Small ONNX runtime matching the official MicroDuck 61D contract."""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort

from .constants import DECIMATION, DEFAULT_POSE, SIM_DT


class PolicySuite:
    """Load named policies and expose one common observation/action loop."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, policy_paths: dict[str, Path]):
        self.model = model
        self.data = data
        self.sessions: dict[str, ort.InferenceSession] = {}
        for name, path in policy_paths.items():
            if not path.exists():
                raise FileNotFoundError(f"Missing ONNX policy for {name}: {path}")
            session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            input_shape = session.get_inputs()[0].shape
            output_shape = session.get_outputs()[0].shape
            if input_shape[-1] != 61 or output_shape[-1] != 14:
                raise ValueError(
                    f"{name} must have shape [1,61] -> [1,14], "
                    f"got {input_shape} -> {output_shape}"
                )
            self.sessions[name] = session

        self.policy_name = next(iter(self.sessions), None)
        if self.policy_name is None:
            raise ValueError("At least one policy is required")
        self._input_name = self.sessions[self.policy_name].get_inputs()[0].name
        self._output_name = self.sessions[self.policy_name].get_outputs()[0].name

        self.default_pose = np.asarray(DEFAULT_POSE, dtype=np.float32)
        self.last_action = np.zeros(14, dtype=np.float32)
        self.command = np.zeros(13, dtype=np.float32)

        self.joint_qpos_indices = [
            int(model.jnt_qposadr[model.actuator_trnid[i, 0]]) for i in range(model.nu)
        ]
        self.joint_qvel_indices = [
            int(model.jnt_dofadr[model.actuator_trnid[i, 0]]) for i in range(model.nu)
        ]

        trunk_joint = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, "trunk_base_freejoint"
        )
        self.trunk_qpos_adr = int(model.jnt_qposadr[trunk_joint])
        self.trunk_qvel_adr = int(model.jnt_dofadr[trunk_joint])
        self.trunk_body_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, "trunk_base"
        )
        self.imu_sensor_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_ang_vel"
        )
        if self.imu_sensor_id < 0 or self.trunk_body_id < 0:
            raise ValueError("The playground scene is missing MicroDuck IMU/trunk names")

    def select(self, name: str) -> None:
        if name not in self.sessions:
            available = ", ".join(sorted(self.sessions))
            raise KeyError(f"Unknown policy {name}; available: {available}")
        self.policy_name = name
        self._input_name = self.sessions[name].get_inputs()[0].name
        self._output_name = self.sessions[name].get_outputs()[0].name

    def set_command(self, command: np.ndarray | list[float]) -> None:
        command = np.asarray(command, dtype=np.float32)
        if command.shape != (13,):
            raise ValueError(f"Command must have shape (13,), got {command.shape}")
        self.command[:] = command

    @staticmethod
    def _quat_rotate_inverse(quat: np.ndarray, vec: np.ndarray) -> np.ndarray:
        w = quat[0]
        xyz = quat[1:4]
        t = np.cross(xyz, vec) * 2.0
        return vec - w * t + np.cross(xyz, t)

    def projected_gravity(self) -> np.ndarray:
        quat = self.data.xquat[self.trunk_body_id].astype(np.float32)
        return self._quat_rotate_inverse(quat, np.array([0.0, 0.0, -1.0], dtype=np.float32))

    def yaw(self) -> float:
        q = self.data.qpos[self.trunk_qpos_adr + 3 : self.trunk_qpos_adr + 7]
        return math.atan2(2.0 * (q[0] * q[3] + q[1] * q[2]), 1.0 - 2.0 * (q[2] ** 2 + q[3] ** 2))

    def position(self) -> np.ndarray:
        return self.data.qpos[self.trunk_qpos_adr : self.trunk_qpos_adr + 3].astype(np.float32)

    def body_velocity(self) -> np.ndarray:
        q = self.data.qpos[self.trunk_qpos_adr + 3 : self.trunk_qpos_adr + 7]
        world = self.data.qvel[self.trunk_qvel_adr : self.trunk_qvel_adr + 3].astype(np.float32)
        return self._quat_rotate_inverse(q, world)

    def observations(self) -> np.ndarray:
        sensor_adr = self.model.sensor_adr[self.imu_sensor_id]
        gyro = self.data.sensordata[sensor_adr : sensor_adr + 3].astype(np.float32)
        joint_pos = self.data.qpos[self.joint_qpos_indices].astype(np.float32) - self.default_pose
        joint_vel = self.data.qvel[self.joint_qvel_indices].astype(np.float32)
        obs = np.concatenate((gyro, self.projected_gravity(), joint_pos, joint_vel, self.last_action, self.command))
        if obs.shape != (61,):
            raise RuntimeError(f"Observation contract broken: expected (61,), got {obs.shape}")
        return obs

    def infer(self) -> np.ndarray:
        session = self.sessions[self.policy_name]
        action = session.run(
            [self._output_name],
            {self._input_name: self.observations().reshape(1, 61)},
        )[0].squeeze(0).astype(np.float32)
        if action.shape != (14,):
            raise RuntimeError(f"Policy {self.policy_name} returned {action.shape}, expected (14,)")
        self.last_action = action.copy()
        return action

    def apply(self, action: np.ndarray, action_scale: float = 1.0) -> None:
        if action.shape != (14,):
            raise ValueError(f"Action must have shape (14,), got {action.shape}")
        self.data.ctrl[:] = self.default_pose + action * action_scale

    def step(self, action_scale: float = 1.0) -> np.ndarray:
        action = self.infer()
        self.apply(action, action_scale=action_scale)
        for _ in range(DECIMATION):
            mujoco.mj_step(self.model, self.data)
        return action

    def upright(self, min_height: float = 0.105, gravity_z: float = -0.90) -> bool:
        return bool(self.position()[2] >= min_height and self.projected_gravity()[2] <= gravity_z)

    @property
    def control_dt(self) -> float:
        return DECIMATION * SIM_DT
