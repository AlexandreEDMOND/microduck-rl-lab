"""Deterministic mission director for the visual playground."""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from .constants import (
    CONTROL_DT,
    DEFAULT_POSE,
    STAND_HEIGHT,
    UPRIGHT_GRAVITY_Z,
    wrap_angle,
)
from .policy import PolicySuite


@dataclass(frozen=True)
class MissionConfig:
    start: tuple[float, float]
    start_yaw: float
    waypoints: dict[str, tuple[float, float]]
    kick_yaw: float
    arrival_radius: float
    arrival_yaw: float
    arrival_hold_s: float
    walk_vx: float
    walk_vy: float
    walk_vyaw: float
    phase_period_s: float
    sit_timeout_s: float
    ground_pick_timeout_s: float
    roulade_duration_s: float
    roulade_timeout_s: float
    kick_duration_s: float
    finish_hold_s: float

    @classmethod
    def load(cls, path: Path) -> MissionConfig:
        with path.open("rb") as stream:
            raw = tomllib.load(stream)
        limits = raw["limits"]
        waypoints = raw["waypoints"]
        return cls(
            start=tuple(raw["scene"]["start"]),
            start_yaw=float(raw["scene"]["start_yaw"]),
            waypoints={name: tuple(value) for name, value in waypoints.items() if name != "kick_yaw"},
            kick_yaw=float(waypoints["kick_yaw"]),
            **{name: float(value) for name, value in limits.items()},
        )


@dataclass(frozen=True)
class MissionStatus:
    phase: str
    elapsed_s: float
    done: bool
    failed: bool
    message: str


class MissionDirector:
    """Compose the five policies without adding a learned high-level controller."""

    WALK_PHASES = (
        "walk_obstacle_entry",
        "walk_obstacle_detour",
        "walk_sit",
        "walk_ground_pick",
        "walk_roll",
        "walk_kick",
    )

    def __init__(self, suite: PolicySuite, config: MissionConfig, *, walk_only: bool = False):
        self.suite = suite
        self.model = suite.model
        self.data = suite.data
        self.config = config
        self.walk_only = walk_only
        self.phase = "walk_obstacle_entry"
        self.elapsed_s = 0.0
        self.total_elapsed_s = 0.0
        self.arrival_hold_s = 0.0
        self.phase_events: list[dict[str, object]] = []
        self.message = "starting"
        self.failed = False
        self.done = False
        self.ground_phase = 0.0
        self.ground_pick_min_mouth_z: float | None = None
        self.kick_ball_start_xy: np.ndarray | None = None
        self.kick_ball_forward_m = 0.0
        self.ball_qpos_adr = self._joint_qpos_adr("ball_free")
        self.mouth_site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "mouth_tip"
        )
        if self.mouth_site_id < 0:
            raise ValueError("Scene is missing the mouth_tip site")
        self.obstacle_geom_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "playground_obstacle"
        )
        self.suite.select("walking")

    def reset_scene(self) -> None:
        self.phase = "walk_obstacle_entry"
        self.elapsed_s = 0.0
        self.total_elapsed_s = 0.0
        self.arrival_hold_s = 0.0
        self.phase_events.clear()
        self.message = "starting"
        self.failed = False
        self.done = False
        self.ground_phase = 0.0
        self.ground_pick_min_mouth_z = None
        self.kick_ball_start_xy = None
        self.kick_ball_forward_m = 0.0
        self.phase_events.append({"phase": self.phase, "time_s": 0.0})
        self.suite.select("walking")
        adr = self.suite.trunk_qpos_adr
        self.data.qpos[adr : adr + 3] = [self.config.start[0], self.config.start[1], 0.125]
        half = self.config.start_yaw / 2.0
        self.data.qpos[adr + 3 : adr + 7] = [math.cos(half), 0.0, 0.0, math.sin(half)]
        for index, qpos_index in enumerate(self.suite.joint_qpos_indices):
            self.data.qpos[qpos_index] = DEFAULT_POSE[index]
        # Right-foot kick: x=+0.09, y=-0.042 in the robot's initial frame.
        self.data.qpos[self.ball_qpos_adr : self.ball_qpos_adr + 7] = [
            self.config.waypoints["kick"][0] + 0.09,
            self.config.waypoints["kick"][1] - 0.042,
            0.035,
            1.0,
            0.0,
            0.0,
            0.0,
        ]
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = np.asarray(DEFAULT_POSE, dtype=np.float64)
        mujoco.mj_forward(self.model, self.data)
        self.suite.last_action[:] = 0.0
        self.suite.set_command(np.zeros(13, dtype=np.float32))

    def _joint_qpos_adr(self, name: str) -> int:
        joint_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if joint_id < 0:
            raise ValueError(f"Scene is missing joint {name!r}")
        return int(self.model.jnt_qposadr[joint_id])

    def _set_phase(self, phase: str, message: str) -> None:
        self.phase = phase
        self.elapsed_s = 0.0
        self.arrival_hold_s = 0.0
        self.message = message
        if phase == "ground_pick":
            self.ground_phase = 0.0
            self.ground_pick_min_mouth_z = None
        elif phase == "kick":
            self.kick_ball_start_xy = self.data.qpos[self.ball_qpos_adr : self.ball_qpos_adr + 2].copy()
        self.phase_events.append({"phase": phase, "time_s": self.total_elapsed_s})

    def _target_for_phase(self) -> tuple[tuple[float, float], float]:
        name = self.phase.removeprefix("walk_")
        if name == "obstacle_entry":
            return self.config.waypoints["obstacle_entry"], 0.0
        if name == "obstacle_detour":
            return self.config.waypoints["obstacle_detour"], 0.0
        if name == "sit":
            return self.config.waypoints["sit"], 0.0
        if name == "ground_pick":
            return self.config.waypoints["ground_pick"], 0.0
        if name == "roll":
            return self.config.waypoints["roll"], 0.0
        if name == "kick":
            return self.config.waypoints["kick"], self.config.kick_yaw
        raise RuntimeError(f"Not a walking phase: {self.phase}")

    def _walk_command(self) -> np.ndarray:
        (tx, ty), target_yaw = self._target_for_phase()
        pos = self.suite.position()
        dx, dy = tx - float(pos[0]), ty - float(pos[1])
        yaw = self.suite.yaw()
        c, s = math.cos(yaw), math.sin(yaw)
        body_x = c * dx + s * dy
        body_y = -s * dx + c * dy
        return np.array(
            [
                np.clip(1.4 * body_x, -self.config.walk_vx, self.config.walk_vx),
                np.clip(1.6 * body_y, -self.config.walk_vy, self.config.walk_vy),
                np.clip(2.0 * wrap_angle(target_yaw - yaw), -self.config.walk_vyaw, self.config.walk_vyaw),
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ],
            dtype=np.float32,
        )

    def _arrived(self, dt: float) -> bool:
        (tx, ty), target_yaw = self._target_for_phase()
        pos = self.suite.position()
        distance = math.hypot(tx - float(pos[0]), ty - float(pos[1]))
        yaw_error = abs(wrap_angle(target_yaw - self.suite.yaw()))
        if distance <= self.config.arrival_radius and yaw_error <= self.config.arrival_yaw:
            self.arrival_hold_s += dt
        else:
            self.arrival_hold_s = 0.0
        return self.arrival_hold_s >= self.config.arrival_hold_s

    def _fail(self, message: str) -> None:
        self.failed = True
        self.message = message

    def _advance_walk(self) -> None:
        if self.walk_only and self.phase == "walk_obstacle_entry":
            self._set_phase("finish", "walk target reached")
            return
        next_phase = {
            "walk_obstacle_entry": "walk_obstacle_detour",
            "walk_obstacle_detour": "walk_sit",
            "walk_sit": "sit_down",
            "walk_ground_pick": "ground_pick",
            "walk_roll": "roulade",
            "walk_kick": "kick",
        }.get(self.phase)
        if next_phase is None:
            self._fail(f"No transition from {self.phase}")
            return
        self._set_phase(next_phase, f"entered {next_phase}")
        if next_phase in {"sit_down", "ground_pick", "roulade", "kick"}:
            self._select_for_phase(next_phase)

    def _select_for_phase(self, phase: str) -> None:
        policy = {
            "sit_down": "sitstand",
            "ground_pick": "ground_pick",
            "roulade": "roulade",
            "kick": "kick_right",
        }.get(phase, "walking")
        self.suite.select(policy)

    def tick(self, dt: float = CONTROL_DT) -> None:
        """Set the current policy command and advance the mission state."""

        if self.done or self.failed:
            self.suite.set_command(np.zeros(13, dtype=np.float32))
            return
        self.elapsed_s += dt
        self.total_elapsed_s += dt

        if self.phase.startswith("walk_"):
            self.suite.select("walking")
            self.suite.set_command(self._walk_command())
            if self._arrived(dt):
                self._advance_walk()
            elif self.elapsed_s > 15.0:
                self._fail(f"timeout while walking to {self.phase}")
            return

        if self.phase == "sit_down":
            self.suite.set_command(np.array([1.0] + [0.0] * 12, dtype=np.float32))
            if float(self.suite.position()[2]) < 0.085 and self.elapsed_s > 0.5:
                self._set_phase("sit_hold", "sit reached")
            elif self.elapsed_s > self.config.sit_timeout_s:
                self._fail("sitstand did not reach the seated posture")
            return

        if self.phase == "sit_hold":
            self.suite.set_command(np.array([1.0] + [0.0] * 12, dtype=np.float32))
            if self.elapsed_s >= 1.0:
                self._set_phase("stand_up", "standing up")
            return

        if self.phase == "stand_up":
            self.suite.set_command(np.zeros(13, dtype=np.float32))
            if self.suite.upright(min_height=STAND_HEIGHT, gravity_z=UPRIGHT_GRAVITY_Z):
                self._set_phase("walk_ground_pick", "sitstand complete")
                self._select_for_phase(self.phase)
            elif self.elapsed_s > self.config.sit_timeout_s:
                self._fail("sitstand did not return to a stable stand")
            return

        if self.phase == "ground_pick":
            self.ground_phase += dt / self.config.phase_period_s
            phase = 2.0 * math.pi * self.ground_phase
            self.suite.set_command(np.array([math.cos(phase), math.sin(phase), 0.0] + [0.0] * 10, dtype=np.float32))
            mouth_z = float(self.data.site_xpos[self.mouth_site_id, 2])
            self.ground_pick_min_mouth_z = (
                mouth_z
                if self.ground_pick_min_mouth_z is None
                else min(self.ground_pick_min_mouth_z, mouth_z)
            )
            if self.ground_phase >= 0.70:
                if self.ground_pick_min_mouth_z is None or self.ground_pick_min_mouth_z > 0.055:
                    self._fail("ground-pick did not touch the ground")
                else:
                    self._set_phase("ground_pick_settle", "ground pick complete")
                    self.suite.select("walking")
            elif self.elapsed_s > self.config.ground_pick_timeout_s:
                self._fail("ground-pick timeout")
            return

        if self.phase == "ground_pick_settle":
            self.suite.set_command(np.zeros(13, dtype=np.float32))
            if self.suite.upright():
                self._set_phase("walk_roll", "ground pick settled")
            elif self.elapsed_s > 3.0:
                self._fail("ground-pick did not settle upright")
            return

        if self.phase == "roulade":
            self.suite.set_command(np.zeros(13, dtype=np.float32))
            if self.elapsed_s >= self.config.roulade_duration_s:
                self._set_phase("roulade_settle", "roulade complete")
                self.suite.select("walking")
            elif self.elapsed_s > self.config.roulade_timeout_s:
                self._fail("roulade timeout")
            return

        if self.phase == "roulade_settle":
            self.suite.set_command(np.zeros(13, dtype=np.float32))
            if self.suite.upright():
                self._set_phase("walk_kick", "roulade settled")
            elif self.elapsed_s > 4.0:
                self._fail("roulade did not settle upright")
            return

        if self.phase == "kick":
            self.suite.set_command(np.zeros(13, dtype=np.float32))
            if self.elapsed_s >= self.config.kick_duration_s:
                if self.kick_ball_start_xy is not None:
                    ball_xy = self.data.qpos[self.ball_qpos_adr : self.ball_qpos_adr + 2]
                    delta = ball_xy - self.kick_ball_start_xy
                    self.kick_ball_forward_m = float(
                        math.cos(self.config.kick_yaw) * delta[0]
                        + math.sin(self.config.kick_yaw) * delta[1]
                    )
                if self.kick_ball_forward_m < 0.03:
                    self._fail("kick did not move the ball forward")
                else:
                    self._set_phase("finish", "kick complete")
                    self.suite.select("walking")
            return

        if self.phase == "finish":
            self.suite.set_command(np.zeros(13, dtype=np.float32))
            if self.elapsed_s >= self.config.finish_hold_s:
                self.done = True
                self.message = "mission complete"
            return

        self._fail(f"unknown mission phase {self.phase}")

    def check_contacts(self) -> None:
        """Fail fast if the robot physically hits the course obstacle."""

        if self.obstacle_geom_id < 0 or self.failed:
            return
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            if contact.geom1 != self.obstacle_geom_id and contact.geom2 != self.obstacle_geom_id:
                continue
            other = contact.geom2 if contact.geom1 == self.obstacle_geom_id else contact.geom1
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, other) or "unknown"
            if name != "floor":
                self._fail(f"obstacle collision with {name}")
                return

    def status(self) -> MissionStatus:
        return MissionStatus(self.phase, self.elapsed_s, self.done, self.failed, self.message)

    def metrics(self) -> dict[str, float | str | bool | None]:
        ball = self.data.qpos[self.ball_qpos_adr : self.ball_qpos_adr + 3]
        return {
            "phase": self.phase,
            "done": self.done,
            "failed": self.failed,
            "message": self.message,
            "total_time_s": self.total_elapsed_s,
            "trunk_x": float(self.suite.position()[0]),
            "trunk_y": float(self.suite.position()[1]),
            "trunk_z": float(self.suite.position()[2]),
            "ball_x": float(ball[0]),
            "ball_y": float(ball[1]),
            "ball_z": float(ball[2]),
            "ground_pick_min_mouth_z": self.ground_pick_min_mouth_z,
            "kick_ball_forward_m": self.kick_ball_forward_m,
            "upright": self.suite.upright(),
        }
