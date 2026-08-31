#!/usr/bin/env python3
"""Headless open-loop probe for Microduck salto feasibility.

This is deliberately *not* an RL experiment.  It loads the same Microduck
all-collisions model and BAM actuator configuration as the dynamic roulade
task, removes reward/DR/curriculum effects, and drives a small set of
repeatable crouch -> extension profiles.  The output is a JSON report that
answers the first physical questions before PPO is allowed to run:

* does the robot start with both feet supported?
* what vertical speed and apex can an extension produce?
* how much sagittal angular velocity/momentum is available at takeoff?
* does the robot become airborne, and for how long?
* what rotation, actuator effort, joint-limit excursion and impact occur?

The probe uses ``ManagerBasedRlEnv`` rather than raw ``mujoco.MjModel`` so the
measurement includes the BAM M6 actuator, its delays, and the same contact
sensor path as training.  It is open-loop: no policy or PPO checkpoint is
loaded.

Examples::

    # Fast GPU run (recommended when a CUDA device is available).
    uv run python scripts/probe_salto_feasibility.py --device cuda:0

    # Small CPU smoke run; the first Warp compilation can take a while.
    uv run python scripts/probe_salto_feasibility.py --device cpu --repeats 1
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab_microduck.tasks.microduck_roulade_env_cfg import (
    TUCK_OVERRIDES,
    make_microduck_roulade_env_cfg,
)


OUTPUT_DEFAULT = Path("artifacts/salto_feasibility.json")
TUCK_INDICES = tuple(sorted(TUCK_OVERRIDES))
MIN_AIRBORNE_STEPS = 3
MIN_TAKEOFF_VZ = 0.02


@dataclass(frozen=True)
class ExtensionProfile:
    """One deterministic crouch/extension command schedule."""

    name: str
    crouch_fraction: float
    crouch_time_s: float
    hold_time_s: float
    extension_time_s: float

    @property
    def total_schedule_s(self) -> float:
        return self.crouch_time_s + self.hold_time_s + self.extension_time_s


PROFILES = (
    ExtensionProfile("home_hold", 0.0, 0.35, 0.0, 0.0),
    ExtensionProfile("crouch_050_fast", 0.50, 0.35, 0.12, 0.08),
    ExtensionProfile("crouch_075_fast", 0.75, 0.35, 0.12, 0.08),
    ExtensionProfile("crouch_100_fast", 1.00, 0.35, 0.12, 0.08),
    ExtensionProfile("crouch_075_slow", 0.75, 0.35, 0.25, 0.25),
)


def _build_probe_cfg(num_envs: int, duration_s: float, seed: int | None):
    """Build a nominal, open-loop config from the tested roulade recipe."""

    cfg = make_microduck_roulade_env_cfg(play=True)
    cfg.scene.num_envs = num_envs
    cfg.episode_length_s = duration_s + 1.0
    cfg.auto_reset = False
    cfg.seed = seed

    # T0.2 measures nominal mechanics, not robustness.  Keep BAM expansion,
    # reset events, contact sensors and the NaN guard, but remove random fields
    # and curriculum terms so repeated profiles see the same model.
    cfg.curriculum.clear()
    for group in cfg.observations.values():
        group.enable_corruption = False

    for event_name in (
        "foot_friction",
        "encoder_bias",
        "base_com",
        "randomize_com",
        "randomize_head_com",
        "randomize_armature",
        "randomize_mass_inertia",
        "randomize_joint_friction",
        "randomize_motor_gains",
        "randomize_joint_damping",
    ):
        cfg.events.pop(event_name, None)

    # Force every reset into the same standing bucket.  The state-reset event
    # writes the root state after reset_base/reset_robot_joints, so its values
    # are the authoritative ones for this probe.
    reset_params = cfg.events["set_roulade_state"].params
    reset_params.update(
        {
            "standing_prob": 1.0,
            "midroll_prob": 0.0,
            "standing_z_min": 0.115,
            "standing_z_max": 0.115,
            "standing_tilt_max": 0.0,
            "forward_vel_range": (0.0, 0.0),
            "joint_noise_std": 0.0,
        }
    )

    # No reward is needed for an open-loop mechanics probe.  Removing the
    # terms also prevents roulade's internal progress accumulator from being
    # mistaken for a probe measurement.
    cfg.rewards.clear()

    # Keep the NaN termination as a diagnostic, but do not stop a profile just
    # because it moved outside the small terrain bounds or reached the normal
    # task timeout.  The probe loop controls its own duration.
    cfg.terminations.pop("out_of_terrain_bounds", None)
    cfg.terminations.pop("time_out", None)
    return cfg


def _finite(*tensors: torch.Tensor) -> torch.Tensor:
    """Return a per-environment finite mask for the supplied tensors."""

    mask = torch.ones(tensors[0].shape[0], dtype=torch.bool, device=tensors[0].device)
    for tensor in tensors:
        mask &= torch.isfinite(tensor.reshape(tensor.shape[0], -1)).all(dim=1)
    return mask


def _any_contact(sensor: Any) -> torch.Tensor:
    found = sensor.data.found
    return (found.reshape(found.shape[0], -1) > 0).any(dim=1)


def _all_contact(sensor: Any) -> torch.Tensor:
    found = sensor.data.found
    return (found.reshape(found.shape[0], -1) > 0).all(dim=1)


def _sensor_vector(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
    """Read a built-in MuJoCo sensor from the batched Warp data."""

    # Entity attachment prefixes robot-local MJCF names with ``robot/``.
    # Accept both forms so this helper remains useful if the scene later
    # changes its attachment policy.
    sensor_id = -1
    for candidate in (sensor_name, f"robot/{sensor_name}"):
        sensor_id = mujoco.mj_name2id(
            env.sim.mj_model, mujoco.mjtObj.mjOBJ_SENSOR, candidate
        )
        if sensor_id >= 0:
            break
    if sensor_id < 0:
        raise RuntimeError(f"Required built-in sensor is missing: {sensor_name}")
    start = int(env.sim.mj_model.sensor_adr[sensor_id])
    dim = int(env.sim.mj_model.sensor_dim[sensor_id])
    if dim != 3:
        raise RuntimeError(f"Expected 3D sensor {sensor_name}, got dimension {dim}")
    return env.sim.data.sensordata[:, start : start + dim]


def _pose_for_fraction(home: torch.Tensor, fraction: float) -> torch.Tensor:
    """Interpolate the standing pose toward the measured roulade tuck pose."""

    pose = home.clone()
    for joint_index in TUCK_INDICES:
        tuck = float(TUCK_OVERRIDES[joint_index])
        pose[joint_index] = home[joint_index] + fraction * (tuck - home[joint_index])
    return pose


def _targets_at_time(
    profiles: tuple[ExtensionProfile, ...],
    profile_ids: torch.Tensor,
    home: torch.Tensor,
    crouch_poses: tuple[torch.Tensor, ...],
    time_s: float,
) -> torch.Tensor:
    """Build absolute joint targets for all parallel probe environments."""

    num_envs = profile_ids.shape[0]
    targets = home.unsqueeze(0).expand(num_envs, -1).clone()
    for profile_index, profile in enumerate(profiles):
        selected = profile_ids == profile_index
        if not selected.any():
            continue
        crouch = crouch_poses[profile_index]
        if profile.crouch_fraction == 0.0:
            continue
        if time_s < profile.crouch_time_s:
            alpha = time_s / max(profile.crouch_time_s, 1.0e-6)
            targets[selected] = home + alpha * (crouch - home)
        elif time_s < profile.crouch_time_s + profile.hold_time_s:
            targets[selected] = crouch
        elif time_s < profile.total_schedule_s:
            alpha = (time_s - profile.crouch_time_s - profile.hold_time_s) / max(
                profile.extension_time_s, 1.0e-6
            )
            targets[selected] = crouch + alpha * (home - crouch)
    return targets


def _initialise_nominal_state(
    env: ManagerBasedRlEnv,
    home: torch.Tensor,
) -> None:
    """Remove reset noise and refresh derived kinematics before stepping."""

    robot = env.scene["robot"]
    qpos = env.sim.data.qpos
    qvel = env.sim.data.qvel
    root_q = robot.indexing.free_joint_q_adr
    root_v = robot.indexing.free_joint_v_adr
    joint_q = robot.indexing.joint_q_adr
    joint_v = robot.indexing.joint_v_adr

    # Keep the reset event's x/y/origin placement, but force the measured
    # standing height and identity orientation.  The qvel angular part is in
    # the freejoint's body frame, as in reset_roulade_state.
    qpos[:, root_q[2]] = 0.115
    qpos[:, root_q[3]] = 1.0
    qpos[:, root_q[4:7]] = 0.0
    qvel[:, root_v] = 0.0
    qpos[:, joint_q] = home.unsqueeze(0)
    qvel[:, joint_v] = 0.0

    env.scene.write_data_to_sim()
    env.sim.forward()
    env.sim.sense()
    # ``scene.update`` invalidates sensor caches after the direct qpos/qvel
    # writes, so the first contact read reflects the nominal state above.
    env.scene.update(dt=0.0)
    env.observation_manager.compute(update_history=True)


def _new_metrics(num_envs: int, device: str) -> dict[str, torch.Tensor]:
    nan = torch.full((num_envs,), float("nan"), device=device)
    return {
        "initial_supported": torch.zeros(num_envs, dtype=torch.bool, device=device),
        "head_contact_seen": torch.zeros(num_envs, dtype=torch.bool, device=device),
        "robot_contact_seen": torch.zeros(num_envs, dtype=torch.bool, device=device),
        "actuator_saturation_seen": torch.zeros(
            num_envs, dtype=torch.bool, device=device
        ),
        "takeoff_seen": torch.zeros(num_envs, dtype=torch.bool, device=device),
        "landing_seen": torch.zeros(num_envs, dtype=torch.bool, device=device),
        "landing_both_seen": torch.zeros(
            num_envs, dtype=torch.bool, device=device
        ),
        "nan_seen": torch.zeros(num_envs, dtype=torch.bool, device=device),
        "max_no_contact_gap_steps": torch.zeros(
            num_envs, dtype=torch.long, device=device
        ),
        "max_no_robot_contact_gap_steps": torch.zeros(
            num_envs, dtype=torch.long, device=device
        ),
        "takeoff_step": torch.full((num_envs,), -1, dtype=torch.long, device=device),
        "landing_step": torch.full((num_envs,), -1, dtype=torch.long, device=device),
        "landing_both_step": torch.full(
            (num_envs,), -1, dtype=torch.long, device=device
        ),
        "initial_z": nan.clone(),
        "takeoff_vz": nan.clone(),
        "takeoff_omega_y": nan.clone(),
        "takeoff_angmom_y": nan.clone(),
        "max_z": torch.full((num_envs,), -float("inf"), device=device),
        "min_z": torch.full((num_envs,), float("inf"), device=device),
        "max_vz": torch.full((num_envs,), -float("inf"), device=device),
        "min_vz": torch.full((num_envs,), float("inf"), device=device),
        "max_abs_omega_y": torch.zeros(num_envs, device=device),
        "max_abs_angmom": torch.zeros(num_envs, device=device),
            "max_actuator_force_nm": torch.zeros(num_envs, device=device),
        "max_joint_limit_violation": torch.zeros(num_envs, device=device),
        "rotation_integral": torch.zeros(num_envs, device=device),
        "absolute_rotation_integral": torch.zeros(num_envs, device=device),
    }


def _as_float(value: torch.Tensor, index: int) -> float | None:
    result = float(value[index].detach().cpu().item())
    return result if math.isfinite(result) else None


def _episode_reports(
    metrics: dict[str, torch.Tensor],
    profiles: tuple[ExtensionProfile, ...],
    profile_ids: torch.Tensor,
    step_dt: float,
) -> list[dict[str, object]]:
    reports: list[dict[str, object]] = []
    ids = profile_ids.detach().cpu().tolist()
    for index, profile_index in enumerate(ids):
        item: dict[str, object] = {
            "profile": profiles[int(profile_index)].name,
            "repeat": index // len(profiles),
            "initial_supported": bool(metrics["initial_supported"][index].item()),
            "head_contact": bool(metrics["head_contact_seen"][index].item()),
            "robot_contact": bool(metrics["robot_contact_seen"][index].item()),
            "actuator_saturated": bool(
                metrics["actuator_saturation_seen"][index].item()
            ),
            "takeoff": bool(metrics["takeoff_seen"][index].item()),
            "landing": bool(metrics["landing_seen"][index].item()),
            "landing_both_feet": bool(metrics["landing_both_seen"][index].item()),
            "nan_seen": bool(metrics["nan_seen"][index].item()),
            "takeoff_time_s": (
                None
                if metrics["takeoff_step"][index].item() < 0
                else metrics["takeoff_step"][index].item() * step_dt
            ),
            "landing_time_s": (
                None
                if metrics["landing_step"][index].item() < 0
                else metrics["landing_step"][index].item() * step_dt
            ),
        }
        takeoff_step = metrics["takeoff_step"][index].item()
        landing_step = metrics["landing_step"][index].item()
        item["airborne_duration_s"] = (
            None
            if takeoff_step < 0 or landing_step < 0
            else (landing_step - takeoff_step) * step_dt
        )
        landing_both_step = metrics["landing_both_step"][index].item()
        item["both_feet_landing_time_s"] = (
            None if landing_both_step < 0 else landing_both_step * step_dt
        )
        item["max_no_contact_gap_s"] = (
            metrics["max_no_contact_gap_steps"][index].item() * step_dt
        )
        item["max_no_robot_contact_gap_s"] = (
            metrics["max_no_robot_contact_gap_steps"][index].item() * step_dt
        )
        for name in (
            "initial_z",
            "takeoff_vz",
            "takeoff_omega_y",
            "takeoff_angmom_y",
            "max_z",
            "min_z",
            "max_vz",
            "min_vz",
            "max_abs_omega_y",
            "max_abs_angmom",
            "max_actuator_force_nm",
            "max_joint_limit_violation",
            "rotation_integral",
            "absolute_rotation_integral",
        ):
            item[name] = _as_float(metrics[name], index)
        reports.append(item)
    return reports


def run_probe(
    *,
    repeats: int,
    duration_s: float,
    seed: int,
    device: str,
    profiles: tuple[ExtensionProfile, ...] = PROFILES,
) -> dict[str, object]:
    if repeats <= 0:
        raise ValueError("repeats must be positive")
    if duration_s <= 0.0:
        raise ValueError("duration_s must be positive")
    if not profiles:
        raise ValueError("at least one extension profile is required")

    num_envs = len(profiles) * repeats
    cfg = _build_probe_cfg(num_envs, duration_s, seed)
    env: ManagerBasedRlEnv | None = None
    try:
        env = ManagerBasedRlEnv(cfg=cfg, device=device)
        env.reset(seed=seed)
        robot = env.scene["robot"]
        home = robot.data.default_joint_pos[0].detach().clone()
        crouch_poses = tuple(
            _pose_for_fraction(home, profile.crouch_fraction) for profile in profiles
        )
        profile_ids = torch.arange(len(profiles), device=device).repeat(repeats)
        _initialise_nominal_state(env, home)

        metrics = _new_metrics(num_envs, device)
        feet_sensor = env.scene.sensors["feet_ground_contact"]
        head_sensor = env.scene.sensors["head_ground_contact"]
        robot_sensor = env.scene.sensors["robot_ground_contact"]
        actuator_limits = torch.as_tensor(
            env.sim.mj_model.actuator_forcerange[:, 1],
            dtype=torch.float32,
            device=device,
        ).abs()
        if actuator_limits.numel() != robot.data.actuator_force.shape[1]:
            raise RuntimeError(
                "MuJoCo actuator force limits do not match robot actuator data: "
                f"{actuator_limits.numel()} != {robot.data.actuator_force.shape[1]}"
            )
        metrics["initial_supported"][:] = _all_contact(feet_sensor)
        step_dt = float(env.step_dt)
        max_steps = math.ceil(duration_s / step_dt)
        root_origin_z = env.scene.terrain.env_origins[:, 2]
        metrics["initial_z"] = (
            robot.data.root_link_pos_w[:, 2] - root_origin_z
        ).detach().clone()
        no_contact_run = torch.zeros(num_envs, dtype=torch.long, device=device)
        no_robot_contact_run = torch.zeros(num_envs, dtype=torch.long, device=device)
        candidate_vz = torch.zeros(num_envs, device=device)
        candidate_omega_y = torch.zeros(num_envs, device=device)
        candidate_angmom_y = torch.zeros(num_envs, device=device)
        for step in range(1, max_steps + 1):
            time_s = (step - 1) * step_dt
            targets = _targets_at_time(
                profiles, profile_ids, home, crouch_poses, time_s
            )
            # Keep every probe target inside the compiled mechanical limits.
            # This is a guard for future TUCK_OVERRIDES edits, not a substitute
            # for reporting the measured qpos-side excursion below.
            joint_limits = robot.data.joint_pos_limits
            targets = torch.maximum(targets, joint_limits[..., 0])
            targets = torch.minimum(targets, joint_limits[..., 1])
            # JointPositionActionCfg(use_default_offset=True, scale=1.0) turns
            # this raw delta into the absolute target used by the BAM controller.
            action = targets - robot.data.default_joint_pos
            env.step(action)

            root_pos = robot.data.root_link_pos_w
            root_vel = robot.data.root_link_lin_vel_w
            omega_b = robot.data.root_link_ang_vel_b
            angmom = _sensor_vector(env, "root_angmom")
            feet_contact = _any_contact(feet_sensor)
            feet_both_contact = _all_contact(feet_sensor)
            head_contact_now = _any_contact(head_sensor)
            robot_contact_now = _any_contact(robot_sensor)
            metrics["head_contact_seen"] |= head_contact_now
            metrics["robot_contact_seen"] |= robot_contact_now
            finite = _finite(root_pos, root_vel, omega_b, angmom, robot.data.joint_pos)
            metrics["nan_seen"] |= ~finite

            z = root_pos[:, 2] - root_origin_z
            vz = root_vel[:, 2]
            omega_y = omega_b[:, 1]
            metrics["max_z"] = torch.maximum(metrics["max_z"], z)
            metrics["min_z"] = torch.minimum(metrics["min_z"], z)
            metrics["max_vz"] = torch.maximum(metrics["max_vz"], vz)
            metrics["min_vz"] = torch.minimum(metrics["min_vz"], vz)
            metrics["max_abs_omega_y"] = torch.maximum(
                metrics["max_abs_omega_y"], omega_y.abs()
            )
            metrics["max_abs_angmom"] = torch.maximum(
                metrics["max_abs_angmom"], angmom.norm(dim=-1)
            )
            metrics["max_actuator_force_nm"] = torch.maximum(
                metrics["max_actuator_force_nm"],
                robot.data.actuator_force.abs().amax(dim=1),
            )
            force_ratio = robot.data.actuator_force.abs() / actuator_limits.clamp_min(
                1.0e-9
            ).unsqueeze(0)
            metrics["actuator_saturation_seen"] |= (force_ratio >= 0.999).any(dim=1)

            limits = robot.data.joint_pos_limits
            q = robot.data.joint_pos
            violation = torch.maximum(limits[..., 0] - q, q - limits[..., 1]).clamp_min(0.0)
            metrics["max_joint_limit_violation"] = torch.maximum(
                metrics["max_joint_limit_violation"], violation.amax(dim=1)
            )

            no_contact_run = torch.where(
                ~feet_contact,
                no_contact_run + 1,
                torch.zeros_like(no_contact_run),
            )
            no_robot_contact_run = torch.where(
                ~robot_contact_now,
                no_robot_contact_run + 1,
                torch.zeros_like(no_robot_contact_run),
            )
            metrics["max_no_contact_gap_steps"] = torch.maximum(
                metrics["max_no_contact_gap_steps"], no_contact_run
            )
            metrics["max_no_robot_contact_gap_steps"] = torch.maximum(
                metrics["max_no_robot_contact_gap_steps"], no_robot_contact_run
            )
            candidate_start = (
                metrics["initial_supported"]
                & ~metrics["takeoff_seen"]
                & (no_robot_contact_run == 1)
                & finite
            )
            candidate_vz = torch.where(candidate_start, vz, candidate_vz)
            candidate_omega_y = torch.where(candidate_start, omega_y, candidate_omega_y)
            candidate_angmom_y = torch.where(
                candidate_start, angmom[:, 1], candidate_angmom_y
            )

            takeoff = (
                metrics["initial_supported"]
                & ~metrics["takeoff_seen"]
                & ~feet_contact
                & ~robot_contact_now
                & (no_robot_contact_run >= MIN_AIRBORNE_STEPS)
                & (candidate_vz >= MIN_TAKEOFF_VZ)
                & finite
            )
            metrics["takeoff_seen"] |= takeoff
            metrics["takeoff_step"] = torch.where(
                takeoff,
                torch.full_like(
                    metrics["takeoff_step"], step - MIN_AIRBORNE_STEPS + 1
                ),
                metrics["takeoff_step"],
            )
            metrics["takeoff_vz"] = torch.where(
                takeoff, candidate_vz, metrics["takeoff_vz"]
            )
            metrics["takeoff_omega_y"] = torch.where(
                takeoff, candidate_omega_y, metrics["takeoff_omega_y"]
            )
            metrics["takeoff_angmom_y"] = torch.where(
                takeoff, candidate_angmom_y, metrics["takeoff_angmom_y"]
            )

            airborne = (
                metrics["takeoff_seen"]
                & ~metrics["landing_seen"]
                & ~robot_contact_now
            )
            metrics["rotation_integral"] += torch.where(airborne, omega_y, 0.0) * step_dt
            metrics["absolute_rotation_integral"] += torch.where(
                airborne, omega_y.abs(), 0.0
            ) * step_dt
            landing = metrics["takeoff_seen"] & ~metrics["landing_seen"] & feet_contact
            metrics["landing_seen"] |= landing
            metrics["landing_step"] = torch.where(
                landing,
                torch.full_like(metrics["landing_step"], step),
                metrics["landing_step"],
            )
            landing_both = (
                metrics["takeoff_seen"]
                & ~metrics["landing_both_seen"]
                & feet_both_contact
            )
            metrics["landing_both_seen"] |= landing_both
            metrics["landing_both_step"] = torch.where(
                landing_both,
                torch.full_like(metrics["landing_both_step"], step),
                metrics["landing_both_step"],
            )
            # A NaN is a hard diagnostic.  With auto_reset disabled, continuing
            # would only spread invalid state to the other measured quantities.
            if bool(metrics["nan_seen"].any().item()):
                break

        episodes = _episode_reports(metrics, profiles, profile_ids, step_dt)
        model = env.sim.mj_model
        actuator_cfg = cfg.scene.entities["robot"].articulation.actuators[0]
        takeoff_mask = metrics["takeoff_seen"]
        landing_mask = metrics["landing_seen"]
        summary = {
            "initial_support_rate": float(metrics["initial_supported"].float().mean().item()),
            "head_contact_rate": float(metrics["head_contact_seen"].float().mean().item()),
            "robot_contact_rate": float(metrics["robot_contact_seen"].float().mean().item()),
            "actuator_saturation_rate": float(
                metrics["actuator_saturation_seen"].float().mean().item()
            ),
            "takeoff_rate": float(takeoff_mask.float().mean().item()),
            "landing_rate": float(landing_mask.float().mean().item()),
            "nan_rate": float(metrics["nan_seen"].float().mean().item()),
            "max_no_contact_gap_s": float(
                metrics["max_no_contact_gap_steps"].max().detach().cpu().item()
                * step_dt
            ),
            "max_no_robot_contact_gap_s": float(
                metrics["max_no_robot_contact_gap_steps"].max().detach().cpu().item()
                * step_dt
            ),
            "max_apex_m": float(metrics["max_z"].max().detach().cpu().item()),
            "max_height_gain_m": float(
                (metrics["max_z"] - metrics["initial_z"]).max().detach().cpu().item()
            ),
            "max_upward_speed_m_s": float(metrics["max_vz"].max().detach().cpu().item()),
            "max_abs_pitch_rate_rad_s": float(
                metrics["max_abs_omega_y"].max().detach().cpu().item()
            ),
            "max_abs_angular_momentum": float(
                metrics["max_abs_angmom"].max().detach().cpu().item()
            ),
            "max_actuator_force_nm": float(
                metrics["max_actuator_force_nm"].max().detach().cpu().item()
            ),
        }
        return {
            "schema_version": 1,
            "probe": "open_loop_crouch_extension",
            "seed": seed,
            "device": device,
            "num_envs": num_envs,
            "repeats": repeats,
            "duration_s": duration_s,
            "step_dt_s": step_dt,
            "model": {
                "mj_model_mass_kg": float(mujoco.mj_getTotalmass(model)),
                "nbody": int(model.nbody),
                "njnt": int(model.njnt),
                "nu": int(model.nu),
                "bam_motor": actuator_cfg.motor_name,
                "bam_model": actuator_cfg.model,
                "bam_kp_fw": actuator_cfg.kp_fw,
                "bam_vin_range_v": list(actuator_cfg.vin_range),
                "bam_vin_min_v": actuator_cfg.vin_min,
                "bam_delay_lag": [actuator_cfg.delay_min_lag, actuator_cfg.delay_max_lag],
                "actuator_force_limit_nm": float(actuator_limits.max().item()),
            },
            "profiles": [
                {
                    "name": profile.name,
                    "crouch_fraction": profile.crouch_fraction,
                    "crouch_time_s": profile.crouch_time_s,
                    "hold_time_s": profile.hold_time_s,
                    "extension_time_s": profile.extension_time_s,
                }
                for profile in profiles
            ],
            "summary": summary,
            "episodes": episodes,
        }
    finally:
        if env is not None:
            env.close()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--duration-s", type=float, default=2.5)
    parser.add_argument("--seed", type=int, default=20260831)
    parser.add_argument(
        "--device",
        default="auto",
        help="Torch device (default: cuda:0 when available, otherwise cpu)",
    )
    parser.add_argument("--output", type=Path, default=OUTPUT_DEFAULT)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    device = args.device
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    report = run_probe(
        repeats=args.repeats,
        duration_s=args.duration_s,
        seed=args.seed,
        device=device,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["summary"], indent=2))
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
