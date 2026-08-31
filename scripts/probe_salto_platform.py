#!/usr/bin/env python3
"""Headless T1.2 reset/settle probe for the Microduck salto platform.

The probe holds the standing and crouched joint targets for three seconds at
each generated platform height.  It is a geometry/reset check, not a policy
evaluation: the open-loop hold deliberately tells us whether a target pose is
itself a stable equilibrium before T2 adds an airborne controller.

Example::

    uv run python scripts/probe_salto_platform.py --device cuda:0
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
from pathlib import Path

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab_microduck.tasks.microduck_salto_env_cfg import (
    PLATFORM_HEIGHT_MAX_M,
    PLATFORM_HEIGHT_RANGE_M,
    PLATFORM_NUM_LEVELS,
    PLATFORM_TILE_SIZE_M,
    SALTO_CROUCH_ROOT_Z_M,
    SALTO_CROUCH_TUCK_FRACTION,
    SALTO_START_ROOT_Z_M,
    SALTO_START_TUCK_FRACTION,
    make_microduck_salto_env_cfg,
)

try:
    from scripts.probe_salto_feasibility import (
        _all_contact,
        _any_contact,
        _finite,
        _pose_for_fraction,
    )
except ModuleNotFoundError as exc:
    if exc.name != "scripts":
        raise
    from probe_salto_feasibility import (
        _all_contact,
        _any_contact,
        _finite,
        _pose_for_fraction,
    )


OUTPUT_DEFAULT = Path("artifacts/salto_platform_settle.json")
DEFAULT_HEIGHTS_M = (0.0, 0.2, 0.4, 0.6, 0.8)
DEFAULT_DURATION_S = 3.0
INITIAL_JOINT_NOISE_STD = 0.005
MAX_TILT_DEG = 30.0
MAX_FOOT_DRIFT_M = 0.05


def _set_initial_poses(
    env: ManagerBasedRlEnv,
    poses: torch.Tensor,
    seed: int,
) -> None:
    """Place standing/crouch targets on the generated platform with noise."""

    robot = env.scene["robot"]
    qpos = env.sim.data.qpos
    qvel = env.sim.data.qvel
    root_q = robot.indexing.free_joint_q_adr
    root_v = robot.indexing.free_joint_v_adr
    joint_q = robot.indexing.joint_q_adr
    joint_v = robot.indexing.joint_v_adr
    origin_z = env.scene.terrain.env_origins[:, 2]

    # The crouch has a shorter leg chain than HOME; use the measured root
    # height that puts both soles on the platform instead of testing a floating
    # crouch and mistaking it for a terrain failure.
    root_z = torch.tensor(
        (SALTO_START_ROOT_Z_M, SALTO_CROUCH_ROOT_Z_M),
        device=env.device,
        dtype=poses.dtype,
    )
    qpos[:, root_q[2]] = origin_z + root_z
    qpos[:, root_q[3]] = 1.0
    qpos[:, root_q[4:7]] = 0.0
    qvel[:, root_v] = 0.0
    generator = torch.Generator(device=env.device)
    generator.manual_seed(seed)
    noise = torch.randn(
        poses.shape,
        generator=generator,
        device=env.device,
        dtype=poses.dtype,
    ) * INITIAL_JOINT_NOISE_STD
    limits = robot.data.joint_pos_limits
    qpos[:, joint_q] = torch.maximum(
        torch.minimum(poses + noise, limits[..., 1]), limits[..., 0]
    )
    qvel[:, joint_v] = 0.0

    env.scene.write_data_to_sim()
    env.sim.forward()
    env.sim.sense()
    env.scene.update(dt=0.0)
    env.observation_manager.compute(update_history=True)


def _run_height(
    height_m: float,
    duration_s: float,
    seed: int,
    device: str,
) -> list[dict[str, object]]:
    cfg = make_microduck_salto_env_cfg(play=True)
    generator_cfg = cfg.scene.terrain.terrain_generator
    generator_cfg.num_rows = 1
    generator_cfg.difficulty_range = (
        height_m / PLATFORM_HEIGHT_MAX_M,
        height_m / PLATFORM_HEIGHT_MAX_M,
    )
    cfg.scene.terrain.max_init_terrain_level = None
    cfg.scene.num_envs = 2
    cfg.episode_length_s = duration_s + 1.0
    cfg.auto_reset = False

    # mjlab prints a full manager table per construction; keep the JSON probe
    # readable while retaining all measurements in the report.
    with contextlib.redirect_stdout(io.StringIO()):
        env = ManagerBasedRlEnv(cfg=cfg, device=device)
        env.reset(seed=seed)
    try:
        robot = env.scene["robot"]
        home = robot.data.default_joint_pos[0].detach().clone()
        poses = torch.stack(
            (
                _pose_for_fraction(home, SALTO_START_TUCK_FRACTION),
                _pose_for_fraction(home, SALTO_CROUCH_TUCK_FRACTION),
            )
        )
        _set_initial_poses(env, poses, seed)

        feet_sensor = env.scene.sensors["feet_ground_contact"]
        head_sensor = env.scene.sensors["head_ground_contact"]
        root_origin_z = env.scene.terrain.env_origins[:, 2]
        foot_site_ids = [
            robot.site_names.index("left_foot"),
            robot.site_names.index("right_foot"),
        ]
        initial_root = robot.data.root_link_pos_w.detach().clone()
        initial_feet = robot.data.site_pos_w[:, foot_site_ids, :].detach().clone()
        initial_feet_contact = _all_contact(feet_sensor)
        num_poses = poses.shape[0]
        max_tilt = torch.zeros(num_poses, device=device)
        max_root_drift = torch.zeros(num_poses, device=device)
        max_foot_drift = torch.zeros(num_poses, device=device)
        min_root_height = torch.full((num_poses,), float("inf"), device=device)
        max_joint_limit_violation = torch.zeros(num_poses, device=device)
        nan_seen = torch.zeros(num_poses, dtype=torch.bool, device=device)
        head_contact_seen = torch.zeros(num_poses, dtype=torch.bool, device=device)
        step_count = math.ceil(duration_s / float(env.step_dt))
        action = poses - robot.data.default_joint_pos

        for _ in range(step_count):
            env.step(action)
            quat = robot.data.root_link_quat_w
            upright = 1.0 - 2.0 * (quat[:, 1].square() + quat[:, 2].square())
            tilt = torch.acos(upright.clamp(-1.0, 1.0))
            max_tilt = torch.maximum(max_tilt, tilt)
            root = robot.data.root_link_pos_w
            root_drift = (root[:, :2] - initial_root[:, :2]).norm(dim=-1)
            max_root_drift = torch.maximum(max_root_drift, root_drift)
            feet = robot.data.site_pos_w[:, foot_site_ids, :]
            foot_drift = (feet[:, :, :2] - initial_feet[:, :, :2]).norm(dim=-1).amax(dim=-1)
            max_foot_drift = torch.maximum(max_foot_drift, foot_drift)
            min_root_height = torch.minimum(
                min_root_height, root[:, 2] - root_origin_z
            )
            limits = robot.data.joint_pos_limits
            q = robot.data.joint_pos
            violation = torch.maximum(limits[..., 0] - q, q - limits[..., 1]).clamp_min(0.0)
            max_joint_limit_violation = torch.maximum(
                max_joint_limit_violation, violation.amax(dim=1)
            )
            finite = _finite(
                root,
                robot.data.root_link_quat_w,
                robot.data.root_link_lin_vel_w,
                robot.data.root_link_ang_vel_b,
                robot.data.joint_pos,
            )
            nan_seen |= ~finite
            head_contact_seen |= _any_contact(head_sensor)

        stable = (
            initial_feet_contact
            & ~nan_seen
            & (max_tilt <= math.radians(MAX_TILT_DEG))
            & (max_foot_drift <= MAX_FOOT_DRIFT_M)
            & (min_root_height >= -0.01)
            & (max_joint_limit_violation <= 1.0e-6)
        )
        pose_names = ("standing_launch_60", "crouch_70")
        origins = env.scene.terrain.env_origins[:, 2].detach().cpu().tolist()
        reports = []
        for index, pose_name in enumerate(pose_names):
            reports.append(
                {
                    "height_m": height_m,
                    "terrain_origin_z_m": origins[index],
                    "pose": pose_name,
                    "initial_root_z_relative_m": float(
                        initial_root[index, 2].detach().cpu().item() - origins[index]
                    ),
                    "initial_feet_contact": bool(initial_feet_contact[index].item()),
                    "head_contact_seen": bool(head_contact_seen[index].item()),
                    "nan_seen": bool(nan_seen[index].item()),
                    "max_tilt_deg": float(
                        math.degrees(max_tilt[index].detach().cpu().item())
                    ),
                    "max_root_drift_m": float(max_root_drift[index].detach().cpu().item()),
                    "max_foot_drift_m": float(max_foot_drift[index].detach().cpu().item()),
                    "min_root_height_relative_m": float(
                        min_root_height[index].detach().cpu().item()
                    ),
                    "max_joint_limit_violation": float(
                        max_joint_limit_violation[index].detach().cpu().item()
                    ),
                    "stable_open_loop": bool(stable[index].item()),
                }
            )
        return reports
    finally:
        env.close()


def run_settle_probe(
    *,
    heights_m: tuple[float, ...],
    duration_s: float,
    seed: int,
    device: str,
) -> dict[str, object]:
    if not heights_m:
        raise ValueError("at least one platform height is required")
    lo, hi = PLATFORM_HEIGHT_RANGE_M
    if any(height < lo or height > hi for height in heights_m):
        raise ValueError(f"heights must be in [{lo}, {hi}] m")
    if duration_s <= 0.0:
        raise ValueError("duration_s must be positive")

    cases = [
        report
        for offset, height in enumerate(heights_m)
        for report in _run_height(height, duration_s, seed + offset, device)
    ]
    summary = {
        "num_cases": len(cases),
        "num_heights": len(heights_m),
        "duration_s": duration_s,
        "initial_feet_contact_rate": sum(
            bool(case["initial_feet_contact"]) for case in cases
        )
        / len(cases),
        "stable_open_loop_rate": sum(
            bool(case["stable_open_loop"]) for case in cases
        )
        / len(cases),
        "nan_rate": sum(bool(case["nan_seen"]) for case in cases) / len(cases),
        "max_tilt_deg": max(float(case["max_tilt_deg"]) for case in cases),
        "max_foot_drift_m": max(float(case["max_foot_drift_m"]) for case in cases),
    }
    return {
        "schema_version": 1,
        "probe": "salto_platform_reset_settle",
        "seed": seed,
        "device": device,
        "platform_levels": PLATFORM_NUM_LEVELS,
        "tile_size_m": PLATFORM_TILE_SIZE_M,
        "heights_m": list(heights_m),
        "initial_joint_noise_std_rad": INITIAL_JOINT_NOISE_STD,
        "stability_thresholds": {
            "max_tilt_deg": MAX_TILT_DEG,
            "max_foot_drift_m": MAX_FOOT_DRIFT_M,
        },
        "summary": summary,
        "cases": cases,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heights", nargs="+", type=float, default=DEFAULT_HEIGHTS_M)
    parser.add_argument("--duration-s", type=float, default=DEFAULT_DURATION_S)
    parser.add_argument("--seed", type=int, default=20260831)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path, default=OUTPUT_DEFAULT)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    device = args.device
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    report = run_settle_probe(
        heights_m=tuple(args.heights),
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
