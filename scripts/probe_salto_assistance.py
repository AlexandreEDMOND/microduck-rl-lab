#!/usr/bin/env python3
"""Measure the smallest useful assistance for a Microduck front salto.

This is the T0.3 follow-up to ``probe_salto_feasibility.py``.  It does not
train a policy or create a platform mesh yet.  Instead, it represents a flat
landing plane and an equivalent platform height by placing the robot's root
above that plane, then gives it a controlled initial vertical and sagittal
angular velocity.  The robot is held in the measured tucked pose while flying.

The sweep answers a deliberately narrow question before T1: which measured
combination of clear-drop height, initial ``v_z`` and initial ``omega_y`` can
complete one full rotation and touch down feet-first without a large impact?
All cases use the all-collisions model, BAM actuators and the same contact
sensors as the roulade task.  The reported ``height_m`` is the root-height
offset above the nominal landing plane (the future platform height must be
converted to this quantity once T1's geometry exists).

Examples::

    uv run python scripts/probe_salto_assistance.py --device cuda:0
    uv run python scripts/probe_salto_assistance.py --device cuda:0 --repeats 2
    uv run python scripts/probe_salto_assistance.py --device cuda:0 --refined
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
try:
    from scripts.probe_salto_feasibility import (
        _all_contact,
        _any_contact,
        _build_probe_cfg,
        _finite,
        _pose_for_fraction,
        _sensor_vector,
    )
except ModuleNotFoundError as exc:
    # ``python scripts/foo.py`` puts ``scripts/`` (not the repository root) on
    # sys.path, while importing the module from tests uses the package path.
    if exc.name != "scripts":
        raise
    from probe_salto_feasibility import (
        _all_contact,
        _any_contact,
        _build_probe_cfg,
        _finite,
        _pose_for_fraction,
        _sensor_vector,
    )


OUTPUT_DEFAULT = Path("artifacts/salto_assistance.json")
NOMINAL_ROOT_Z_M = 0.115
TARGET_ROTATION_RAD = 2.0 * math.pi
DEFAULT_IMPACT_VZ_LIMIT_M_S = 2.0
MIN_HEIGHT_M = 0.0


@dataclass(frozen=True)
class AssistanceCase:
    """One initial-condition point in the T0.3 assistance grid."""

    height_m: float
    initial_vz_m_s: float
    initial_omega_y_rad_s: float

    @property
    def free_fall_time_s(self) -> float:
        """Analytic time to the landing plane, ignoring robot dynamics."""

        gravity = 9.81
        discriminant = self.initial_vz_m_s**2 + 2.0 * gravity * self.height_m
        return (self.initial_vz_m_s + math.sqrt(max(discriminant, 0.0))) / gravity


HEIGHTS_M = tuple(round(0.10 * index, 2) for index in range(11))
INITIAL_VZ_M_S = (-0.50, -0.25, 0.0, 0.25, 0.50)
INITIAL_OMEGA_Y_RAD_S = (0.0, 8.0, 12.0, 16.0, 20.0, 24.0, 28.0, 32.0, 36.0)
REFINED_HEIGHTS_M = tuple(round(0.025 * index, 3) for index in range(12, 39))
REFINED_OMEGA_Y_RAD_S = tuple(float(value) for value in range(16, 37, 2))


def _make_grid(
    heights_m: tuple[float, ...] = HEIGHTS_M,
    initial_vz_m_s: tuple[float, ...] = INITIAL_VZ_M_S,
    initial_omega_y_rad_s: tuple[float, ...] = INITIAL_OMEGA_Y_RAD_S,
) -> tuple[AssistanceCase, ...]:
    cases = tuple(
        AssistanceCase(height, vz, omega)
        for height in heights_m
        for vz in initial_vz_m_s
        for omega in initial_omega_y_rad_s
    )
    if not cases:
        raise ValueError("the assistance grid must not be empty")
    if any(case.height_m < MIN_HEIGHT_M for case in cases):
        raise ValueError("height values must be non-negative")
    return cases


def _make_refined_grid() -> tuple[AssistanceCase, ...]:
    """Refine the coarse boundary around the first feasible cases."""

    return _make_grid(REFINED_HEIGHTS_M, INITIAL_VZ_M_S, REFINED_OMEGA_Y_RAD_S)


def _new_metrics(num_envs: int, device: str) -> dict[str, torch.Tensor]:
    nan = torch.full((num_envs,), float("nan"), device=device)
    return {
        "initial_clear": torch.zeros(num_envs, dtype=torch.bool, device=device),
        "initial_feet_contact": torch.zeros(
            num_envs, dtype=torch.bool, device=device
        ),
        "nan_seen": torch.zeros(num_envs, dtype=torch.bool, device=device),
        "actuator_saturated": torch.zeros(
            num_envs, dtype=torch.bool, device=device
        ),
        "first_contact_step": torch.full(
            (num_envs,), -1, dtype=torch.long, device=device
        ),
        "first_feet_step": torch.full(
            (num_envs,), -1, dtype=torch.long, device=device
        ),
        "first_head_step": torch.full(
            (num_envs,), -1, dtype=torch.long, device=device
        ),
        "landed": torch.zeros(num_envs, dtype=torch.bool, device=device),
        "feet_first": torch.zeros(num_envs, dtype=torch.bool, device=device),
        "rotation_reached": torch.zeros(
            num_envs, dtype=torch.bool, device=device
        ),
        "rotation_integral": torch.zeros(num_envs, device=device),
        "absolute_rotation_integral": torch.zeros(num_envs, device=device),
        "rotation_at_first_contact": nan.clone(),
        "impact_vz": nan.clone(),
        "initial_z": nan.clone(),
        "max_z": torch.full((num_envs,), -float("inf"), device=device),
        "min_z": torch.full((num_envs,), float("inf"), device=device),
        "max_abs_omega_y": torch.zeros(num_envs, device=device),
        "max_abs_angmom": torch.zeros(num_envs, device=device),
        "max_abs_az": torch.zeros(num_envs, device=device),
        "max_actuator_force_nm": torch.zeros(num_envs, device=device),
        "max_joint_limit_violation": torch.zeros(num_envs, device=device),
    }


def _as_float(value: torch.Tensor, index: int) -> float | None:
    result = float(value[index].detach().cpu().item())
    return result if math.isfinite(result) else None


def _initialise_assisted_state(
    env: ManagerBasedRlEnv,
    tuck: torch.Tensor,
    cases: tuple[AssistanceCase, ...],
) -> None:
    """Place every case in a clear-drop state with the requested velocities."""

    robot = env.scene["robot"]
    qpos = env.sim.data.qpos
    qvel = env.sim.data.qvel
    root_q = robot.indexing.free_joint_q_adr
    root_v = robot.indexing.free_joint_v_adr
    joint_q = robot.indexing.joint_q_adr
    joint_v = robot.indexing.joint_v_adr

    heights = torch.tensor(
        [case.height_m for case in cases], dtype=torch.float32, device=env.device
    )
    vertical = torch.tensor(
        [case.initial_vz_m_s for case in cases],
        dtype=torch.float32,
        device=env.device,
    )
    angular = torch.tensor(
        [case.initial_omega_y_rad_s for case in cases],
        dtype=torch.float32,
        device=env.device,
    )
    root_origin_z = env.scene.terrain.env_origins[:, 2]

    qpos[:, root_q[2]] = root_origin_z + NOMINAL_ROOT_Z_M + heights
    qpos[:, root_q[3]] = 1.0
    qpos[:, root_q[4:7]] = 0.0
    qvel[:, root_v] = 0.0
    qvel[:, root_v[2]] = vertical
    # The roulade convention is forward rotation about body +y.
    qvel[:, root_v[4]] = angular
    qpos[:, joint_q] = tuck.unsqueeze(0)
    qvel[:, joint_v] = 0.0

    env.scene.write_data_to_sim()
    env.sim.forward()
    env.sim.sense()
    env.scene.update(dt=0.0)
    env.observation_manager.compute(update_history=True)


def _case_report(
    metrics: dict[str, torch.Tensor],
    cases: tuple[AssistanceCase, ...],
    index: int,
    step_dt: float,
    impact_vz_limit_m_s: float,
) -> dict[str, object]:
    case = cases[index]
    first_contact = int(metrics["first_contact_step"][index].item())
    first_feet = int(metrics["first_feet_step"][index].item())
    first_head = int(metrics["first_head_step"][index].item())
    feet_first = bool(metrics["feet_first"][index].item())
    rotation_reached = bool(metrics["rotation_reached"][index].item())
    impact_vz = _as_float(metrics["impact_vz"], index)
    safe_impact = impact_vz is not None and impact_vz <= impact_vz_limit_m_s
    no_limit_violation = metrics["max_joint_limit_violation"][index].item() <= 1.0e-6
    item: dict[str, object] = {
        "height_m": case.height_m,
        "initial_vz_m_s": case.initial_vz_m_s,
        "initial_omega_y_rad_s": case.initial_omega_y_rad_s,
        "analytic_free_fall_time_s": case.free_fall_time_s,
        "analytic_rotation_rad": case.initial_omega_y_rad_s
        * case.free_fall_time_s,
        "initial_clear": bool(metrics["initial_clear"][index].item()),
        "initial_feet_contact": bool(metrics["initial_feet_contact"][index].item()),
        "nan_seen": bool(metrics["nan_seen"][index].item()),
        "actuator_saturated": bool(metrics["actuator_saturated"][index].item()),
        "first_contact_time_s": (
            None if first_contact < 0 else first_contact * step_dt
        ),
        "first_feet_contact_time_s": (
            None if first_feet < 0 else first_feet * step_dt
        ),
        "first_head_contact_time_s": (
            None if first_head < 0 else first_head * step_dt
        ),
        "landed": bool(metrics["landed"][index].item()),
        "feet_first": feet_first,
        "rotation_reached": rotation_reached,
        "rotation_and_feet_first": rotation_reached and feet_first,
        "impact_vz_safe": safe_impact,
        "safe_assisted": (
            rotation_reached
            and feet_first
            and safe_impact
            and not bool(metrics["nan_seen"][index].item())
            and not bool(metrics["actuator_saturated"][index].item())
            and no_limit_violation
        ),
        "impact_vz_limit_m_s": impact_vz_limit_m_s,
    }
    for name in (
        "rotation_integral",
        "absolute_rotation_integral",
        "rotation_at_first_contact",
        "impact_vz",
        "initial_z",
        "max_z",
        "min_z",
        "max_abs_omega_y",
        "max_abs_angmom",
        "max_abs_az",
        "max_actuator_force_nm",
        "max_joint_limit_violation",
    ):
        item[name] = _as_float(metrics[name], index)
    return item


def _pareto_frontier(cases: list[dict[str, object]]) -> list[dict[str, object]]:
    """Return non-dominated safe cases, minimizing all three assistance axes."""

    feasible = [case for case in cases if bool(case["safe_assisted"])]
    frontier: list[dict[str, object]] = []
    seen: set[tuple[float, float, float]] = set()
    for candidate in feasible:
        candidate_key = (
            float(candidate["height_m"]),
            float(candidate["initial_vz_m_s"]),
            float(candidate["initial_omega_y_rad_s"]),
        )
        if candidate_key in seen:
            continue
        seen.add(candidate_key)
        c = (
            float(candidate["height_m"]),
            abs(float(candidate["initial_vz_m_s"])),
            float(candidate["initial_omega_y_rad_s"]),
        )
        dominated = False
        for other in feasible:
            if other is candidate:
                continue
            o = (
                float(other["height_m"]),
                abs(float(other["initial_vz_m_s"])),
                float(other["initial_omega_y_rad_s"]),
            )
            if all(a <= b for a, b in zip(o, c)) and any(a < b for a, b in zip(o, c)):
                dominated = True
                break
        if not dominated:
            frontier.append(candidate)
    return sorted(
        frontier,
        key=lambda case: (
            float(case["height_m"]),
            abs(float(case["initial_vz_m_s"])),
            float(case["initial_omega_y_rad_s"]),
        ),
    )


def run_assistance_probe(
    *,
    repeats: int,
    duration_s: float,
    seed: int,
    device: str,
    impact_vz_limit_m_s: float = DEFAULT_IMPACT_VZ_LIMIT_M_S,
    cases: tuple[AssistanceCase, ...] | None = None,
) -> dict[str, object]:
    if repeats <= 0:
        raise ValueError("repeats must be positive")
    if duration_s <= 0.0:
        raise ValueError("duration_s must be positive")
    if impact_vz_limit_m_s <= 0.0:
        raise ValueError("impact_vz_limit_m_s must be positive")
    base_cases = _make_grid() if cases is None else cases
    if not base_cases:
        raise ValueError("at least one assistance case is required")
    all_cases = base_cases * repeats

    cfg = _build_probe_cfg(len(all_cases), duration_s, seed)
    env: ManagerBasedRlEnv | None = None
    try:
        env = ManagerBasedRlEnv(cfg=cfg, device=device)
        env.reset(seed=seed)
        robot = env.scene["robot"]
        home = robot.data.default_joint_pos[0].detach().clone()
        tuck = _pose_for_fraction(home, 1.0)
        _initialise_assisted_state(env, tuck, all_cases)

        metrics = _new_metrics(len(all_cases), device)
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

        robot_contact_initial = _any_contact(robot_sensor)
        metrics["initial_clear"] = ~robot_contact_initial
        metrics["initial_feet_contact"] = _any_contact(feet_sensor)
        step_dt = float(env.step_dt)
        max_steps = math.ceil(duration_s / step_dt)
        root_origin_z = env.scene.terrain.env_origins[:, 2]
        metrics["initial_z"] = (
            robot.data.root_link_pos_w[:, 2] - root_origin_z
        ).detach().clone()
        previous_vz = robot.data.root_link_lin_vel_w[:, 2].detach().clone()
        action = tuck.unsqueeze(0) - robot.data.default_joint_pos

        for step in range(1, max_steps + 1):
            env.step(action)
            root_pos = robot.data.root_link_pos_w
            root_vel = robot.data.root_link_lin_vel_w
            omega_y = robot.data.root_link_ang_vel_b[:, 1]
            angmom = _sensor_vector(env, "root_angmom")
            feet_contact = _any_contact(feet_sensor)
            head_contact = _any_contact(head_sensor)
            robot_contact = _any_contact(robot_sensor)
            finite = _finite(
                root_pos,
                root_vel,
                robot.data.root_link_ang_vel_b,
                angmom,
                robot.data.joint_pos,
            )
            metrics["nan_seen"] |= ~finite

            z = root_pos[:, 2] - root_origin_z
            vz = root_vel[:, 2]
            az = (vz - previous_vz) / step_dt
            previous_vz = vz.detach().clone()
            metrics["max_z"] = torch.maximum(metrics["max_z"], z)
            metrics["min_z"] = torch.minimum(metrics["min_z"], z)
            metrics["max_abs_omega_y"] = torch.maximum(
                metrics["max_abs_omega_y"], omega_y.abs()
            )
            metrics["max_abs_angmom"] = torch.maximum(
                metrics["max_abs_angmom"], angmom.norm(dim=-1)
            )
            metrics["max_abs_az"] = torch.maximum(metrics["max_abs_az"], az.abs())
            metrics["max_actuator_force_nm"] = torch.maximum(
                metrics["max_actuator_force_nm"],
                robot.data.actuator_force.abs().amax(dim=1),
            )
            actuator_ratio = robot.data.actuator_force.abs() / actuator_limits.clamp_min(
                1.0e-9
            ).unsqueeze(0)
            metrics["actuator_saturated"] |= (actuator_ratio >= 0.999).any(dim=1)
            limits = robot.data.joint_pos_limits
            q = robot.data.joint_pos
            violation = torch.maximum(
                limits[..., 0] - q, q - limits[..., 1]
            ).clamp_min(0.0)
            metrics["max_joint_limit_violation"] = torch.maximum(
                metrics["max_joint_limit_violation"], violation.amax(dim=1)
            )

            was_airborne = metrics["initial_clear"] & ~metrics["landed"]
            metrics["rotation_integral"] += torch.where(
                was_airborne, omega_y, 0.0
            ) * step_dt
            metrics["absolute_rotation_integral"] += torch.where(
                was_airborne, omega_y.abs(), 0.0
            ) * step_dt
            metrics["rotation_reached"] |= (
                was_airborne
                & (metrics["rotation_integral"] >= TARGET_ROTATION_RAD)
            )

            first_contact = metrics["first_contact_step"] < 0
            first_feet = metrics["first_feet_step"] < 0
            first_head = metrics["first_head_step"] < 0
            metrics["first_contact_step"] = torch.where(
                first_contact & robot_contact,
                torch.full_like(metrics["first_contact_step"], step),
                metrics["first_contact_step"],
            )
            metrics["first_feet_step"] = torch.where(
                first_feet & feet_contact,
                torch.full_like(metrics["first_feet_step"], step),
                metrics["first_feet_step"],
            )
            metrics["first_head_step"] = torch.where(
                first_head & head_contact,
                torch.full_like(metrics["first_head_step"], step),
                metrics["first_head_step"],
            )
            new_landing = was_airborne & robot_contact
            metrics["rotation_at_first_contact"] = torch.where(
                new_landing,
                metrics["rotation_integral"],
                metrics["rotation_at_first_contact"],
            )
            metrics["impact_vz"] = torch.where(
                new_landing & feet_contact,
                vz.abs(),
                metrics["impact_vz"],
            )
            metrics["landed"] |= new_landing

            contact_step = metrics["first_contact_step"]
            feet_step = metrics["first_feet_step"]
            head_step = metrics["first_head_step"]
            feet_first = (
                new_landing
                & feet_contact
                & (contact_step == feet_step)
                & ((head_step < 0) | (head_step > feet_step))
            )
            metrics["feet_first"] |= feet_first
            if bool(metrics["nan_seen"].all().item()):
                break

        reports = [
            _case_report(
                metrics,
                base_cases,
                index % len(base_cases),
                step_dt,
                impact_vz_limit_m_s,
            )
            for index in range(len(all_cases))
        ]
        for index, report in enumerate(reports):
            report["repeat"] = index // len(base_cases)

        safe = [bool(report["safe_assisted"]) for report in reports]
        rotation_and_feet = [
            bool(report["rotation_and_feet_first"]) for report in reports
        ]
        summary = {
            "num_cases": len(reports),
            "initial_clear_rate": sum(
                bool(report["initial_clear"]) for report in reports
            )
            / len(reports),
            "rotation_and_feet_first_rate": sum(rotation_and_feet) / len(reports),
            "safe_assisted_rate": sum(safe) / len(reports),
            "robot_contact_rate": sum(bool(report["landed"]) for report in reports)
            / len(reports),
            "feet_contact_rate": sum(
                report["first_feet_contact_time_s"] is not None for report in reports
            )
            / len(reports),
            "feet_first_rate": sum(
                bool(report["feet_first"]) for report in reports
            )
            / len(reports),
            "nan_rate": sum(bool(report["nan_seen"]) for report in reports)
            / len(reports),
            "actuator_saturation_rate": sum(
                bool(report["actuator_saturated"]) for report in reports
            )
            / len(reports),
            "max_rotation_rad": max(
                float(report["absolute_rotation_integral"]) for report in reports
            ),
            "max_impact_vz_m_s": max(
                float(report["impact_vz"] or 0.0) for report in reports
            ),
            "max_abs_az_m_s2": max(
                float(report["max_abs_az"] or 0.0) for report in reports
            ),
            "max_actuator_force_nm": max(
                float(report["max_actuator_force_nm"] or 0.0)
                for report in reports
            ),
        }
        frontier = _pareto_frontier(reports)
        recommended = frontier[0] if frontier else None
        low_impulse = (
            min(
                frontier,
                key=lambda case: (
                    abs(float(case["initial_vz_m_s"])),
                    float(case["height_m"]),
                    float(case["initial_omega_y_rad_s"]),
                ),
            )
            if frontier
            else None
        )
        model = env.sim.mj_model
        actuator_cfg = cfg.scene.entities["robot"].articulation.actuators[0]
        return {
            "schema_version": 1,
            "probe": "assisted_initial_condition_sweep",
            "seed": seed,
            "device": device,
            "repeats": repeats,
            "duration_s": duration_s,
            "step_dt_s": step_dt,
            "landing_plane": "flat terrain z=0; no platform mesh in T0.3",
            "initial_pose": "full measured TUCK_OVERRIDES pose held open-loop",
            "target_rotation_rad": TARGET_ROTATION_RAD,
            "impact_vz_limit_m_s": impact_vz_limit_m_s,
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
                "bam_delay_lag": [
                    actuator_cfg.delay_min_lag,
                    actuator_cfg.delay_max_lag,
                ],
                "actuator_force_limit_nm": float(actuator_limits.max().item()),
            },
            "grid": {
                "height_m": sorted({case.height_m for case in base_cases}),
                "initial_vz_m_s": sorted(
                    {case.initial_vz_m_s for case in base_cases}
                ),
                "initial_omega_y_rad_s": sorted(
                    {case.initial_omega_y_rad_s for case in base_cases}
                ),
            },
            "summary": summary,
            "recommended_minimum": recommended,
            "recommended_low_impulse": low_impulse,
            "pareto_frontier": frontier,
            "cases": reports,
        }
    finally:
        if env is not None:
            env.close()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--duration-s", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=20260831)
    parser.add_argument(
        "--refined",
        action="store_true",
        help="use the 2.5 cm / 2 rad/s boundary grid instead of the coarse grid",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Torch device (default: cuda:0 when available, otherwise cpu)",
    )
    parser.add_argument(
        "--impact-vz-limit",
        type=float,
        default=DEFAULT_IMPACT_VZ_LIMIT_M_S,
        help="diagnostic safe-impact threshold in m/s (default: 2.0)",
    )
    parser.add_argument("--output", type=Path, default=OUTPUT_DEFAULT)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    device = args.device
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    report = run_assistance_probe(
        repeats=args.repeats,
        duration_s=args.duration_s,
        seed=args.seed,
        device=device,
        impact_vz_limit_m_s=args.impact_vz_limit,
        cases=_make_refined_grid() if args.refined else None,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["summary"], indent=2))
    print("recommended_minimum:")
    print(json.dumps(report["recommended_minimum"], indent=2))
    print("recommended_low_impulse:")
    print(json.dumps(report["recommended_low_impulse"], indent=2))
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
