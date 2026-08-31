"""Microduck front-salto environment on a curriculum raised platform (T2.2).

The scene/reset work from T1 is retained, while the reward stack is now driven
by the airborne salto state machine.  T3 will add the measured assistance and
platform-height curriculum after this signal set is validated.
"""

from __future__ import annotations

import math
import os
from copy import deepcopy

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import CurriculumTermCfg, RewardTermCfg, TerminationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg

from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.microduck_roulade_env_cfg import (
    EPISODE_LENGTH_S,
    MicroduckRouladeRlCfg,
    TUCK_OVERRIDES,
    make_microduck_roulade_env_cfg,
)
from mjlab_microduck.tasks.salto_terrain import (
    PLATFORM_HEIGHT_MAX_M,
    PLATFORM_HEIGHT_MIN_M,
    SaltoPlatformTerrainCfg,
)


PLATFORM_HEIGHT_RANGE_M = (PLATFORM_HEIGHT_MIN_M, PLATFORM_HEIGHT_MAX_M)
PLATFORM_TILE_SIZE_M = (7.0, 4.0)
PLATFORM_NUM_LEVELS = 9
PLATFORM_THICKNESS_M = 0.25
PLATFORM_GAP_LENGTH_M = 0.8
PLATFORM_LANDING_LENGTH_M = 4.0
PLATFORM_LANDING_WIDTH_M = 3.0

# A failed jump must not remain alive indefinitely below the terrain grid.  The
# threshold is below the landing floor (z=0) but well above numerical underflow.
VOID_FLOOR_Z_M = -0.75
PLAY_HEIGHT_ENV = "SALTO_PLATFORM_HEIGHT_M"

# HOME is not a passive equilibrium under the current BAM/full-collision
# mechanics: the 3 s T1.2 probe falls on every platform height.  A measured
# 60% interpolation toward the existing roulade tuck is the highest tested
# launch stance that remains stable on all five heights (max tilt 18.3°).
# Keep this correction local to salto so walking/standup policies retain their
# shared HOME observation/action convention.
SALTO_START_TUCK_FRACTION = 0.60
SALTO_START_ROOT_Z_M = 0.083
SALTO_START_JOINT_NOISE_STD = 0.005

# Deeper comparison pose used by the T1.2 settle probe (max tilt 11.7°).
SALTO_CROUCH_TUCK_FRACTION = 0.70
SALTO_CROUCH_ROOT_Z_M = 0.075

SALTO_ROTATION_TARGET_RAD = 2.0 * math.pi
SALTO_LANDING_ROOT_Z_M = SALTO_START_ROOT_Z_M
SALTO_LANDING_JOINTS = (0, 1, 2, 3, 4, 9, 10, 11, 12, 13)


def _height_to_difficulty(height_m: float) -> float:
    lo, hi = PLATFORM_HEIGHT_RANGE_M
    if not lo <= height_m <= hi:
        raise ValueError(
            f"{PLAY_HEIGHT_ENV} must be in [{lo}, {hi}] m, got {height_m}"
        )
    if hi == lo:
        return 0.0
    return (height_m - lo) / (hi - lo)


def _resolve_play_height() -> float | None:
    """Read an optional exact play height without changing training defaults."""

    raw = os.environ.get(PLAY_HEIGHT_ENV)
    if raw is None or raw.strip().lower() in {"", "none", "random"}:
        return None
    try:
        return float(raw)
    except ValueError:
        print(f"[salto] {PLAY_HEIGHT_ENV}={raw!r} invalide -> hauteur aléatoire")
        return None


def make_microduck_salto_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Create the T2.2 platform scene with the shared 61D contract."""

    cfg = make_microduck_roulade_env_cfg(play=play)
    cfg.episode_length_s = EPISODE_LENGTH_S

    cfg.scene.terrain = TerrainEntityCfg(
        terrain_type="generator",
        terrain_generator=TerrainGeneratorCfg(
            size=PLATFORM_TILE_SIZE_M,
            curriculum=True,
            num_rows=PLATFORM_NUM_LEVELS,
            num_cols=1,
            difficulty_range=(0.0, 1.0),
            sub_terrains={
                "salto_platform": SaltoPlatformTerrainCfg(
                    height_min_m=PLATFORM_HEIGHT_RANGE_M[0],
                    height_max_m=PLATFORM_HEIGHT_RANGE_M[1],
                    gap_length_m=PLATFORM_GAP_LENGTH_M,
                    landing_length_m=PLATFORM_LANDING_LENGTH_M,
                    landing_width_m=PLATFORM_LANDING_WIDTH_M,
                    thickness_m=PLATFORM_THICKNESS_M,
                )
            },
        ),
        # Training starts at the flat/low row.  T3 will add measured promotion
        # once an airborne success latch exists.
        max_init_terrain_level=0,
    )

    # T2.1 needs to distinguish a feet-first landing from a trunk/head impact.
    # The inherited whole-robot contact sensor only answers "something
    # touched"; this complementary sensor excludes the two ankle/sole bodies
    # and is used solely by the zero-weight state-machine hook.
    nonfoot_ground_cfg = ContactSensorCfg(
        name="nonfoot_ground_contact",
        primary=ContactMatch(
            mode="body",
            pattern=r".*",
            entity="robot",
            exclude=("ankle_left", "ankle_right"),
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found",),
        reduce="none",
        num_slots=1,
    )
    cfg.scene.sensors = tuple(cfg.scene.sensors) + (nonfoot_ground_cfg,)
    # T2.2 replaces the roulade-specific support-gated reward stack.  Keep the
    # shared mechanical regularisers from the template, but make every salto
    # objective read the airborne automaton instead of a ground-roll clock.
    for name in tuple(cfg.rewards):
        if name.startswith("roulade_"):
            cfg.rewards.pop(name)
    # The roulade template also has generic arrival terms.  T2.2 replaces
    # those with the event-gated salto versions below; leaving them in place
    # would silently add an untracked landing objective.
    cfg.rewards.pop("arrival_damping", None)
    cfg.rewards.pop("gentle_landing", None)

    cfg.rewards["salto_state_machine"] = RewardTermCfg(
        func=microduck_mdp.salto_state_machine,
        weight=0.0,
    )
    cfg.rewards["salto_rotation_progress"] = RewardTermCfg(
        func=microduck_mdp.salto_rotation_progress,
        weight=8.0,
        params={
            "target_rotation_rad": SALTO_ROTATION_TARGET_RAD,
            "max_paid_rate": 5.0,
        },
    )
    cfg.rewards["salto_takeoff_bootstrap"] = RewardTermCfg(
        func=microduck_mdp.salto_takeoff_bootstrap,
        weight=1.0,
        params={"max_height_rate": 0.12, "height_normalizer": 0.04},
    )
    cfg.rewards["salto_landing_composite"] = RewardTermCfg(
        func=microduck_mdp.salto_landing_composite,
        weight=5.0,
        params={
            "target_height": SALTO_LANDING_ROOT_Z_M,
            "height_std": 0.025,
            "upright_std": 0.40,
            "pose_std": 0.40,
            "joint_indices": SALTO_LANDING_JOINTS,
            "target_overrides": TUCK_OVERRIDES,
            "target_override_factor": SALTO_START_TUCK_FRACTION,
            "landing_floor_z": 0.0,
        },
    )
    # Impact and residual-arrival taxes start at zero; the curriculum introduces
    # them only after the rotation/landing behavior has had time to emerge.
    cfg.rewards["salto_impact_penalty"] = RewardTermCfg(
        func=microduck_mdp.salto_impact_penalty,
        weight=0.0,
        params={"impact_accel_cap": 100.0},
    )
    cfg.rewards["salto_arrival_damping"] = RewardTermCfg(
        func=microduck_mdp.salto_arrival_damping,
        weight=0.0,
        params={"tilt_full_deg": 20.0, "tilt_zero_deg": 45.0},
    )
    cfg.rewards["salto_lateral_drift"] = RewardTermCfg(
        func=microduck_mdp.salto_lateral_drift_penalty,
        weight=-0.05,
        params={"drift_std": 0.05},
    )
    cfg.rewards["salto_out_of_plane"] = RewardTermCfg(
        func=microduck_mdp.salto_out_of_plane_penalty,
        weight=-0.05,
        params={"omega_std": 4.0},
    )

    cfg.curriculum.pop("arrival_damping_weight", None)
    cfg.curriculum.pop("gentle_landing_weight", None)
    cfg.curriculum["salto_arrival_damping_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name": "salto_arrival_damping",
            "weight_stages": [
                {"step": 0, "weight": 0.0},
                {"step": 2500 * 24, "weight": -0.025},
                {"step": 3500 * 24, "weight": -0.05},
            ],
        },
    )
    cfg.curriculum["salto_impact_weight"] = CurriculumTermCfg(
        func=microduck_mdp.reward_weight,
        params={
            "reward_name": "salto_impact_penalty",
            "weight_stages": [
                {"step": 0, "weight": 0.0},
                {"step": 2500 * 24, "weight": 0.002},
                {"step": 3500 * 24, "weight": 0.005},
            ],
        },
    )

    if play:
        play_height = _resolve_play_height()
        if play_height is not None:
            difficulty = _height_to_difficulty(play_height)
            cfg.scene.terrain.terrain_generator.difficulty_range = (
                difficulty,
                difficulty,
            )
        cfg.scene.terrain.max_init_terrain_level = None

    # reset_roulade_state writes the task-specific z directly.  Tell it to add
    # the generated platform origin so standing and mid-roll spawns sit on the
    # selected platform instead of falling through it.
    cfg.events["set_roulade_state"].params["add_env_origin"] = True
    cfg.events["set_roulade_state"].params.update(
        {
            "standing_z_min": SALTO_START_ROOT_Z_M,
            "standing_z_max": SALTO_START_ROOT_Z_M,
            "standing_overrides": TUCK_OVERRIDES,
            "standing_override_factor": SALTO_START_TUCK_FRACTION,
            "standing_joint_noise_std": SALTO_START_JOINT_NOISE_STD,
            "reset_salto_latches": True,
        }
    )

    # The generated tile is wider than the robot's normal excursion, so the
    # generic edge termination would turn a missed jump into a geometry event
    # rather than the explicit below-floor diagnostic used here.
    cfg.terminations.pop("out_of_terrain_bounds", None)
    # Terminate a missed jump once the trunk has passed below the landing plane
    # by a safe margin.
    cfg.terminations["fell_into_void"] = TerminationTermCfg(
        func=microduck_mdp.root_height_below,
        params={
            "min_height": VOID_FLOOR_Z_M,
            "asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
        },
    )

    return cfg


# Keep an independent runner name so T1 geometry smoke tests cannot overwrite
# the roulade experiment directory.  The network and PPO settings stay aligned
# until T2 defines the airborne reward/state-machine recipe.
MicroduckSaltoRlCfg: RslRlOnPolicyRunnerCfg = deepcopy(MicroduckRouladeRlCfg)
MicroduckSaltoRlCfg.experiment_name = "microduck_salto_platform_t2_2"
MicroduckSaltoRlCfg.run_name = "microduck_salto_platform_t2_2"
