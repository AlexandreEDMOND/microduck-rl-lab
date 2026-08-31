import math

import mujoco
import numpy as np

from mjlab_microduck.tasks.microduck_salto_env_cfg import (
    PLATFORM_NUM_LEVELS,
    PLATFORM_TILE_SIZE_M,
    SALTO_START_JOINT_NOISE_STD,
    SALTO_START_ROOT_Z_M,
    SALTO_START_TUCK_FRACTION,
    VOID_FLOOR_Z_M,
    MicroduckSaltoRlCfg,
    make_microduck_salto_env_cfg,
)
from mjlab_microduck.tasks.salto_terrain import (
    PLATFORM_HEIGHT_MAX_M,
    PLATFORM_HEIGHT_MIN_M,
    SaltoPlatformTerrainCfg,
    platform_height_by_difficulty,
)


def _empty_terrain_spec():
    spec = mujoco.MjSpec()
    spec.worldbody.add_body(name="terrain")
    return spec


def test_platform_height_mapping_is_clamped_and_monotonic():
    assert platform_height_by_difficulty(-1.0) == PLATFORM_HEIGHT_MIN_M
    assert platform_height_by_difficulty(2.0) == PLATFORM_HEIGHT_MAX_M
    assert platform_height_by_difficulty(0.0) < platform_height_by_difficulty(1.0)
    assert math.isclose(
        platform_height_by_difficulty(0.5),
        (PLATFORM_HEIGHT_MIN_M + PLATFORM_HEIGHT_MAX_M) / 2.0,
    )


def test_zero_height_is_continuous_flat_baseline():
    cfg = SaltoPlatformTerrainCfg()
    cfg.size = PLATFORM_TILE_SIZE_M
    out = cfg.function(0.0, _empty_terrain_spec(), np.random.default_rng(0))
    assert len(out.geometries) == 2
    assert out.origin.tolist() == [cfg.platform_length_m / 2.0, 0.0, 0.0]
    platform, landing = (item.geom for item in out.geometries)
    platform_end = platform.pos[0] + platform.size[0]
    landing_start = landing.pos[0] - landing.size[0]
    assert math.isclose(platform_end, landing_start, abs_tol=1e-9)
    assert math.isclose(platform.pos[2] + platform.size[2], 0.0, abs_tol=1e-9)
    assert math.isclose(landing.pos[2] + landing.size[2], 0.0, abs_tol=1e-9)


def test_raised_platform_has_gap_and_landing_floor():
    cfg = SaltoPlatformTerrainCfg()
    cfg.size = PLATFORM_TILE_SIZE_M
    out = cfg.function(1.0, _empty_terrain_spec(), np.random.default_rng(0))
    platform, landing = (item.geom for item in out.geometries)
    assert math.isclose(out.origin[2], PLATFORM_HEIGHT_MAX_M, abs_tol=1e-9)
    assert platform.pos[2] + platform.size[2] > landing.pos[2] + landing.size[2]
    assert landing.pos[0] - landing.size[0] > platform.pos[0] + platform.size[0]
    assert math.isclose(landing.pos[2] + landing.size[2], 0.0, abs_tol=1e-9)


def test_platform_cfg_uses_curriculum_and_origin_aware_reset():
    cfg = make_microduck_salto_env_cfg()
    terrain = cfg.scene.terrain
    assert terrain.terrain_type == "generator"
    assert terrain.terrain_generator is not None
    assert terrain.terrain_generator.curriculum is True
    assert terrain.terrain_generator.num_rows == PLATFORM_NUM_LEVELS
    assert terrain.max_init_terrain_level == 0
    assert cfg.events["set_roulade_state"].params["add_env_origin"] is True
    reset = cfg.events["set_roulade_state"].params
    assert reset["standing_z_min"] == SALTO_START_ROOT_Z_M
    assert reset["standing_z_max"] == SALTO_START_ROOT_Z_M
    assert reset["standing_override_factor"] == SALTO_START_TUCK_FRACTION
    assert reset["standing_joint_noise_std"] == SALTO_START_JOINT_NOISE_STD
    assert reset["standing_overrides"]
    assert reset["reset_salto_latches"] is True
    assert cfg.terminations["fell_into_void"].params["min_height"] == VOID_FLOOR_Z_M


def test_play_height_override_is_optional_and_runner_is_distinct(monkeypatch):
    train = make_microduck_salto_env_cfg()
    play = make_microduck_salto_env_cfg(play=True)
    assert train.scene.terrain.terrain_generator.difficulty_range == (0.0, 1.0)
    assert play.scene.terrain.max_init_terrain_level is None
    assert MicroduckSaltoRlCfg.experiment_name == "microduck_salto_platform_t2_2"
    monkeypatch.setenv("SALTO_PLATFORM_HEIGHT_M", "0.4")
    forced = make_microduck_salto_env_cfg(play=True)
    assert forced.scene.terrain.terrain_generator.difficulty_range == (0.5, 0.5)


def test_task_and_backlash_variant_are_registered():
    from mjlab.tasks.registry import list_tasks

    import mjlab_microduck.tasks  # noqa: F401  (registration side effect)

    tasks = list_tasks()
    assert "Mjlab-Salto-Platform-Flat-MicroDuck" in tasks
    assert "Mjlab-Salto-Platform-Flat-Backlash-MicroDuck" in tasks


def test_actor_observation_layout_matches_roulade():
    from mjlab_microduck.tasks.microduck_roulade_env_cfg import (
        make_microduck_roulade_env_cfg,
    )

    salto = make_microduck_salto_env_cfg()
    roulade = make_microduck_roulade_env_cfg()
    for group in ("actor", "critic"):
        assert list(salto.observations[group].terms) == list(
            roulade.observations[group].terms
        )
