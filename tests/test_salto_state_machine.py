from types import SimpleNamespace

import torch
from pytest import approx

from mjlab_microduck.tasks import mdp
from mjlab_microduck.tasks.microduck_salto_env_cfg import make_microduck_salto_env_cfg


class _Scene(dict):
    def __init__(self, robot, sensors):
        super().__init__(robot=robot)
        self.sensors = sensors


def _fake_env() -> SimpleNamespace:
    robot_data = SimpleNamespace(
        root_link_ang_vel_b=torch.zeros(1, 3),
        root_link_lin_vel_w=torch.zeros(1, 3),
        root_link_pos_w=torch.tensor([[0.0, 0.0, 0.083]]),
        root_link_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        joint_pos=torch.zeros(1, 14),
        default_joint_pos=torch.zeros(1, 14),
    )
    robot = SimpleNamespace(
        data=robot_data,
        find_joints=lambda pattern: (list(range(14)), []),
    )
    sensors = {
        name: SimpleNamespace(data=SimpleNamespace(found=torch.zeros(1, slots, 1)))
        for name, slots in (
            ("feet_ground_contact", 2),
            ("robot_ground_contact", 1),
            ("nonfoot_ground_contact", 1),
            ("head_ground_contact", 1),
        )
    }
    return SimpleNamespace(
        num_envs=1,
        device=torch.device("cpu"),
        step_dt=0.02,
        common_step_counter=0,
        scene=_Scene(robot, sensors),
    )


def _contacts(env, *, feet=False, support=False, nonfoot=False, head=False):
    env.scene.sensors["feet_ground_contact"].data.found.fill_(float(feet))
    env.scene.sensors["robot_ground_contact"].data.found.fill_(float(support))
    env.scene.sensors["nonfoot_ground_contact"].data.found.fill_(float(nonfoot))
    env.scene.sensors["head_ground_contact"].data.found.fill_(float(head))


def _step(env, **contacts):
    _contacts(env, **contacts)
    env.common_step_counter += 1
    return mdp.salto_state_machine(
        env,
        target_rotation_rad=0.04,
        stable_landing_steps=2,
    )


def test_salto_latches_takeoff_airborne_rotation_and_stable_feet_landing():
    env = _fake_env()

    _step(env, feet=True, support=True)
    state = mdp.get_salto_state(env)
    assert state["phase"].item() == mdp.SALTO_PHASE_SUPPORT
    assert state["initial_support"].item()

    env.scene["robot"].data.root_link_ang_vel_b[:, 1] = 2.0
    _step(env)
    _step(env)
    state = mdp.get_salto_state(env)
    assert state["takeoff"].item()
    assert state["airborne"].item()
    assert state["rotation_rad"].item() == approx(0.08)
    assert state["rotation_complete"].item()
    assert state["phase"].item() == mdp.SALTO_PHASE_AIRBORNE

    env.scene["robot"].data.root_link_ang_vel_b.zero_()
    _step(env, feet=True, support=True)
    state = mdp.get_salto_state(env)
    assert state["landing_contact"].item()
    assert state["feet_contact"].item()
    assert state["feet_first"].item()
    assert state["phase"].item() == mdp.SALTO_PHASE_CONTACT
    assert not state["stable_landing"].item()

    _step(env, feet=True, support=True)
    state = mdp.get_salto_state(env)
    assert state["stable_landing"].item()
    assert state["phase"].item() == mdp.SALTO_PHASE_STABLE


def test_salto_rotation_is_airborne_only_and_update_is_step_guarded():
    env = _fake_env()
    env.scene["robot"].data.root_link_ang_vel_b[:, 1] = 20.0
    _step(env, feet=True, support=True)
    state = mdp.get_salto_state(env)
    assert state["rotation_rad"].item() == 0.0

    env.common_step_counter += 1
    _contacts(env)
    mdp.salto_state_machine(env)
    first = mdp.get_salto_state(env)["rotation_rad"].item()
    mdp.salto_state_machine(env)
    assert mdp.get_salto_state(env)["rotation_rad"].item() == first


def test_salto_landing_without_rotation_never_validates():
    env = _fake_env()
    _step(env, feet=True, support=True)
    _step(env)
    _step(env, feet=True, support=True)
    state = mdp.get_salto_state(env)
    assert state["landing_contact"].item()
    assert not state["rotation_complete"].item()
    assert not state["stable_landing"].item()

    env.common_step_counter += 1
    score = mdp.salto_landing_composite(
        env,
        target_height=0.083,
        height_std=0.025,
        upright_std=0.40,
        pose_std=0.40,
        joint_indices=(0, 1),
    )
    assert score.item() == approx(0.0)


def test_salto_head_or_trunk_contact_invalidates_landing():
    env = _fake_env()
    _step(env, feet=True, support=True)
    _step(env)
    _step(env, support=True, nonfoot=True)
    state = mdp.get_salto_state(env)
    assert state["invalid_contact"].item()
    assert not state["feet_first"].item()
    assert state["phase"].item() == mdp.SALTO_PHASE_INVALID


def test_salto_reset_clears_every_latch():
    env = _fake_env()
    _step(env, feet=True, support=True)
    _step(env)
    mdp.reset_salto_state(env)
    state = mdp.get_salto_state(env)
    assert state["phase"].item() == mdp.SALTO_PHASE_READY
    assert not any(state[name].item() for name in (
        "initial_support",
        "takeoff",
        "airborne",
        "landing_contact",
        "feet_contact",
        "feet_first",
        "invalid_contact",
        "rotation_complete",
        "stable_landing",
    ))
    assert state["rotation_rad"].item() == 0.0
    assert state["max_rotation_rad"].item() == 0.0


def test_salto_cfg_registers_nonfoot_sensor_and_zero_weight_hook():
    cfg = make_microduck_salto_env_cfg()
    sensor_names = {sensor.name for sensor in cfg.scene.sensors}
    assert "nonfoot_ground_contact" in sensor_names
    assert cfg.rewards["salto_state_machine"].weight == 0.0


def test_salto_rotation_progress_is_capped_and_not_repaid():
    env = _fake_env()
    _step(env, feet=True, support=True)
    env.scene["robot"].data.root_link_ang_vel_b[:, 1] = 20.0
    env.common_step_counter += 1
    _contacts(env)
    first = mdp.salto_rotation_progress(
        env, target_rotation_rad=1.0, max_paid_rate=1.0
    )
    second = mdp.salto_rotation_progress(
        env, target_rotation_rad=1.0, max_paid_rate=1.0
    )
    assert first.item() == approx(1.0)
    assert second.item() == approx(0.0)


def test_salto_takeoff_bootstrap_pays_only_new_supported_height():
    env = _fake_env()
    _contacts(env, feet=True, support=True)
    env.common_step_counter += 1
    baseline = mdp.salto_takeoff_bootstrap(
        env, max_height_rate=0.12, height_normalizer=0.04
    )
    assert baseline.item() == approx(0.0)

    env.scene["robot"].data.root_link_pos_w[:, 2] = 0.10
    env.common_step_counter += 1
    _contacts(env, feet=True, support=True)
    progress = mdp.salto_takeoff_bootstrap(
        env, max_height_rate=0.12, height_normalizer=0.04
    )
    assert progress.item() > 0.0

    env.common_step_counter += 1
    repeat = mdp.salto_takeoff_bootstrap(
        env, max_height_rate=0.12, height_normalizer=0.04
    )
    assert repeat.item() == approx(0.0)


def test_salto_landing_composite_is_a_monotonic_potential():
    env = _fake_env()
    _step(env, feet=True, support=True)
    env.scene["robot"].data.root_link_ang_vel_b[:, 1] = 2.0
    _step(env)
    _step(env)
    env.scene["robot"].data.root_link_ang_vel_b.zero_()
    _contacts(env, feet=True, support=True)
    env.common_step_counter += 1
    first = mdp.salto_landing_composite(
        env,
        target_height=0.083,
        height_std=0.025,
        upright_std=0.40,
        pose_std=0.40,
        joint_indices=(0, 1),
    )
    env.common_step_counter += 1
    second = mdp.salto_landing_composite(
        env,
        target_height=0.083,
        height_std=0.025,
        upright_std=0.40,
        pose_std=0.40,
        joint_indices=(0, 1),
    )
    assert first.item() > 0.0
    assert second.item() == approx(0.0)


def test_salto_impact_penalty_uses_the_pre_contact_vertical_velocity():
    env = _fake_env()
    _step(env, feet=True, support=True)
    _step(env)
    env.scene["robot"].data.root_link_lin_vel_w[:, 2] = -1.0
    env.common_step_counter += 1
    _contacts(env, feet=True, support=True)
    penalty = mdp.salto_impact_penalty(env, impact_accel_cap=100.0)
    assert penalty.item() == approx(-50.0)


def test_salto_t22_reward_stack_replaces_roulade_landing_terms():
    cfg = make_microduck_salto_env_cfg()
    expected = {
        "salto_state_machine",
        "salto_rotation_progress",
        "salto_takeoff_bootstrap",
        "salto_landing_composite",
        "salto_impact_penalty",
        "salto_arrival_damping",
        "salto_lateral_drift",
        "salto_out_of_plane",
    }
    assert expected <= set(cfg.rewards)
    assert "arrival_damping" not in cfg.rewards
    assert "gentle_landing" not in cfg.rewards
    assert not any(name.startswith("roulade_") for name in cfg.rewards)
    assert cfg.rewards["salto_rotation_progress"].weight > 0.0
    assert cfg.rewards["salto_takeoff_bootstrap"].weight > 0.0
    assert cfg.rewards["salto_landing_composite"].weight > 0.0
    assert cfg.rewards["salto_impact_penalty"].weight == 0.0
    assert cfg.rewards["salto_arrival_damping"].weight == 0.0
    assert cfg.rewards["salto_lateral_drift"].weight < 0.0
    assert cfg.rewards["salto_out_of_plane"].weight < 0.0

    impact_stages = cfg.curriculum["salto_impact_weight"].params["weight_stages"]
    damping_stages = cfg.curriculum["salto_arrival_damping_weight"].params[
        "weight_stages"
    ]
    assert impact_stages[0]["weight"] == 0.0
    assert impact_stages[-1]["weight"] > 0.0
    assert damping_stages[0]["weight"] == 0.0
    assert damping_stages[-1]["weight"] < 0.0


def test_servo_selector_excludes_interleaved_passive_joints():
    env = _fake_env()
    asset = env.scene["robot"]
    asset.data.joint_pos = torch.tensor([[1.0, 99.0, 2.0, 99.0, 3.0]])
    asset.find_joints = lambda pattern: ([0, 2, 4], [])
    assert mdp._servo_joint_ids(env, asset) == [0, 2, 4]
    assert torch.equal(
        mdp._servo_joint_pos(env, asset),
        torch.tensor([[1.0, 2.0, 3.0]]),
    )
