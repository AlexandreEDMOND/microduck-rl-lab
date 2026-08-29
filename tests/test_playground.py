from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import onnx
import pytest
from onnx import helper, numpy_helper

from microduck_playground.constants import SCENE_PATH, wrap_angle
from microduck_playground.mission import MissionConfig, MissionDirector
from microduck_playground.policy import PolicySuite

ROOT = Path(__file__).resolve().parents[1]
MISSION_PATH = ROOT / "configs" / "mission.toml"


def make_constant_policy(path: Path, obs_width: int = 61, action_width: int = 14) -> None:
    obs = helper.make_tensor_value_info("obs", onnx.TensorProto.FLOAT, [1, obs_width])
    action = helper.make_tensor_value_info("action", onnx.TensorProto.FLOAT, [1, action_width])
    value = numpy_helper.from_array(np.zeros((1, action_width), dtype=np.float32), name="zeros")
    node = helper.make_node("Constant", inputs=[], outputs=["action"], value=value)
    graph = helper.make_graph([node], "constant_policy", [obs], [action])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
    onnx.save(model, path)


def test_scene_contains_full_robot_and_course_objects() -> None:
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    assert model.nu == 14
    assert model.nq == 28  # 14 servo joints + robot and ball free joints
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "playground_obstacle") >= 0
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "mouth_tip") >= 0
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "ball_free") >= 0


def test_mission_config_is_loadable() -> None:
    config = MissionConfig.load(MISSION_PATH)
    assert config.start == (-1.6, -0.5)
    assert config.waypoints["kick"] == (1.45, -0.35)
    assert config.phase_period_s == 4.0


def test_policy_suite_builds_the_61d_contract(tmp_path: Path) -> None:
    names = ("walking", "sitstand", "ground_pick", "roulade", "kick_right")
    paths = {}
    for name in names:
        path = tmp_path / f"{name}.onnx"
        make_constant_policy(path)
        paths[name] = path

    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    data = mujoco.MjData(model)
    suite = PolicySuite(model, data, paths)
    suite.set_command(np.zeros(13, dtype=np.float32))
    assert suite.observations().shape == (61,)
    assert suite.infer().shape == (14,)


def test_policy_suite_rejects_wrong_observation_width(tmp_path: Path) -> None:
    path = tmp_path / "bad.onnx"
    make_constant_policy(path, obs_width=51)
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    with pytest.raises(ValueError, match="61"):
        PolicySuite(model, mujoco.MjData(model), {"walking": path})


def test_director_can_reset_and_issue_a_command(tmp_path: Path) -> None:
    paths = {}
    for name in ("walking", "sitstand", "ground_pick", "roulade", "kick_right"):
        path = tmp_path / f"{name}.onnx"
        make_constant_policy(path)
        paths[name] = path
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    data = mujoco.MjData(model)
    suite = PolicySuite(model, data, paths)
    director = MissionDirector(suite, MissionConfig.load(MISSION_PATH))
    director.reset_scene()
    director.tick()
    suite.step()
    director.check_contacts()
    assert director.status().phase == "walk_obstacle_entry"


def test_walk_only_director_stops_at_first_target(tmp_path: Path) -> None:
    paths = {}
    for name in ("walking",):
        path = tmp_path / f"{name}.onnx"
        make_constant_policy(path)
        paths[name] = path
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    data = mujoco.MjData(model)
    suite = PolicySuite(model, data, paths)
    director = MissionDirector(suite, MissionConfig.load(MISSION_PATH), walk_only=True)
    director.reset_scene()
    adr = suite.trunk_qpos_adr
    data.qpos[adr : adr + 2] = MissionConfig.load(MISSION_PATH).waypoints["obstacle_entry"]
    mujoco.mj_forward(model, data)
    for _ in range(30):
        director.tick()
    assert director.status().phase == "finish"


def test_wrap_angle_is_bounded() -> None:
    assert -np.pi <= wrap_angle(7.0) <= np.pi
    assert abs(wrap_angle(np.pi + 0.2) + np.pi - 0.2) < 1e-9
