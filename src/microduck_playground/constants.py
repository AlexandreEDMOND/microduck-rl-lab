"""Shared constants for the ONNX inference and the demo director."""

from __future__ import annotations

import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCENE_PATH = ROOT / "src" / "mjlab_microduck" / "robot" / "microduck" / "scene_playground.xml"
ARTIFACTS = ROOT / "artifacts"
POLICIES_DIR = ARTIFACTS / "policies"
MANIFEST_PATH = ARTIFACTS / "manifest.json"

# The reference frame used by the official 61D policies and scene inference.
DEFAULT_POSE = (
    0.0,
    -0.0873,
    -0.4579,
    -0.0049,
    0.4530,
    0.3491,
    0.3491,
    0.0,
    0.0,
    0.0,
    0.0873,
    0.4579,
    0.0049,
    -0.4530,
)

CONTROL_DT = 0.02
SIM_DT = 0.005
DECIMATION = 4
UPRIGHT_GRAVITY_Z = -0.90
STAND_HEIGHT = 0.105

INITIAL_ITERATIONS = {
    "walking": 3000,
    "sitstand": 3500,
    "ground_pick": 3000,
    "roulade": 7000,
    "kick_right": 2500,
}

TASK_IDS = {
    "walking": "Mjlab-Velocity-Flat-MicroDuck",
    "sitstand": "Mjlab-SitStand-Flat-MicroDuck",
    "ground_pick": "Mjlab-GroundPick-Flat-MicroDuck",
    "roulade": "Mjlab-Roulade-Flat-MicroDuck",
    "kick_right": "Mjlab-BallKick-Flat-MicroDuck",
}

MAX_ITERATIONS = {
    "walking": 50_000,
    "sitstand": 15_000,
    "ground_pick": 20_000,
    "roulade": 10_000,
    "kick_right": 10_000,
}


def wrap_angle(angle: float) -> float:
    """Return an angle in ``[-pi, pi]``."""

    return (angle + math.pi) % (2.0 * math.pi) - math.pi
