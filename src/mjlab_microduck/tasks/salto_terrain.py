"""Procedural raised platform and landing-floor terrain for the front salto.

The terrain is intentionally small and deterministic.  At positive difficulty
the robot starts on a raised take-off platform, crosses a clear gap, and meets
a lower landing floor.  Difficulty zero collapses both surfaces to one flat
patch, which gives T1 a genuine no-drop baseline instead of a hidden hole.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from mjlab.terrains.terrain_generator import (
    SubTerrainCfg,
    TerrainGeometry,
    TerrainOutput,
)


PLATFORM_HEIGHT_MIN_M = 0.0
PLATFORM_HEIGHT_MAX_M = 0.8


def platform_height_by_difficulty(
    difficulty: float,
    height_min_m: float = PLATFORM_HEIGHT_MIN_M,
    height_max_m: float = PLATFORM_HEIGHT_MAX_M,
) -> float:
    """Map a terrain difficulty in [0, 1] to a platform height in metres."""

    if height_min_m < 0.0 or height_max_m < height_min_m:
        raise ValueError("platform height range must be non-negative and ordered")
    d = float(np.clip(difficulty, 0.0, 1.0))
    return height_min_m + d * (height_max_m - height_min_m)


@dataclass(kw_only=True)
class SaltoPlatformTerrainCfg(SubTerrainCfg):
    """Take-off platform → clear drop → lower landing floor.

    ``height_min_m``/``height_max_m`` are the heights of the platform surface
    above the landing surface.  The returned terrain origin is at the centre of
    the take-off platform and exactly on its top surface, so reset events that
    add the robot's nominal trunk height place the feet on the platform.

    At zero platform height the gap is removed and the two boxes become a
    continuous flat floor.  This is the explicit height-zero curriculum anchor.
    """

    height_min_m: float = PLATFORM_HEIGHT_MIN_M
    height_max_m: float = PLATFORM_HEIGHT_MAX_M
    platform_length_m: float = 1.4
    platform_width_m: float = 1.4
    gap_length_m: float = 0.8
    landing_length_m: float = 4.0
    landing_width_m: float = 3.0
    thickness_m: float = 0.25

    def function(
        self, difficulty: float, spec: mujoco.MjSpec, rng
    ) -> TerrainOutput:
        """Create the boxes and return a platform-top spawn origin."""

        if self.thickness_m <= 0.0:
            raise ValueError("terrain box thickness must be positive")
        if self.platform_length_m <= 0.0 or self.platform_width_m <= 0.0:
            raise ValueError("platform dimensions must be positive")
        if self.landing_length_m <= 0.0 or self.landing_width_m <= 0.0:
            raise ValueError("landing dimensions must be positive")
        if self.gap_length_m < 0.0:
            raise ValueError("gap length must be non-negative")

        platform_height = platform_height_by_difficulty(
            difficulty, self.height_min_m, self.height_max_m
        )
        # Height zero is a real flat baseline: no discontinuous hole between
        # the launch and landing boxes.  Positive heights retain the measured
        # clear-drop gap used by T0.3.
        gap_length = self.gap_length_m if platform_height > 1.0e-9 else 0.0
        total_length = (
            self.platform_length_m + gap_length + self.landing_length_m
        )
        if total_length > self.size[0] + 1.0e-9:
            raise ValueError(
                "platform + gap + landing floor do not fit in terrain tile: "
                f"{total_length:.3f} > {self.size[0]:.3f} m"
            )
        if self.platform_width_m > self.size[1] + 1.0e-9:
            raise ValueError("platform width does not fit in terrain tile")
        if self.landing_width_m > self.size[1] + 1.0e-9:
            raise ValueError("landing width does not fit in terrain tile")

        body = spec.body("terrain")
        thickness = self.thickness_m
        platform = body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(
                self.platform_length_m / 2.0,
                self.platform_width_m / 2.0,
                thickness / 2.0,
            ),
            pos=(
                self.platform_length_m / 2.0,
                0.0,
                platform_height - thickness / 2.0,
            ),
        )

        landing_start = self.platform_length_m + gap_length
        landing = body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(
                self.landing_length_m / 2.0,
                self.landing_width_m / 2.0,
                thickness / 2.0,
            ),
            pos=(
                landing_start + self.landing_length_m / 2.0,
                0.0,
                -thickness / 2.0,
            ),
        )

        return TerrainOutput(
            origin=np.array(
                [self.platform_length_m / 2.0, 0.0, platform_height]
            ),
            geometries=[
                TerrainGeometry(geom=platform, color=(0.32, 0.48, 0.72, 1.0)),
                TerrainGeometry(geom=landing, color=(0.50, 0.50, 0.50, 1.0)),
            ],
        )
