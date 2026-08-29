"""Simulation and MP4 runner for the automatic mission."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

from .constants import CONTROL_DT, SCENE_PATH, SIM_DT
from .mission import MissionConfig, MissionDirector
from .policy import PolicySuite


class VideoWriter:
    def __init__(self, path: Path, width: int, height: int, fps: int):
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise RuntimeError("ffmpeg is required for --record")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.process = subprocess.Popen(
            [
                ffmpeg,
                "-y",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{width}x{height}",
                "-r",
                str(fps),
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                str(path),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        self.width = width
        self.height = height

    def write(self, frame: np.ndarray) -> None:
        if frame.shape != (self.height, self.width, 3):
            raise ValueError(f"Expected {(self.height, self.width, 3)}, got {frame.shape}")
        assert self.process.stdin is not None
        self.process.stdin.write(np.ascontiguousarray(frame).tobytes())

    def close(self) -> None:
        if self.process.stdin is not None:
            self.process.stdin.close()
        stderr = self.process.stderr.read().decode(errors="replace") if self.process.stderr else ""
        return_code = self.process.wait()
        if return_code:
            raise RuntimeError(f"ffmpeg failed ({return_code}): {stderr[-500:]}")


def _camera(model: mujoco.MjModel) -> mujoco.MjvCamera:
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, camera)
    camera.distance = 3.4
    camera.azimuth = 112.0
    camera.elevation = -23.0
    camera.lookat[:] = [0.1, -0.05, 0.12]
    return camera


def _render(renderer: mujoco.Renderer, camera: mujoco.MjvCamera, suite: PolicySuite) -> np.ndarray:
    position = suite.position()
    camera.lookat[0] = 0.90 * camera.lookat[0] + 0.10 * float(position[0])
    camera.lookat[1] = 0.90 * camera.lookat[1] + 0.10 * float(position[1])
    renderer.update_scene(suite.data, camera=camera)
    return renderer.render()


def run_demo(
    policy_paths: dict[str, Path],
    mission_path: Path,
    record_path: Path | None = None,
    width: int = 1280,
    height: int = 720,
    fps: int = 30,
    max_seconds: float = 60.0,
    viewer: bool = False,
    report_path: Path | None = None,
    walk_only: bool = False,
) -> dict[str, object]:
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    model.opt.timestep = SIM_DT
    data = mujoco.MjData(model)
    suite = PolicySuite(model, data, policy_paths)
    mission = MissionDirector(suite, MissionConfig.load(mission_path), walk_only=walk_only)
    mission.reset_scene()

    writer = VideoWriter(record_path, width, height, fps) if record_path else None
    renderer = mujoco.Renderer(model, height=height, width=width) if writer else None
    camera = _camera(model) if renderer else None
    if camera and walk_only:
        camera.distance = 2.3
        camera.lookat[:] = [-1.25, -0.50, 0.12]
    next_frame_s = 0.0
    sim_time = 0.0
    next_log_s = 0.0

    try:
        passive_viewer = None
        if viewer:
            passive_viewer = mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False)
            passive_viewer.sync()
        while sim_time <= max_seconds and not mission.done and not mission.failed:
            mission.tick(CONTROL_DT)
            suite.step()
            mission.check_contacts()
            sim_time += CONTROL_DT

            if writer and renderer and camera and sim_time + 1e-9 >= next_frame_s:
                writer.write(_render(renderer, camera, suite))
                next_frame_s += 1.0 / fps
            if passive_viewer:
                passive_viewer.sync()
            if sim_time >= next_log_s:
                status = mission.status()
                print(f"[{sim_time:6.2f}s] {status.phase}: {status.message}")
                next_log_s += 1.0
        if passive_viewer:
            passive_viewer.close()
    finally:
        if writer:
            writer.close()

    report: dict[str, object] = {
        "success": bool(mission.done and not mission.failed),
        "sim_time_s": sim_time,
        "metrics": mission.metrics(),
        "phase_events": mission.phase_events,
    }
    if report_path:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2) + "\n")
    return report
