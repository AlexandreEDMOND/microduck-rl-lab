"""Command line entry point for training, exporting, validating and filming."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tomllib
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from .constants import ARTIFACTS, MANIFEST_PATH, POLICIES_DIR

ROOT = Path(__file__).resolve().parents[2]
SKILLS_CONFIG = ROOT / "configs" / "skills.toml"
MISSION_CONFIG = ROOT / "configs" / "mission.toml"


@dataclass(frozen=True)
class SkillSpec:
    name: str
    task_id: str
    initial_iterations: int
    max_iterations: int
    onnx_name: str


def load_specs() -> dict[str, SkillSpec]:
    with SKILLS_CONFIG.open("rb") as stream:
        raw = tomllib.load(stream)
    return {
        name: SkillSpec(
            name=name,
            task_id=values["task_id"],
            initial_iterations=int(values["initial_iterations"]),
            max_iterations=int(values["max_iterations"]),
            onnx_name=values["onnx"],
        )
        for name, values in raw.items()
    }


def _selected_specs(specs: dict[str, SkillSpec], skill: str) -> list[SkillSpec]:
    if skill == "all":
        return list(specs.values())
    if skill not in specs:
        raise SystemExit(f"Unknown skill {skill!r}; choose from all, {', '.join(specs)}")
    return [specs[skill]]


def _run(command: list[str], *, env: dict[str, str] | None = None, dry_run: bool = False) -> None:
    print("$ " + " ".join(command))
    if not dry_run:
        subprocess.run(command, cwd=ROOT, env=env, check=True)


def _training_env(online: bool) -> dict[str, str]:
    env = os.environ.copy()
    if not online:
        env.setdefault("WANDB_MODE", "offline")
    return env


def _newest_checkpoint(started_at: float) -> Path:
    candidates = [
        path
        for path in (ROOT / "logs").glob("**/model_*.pt")
        if path.is_file() and path.stat().st_mtime >= started_at - 2.0
    ]
    if not candidates:
        raise FileNotFoundError("Training finished without a model_*.pt checkpoint under logs/")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def train(
    specs: list[SkillSpec],
    smoke: bool,
    online: bool,
    dry_run: bool,
    *,
    resume: bool = False,
    iteration_increment: int = 500,
) -> None:
    if resume and smoke:
        raise SystemExit("--resume cannot be combined with --smoke")
    if iteration_increment <= 0:
        raise ValueError("iteration_increment must be positive")
    manifest = _load_manifest()
    policies = manifest.setdefault("policies", {})
    assert isinstance(policies, dict)
    for spec in specs:
        entry = policies.get(spec.name, {})
        completed_iterations = int(entry.get("iterations", 0)) if isinstance(entry, dict) else 0
        command_resume = False
        checkpoint: Path | None = None
        if resume:
            if not isinstance(entry, dict) or not entry.get("checkpoint"):
                raise FileNotFoundError(
                    f"No checkpoint recorded for {spec.name}; run an initial train first"
                )
            checkpoint = Path(str(entry["checkpoint"]))
            if not checkpoint.is_absolute():
                checkpoint = ROOT / checkpoint
            if not checkpoint.exists():
                raise FileNotFoundError(f"Checkpoint for {spec.name} does not exist: {checkpoint}")
            remaining = spec.max_iterations - completed_iterations
            if remaining <= 0:
                print(f"{spec.name}: already at max_iterations={spec.max_iterations}")
                continue
            iterations = min(iteration_increment, remaining)
            command_resume = True
        else:
            iterations = 5 if smoke else spec.initial_iterations
        envs = 64 if smoke else 4096
        started_at = datetime.now(UTC).timestamp()
        command = [
            sys.executable,
            "-m",
            "mjlab_microduck.train_cli",
            spec.task_id,
            "--env.scene.num-envs",
            str(envs),
            "--agent.max_iterations",
            str(iterations),
            "--agent.run-name",
            f"playground_{spec.name}",
        ]
        if command_resume:
            command.extend(
                [
                    "--agent.resume",
                    "True",
                    "--agent.load-run",
                    checkpoint.parent.name,
                    "--agent.load-checkpoint",
                    checkpoint.name,
                ]
            )
        _run(command, env=_training_env(online), dry_run=dry_run)
        if not dry_run:
            checkpoint = _newest_checkpoint(started_at)
            print(f"Checkpoint: {checkpoint}")
            total_iterations = completed_iterations + iterations if command_resume else iterations
            policies[spec.name] = {
                "task_id": spec.task_id,
                "checkpoint": str(checkpoint),
                "onnx": str(POLICIES_DIR / spec.onnx_name),
                "iterations": total_iterations,
            }
    if not dry_run:
        ARTIFACTS.mkdir(parents=True, exist_ok=True)
        manifest["generated_at"] = datetime.now(UTC).isoformat()
        MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_manifest() -> dict[str, object]:
    if not MANIFEST_PATH.exists():
        return {"policies": {}}
    return json.loads(MANIFEST_PATH.read_text())


def export(specs: list[SkillSpec], dry_run: bool) -> None:
    manifest = _load_manifest()
    policies = manifest.setdefault("policies", {})
    assert isinstance(policies, dict)
    POLICIES_DIR.mkdir(parents=True, exist_ok=True)
    for spec in specs:
        entry = policies.get(spec.name, {})
        if isinstance(entry, dict) and entry.get("checkpoint"):
            checkpoint = Path(entry["checkpoint"])
        elif dry_run:
            checkpoint = ROOT / "logs" / "<latest>" / "model_final.pt"
        else:
            checkpoint = _newest_checkpoint(0.0)
        if not checkpoint.is_absolute():
            checkpoint = ROOT / checkpoint
        output = POLICIES_DIR / spec.onnx_name
        command = [
            sys.executable,
            "scripts/export.py",
            spec.task_id,
            "--checkpoint-file",
            str(checkpoint),
            "--onnx-file",
            str(output),
        ]
        _run(command, dry_run=dry_run)
        if not dry_run:
            exported_entry: dict[str, object] = {
                "task_id": spec.task_id,
                "checkpoint": str(checkpoint),
                "onnx": str(output),
                "sha256": _sha256(output),
            }
            if isinstance(entry, dict) and "iterations" in entry:
                exported_entry["iterations"] = int(entry["iterations"])
            policies[spec.name] = exported_entry
    if not dry_run:
        ARTIFACTS.mkdir(parents=True, exist_ok=True)
        manifest["generated_at"] = datetime.now(UTC).isoformat()
        MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n")


def policy_paths(specs: list[SkillSpec], policy_dir: Path | None = None) -> dict[str, Path]:
    manifest = _load_manifest()
    entries = manifest.get("policies", {})
    assert isinstance(entries, dict)
    paths: dict[str, Path] = {}
    for spec in specs:
        entry = entries.get(spec.name, {})
        if policy_dir is not None:
            path = policy_dir / spec.onnx_name
        else:
            path = Path(entry.get("onnx", POLICIES_DIR / spec.onnx_name)) if isinstance(entry, dict) else POLICIES_DIR / spec.onnx_name
        paths[spec.name] = path if path.is_absolute() else ROOT / path
    return paths


def validate_and_demo(args: argparse.Namespace, specs: list[SkillSpec]) -> int:
    # Import after the CLI has had a chance to select a headless OpenGL backend.
    if args.record or not args.viewer:
        os.environ.setdefault("MUJOCO_GL", "egl")
    from .runner import run_demo

    report_path = Path(args.report) if args.report else ARTIFACTS / "reports" / "mission.json"
    policy_dir = getattr(args, "policy_dir", None)
    output = run_demo(
        policy_paths(
            specs,
            Path(policy_dir) if policy_dir else None,
        ),
        MISSION_CONFIG,
        record_path=Path(args.record) if args.record else None,
        width=args.width,
        height=args.height,
        fps=args.fps,
        max_seconds=args.max_seconds,
        viewer=args.viewer,
        report_path=report_path,
        walk_only=getattr(args, "skill", "all") == "walking",
    )
    print(json.dumps(output, indent=2))
    return 0 if output["success"] else 1


def parser() -> argparse.ArgumentParser:
    names = ["all", *load_specs()]
    root = argparse.ArgumentParser(prog="microduck-playground")
    sub = root.add_subparsers(dest="command", required=True)

    train_parser = sub.add_parser("train", help="run official RL tasks")
    train_parser.add_argument("--skill", choices=names, default="all")
    train_parser.add_argument("--smoke", action="store_true")
    train_parser.add_argument("--online", action="store_true", help="enable online W&B logging")
    train_parser.add_argument("--resume", action="store_true", help="resume from the manifest checkpoint")
    train_parser.add_argument("--iterations", type=int, default=500, help="iterations for each resume step")
    train_parser.add_argument("--dry-run", action="store_true")

    export_parser = sub.add_parser("export", help="export latest checkpoints to normalized ONNX")
    export_parser.add_argument("--skill", choices=names, default="all")
    export_parser.add_argument("--dry-run", action="store_true")

    for command in ("validate", "demo"):
        demo_parser = sub.add_parser(command)
        demo_parser.add_argument("--skill", choices=names, default="all")
        demo_parser.add_argument("--policy-dir", default=None)
        demo_parser.add_argument("--record", default=None)
        demo_parser.add_argument("--report", default=None)
        demo_parser.add_argument("--viewer", action="store_true")
        demo_parser.add_argument("--width", type=int, default=1280)
        demo_parser.add_argument("--height", type=int, default=720)
        demo_parser.add_argument("--fps", type=int, default=30)
        demo_parser.add_argument("--max-seconds", type=float, default=60.0)

    pipeline_parser = sub.add_parser("pipeline", help="smoke-test, train, export and validate")
    pipeline_parser.add_argument("--all", action="store_true", help="run the complete five-skill pipeline")
    pipeline_parser.add_argument("--smoke", action="store_true", help="only run the 64-env smoke tests")
    pipeline_parser.add_argument("--online", action="store_true")
    pipeline_parser.add_argument(
        "--until-valid",
        action="store_true",
        help="resume each unfinished skill in 500-iteration steps until validation succeeds or budgets are exhausted",
    )
    pipeline_parser.add_argument("--iterations", type=int, default=500, help="iterations per automatic resume step")
    pipeline_parser.add_argument("--dry-run", action="store_true")
    return root


def main() -> int:
    args = parser().parse_args()
    specs = load_specs()
    if args.command == "train":
        train(
            _selected_specs(specs, args.skill),
            args.smoke,
            args.online,
            args.dry_run,
            resume=args.resume,
            iteration_increment=args.iterations,
        )
        return 0
    if args.command == "export":
        export(_selected_specs(specs, args.skill), args.dry_run)
        return 0
    if args.command in {"validate", "demo"}:
        if args.skill not in {"all", "walking"}:
            raise SystemExit("validate/demo support --skill walking or --skill all")
        selected = list(specs.values()) if args.skill == "all" else [specs["walking"]]
        return validate_and_demo(args, selected)
    selected = list(specs.values())
    train(selected, smoke=args.smoke, online=args.online, dry_run=args.dry_run)
    if args.smoke:
        return 0
    export(selected, dry_run=args.dry_run)
    if args.dry_run:
        return 0
    demo_args = argparse.Namespace(
        record=None,
        report=str(ARTIFACTS / "reports" / "mission.json"),
        viewer=False,
        width=1280,
        height=720,
        fps=30,
        max_seconds=60.0,
    )
    result = validate_and_demo(demo_args, selected)
    if result == 0 or not args.until_valid:
        return result

    while True:
        manifest = _load_manifest()
        entries = manifest.get("policies", {})
        assert isinstance(entries, dict)
        unfinished = []
        for spec in selected:
            entry = entries.get(spec.name, {})
            completed = int(entry.get("iterations", 0)) if isinstance(entry, dict) else 0
            if completed < spec.max_iterations:
                unfinished.append(spec)
        if not unfinished:
            print("Validation is still failing and all skill budgets are exhausted.")
            return result
        train(
            unfinished,
            smoke=False,
            online=args.online,
            dry_run=False,
            resume=True,
            iteration_increment=args.iterations,
        )
        export(selected, dry_run=False)
        result = validate_and_demo(demo_args, selected)
        if result == 0:
            return 0


if __name__ == "__main__":
    raise SystemExit(main())
