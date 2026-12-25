"""Configuration-driven, seed-complete locomotion experiments and portable data."""
from __future__ import annotations

import csv
import hashlib
import json
import platform
import subprocess
import time
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import yaml

from openmotion.runtime import RobotSession, make_controller, project_root, resolve_model


def load_config(path: str | Path) -> dict:
    with Path(path).open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    return validate_config(config)


def _validate_config_v1(config: dict) -> dict:
    if not isinstance(config, dict) or config.get("schema_version") != 1:
        raise ValueError("Experiment config requires schema_version: 1")
    unknown = set(config) - {"schema_version", "name", "plugins", "robots", "controllers", "simulation", "evaluation"}
    if unknown:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")
    if not config.get("robots") or not config.get("controllers"):
        raise ValueError("At least one robot and controller is required")
    plugins = config.get("plugins", [])
    if not isinstance(plugins, list) or any(not isinstance(path, str) or not path.strip() for path in plugins):
        raise ValueError("plugins must be a list of non-empty Python file paths")
    allowed = {
        "robots": {"id", "model_path", "controller_parameters"},
        "controllers": {"id", "parameters"},
        "simulation": {"dt", "settle_time", "reset_mode"},
        "evaluation": {"task", "duration_s", "seeds", "joint_noise_std", "stop_on_fall",
                       "max_tilt_rad", "min_forward_height_ratio"},
    }
    for kind in ("robots", "controllers"):
        entries = config[kind]
        if not isinstance(entries, list) or any(not isinstance(e, dict) or not isinstance(e.get("id"), str) for e in entries):
            raise ValueError(f"{kind} must be a list of mappings with string ids")
        if len({e["id"] for e in entries}) != len(entries):
            raise ValueError(f"Duplicate {kind} ids; use separate experiment configs for parameter sweeps")
        for entry in entries:
            if set(entry) - allowed[kind]:
                raise ValueError(f"Unknown {kind} keys: {sorted(set(entry) - allowed[kind])}")
    for kind in ("simulation", "evaluation"):
        entry = config.get(kind, {})
        if not isinstance(entry, dict) or set(entry) - allowed[kind]:
            raise ValueError(f"Unknown or invalid {kind} configuration")
    evaluation = config.get("evaluation", {})
    seeds = evaluation.get("seeds", [0])
    if not seeds or any(type(seed) is not int for seed in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be distinct integers")
    duration = float(evaluation.get("duration_s", 3.0))
    dt = float(config.get("simulation", {}).get("dt", 0.005))
    if not np.isfinite(duration) or not np.isfinite(dt) or duration < dt or dt <= 0:
        raise ValueError("duration_s and dt must be finite, with duration_s >= dt > 0")
    if not np.isclose(duration / dt, round(duration / dt)):
        raise ValueError("duration_s must be an integer multiple of simulation.dt")
    if evaluation.get("task", "walk") not in {"stand", "walk"}:
        raise ValueError("evaluation.task must be stand or walk")
    for name, default in (("joint_noise_std", 0.), ("min_forward_height_ratio", .5), ("max_tilt_rad", .6)):
        value = float(evaluation.get(name, default))
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative")
    if config.get("simulation", {}).get("reset_mode", "grounded") not in {"grounded", "native_keyframe"}:
        raise ValueError("simulation.reset_mode must be grounded or native_keyframe")
    settle = float(config.get("simulation", {}).get("settle_time", .3))
    if not np.isfinite(settle) or settle < 0:
        raise ValueError("settle_time must be finite and non-negative")
    if not isinstance(evaluation.get("stop_on_fall", True), bool):
        raise ValueError("stop_on_fall must be boolean")
    return config


def validate_config(config: dict) -> dict:
    """Validate schema 1 in place or dispatch schema 2 to its strict validator."""
    if not isinstance(config, dict):
        raise ValueError("Experiment config must be a mapping")
    version = config.get("schema_version")
    if version == 1 and not isinstance(version, bool):
        return _validate_config_v1(config)
    if version == 2 and not isinstance(version, bool):
        from openmotion.experiments_v2 import validate_config_v2
        return validate_config_v2(config)
    raise ValueError("Experiment config requires schema_version: 1 or 2")


def compiled_model_sha256(robot: RobotSession) -> str:
    """Hash compiled dynamics and assets, including XML includes and mesh buffers."""
    mujoco = robot.env.mujoco
    buffer = np.zeros(mujoco.mj_sizeModel(robot.env.model), dtype=np.uint8)
    mujoco.mj_saveModel(robot.env.model, buffer=buffer)
    return hashlib.sha256(buffer.tobytes()).hexdigest()


def _versions() -> dict:
    versions = {"python": platform.python_version(), "platform": platform.platform()}
    for name in ("numpy", "mujoco", "PyYAML"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return versions


def _source_identity(root: Path) -> dict:
    identity = {"git_head": None, "git_dirty": None}
    try:
        identity["git_head"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL).strip()
        identity["git_dirty"] = bool(subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=root, text=True, stderr=subprocess.DEVNULL).strip())
    except (OSError, subprocess.CalledProcessError):
        pass
    package = Path(__file__).parent
    identity["python_source_sha256"] = {
        p.relative_to(package).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(package.rglob("*.py"))}
    return identity


def run_one(robot_cfg: dict, controller_cfg: dict, config: dict, seed: int,
            *, root: Path, trace_path: Path) -> dict:
    evaluation = config.get("evaluation", {})
    sim = config.get("simulation", {})
    robot_id, controller_id = robot_cfg["id"], controller_cfg["id"]
    record = {"robot": robot_id, "controller": controller_id, "seed": seed,
              "status": "error", "success": False, "error": None}
    start = time.perf_counter()
    try:
        # Resolve the controller first: unavailable methods must never fall back.
        parameters = dict(controller_cfg.get("parameters", {}))
        parameters.update(robot_cfg.get("controller_parameters", {}).get(controller_id, {}))
        if controller_id == "onnx" and isinstance(parameters.get("spec"), str):
            spec_path = Path(parameters["spec"]).expanduser()
            parameters["spec"] = str(spec_path if spec_path.is_absolute() else root / spec_path)
        controller = make_controller(controller_id, **parameters)
        reset_mode = sim.get("reset_mode", "grounded")
        declared_model = robot_cfg.get("model_path")
        configure = getattr(controller, "configure_robot", None)
        if declared_model is None and callable(configure):
            declared_model = getattr(controller, "provenance", {}).get("model_path")
        path = resolve_model(robot_id, model_path=declared_model, root=root)
        robot = RobotSession(path, name=robot_id, **{k: v for k, v in sim.items() if k != "reset_mode"})
        if callable(configure):
            configure(robot)
        observation = robot.reset(seed=seed, joint_noise_std=float(evaluation.get("joint_noise_std", 0.0)),
                                  reset_mode=reset_mode)
        controller.reset(robot)
        record.update(model_path=str(path), scene_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                      compiled_model_sha256=compiled_model_sha256(robot),
                      parameters=parameters, action_semantics="joint_position_offset_from_home_rad",
                      joint_names=list(robot.joint_names), home=robot.home.tolist(),
                      actuator_contract=robot.actuator_contract,
                      control_dt_s=robot.dt, physics_dt_s=robot.env.model.opt.timestep,
                      reset_mode=robot.reset_mode)
        if hasattr(controller, "provenance"):
            record["controller_provenance"] = controller.provenance
        initial = observation["base_pos"].copy()
        heading = robot.env.data.xmat[robot.env.profile.trunk_body].reshape(3, 3)[:2, 0].copy()
        heading /= max(float(np.linalg.norm(heading)), 1e-12)
        observations = [observation]
        commands = []
        duration = float(evaluation.get("duration_s", 3.0))
        for _ in range(round(duration / robot.dt)):
            command = controller.act(observation)
            commands.append(np.asarray(command.offsets).copy())
            observation = robot.step(command)
            observations.append(observation)
            if not np.isfinite(observation["joint_pos"]).all():
                raise FloatingPointError("Non-finite simulation state")
            if robot.env.metrics().fell and evaluation.get("stop_on_fall", True):
                break
        metrics = asdict(robot.env.metrics())
        metrics["final_xy"] = metrics["final_xy"].tolist()
        delta = observation["base_pos"][:2] - initial[:2]
        forward = float(delta @ heading)
        lateral = float(delta @ np.array([-heading[1], heading[0]]))
        tilt_limit = float(evaluation.get("max_tilt_rad", 0.6))
        minimum = float(evaluation.get("min_forward_height_ratio", 0.5)) * observation["stand_height"]
        task = evaluation.get("task", "walk")
        if task not in {"stand", "walk"}:
            raise ValueError("evaluation.task must be stand or walk")
        success = (not metrics["fell"] and metrics["max_tilt"] < tilt_limit
                   and (task == "stand" or forward >= minimum))
        metrics.update(forward_m=forward, lateral_m=lateral, actual_duration_s=observation["t"])
        np.savez_compressed(trace_path,
                            time_s=np.asarray([o["t"] for o in observations]),
                            base_pos=np.asarray([o["base_pos"] for o in observations]),
                            base_quat_wxyz=np.asarray([o["base_quat"] for o in observations]),
                            joint_pos_rad=np.asarray([o["joint_pos"] for o in observations]),
                            action_offset_rad=np.asarray(commands))
        record.update(status="completed", success=bool(success), metrics=metrics,
                      trace=trace_path.name, task=task, max_tilt_rad=tilt_limit,
                      min_forward_m=minimum)
    except Exception as error:
        record["error"] = f"{type(error).__name__}: {error}"
    record["wall_time_s"] = time.perf_counter() - start
    return record


def run_experiment(config: dict, output: str | Path, *, root: str | Path | None = None) -> dict:
    validate_config(config)
    base = project_root(root)
    if config.get("schema_version") == 2 and not isinstance(
            config.get("schema_version"), bool):
        from openmotion.experiments_v2 import run_experiment_v2
        return run_experiment_v2(config, output, root=base)
    destination = Path(output)
    if destination.exists():
        if not destination.is_dir() or any(destination.iterdir()):
            raise FileExistsError(f"Refusing to overwrite existing experiment: {destination}")
    from openmotion.plugins import load_plugins
    # Refuse an existing bundle before executing plugin code. Import errors also happen
    # before mkdir, so an invalid plugin never leaves a misleading empty run directory.
    plugin_records = load_plugins(config.get("plugins", []), root=base)
    destination.mkdir(parents=True, exist_ok=True)
    frozen = json.dumps(config, sort_keys=True, ensure_ascii=False)
    manifest = {"schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
                "config": config, "config_sha256": hashlib.sha256(frozen.encode()).hexdigest(),
                "versions": _versions(), "source": _source_identity(base),
                "metrics_version": "locomotion-v1", "plugins": plugin_records, "joint_noise_note":
                "Seeds perturb initial actuated joint positions only; zero noise gives deterministic repeats."}
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    rows = []
    seeds = config.get("evaluation", {}).get("seeds", [0])
    with (destination / "runs.jsonl").open("w", encoding="utf-8") as stream:
        for robot in config["robots"]:
            for controller in config["controllers"]:
                for seed in seeds:
                    row = run_one(robot, controller, config, seed, root=base,
                                  trace_path=destination / f"trace_{len(rows):04d}.npz")
                    rows.append(row)
                    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                    stream.flush()
                    print(f"{row['robot']} / {row['controller']} / seed={seed}: "
                          f"{row['status']}, success={row['success']}", flush=True)
    groups = []
    for robot in config["robots"]:
        for controller in config["controllers"]:
            cells = [r for r in rows if r["robot"] == robot["id"] and r["controller"] == controller["id"]]
            complete = [r for r in cells if r["status"] == "completed"]
            groups.append({"robot": robot["id"], "controller": controller["id"],
                           "requested": len(cells), "completed": len(complete),
                           "errors": len(cells) - len(complete),
                           "successes": sum(r["success"] for r in cells),
                           "success_rate_requested": sum(r["success"] for r in cells) / len(cells),
                           "mean_forward_m_completed": float(np.mean([r["metrics"]["forward_m"] for r in complete])) if complete else None,
                           "mean_upright_s_completed": float(np.mean([r["metrics"]["upright_time"] for r in complete])) if complete else None})
    summary = {"schema_version": 1, "runs": len(rows), "groups": groups}
    (destination / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    with (destination / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(groups[0]))
        writer.writeheader()
        writer.writerows(groups)
    return summary
