"""Schema-2 contributed body/controller/task experiments.

This module is an internal helper used by :func:`openmotion.experiments.run_experiment`.
There is no second runner: the CLI and the public experiment API dispatch here only
when the frozen config declares ``schema_version: 2``. Schema 1 stays in
``openmotion.experiments`` unchanged.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import numbers
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import yaml

from openmotion import bodies as bodies_module
from openmotion import runtime as runtime_module
from openmotion import tasks as tasks_module
from openmotion.bodies import BodyDescriptor, build_body_runtime, validate_body_descriptor
from openmotion.experiments import (
    _source_identity,
    _versions,
    compiled_model_sha256,
)
from openmotion.plugins import (
    canonical_task_identity,
    canonical_task_sha256,
    load_plugins,
    plugin_source_bytes,
)
from openmotion.model_assets import capture_xml_model, sha256_file
from openmotion.observations import validate_controller_observation
from openmotion.runtime import (
    apply_controller_resources, list_controllers, make_controller,
    ACTION_UNITS, ACTION_SEMANTICS, normalize_joint_action, check_controller_compatibility,
)
from openmotion.sim.model_identity import semantic_model_sha256
from openmotion.tasks import (
    TERMINATION_ERROR,
    TaskOutcome,
    TaskRunConfig,
    TaskRuntime,
    get_task_record,
    get_task_spec,
    make_task, check_task_controller_compatibility,
)

CONFIG_SCHEMA = 2
MANIFEST_SCHEMA = 2
EVIDENCE_SCHEMA = "openmotion-experiment-evidence-v1"
METRICS_VERSION = "task-v1"

_TOP_KEYS = {"schema_version", "name", "plugins", "robots", "controllers",
             "tasks", "simulation", "evaluation"}
_ROBOT_KEYS = {"id", "body", "controller_parameters"}
_CONTROLLER_KEYS = {"id", "parameters"}
_TASK_KEYS = {"id", "parameters"}
_SIMULATION_KEYS = {"dt", "settle_time"}
_EVALUATION_KEYS = {"duration_s", "seeds", "joint_noise_std", "stop_on_fall"}


# ---------------------------------------------------------------------------
# Config validation
# ---------------------------------------------------------------------------

def _number(value: Any, label: str, *, positive: bool = False,
            nonnegative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{label} must be a finite number, not {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite")
    if positive and number <= 0:
        raise ValueError(f"{label} must be positive")
    if nonnegative and number < 0:
        raise ValueError(f"{label} must be non-negative")
    return number


def _json_value(value: Any, label: str) -> Any:
    """Reject values that cannot be frozen as finite JSON parameters."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"{label} contains a non-finite number")
        return int(value) if isinstance(value, numbers.Integral) else number
    if isinstance(value, list):
        return [_json_value(item, f"{label}[{index}]") for index, item in enumerate(value)]
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str) or not key:
                raise ValueError(f"{label} keys must be non-empty strings")
            out[key] = _json_value(item, f"{label}.{key}")
        return out
    raise ValueError(f"{label} must be finite JSON data, not {type(value).__name__}")


def _params(value: Any, label: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a mapping")
    return _json_value(value, label)

def _ids(entries: Any, kind: str) -> list[dict[str, Any]]:
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{kind} must be a non-empty list")
    seen: set[str] = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError(f"{kind} entries must be mappings")
        entry_id = entry.get("id")
        if not isinstance(entry_id, str) or not entry_id.strip():
            raise ValueError(f"{kind} entries require non-empty string ids")
        if entry_id in seen:
            raise ValueError(f"duplicate {kind} id {entry_id!r}")
        seen.add(entry_id)
    return entries


def validate_config_v2(config: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(config, Mapping):
        raise ValueError("Experiment config must be a mapping")
    config = dict(config)
    if config.get("schema_version") != CONFIG_SCHEMA or isinstance(
            config.get("schema_version"), bool):
        raise ValueError("Schema-2 experiment config requires schema_version: 2")
    unknown = set(config) - _TOP_KEYS
    if unknown:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")
    if "name" in config and not isinstance(config["name"], str):
        raise ValueError("name must be a string")

    plugins = config.get("plugins", [])
    if not isinstance(plugins, list) or any(
            not isinstance(path, str) or not path.strip() for path in plugins):
        raise ValueError("plugins must be a list of non-empty Python file paths")
    if len({str(Path(path).expanduser()) for path in plugins}) != len(plugins):
        raise ValueError("plugins contains duplicate declarations")

    robots = _ids(config.get("robots"), "robots")
    controllers = _ids(config.get("controllers"), "controllers")
    tasks = _ids(config.get("tasks"), "tasks")
    controller_ids = {entry["id"] for entry in controllers}

    for entry in robots:
        if set(entry) - _ROBOT_KEYS:
            raise ValueError(f"Unknown robots keys: {sorted(set(entry) - _ROBOT_KEYS)}")
        if not isinstance(entry.get("body"), str) or not entry["body"].strip():
            raise ValueError("each robot requires a non-empty body descriptor path")
        overrides = entry.get("controller_parameters", {})
        if not isinstance(overrides, Mapping):
            raise ValueError("robot controller_parameters must be a mapping")
        for controller_id, parameters in overrides.items():
            if not isinstance(controller_id, str) or controller_id not in controller_ids:
                raise ValueError(
                    f"robot {entry['id']!r} controller_parameters references unknown "
                    f"controller {controller_id!r}")
            _params(parameters, f"robots[{entry['id']}].controller_parameters[{controller_id}]")
    for entry in controllers:
        if set(entry) - _CONTROLLER_KEYS:
            raise ValueError(f"Unknown controllers keys: {sorted(set(entry) - _CONTROLLER_KEYS)}")
        _params(entry.get("parameters"), f"controllers[{entry['id']}].parameters")
    for entry in tasks:
        if set(entry) - _TASK_KEYS:
            raise ValueError(f"Unknown tasks keys: {sorted(set(entry) - _TASK_KEYS)}")
        _params(entry.get("parameters"), f"tasks[{entry['id']}].parameters")

    simulation = config.get("simulation", {})
    if not isinstance(simulation, Mapping) or set(simulation) - _SIMULATION_KEYS:
        raise ValueError("Unknown or invalid simulation configuration")
    simulation = dict(simulation)
    dt = _number(simulation.get("dt", 0.005), "simulation.dt", positive=True)
    _number(simulation.get("settle_time", 0.3), "simulation.settle_time", nonnegative=True)

    evaluation = config.get("evaluation", {})
    if not isinstance(evaluation, Mapping) or set(evaluation) - _EVALUATION_KEYS:
        raise ValueError("Unknown or invalid evaluation configuration")
    evaluation = dict(evaluation)
    duration = _number(evaluation.get("duration_s", 3.0), "evaluation.duration_s",
                       positive=True)
    if duration < dt:
        raise ValueError("evaluation.duration_s must be >= simulation.dt")
    ratio = duration / dt
    if not math.isclose(ratio, round(ratio), rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError("evaluation.duration_s must be an integer multiple of simulation.dt")
    seeds = evaluation.get("seeds", [0])
    if (not isinstance(seeds, list) or not seeds
            or any(type(seed) is not int for seed in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("seeds must be distinct integers")
    _number(evaluation.get("joint_noise_std", 0.0), "evaluation.joint_noise_std",
            nonnegative=True)
    if not isinstance(evaluation.get("stop_on_fall", True), bool):
        raise ValueError("stop_on_fall must be boolean")
    return config

# ---------------------------------------------------------------------------
# Freezing helpers
# ---------------------------------------------------------------------------

def _sha_json(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _safe_name(value: str) -> str:
    text = "".join(character if character.isalnum() or character in "-_." else "_"
                   for character in value)
    return text or "item"


def _resolve_file(declared: str, root: Path, label: str) -> Path:
    path = Path(declared).expanduser()
    if not path.is_absolute():
        path = root / path
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{label} does not exist: {path}")
    return path


def _read_descriptor(path: Path) -> tuple[BodyDescriptor, bytes]:
    """Read raw descriptor bytes once and validate exactly those bytes."""
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(f"body descriptor must be UTF-8: {path}") from error
    loader = getattr(bodies_module, "_UniqueKeyLoader", yaml.SafeLoader)
    try:
        data = yaml.load(text, Loader=loader)
    except bodies_module.BodyDescriptorError:
        raise
    except yaml.YAMLError as error:
        raise ValueError(f"cannot parse body descriptor {path}: {error}") from error
    body = validate_body_descriptor(data, base_dir=path.parent,
                                    descriptor_sha256=digest)
    if body.descriptor_sha256 != digest:
        raise RuntimeError("descriptor hash differs from the validated bytes")
    return body, raw


def _capture_metadata(capture: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema": capture["schema"],
        "source_scene": capture["source_scene"],
        "source_sha256": capture["source_sha256"],
        "xml_sha256": capture["xml_sha256"],
        "compiled_semantic_sha256": capture["compiled_semantic_sha256"],
        "native_verification": capture["native_verification"],
        "resources": [dict(resource) for resource in capture["resources"]],
        "resource_count": len(capture["resources"]),
        "assets_copied": False,
    }


def _build_preflight(body: BodyDescriptor, simulation: Mapping[str, Any]
                    ) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    dt = _number(simulation.get("dt", 0.005), "simulation.dt", positive=True)
    settle = _number(simulation.get("settle_time", 0.3),
                     "simulation.settle_time", nonnegative=True)
    runtime = build_body_runtime(body, dt=dt, settle_time=settle)
    contract = runtime.contract.as_dict()
    if contract["base_type"] != "floating":
        raise ValueError("contributed experiments require a floating base")
    if contract["source_identity"] != "declared-file-bytes":
        raise ValueError("declared body build did not report declared-file provenance")
    if body.resolved_model_path is None:
        raise ValueError("body descriptor model path could not be resolved")
    capture = capture_xml_model(body.resolved_model_path,
                                key_prefix=f"body:{body.id}", verify_native=True)
    if contract["model_raw_sha256"] != capture["source_sha256"]:
        raise RuntimeError("model bytes changed between build and capture")
    if contract["model_xml_sha256"] != capture["xml_sha256"]:
        raise RuntimeError("captured flattened XML differs from the deployed build")
    if contract["source_compiled_semantic_sha256"] != capture["compiled_semantic_sha256"]:
        raise RuntimeError("captured model compilation differs from the body build")
    return runtime, contract, capture


def _descriptor_entry(robot_cfg: Mapping[str, Any], resolved: Path,
                      body: BodyDescriptor) -> dict[str, Any]:
    return {
        "id": robot_cfg["id"],
        "descriptor_id": body.id,
        "declared_path": robot_cfg["body"],
        "resolved_path": str(resolved),
        "raw_sha256": body.descriptor_sha256,
        "canonical_sha256": body.semantic_sha256,
        "model_path_declared": body.model_path,
        "model_path_resolved": str(body.resolved_model_path) if body.resolved_model_path else None,
        "model_sha256_declared": body.model_sha256,
        "reset_keyframe_declared": body.reset_keyframe,
        "action_joint_names_declared": list(body.action.joint_names),
    }


def _body_row(body_entry: Mapping[str, Any], contract: Mapping[str, Any],
              contract_sha256: str) -> dict[str, Any]:
    return {
        "id": body_entry["id"],
        "descriptor_id": body_entry["descriptor_id"],
        "descriptor_sha256": body_entry["raw_sha256"],
        "descriptor_canonical_sha256": body_entry["canonical_sha256"],
        "descriptor_semantic_sha256": contract["descriptor_semantic_sha256"],
        "model_raw_sha256": contract["model_raw_sha256"],
        "model_xml_sha256": contract["model_xml_sha256"],
        "source_identity": contract["source_identity"],
        "source_compiled_semantic_sha256": contract["source_compiled_semantic_sha256"],
        "deployed_semantic_sha256": contract["deployed_semantic_sha256"],
        "base_type": contract["base_type"],
        "action_type": contract["action_type"],
        "transmission": contract["transmission"],
        "actuation": contract["actuation"],
        "gain_source": contract["gain_source"],
        "joint_names": list(contract["joint_names"]),
        "kp": contract["kp"],
        "kd": contract["kd"],
        "home": list(contract["home"]),
        "reset_source": contract["reset_source"],
        "reset_keyframe": contract["reset_keyframe"],
        "reset_qpos": list(contract["reset_qpos"]),
        "native_timestep": contract["native_timestep"],
        "control_timestep": contract["control_timestep"],
        "physics_timestep": contract["physics_timestep"],
        "physics_substeps": contract["physics_substeps"],
        "contract_sha256": contract_sha256,
    }

def _task_definition(task_cfg: Mapping[str, Any],
                     plugin_records: list[dict[str, Any]]) -> dict[str, Any]:
    task_id = task_cfg["id"]
    parameters = dict(_params(task_cfg.get("parameters"), f"task {task_id} parameters"))
    make_task(task_id, **parameters)
    spec = get_task_spec(task_id)
    record = get_task_record(task_id)
    identity = canonical_task_identity(record)
    canonical_sha = canonical_task_sha256(record)
    plugin = next((item for item in plugin_records
                   if task_id in item.get("registered_tasks", [])), None)
    if plugin is not None:
        implementation = {
            "kind": "plugin",
            "plugin_path": plugin["path"],
            "plugin_sha256": plugin["sha256"],
            "factory_module": record.factory_module,
            "factory_name": record.factory_name,
            "registration_index": record.registration_index,
        }
    else:
        implementation = {
            "kind": "builtin",
            "source_path": "openmotion/tasks.py",
            "source_sha256": sha256_file(Path(tasks_module.__file__)),
            "factory_module": record.factory_module,
            "factory_name": record.factory_name,
            "registration_index": record.registration_index,
        }
    return {
        "id": task_id,
        "spec": spec.as_dict(),
        "record": record.as_dict(),
        "canonical_identity": identity,
        "canonical_sha256": canonical_sha,
        "parameters": parameters,
        "parameters_sha256": _sha_json(parameters),
        "implementation": implementation,
        "plugin_sha256": implementation.get("plugin_sha256"),
        "metrics_version": f"{METRICS_VERSION}:{task_id}:{canonical_sha[:16]}",
    }


def _controller_source(controller_id: str,
                       plugin_records: list[dict[str, Any]]) -> dict[str, Any]:
    plugin = next((item for item in plugin_records
                   if controller_id in item.get("registered_controllers", [])), None)
    if plugin is not None:
        return {
            "kind": "plugin",
            "plugin_path": plugin["path"],
            "plugin_sha256": plugin["sha256"],
        }
    return {
        "kind": "builtin",
        "source_path": "openmotion/runtime.py",
        "source_sha256": sha256_file(Path(runtime_module.__file__)),
    }


def _deployed_identity(robot: Any, contract: Mapping[str, Any]) -> dict[str, Any]:
    """Describe the model and gains actually executed after all setup hooks."""
    model = robot.env.model
    kp = getattr(robot.env, "kp", None)
    kd = getattr(robot.env, "kd", None)
    physics_timestep = float(model.opt.timestep)
    substeps = int(round(float(robot.dt) / physics_timestep)) if physics_timestep > 0 else 0
    semantic = semantic_model_sha256(model)
    adapter_semantic = contract["deployed_semantic_sha256"]
    return {
        "control_timestep": float(robot.dt),
        "physics_timestep": physics_timestep,
        "physics_substeps": substeps,
        "adapter_declared_native_timestep": contract["native_timestep"],
        "compiled_model_sha256": compiled_model_sha256(robot),
        "semantic_model_sha256": semantic,
        "adapter_deployed_semantic_sha256": adapter_semantic,
        "matches_adapter_contract": semantic == adapter_semantic,
        "kp": None if kp is None else [float(value) for value in np.asarray(kp).ravel()],
        "kd": None if kd is None else [float(value) for value in np.asarray(kd).ravel()],
        "joint_names": list(robot.joint_names),
        "home": [float(value) for value in np.asarray(robot.home).ravel()],
        "actual_qpos": [float(value) for value in np.asarray(robot.env.data.qpos).ravel()],
        "actual_qvel": [float(value) for value in np.asarray(robot.env.data.qvel).ravel()],
        "actual_time": float(robot.env.data.time),
    }


def _state_hash(robot: Any) -> str:
    digest = hashlib.sha256()
    data = robot.env.data
    for name in ("qpos", "qvel"):
        array = np.asarray(getattr(data, name), dtype=np.float64)
        digest.update(name.encode("ascii"))
        digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
        digest.update(array.tobytes())
    digest.update(np.float64(data.time).tobytes())
    return digest.hexdigest()


def _trace_array(values: list[Any], dtype: Any = None) -> np.ndarray:
    if not values:
        return np.asarray([], dtype=dtype or np.float64)
    return np.asarray(values, dtype=dtype)


def _controller_command_summary(controller: Any) -> dict[str, Any] | None:
    history = getattr(controller, "command_history", None)
    if history is None:
        return None
    values = np.asarray(history, dtype=float)
    if values.size == 0:
        return {"samples": 0, "all_finite": True}
    if values.ndim != 2:
        raise ValueError("controller command_history must be a 2-D sequence")
    slot = values[:, 0]
    return {
        "samples": int(values.shape[0]),
        "width": int(values.shape[1]),
        "all_finite": bool(np.isfinite(values).all()),
        "slot0_min": float(np.min(slot)),
        "slot0_max": float(np.max(slot)),
        "slot0_unique": int(np.unique(np.round(slot, 12)).size),
    }


def _write_trace(path: Path, observations: list[dict[str, Any]],
                 actions: list[np.ndarray], commands: list[str],
                 steps: int, *, action_mode="position-offset", controls=(), forces=(), targets=(), saturated=(), unclamped_forces=(), force_saturated=()) -> None:
    action_arrays = ({"action_offset_rad": _trace_array(actions)} if action_mode == "position-offset" else {
        "action_trace_schema": np.asarray("openmotion-joint-action-v1"),
        "action_mode": np.asarray(action_mode), "action_unit": np.asarray(ACTION_UNITS[action_mode]),
        "action_values": _trace_array(actions), "actuator_ctrl": _trace_array(controls),
        "joint_actuator_force_Nm": _trace_array(forces),
        "control_target_after_limits": _trace_array(targets),
        "control_saturated": _trace_array(saturated, dtype=bool),
        "unclamped_joint_actuator_force_Nm": _trace_array(unclamped_forces),
        "force_saturated": _trace_array(force_saturated, dtype=bool),
    })
    np.savez_compressed(
        path,
        completed_steps=np.asarray([steps], dtype=np.int64),
        time_s=_trace_array([item["t"] for item in observations]),
        base_pos=_trace_array([item["base_pos"] for item in observations]),
        base_quat_wxyz=_trace_array([item["base_quat"] for item in observations]),
        base_vel=_trace_array([item["base_vel"] for item in observations]),
        joint_pos_rad=_trace_array([item["joint_pos"] for item in observations]),
        joint_vel_rad_s=_trace_array([item["joint_vel"] for item in observations]),
        foot_pos=_trace_array([item["foot_pos"] for item in observations]),
        foot_height=_trace_array([item["foot_height"] for item in observations]),
        stand_height=_trace_array([item["stand_height"] for item in observations]),
        projected_gravity=_trace_array([item["projected_gravity"] for item in observations]),
        **action_arrays,
        task_command_json=_trace_array(commands, dtype=str),
    )

# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def _run_one(robot_cfg: Mapping[str, Any], controller_cfg: Mapping[str, Any],
             task_cfg: Mapping[str, Any], task_definition: Mapping[str, Any],
             body_input: Mapping[str, Any], config: Mapping[str, Any], seed: int,
             *, evidence: Mapping[str, Any], trace_path: Path) -> dict[str, Any]:
    robot_id = robot_cfg["id"]
    controller_id = controller_cfg["id"]
    task_id = task_cfg["id"]
    simulation = config.get("simulation", {})
    evaluation = config.get("evaluation", {})
    controller_parameters = dict(controller_cfg.get("parameters") or {})
    controller_parameters.update(
        (robot_cfg.get("controller_parameters") or {}).get(controller_id) or {})
    if controller_id == "onnx" and isinstance(controller_parameters.get("spec"), str):
        spec_path = Path(controller_parameters["spec"]).expanduser()
        controller_parameters["spec"] = str(
            spec_path if spec_path.is_absolute() else evidence["root"] / spec_path)
    task_parameters = dict(task_definition["parameters"])
    controller_source = _controller_source(controller_id, evidence["plugin_records"])
    body_entry = body_input["entry"]
    contract_sha = body_entry["contract_sha256"]
    record: dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA,
        "robot": robot_id,
        "controller": controller_id,
        "task": task_id,
        "seed": seed,
        "status": "error",
        "success": False,
        "terminal_reason": TERMINATION_ERROR,
        "error": None,
        "error_stage": "setup",
        "reason": "",
        "steps": 0,
        "horizon_steps": 0,
        "metrics": {},
        "metrics_version": task_definition["metrics_version"],
        "controller_parameters": controller_parameters,
        "task_parameters": task_parameters,
        "task_parameters_sha256": task_definition["parameters_sha256"],
        "controller_source": controller_source,
        "task_source": task_definition["implementation"],
        "task_spec": task_definition["spec"],
        "task_record": task_definition["record"],
        "task_canonical_identity": task_definition["canonical_identity"],
        "task_canonical_sha256": task_definition["canonical_sha256"],
        "body": _body_row(body_entry, body_entry["contract"], contract_sha),
        "reset_state_sha256": None,
        "action_semantics": ACTION_SEMANTICS[body_input["action_mode"]],
        "trace": trace_path.name,
        "provenance": {
            "body_descriptor_sha256": body_entry["raw_sha256"],
            "body_capture_sha256": body_entry["capture"]["xml_sha256"],
            "controller": controller_source,
            "task": task_definition["implementation"],
            "plugins": sorted({
                item["sha256"] for item in evidence["plugin_records"]
                if controller_id in item.get("registered_controllers", [])
                or task_id in item.get("registered_tasks", [])
            }),
        },
    }
    if body_input["action_mode"] != "position-offset":
        mode = body_input["action_mode"]
        record["action_contract"] = {"schema": "openmotion-joint-action-v1", "action_mode": mode,
            "action_unit": ACTION_UNITS[mode], "joint_names": list(body_entry["contract"]["joint_names"]),
            "control_dt": body_entry["contract"]["control_timestep"], "hold": "constant-through-physics-substeps"}
    observations: list[dict[str, Any]] = []
    actions: list[np.ndarray] = []
    controls: list[np.ndarray] = []
    forces: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    saturated: list[np.ndarray] = []
    unclamped_forces: list[np.ndarray] = []
    force_saturated: list[np.ndarray] = []
    commands: list[str] = []
    steps = 0
    horizon_steps = 0
    stage = "setup"
    start = time.perf_counter()
    outcome: TaskOutcome | None = None
    try:
        controller = make_controller(controller_id, **controller_parameters)
        controller_resource_bindings = dict(
            (evidence.get("controller_bindings") or {}).get(controller_id) or {})
        controller_resources = apply_controller_resources(
            controller, controller_resource_bindings, controller_id=controller_id,
            require_bound=bool(evidence.get("require_controller_bindings")))
        record["controller_resources"] = controller_resources["requirements"]
        record["controller_resource_provenance"] = controller_resources
        if body_input.get("bound"):
            body_runtime = build_body_runtime(
                body_input["descriptor"],
                dt=float(simulation.get("dt", 0.005)),
                settle_time=float(simulation.get("settle_time", 0.3)),
                model_xml=body_input["capture"].get("xml"),
                model_assets=body_input["capture"].get("assets"))
            actual_contract = body_runtime.contract.as_dict()
            _verify_bound_contract(actual_contract, body_entry["contract"], robot_id)
            contract = dict(body_entry["contract"])
            row_contract_sha = body_entry["contract_sha256"]
        else:
            body_runtime = build_body_runtime(
                body_input["descriptor"],
                dt=float(simulation.get("dt", 0.005)),
                settle_time=float(simulation.get("settle_time", 0.3)))
            contract = body_runtime.contract.as_dict()
            row_contract_sha = _sha_json(contract)
        if (contract["deployed_semantic_sha256"]
                != body_entry["contract"]["deployed_semantic_sha256"]):
            raise RuntimeError("per-run deployed dynamics differ from the frozen body")
        if contract_sha != row_contract_sha:
            raise RuntimeError("per-run body contract differs from the frozen body")
        if contract["base_type"] != "floating":
            raise ValueError("contributed experiments require a floating base")
        record["body"] = _body_row(body_entry, contract, row_contract_sha)
        robot = body_runtime.session
        entry = next(item for item in list_controllers() if item.key == controller_id)
        action_contract = check_controller_compatibility(controller, robot, registered_mode=entry.action_mode)
        if robot.action_mode != "position-offset":
            record["action_contract"] = {"schema": "openmotion-joint-action-v1", **action_contract,
                                         "hold": "constant-through-physics-substeps"}
        task_runtime = TaskRuntime.from_registry(
            task_id,
            config=TaskRunConfig(
                duration_s=float(evaluation.get("duration_s", 3.0)),
                stop_on_fall=bool(evaluation.get("stop_on_fall", True)),
                seed=seed,
                joint_noise_std=float(evaluation.get("joint_noise_std", 0.0)),
            ),
            **task_parameters)
        horizon_steps = task_runtime.horizon_steps(robot)
        record["horizon_steps"] = horizon_steps
        observation = task_runtime.setup(robot, controller)
        stage = "runtime"
        observations.append(observation)
        record["deployed_after_setup"] = _deployed_identity(robot, contract)
        required_observation_spec = getattr(controller, "required_observation_spec", None)
        if required_observation_spec is not None:
            record["required_observation_spec"] = required_observation_spec.to_dict()
            record["available_observation_spec"] = robot.observation_spec.to_dict()
        record["reset_state_sha256"] = _state_hash(robot)
        if hasattr(controller, "provenance"):
            record["controller_provenance"] = controller.provenance
        terminal_reason = "horizon"
        reason = "requested_horizon"
        for step in range(horizon_steps):
            controller_observation, command = task_runtime.enrich_observation(
                observation, step)
            validate_controller_observation(controller, controller_observation)
            action = controller.act(controller_observation)
            observation = robot.step(action)
            steps = step + 1
            observations.append(observation)
            typed_action = normalize_joint_action(action)
            actions.append(np.asarray(typed_action.values, dtype=np.float64).copy())
            if typed_action.mode != "position-offset":
                controls.append(robot.last_action["ctrl"])
                forces.append(robot.last_action["joint_force"])
                targets.append(robot.last_action["control_target_after_limits"])
                saturated.append(robot.last_action["control_saturated"])
                unclamped_forces.append(robot.last_action["unclamped_joint_force"])
                force_saturated.append(robot.last_action["force_saturated"])
            commands.append(
                json.dumps(command.as_dict(), sort_keys=True, ensure_ascii=False)
                if command is not None else "null")
            result = task_runtime.after_step(robot, observation, step)
            if result.terminal:
                terminal_reason = result.terminal_reason
                reason = result.reason
                break
        command_summary = _controller_command_summary(controller)
        if command_summary is not None:
            record["controller_command_summary"] = command_summary
        outcome = task_runtime.finalize_episode(
            robot, observation, terminal_reason=terminal_reason,
            steps=steps, reason=reason)
    except Exception as error:
        outcome = TaskOutcome(
            task_id=task_id,
            terminal_reason=TERMINATION_ERROR,
            success=False,
            metrics={},
            steps=steps,
            horizon_steps=horizon_steps,
            reason="setup_error" if stage == "setup" else "runtime_error",
            error=f"{type(error).__name__}: {error}",
            error_stage=stage,
        )
    finally:
        _write_trace(trace_path, observations, actions, commands, steps,
                     action_mode=body_input["action_mode"], controls=controls, forces=forces,
                     targets=targets, saturated=saturated, unclamped_forces=unclamped_forces,
                     force_saturated=force_saturated)

    record.update(
        status="error" if outcome.terminal_reason == TERMINATION_ERROR else "completed",
        success=bool(outcome.success),
        terminal_reason=outcome.terminal_reason,
        error=outcome.error,
        error_stage=(outcome.error_stage if outcome.terminal_reason == TERMINATION_ERROR
                     else None),
        reason=outcome.reason,
        steps=int(outcome.steps),
        horizon_steps=int(outcome.horizon_steps),
        metrics=dict(outcome.metrics),
    )
    record["wall_time_s"] = time.perf_counter() - start
    return record

def _write_evidence(destination: Path, body_inputs: list[dict[str, Any]],
                    plugin_records: list[dict[str, Any]], root: Path
                    ) -> dict[str, Any]:
    evidence_root = destination / "evidence"
    (evidence_root / "bodies").mkdir(parents=True)
    (evidence_root / "plugins").mkdir(parents=True)
    (evidence_root / "models").mkdir(parents=True)
    body_evidence: dict[str, Any] = {}
    for body_input in body_inputs:
        robot_id = body_input["entry"]["id"]
        name = _safe_name(robot_id)
        suffix = Path(body_input["resolved"]).suffix or ".descriptor"
        descriptor_path = evidence_root / "bodies" / f"{name}{suffix}"
        descriptor_path.write_bytes(body_input["raw"])
        model_root = evidence_root / "models" / name
        model_root.mkdir(parents=True)
        (model_root / "model.xml").write_bytes(
            body_input["capture"]["xml"].encode("utf-8"))
        resources = [dict(resource) for resource in body_input["capture"]["resources"]]
        (model_root / "resources.json").write_text(
            json.dumps(resources, indent=2, ensure_ascii=False), encoding="utf-8")
        capture_metadata = _capture_metadata(body_input["capture"])
        (model_root / "capture.json").write_text(
            json.dumps(capture_metadata, indent=2, ensure_ascii=False),
            encoding="utf-8")
        body_evidence[robot_id] = {
            "descriptor": {
                "declared_path": body_input["entry"]["declared_path"],
                "resolved_path": body_input["entry"]["resolved_path"],
                "sha256": body_input["entry"]["raw_sha256"],
                "evidence_path": descriptor_path.relative_to(destination).as_posix(),
            },
            "model": {
                "source_scene": body_input["capture"]["source_scene"],
                "source_sha256": body_input["capture"]["source_sha256"],
                "xml_sha256": body_input["capture"]["xml_sha256"],
                "xml_evidence_path": (model_root / "model.xml").relative_to(
                    destination).as_posix(),
                "resources_evidence_path": (model_root / "resources.json").relative_to(
                    destination).as_posix(),
                "capture_evidence_path": (model_root / "capture.json").relative_to(
                    destination).as_posix(),
                "assets_copied": False,
            },
        }

    plugin_evidence: list[dict[str, Any]] = []
    for declared, record in zip(
            [item["declared_path"] for item in plugin_records], plugin_records):
        source = plugin_source_bytes(declared, root=root)
        digest = hashlib.sha256(source).hexdigest()
        if digest != record["sha256"]:
            raise RuntimeError("plugin evidence bytes differ from executed bytes")
        path = evidence_root / "plugins" / f"{digest}.py"
        path.write_bytes(source)
        plugin_evidence.append({
            "declared_path": declared,
            "resolved_path": record["path"],
            "sha256": digest,
            "evidence_path": path.relative_to(destination).as_posix(),
        })
    index = {
        "schema": EVIDENCE_SCHEMA,
        "bodies": body_evidence,
        "plugins": plugin_evidence,
    }
    (evidence_root / "evidence.json").write_text(
        json.dumps(index, indent=2, ensure_ascii=False), encoding="utf-8")
    return index

_BOUND_CONTRACT_FIELDS = (
    "descriptor_sha256", "descriptor_semantic_sha256", "model_xml_sha256",
    "source_compiled_semantic_sha256", "deployed_semantic_sha256", "base_type",
    "action_type", "transmission", "actuation", "actuator_contract", "gain_source",
    "joint_names", "kp", "kd", "home", "reset_source", "reset_keyframe",
    "reset_qpos", "native_timestep", "control_timestep", "physics_timestep",
    "physics_substeps", "actuator_names", "actuators", "stand_hip_height",
    "session_dt", "session_timestep",
)


def _verify_bound_contract(actual: Mapping[str, Any], expected: Mapping[str, Any],
                           robot_id: str) -> None:
    fields = _BOUND_CONTRACT_FIELDS + (("action_unit", "action_hold") if expected.get("action_type") != "joint-position-offset" else ())
    for field in fields:
        if field not in expected:
            continue
        if json.dumps(actual.get(field), sort_keys=True, ensure_ascii=False,
                      allow_nan=False, separators=(",", ":")) != json.dumps(
                          expected.get(field), sort_keys=True, ensure_ascii=False,
                          allow_nan=False, separators=(",", ":")):
            raise ValueError(
                f"bound body {robot_id!r} contract field {field} differs from evidence")

def run_experiment_v2(config: Mapping[str, Any], output: str | Path, *,
                      root: str | Path | None = None,
                      body_bindings: Mapping[str, Mapping[str, Any]] | None = None,
                      controller_bindings: Mapping[str, Mapping[str, str | Path]] | None = None,
                      require_controller_bindings: bool = False) -> dict[str, Any]:
    """Run one frozen schema-2 matrix. Callers already validated the config.

    ``controller_bindings`` maps controller ids to exact-key resource paths.
    They are verified and passed to ``bind_resources`` before controller reset.
    The frozen config and controller_parameters bytes/meaning are unchanged.
    """
    config = dict(config)
    validate_config_v2(config)
    if type(require_controller_bindings) is not bool:
        raise ValueError("require_controller_bindings must be boolean")
    controller_bindings = {
        str(controller_id): dict(paths)
        for controller_id, paths in dict(controller_bindings or {}).items()
    }
    base = Path(root).expanduser().resolve() if root is not None else Path.cwd().resolve()
    controller_ids = {entry["id"] for entry in config["controllers"]}
    unknown_controllers = sorted(set(controller_bindings) - controller_ids)
    if unknown_controllers:
        raise ValueError(
            f"controller_bindings contains unknown controllers: {unknown_controllers}")
    destination = Path(output)
    if destination.exists():
        if not destination.is_dir() or any(destination.iterdir()):
            raise FileExistsError(f"Refusing to overwrite existing experiment: {destination}")

    simulation = config.get("simulation", {})
    declared_plugins = list(config.get("plugins", []))
    bindings = dict(body_bindings or {})
    robot_ids = {robot["id"] for robot in config["robots"]}
    unknown_bindings = sorted(set(bindings) - robot_ids)
    if unknown_bindings:
        raise ValueError(f"body_bindings contains unknown robots: {unknown_bindings}")
    # Resolve descriptors and freeze their exact bytes before any plugin executes.
    body_inputs: list[dict[str, Any]] = []
    body_by_robot: dict[str, dict[str, Any]] = {}
    for robot_cfg in config["robots"]:
        robot_id = robot_cfg["id"]
        binding = bindings.get(robot_id)
        if binding is not None:
            required = {"descriptor", "descriptor_bytes", "capture", "contract"}
            if set(binding) != required:
                raise ValueError(
                    f"body binding for {robot_id!r} must have {sorted(required)}")
            resolved = _resolve_file(robot_cfg["body"], base,
                                     f"robot {robot_id} body descriptor")
            descriptor = binding["descriptor"]
            raw = binding["descriptor_bytes"]
            capture = binding["capture"]
            contract = dict(binding["contract"])
            if not isinstance(descriptor, BodyDescriptor) or not isinstance(raw, bytes):
                raise ValueError(f"body binding for {robot_id!r} has invalid descriptor bytes")
            if not isinstance(capture, Mapping) or not isinstance(contract, Mapping):
                raise ValueError(f"body binding for {robot_id!r} has invalid capture/contract")
            entry = _descriptor_entry(robot_cfg, resolved, descriptor)
            if hashlib.sha256(raw).hexdigest() != entry["raw_sha256"]:
                raise ValueError(f"body binding for {robot_id!r} descriptor bytes changed")
            actual_runtime = build_body_runtime(
                descriptor, dt=float(simulation.get("dt", 0.005)),
                settle_time=float(simulation.get("settle_time", 0.3)),
                model_xml=capture.get("xml"), model_assets=capture.get("assets"))
            _verify_bound_contract(actual_runtime.contract.as_dict(), contract, robot_id)
            entry.update({
                "contract": contract,
                "contract_sha256": _sha_json(contract),
                "capture": _capture_metadata(capture),
            })
            body_input = {
                "entry": entry,
                "resolved": resolved,
                "descriptor": descriptor,
                "raw": raw,
                "capture": capture,
                "bound": True,
            }
        else:
            resolved = _resolve_file(robot_cfg["body"], base,
                                     f"robot {robot_id} body descriptor")
            descriptor, raw = _read_descriptor(resolved)
            runtime, contract, capture = _build_preflight(descriptor, simulation)
            entry = _descriptor_entry(robot_cfg, resolved, descriptor)
            entry.update({
                "contract": contract,
                "contract_sha256": _sha_json(contract),
                "capture": _capture_metadata(capture),
            })
            body_input = {
                "entry": entry,
                "resolved": resolved,
                "descriptor": descriptor,
                "raw": raw,
                "capture": capture,
            }
        body_input["action_mode"] = {"joint-position-offset": "position-offset", "joint-torque": "torque",
                                     "joint-velocity": "velocity"}[descriptor.action.type]
        body_input["preflight_session"] = actual_runtime.session if binding is not None else runtime.session
        body_inputs.append(body_input)
        body_by_robot[robot_id] = body_input

    plugin_records = load_plugins(declared_plugins, root=base, record_schema=2)
    for declared, record in zip(declared_plugins, plugin_records):
        record["declared_path"] = declared

    available_controllers = {entry.key for entry in list_controllers()}
    for controller_cfg in config["controllers"]:
        if controller_cfg["id"] not in available_controllers:
            raise ValueError(
                f"controller {controller_cfg['id']!r} is not registered; "
                "declare its plugin in the config")
    task_definitions = [
        _task_definition(task_cfg, plugin_records) for task_cfg in config["tasks"]]

    # Pairwise mode/joint/timing/task validation before reset, settling or output.
    # Constructors may load declared policy assets; validators must not mutate or step.
    registered = {entry.key: entry for entry in list_controllers()}
    for robot_cfg in config["robots"]:
        body_input = body_by_robot[robot_cfg["id"]]
        robot = body_input["preflight_session"]
        for controller_cfg in config["controllers"]:
            parameters = dict(controller_cfg.get("parameters") or {})
            parameters.update((robot_cfg.get("controller_parameters") or {}).get(controller_cfg["id"]) or {})
            if controller_cfg["id"] == "onnx" and isinstance(parameters.get("spec"), str):
                parameters["spec"] = str((base / parameters["spec"]).resolve())
            controller = make_controller(controller_cfg["id"], **parameters)
            apply_controller_resources(controller, controller_bindings.get(controller_cfg["id"]),
                                       controller_id=controller_cfg["id"], require_bound=require_controller_bindings)
            before_time = float(robot.env.data.time)
            before_model = semantic_model_sha256(robot.env.model)
            before_state = _state_hash(robot)
            check_controller_compatibility(controller, robot, registered_mode=registered[controller_cfg["id"]].action_mode)
            if robot.action_mode != "position-offset":
                for task_cfg in config["tasks"]:
                    check_task_controller_compatibility(get_task_spec(task_cfg["id"]), controller)
            if (float(robot.env.data.time) != before_time or _state_hash(robot) != before_state
                    or semantic_model_sha256(robot.env.model) != before_model):
                raise ValueError("Controller compatibility validation mutated the preflight model/state")

    destination.mkdir(parents=True, exist_ok=True)
    evidence = {
        "root": base,
        "plugin_records": plugin_records,
        "plugin_declarations": declared_plugins,
        "controller_bindings": controller_bindings,
        "require_controller_bindings": require_controller_bindings,
    }
    evidence_index = _write_evidence(destination, body_inputs, plugin_records, base)
    for item in plugin_records:
        match = next(record for record in evidence_index["plugins"]
                     if record["resolved_path"] == item["path"])
        item["evidence_path"] = match["evidence_path"]
    for body_input in body_inputs:
        body_input["entry"]["evidence"] = evidence_index["bodies"][body_input["entry"]["id"]]
    evidence_index["root"] = str(base)

    frozen = json.dumps(config, sort_keys=True, ensure_ascii=False, allow_nan=False)
    manifest = {
        "schema_version": MANIFEST_SCHEMA,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "name": config.get("name"),
        "config": config,
        "config_sha256": hashlib.sha256(frozen.encode("utf-8")).hexdigest(),
        "versions": _versions(),
        "source": _source_identity(base),
        "metrics_version": METRICS_VERSION,
        "plugins": plugin_records,
        "bodies": [item["entry"] for item in body_inputs],
        "tasks": task_definitions,
        "evidence": {
            "schema": EVIDENCE_SCHEMA,
            "index_path": "evidence/evidence.json",
            "bodies": evidence_index["bodies"],
            "plugins": evidence_index["plugins"],
        },
        "joint_noise_note": (
            "Seeds perturb initial actuated joint positions only; zero noise gives "
            "deterministic repeats."),
    }
    (destination / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8")

    rows: list[dict[str, Any]] = []
    seeds = list(config.get("evaluation", {}).get("seeds", [0]))
    with (destination / "runs.jsonl").open("w", encoding="utf-8") as stream:
        for robot_cfg in config["robots"]:
            for controller_cfg in config["controllers"]:
                for task_cfg, task_definition in zip(config["tasks"], task_definitions):
                    for seed in seeds:
                        trace_path = destination / f"trace_{len(rows):04d}.npz"
                        row = _run_one(
                            robot_cfg, controller_cfg, task_cfg, task_definition,
                            body_by_robot[robot_cfg["id"]], config, seed,
                            evidence=evidence, trace_path=trace_path)
                        rows.append(row)
                        stream.write(json.dumps(row, ensure_ascii=False,
                                                allow_nan=False) + "\n")
                        stream.flush()
                        print(f"{row['robot']} / {row['controller']} / "
                              f"{row['task']} / seed={seed}: {row['status']}, "
                              f"terminal={row['terminal_reason']}, "
                              f"success={row['success']}", flush=True)

    groups: list[dict[str, Any]] = []
    for robot_cfg in config["robots"]:
        for controller_cfg in config["controllers"]:
            for task_cfg in config["tasks"]:
                cells = [row for row in rows
                         if row["robot"] == robot_cfg["id"]
                         and row["controller"] == controller_cfg["id"]
                         and row["task"] == task_cfg["id"]]
                complete = [row for row in cells if row["status"] == "completed"]
                terminals: dict[str, int] = {}
                for row in cells:
                    terminals[row["terminal_reason"]] = terminals.get(
                        row["terminal_reason"], 0) + 1
                groups.append({
                    "robot": robot_cfg["id"],
                    "controller": controller_cfg["id"],
                    "task": task_cfg["id"],
                    "metrics_version": cells[0]["metrics_version"],
                    "requested": len(cells),
                    "completed": len(complete),
                    "errors": len(cells) - len(complete),
                    "successes": sum(bool(row["success"]) for row in cells),
                    "success_rate_requested": (
                        sum(bool(row["success"]) for row in cells) / len(cells)),
                    "terminal_reasons": terminals,
                })
    summary = {"schema_version": MANIFEST_SCHEMA, "runs": len(rows), "groups": groups}
    (destination / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8")
    fields = ["robot", "controller", "task", "metrics_version", "requested",
              "completed", "errors", "successes", "success_rate_requested",
              "terminal_reasons"]
    with (destination / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for group in groups:
            row = dict(group)
            row["terminal_reasons"] = json.dumps(row["terminal_reasons"], sort_keys=True)
            writer.writerow(row)
    return summary
