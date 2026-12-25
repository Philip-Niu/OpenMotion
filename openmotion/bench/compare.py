"""Strict, offline comparison of completed OpenMotion experiment artifacts.

The loader reads manifest.json and runs.jsonl only; it never trusts the
aggregate summary and never runs a simulation. Two artifact families are
understood:

* experiment-v1 -- the schema written by openmotion run.
* experiment-v2 -- the strict contributed body/controller/task schema, whose
  manifest has schema_version: 2, a complete robot x controller x task x seed
  matrix and frozen body/task/evidence identities.
* terrain-matrix-v4 -- the row-oriented schema written by
  openmotion.bench.terrain_matrix (the manifest has schema: 4).

Anything else is rejected instead of being guessed at. Comparison keeps every
(robot, controller, terrain, task) group separate, so generic task ids never
masquerade as terrain. Paired deltas are emitted only when the actual
model/scene, reset, time step, horizon, success gates, seed set and metric
version match. Model/scene identity is checked per group and per common seed,
because terrain matrices may legitimately vary it by terrain or rough-terrain
seed. Controller identity and controller parameters are the only fields
deliberately excluded from the compatibility fingerprint. Schema 2 compares
recorded descriptor/model/task/evidence bytes and post-setup deployed identity;
it never reads current source files to replace recorded provenance.
"""
from __future__ import annotations

import csv
import hashlib
import html
import io
import json
import math

import numpy as np
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

SCHEMA_VERSION = 1
SUPPORTED_MANIFEST_SCHEMAS = {1: "experiment-v1", 2: "experiment-v2",
                               4: "terrain-matrix-v4"}
_V2_TERMINAL_REASONS = {"task_success", "task_failure", "physics_fall",
                        "horizon", "error"}
_V2_EVIDENCE_SCHEMA = "openmotion-experiment-evidence-v1"
_REQUIRED_REASON_LIMIT = 12


class CompareError(ValueError):
    """Raised when an experiment artifact is malformed or inconsistent."""


def _reject_constant(token: str):
    raise CompareError(f"non-finite JSON constant {token!r}")


def _no_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise CompareError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _load_json(path: Path, what: str) -> Any:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        raise CompareError(f"cannot read {what} at {path}: {error}") from error
    try:
        return json.loads(text, parse_constant=_reject_constant,
                          object_pairs_hook=_no_duplicate_keys)
    except CompareError:
        raise
    except (ValueError, TypeError) as error:
        raise CompareError(f"invalid JSON in {what} at {path}: {error}") from error


def _finite(value: Any, where: str) -> None:
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return
    if isinstance(value, (int, float)):
        if not math.isfinite(float(value)):
            raise CompareError(f"non-finite number at {where}")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            _finite(item, f"{where}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _finite(item, f"{where}[{index}]")
        return


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _inside(root: Path, candidate: str | Path) -> Path:
    root = root.resolve()
    value = Path(candidate)
    resolved = (root / value).resolve() if not value.is_absolute() else value.resolve()
    try:
        resolved.relative_to(root)
    except ValueError as error:
        raise CompareError(f"artifact path escapes its input directory: {candidate!r}") from error
    return resolved


def _require_mapping(value: Any, where: str) -> dict:
    if not isinstance(value, dict):
        raise CompareError(f"{where} must be a JSON object")
    return value


def _require_int(value: Any, where: str) -> int:
    if type(value) is not int:
        raise CompareError(f"{where} must be an integer")
    return value


def _require_str(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value:
        raise CompareError(f"{where} must be a non-empty string")
    return value


def _require_number(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CompareError(f"{where} must be a finite number")
    if not math.isfinite(float(value)):
        raise CompareError(f"{where} must be finite")
    return float(value)


def _rows_from_jsonl(path: Path) -> list[dict]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise CompareError(f"cannot read runs.jsonl at {path}: {error}") from error
    rows = []
    for number, line in enumerate(lines, 1):
        if not line.strip():
            raise CompareError(f"blank line {number} in runs.jsonl")
        try:
            row = json.loads(line, parse_constant=_reject_constant,
                             object_pairs_hook=_no_duplicate_keys)
        except CompareError:
            raise
        except (ValueError, TypeError) as error:
            raise CompareError(f"invalid JSON on runs.jsonl line {number}: {error}") from error
        _require_mapping(row, f"runs.jsonl line {number}")
        _finite(row, f"runs.jsonl line {number}")
        rows.append(row)
    if not rows:
        raise CompareError("runs.jsonl contains no rows")
    return rows


def _schema_name(manifest: dict) -> tuple[int, str]:
    schema = manifest.get("schema_version", manifest.get("schema"))
    if schema not in SUPPORTED_MANIFEST_SCHEMAS:
        raise CompareError(
            f"unsupported manifest schema {schema!r}; supported schemas: "
            f"{sorted(SUPPORTED_MANIFEST_SCHEMAS)}")
    if schema == 1 and not isinstance(manifest.get("config"), dict):
        raise CompareError("experiment-v1 manifest is missing its frozen config")
    if schema == 2 and not isinstance(manifest.get("config"), dict):
        raise CompareError("experiment-v2 manifest is missing its frozen config")
    if schema == 4 and type(manifest.get("requests")) is not int:
        raise CompareError("terrain-matrix-v4 manifest is missing requests")
    return int(schema), SUPPORTED_MANIFEST_SCHEMAS[schema]


def _expected_v1(config: dict) -> dict[tuple, dict]:
    robots = config.get("robots")
    controllers = config.get("controllers")
    seeds = config.get("evaluation", {}).get("seeds", [0])
    if not isinstance(robots, list) or not robots:
        raise CompareError("manifest config has no robots")
    if not isinstance(controllers, list) or not controllers:
        raise CompareError("manifest config has no controllers")
    for kind, entries in (("robot", robots), ("controller", controllers)):
        ids = [_require_str(_require_mapping(entry, f"manifest {kind}").get("id"),
                            f"manifest {kind} id") for entry in entries]
        if len(set(ids)) != len(ids):
            raise CompareError(f"manifest config has duplicate {kind} ids")
    if config.get("schema_version") != 1:
        raise CompareError("manifest config must have schema_version: 1")
    if not isinstance(seeds, list) or any(type(seed) is not int for seed in seeds):
        raise CompareError("manifest config seeds must be integers")
    if len(set(seeds)) != len(seeds):
        raise CompareError("manifest config has duplicate seeds")
    expected = {}
    for robot in robots:
        robot = _require_mapping(robot, "manifest robot")
        robot_id = _require_str(robot.get("id"), "manifest robot id")
        for controller in controllers:
            controller = _require_mapping(controller, "manifest controller")
            controller_id = _require_str(controller.get("id"), "manifest controller id")
            for seed in seeds:
                expected[(robot_id, controller_id, seed)] = {
                    "robot": robot_id, "controller": controller_id, "seed": seed}
    return expected



_V2_TOP_KEYS = {"schema_version", "name", "plugins", "robots", "controllers",
                "tasks", "simulation", "evaluation"}
_V2_ROBOT_KEYS = {"id", "body", "controller_parameters"}
_V2_CONTROLLER_KEYS = {"id", "parameters"}
_V2_TASK_KEYS = {"id", "parameters"}
_V2_SIMULATION_KEYS = {"dt", "settle_time"}
_V2_EVALUATION_KEYS = {"duration_s", "seeds", "joint_noise_std", "stop_on_fall"}


def _v2_canonical(value: Any) -> str:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise CompareError(f"value is not finite canonical JSON: {error}") from error


def _v2_sha(value: Any) -> str:
    return hashlib.sha256(_v2_canonical(value).encode("utf-8")).hexdigest()


def _require_sha256(value: Any, where: str) -> str:
    if (not isinstance(value, str) or len(value) != 64
            or any(character not in "0123456789abcdefABCDEF" for character in value)):
        raise CompareError(f"{where} must be a 64-character SHA-256 digest")
    return value.lower()


def _v2_ids(entries: Any, kind: str) -> list[dict]:
    if not isinstance(entries, list) or not entries:
        raise CompareError(f"manifest config {kind} must be a non-empty list")
    result = []
    seen = set()
    for entry in entries:
        entry = _require_mapping(entry, f"manifest config {kind} entry")
        entry_id = _require_str(entry.get("id"), f"manifest config {kind} id")
        if entry_id in seen:
            raise CompareError(f"manifest config has duplicate {kind} id {entry_id!r}")
        seen.add(entry_id)
        result.append(entry)
    return result


def _expected_v2(config: dict) -> dict[tuple, dict]:
    """Validate the frozen schema-2 config and expand its complete matrix."""
    if type(config.get("schema_version")) is not int or config.get("schema_version") != 2:
        raise CompareError("experiment-v2 config must have schema_version: 2")
    unknown = set(config) - _V2_TOP_KEYS
    if unknown:
        raise CompareError(f"experiment-v2 config has unknown keys: {sorted(unknown)}")
    robots = _v2_ids(config.get("robots"), "robots")
    controllers = _v2_ids(config.get("controllers"), "controllers")
    tasks = _v2_ids(config.get("tasks"), "tasks")
    controller_ids = {entry["id"] for entry in controllers}
    for entry in robots:
        if set(entry) - _V2_ROBOT_KEYS:
            raise CompareError(f"experiment-v2 robot {entry['id']!r} has unknown keys")
        _require_str(entry.get("body"), f"manifest robot {entry['id']} body")
        overrides = entry.get("controller_parameters", {})
        overrides = _require_mapping(
            overrides, f"manifest robot {entry['id']} controller_parameters")
        for controller_id, parameters in overrides.items():
            if controller_id not in controller_ids:
                raise CompareError(
                    f"manifest robot {entry['id']} controller_parameters references "
                    f"unknown controller {controller_id!r}")
            _finite(_require_mapping(parameters, "controller override parameters"),
                    f"manifest robot {entry['id']} controller_parameters")
    for entry in controllers:
        if set(entry) - _V2_CONTROLLER_KEYS:
            raise CompareError(f"experiment-v2 controller {entry['id']!r} has unknown keys")
        _finite(_require_mapping(entry.get("parameters", {}),
                                f"controller {entry['id']} parameters"),
                f"controller {entry['id']} parameters")
    for entry in tasks:
        if set(entry) - _V2_TASK_KEYS:
            raise CompareError(f"experiment-v2 task {entry['id']!r} has unknown keys")
        _finite(_require_mapping(entry.get("parameters", {}),
                                f"task {entry['id']} parameters"),
                f"task {entry['id']} parameters")
    simulation = _require_mapping(config.get("simulation", {}),
                                  "manifest config simulation")
    if set(simulation) - _V2_SIMULATION_KEYS:
        raise CompareError("experiment-v2 simulation has unknown keys")
    dt = _require_number(simulation.get("dt", 0.005), "simulation.dt")
    settle = _require_number(simulation.get("settle_time", 0.3),
                             "simulation.settle_time")
    if dt <= 0 or settle < 0:
        raise CompareError("simulation.dt must be positive and settle_time non-negative")
    evaluation = _require_mapping(config.get("evaluation", {}),
                                  "manifest config evaluation")
    if set(evaluation) - _V2_EVALUATION_KEYS:
        raise CompareError("experiment-v2 evaluation has unknown keys")
    duration = _require_number(evaluation.get("duration_s", 3.0),
                               "evaluation.duration_s")
    if duration < dt:
        raise CompareError("evaluation.duration_s must be >= simulation.dt")
    ratio = duration / dt
    if not math.isclose(ratio, round(ratio), rel_tol=1e-9, abs_tol=1e-9):
        raise CompareError("evaluation.duration_s must be an integer multiple of dt")
    seeds = evaluation.get("seeds", [0])
    if (not isinstance(seeds, list) or not seeds
            or any(type(seed) is not int for seed in seeds)
            or len(set(seeds)) != len(seeds)):
        raise CompareError("manifest config seeds must be distinct integers")
    noise = _require_number(evaluation.get("joint_noise_std", 0.0),
                            "evaluation.joint_noise_std")
    if noise < 0:
        raise CompareError("evaluation.joint_noise_std must be non-negative")
    if not isinstance(evaluation.get("stop_on_fall", True), bool):
        raise CompareError("evaluation.stop_on_fall must be boolean")
    expected = {}
    for robot in robots:
        for controller in controllers:
            for task in tasks:
                for seed in seeds:
                    key = (robot["id"], controller["id"], task["id"], seed)
                    expected[key] = {"robot": robot["id"],
                                     "controller": controller["id"],
                                     "task": task["id"], "seed": seed}
    return expected


def _v2_verify_file(root: Path, relative: Any, digest: Any, where: str) -> Path:
    relative = _require_str(relative, f"{where} path")
    path = _inside(root, relative)
    if not path.is_file():
        raise CompareError(f"{where} does not exist: {relative!r}")
    declared = _require_sha256(digest, f"{where} sha256")
    if _sha256(path).lower() != declared:
        raise CompareError(f"{where} sha256 does not match its evidence bytes")
    return path


def _v2_load_evidence(root: Path, manifest: dict,
                      robot_ids: set[str]) -> tuple[dict, dict, list]:
    declaration = _require_mapping(manifest.get("evidence"), "manifest.evidence")
    index_relative = _require_str(declaration.get("index_path"),
                                  "manifest.evidence.index_path")
    index_path = _inside(root, index_relative)
    if not index_path.is_file():
        raise CompareError("manifest evidence index is missing")
    index = _require_mapping(_load_json(index_path, "evidence.json"), "evidence.json")
    if index.get("schema") != _V2_EVIDENCE_SCHEMA:
        raise CompareError("evidence.json has an unsupported schema")
    if declaration.get("bodies") != index.get("bodies"):
        raise CompareError("manifest evidence bodies disagree with evidence.json")
    if declaration.get("plugins") != index.get("plugins"):
        raise CompareError("manifest evidence plugins disagree with evidence.json")
    bodies = _require_mapping(index.get("bodies"), "evidence.json bodies")
    plugins = index.get("plugins")
    if not isinstance(plugins, list):
        raise CompareError("evidence.json plugins must be a list")
    if set(bodies) != robot_ids:
        raise CompareError("evidence.json bodies do not match config robot ids")
    for robot_id, record in bodies.items():
        record = _require_mapping(record, f"evidence body {robot_id}")
        descriptor = _require_mapping(record.get("descriptor"),
                                      f"evidence body {robot_id} descriptor")
        model = _require_mapping(record.get("model"),
                                 f"evidence body {robot_id} model")
        _v2_verify_file(root, descriptor.get("evidence_path"), descriptor.get("sha256"),
                        f"evidence body {robot_id} descriptor")
        _v2_verify_file(root, model.get("xml_evidence_path"), model.get("xml_sha256"),
                        f"evidence body {robot_id} model XML")
        for field, label in (("resources_evidence_path", "resources"),
                             ("capture_evidence_path", "capture metadata")):
            path = _inside(root, _require_str(model.get(field),
                                              f"evidence body {robot_id} {label}"))
            if not path.is_file():
                raise CompareError(f"evidence body {robot_id} {label} is missing")
        capture = _require_mapping(
            _load_json(_inside(root, model["capture_evidence_path"]),
                       f"evidence body {robot_id} capture.json"),
            f"evidence body {robot_id} capture.json")
        if capture.get("xml_sha256") != model.get("xml_sha256"):
            raise CompareError(f"evidence body {robot_id} capture XML hash disagrees")
    plugin_shas = set()
    for entry in plugins:
        entry = _require_mapping(entry, "evidence plugin entry")
        digest = _require_sha256(entry.get("sha256"), "evidence plugin sha256")
        _v2_verify_file(root, entry.get("evidence_path"), digest, "evidence plugin")
        plugin_shas.add(digest)
    return index, bodies, plugins


def _v2_load_plugins(manifest: dict, evidence_plugins: list) -> tuple[list, set[str]]:
    records = manifest.get("plugins")
    if not isinstance(records, list):
        raise CompareError("experiment-v2 manifest plugins must be a list")
    evidence_by_sha = {}
    for entry in evidence_plugins:
        digest = entry["sha256"].lower()
        evidence_by_sha[digest] = entry
    plugin_shas = set()
    for record in records:
        record = _require_mapping(record, "manifest plugin record")
        digest = _require_sha256(record.get("sha256"), "manifest plugin sha256")
        evidence_path = _require_str(record.get("evidence_path"),
                                     "manifest plugin evidence_path")
        if digest not in evidence_by_sha:
            raise CompareError("manifest plugin bytes are absent from evidence.json")
        if evidence_by_sha[digest].get("evidence_path") != evidence_path:
            raise CompareError("manifest plugin evidence path disagrees with evidence.json")
        for field in ("registered_controllers", "registered_tasks"):
            values = record.get(field, [])
            if not isinstance(values, list) or any(not isinstance(v, str) for v in values):
                raise CompareError(f"manifest plugin {field} must be strings")
        plugin_shas.add(digest)
    return records, plugin_shas


def _v2_load_bodies(manifest: dict, config: dict, robot_ids: set[str],
                    evidence_bodies: dict) -> dict[str, dict]:
    entries = manifest.get("bodies")
    if not isinstance(entries, list) or len(entries) != len(robot_ids):
        raise CompareError("manifest bodies do not cover the robot matrix")
    result = {}
    for entry in entries:
        entry = _require_mapping(entry, "manifest body entry")
        robot_id = _require_str(entry.get("id"), "manifest body id")
        if robot_id in result:
            raise CompareError(f"duplicate manifest body {robot_id!r}")
        if robot_id not in robot_ids:
            raise CompareError(f"manifest body {robot_id!r} is absent from the config")
        declared = next(robot["body"] for robot in config["robots"]
                        if robot["id"] == robot_id)
        if entry.get("declared_path") != declared:
            raise CompareError(
                f"manifest body {robot_id} declared path disagrees with the config")
        _require_str(entry.get("descriptor_id"), f"body {robot_id} descriptor id")
        for field in ("raw_sha256", "canonical_sha256"):
            _require_sha256(entry.get(field), f"body {robot_id} {field}")
        contract = _require_mapping(entry.get("contract"), f"body {robot_id} contract")
        contract_sha = _require_sha256(entry.get("contract_sha256"),
                                       f"body {robot_id} contract_sha256")
        if _v2_sha(contract) != contract_sha:
            raise CompareError(f"body {robot_id} contract hash does not match its contract")
        for field in ("descriptor_semantic_sha256", "source_compiled_semantic_sha256",
                      "deployed_semantic_sha256", "model_xml_sha256",
                      "model_raw_sha256"):
            if contract.get(field) is not None:
                _require_sha256(contract.get(field), f"body {robot_id} {field}")
        _finite(contract, f"manifest body {robot_id} contract")
        evidence = _require_mapping(entry.get("evidence"), f"body {robot_id} evidence")
        descriptor = _require_mapping(evidence.get("descriptor"),
                                      f"body {robot_id} descriptor evidence")
        model = _require_mapping(evidence.get("model"), f"body {robot_id} model evidence")
        if descriptor.get("sha256") != entry.get("raw_sha256"):
            raise CompareError(f"body {robot_id} descriptor evidence hash disagrees")
        if model.get("xml_sha256") != contract.get("model_xml_sha256"):
            raise CompareError(f"body {robot_id} model evidence hash disagrees")
        capture = _require_mapping(entry.get("capture"), f"body {robot_id} capture")
        if capture.get("xml_sha256") != contract.get("model_xml_sha256"):
            raise CompareError(f"body {robot_id} capture hash disagrees with the contract")
        if contract.get("model_raw_sha256") != capture.get("source_sha256"):
            raise CompareError(f"body {robot_id} source bytes disagree with the capture")
        reference = evidence_bodies[robot_id]
        if reference["descriptor"]["sha256"] != entry.get("raw_sha256"):
            raise CompareError(f"body {robot_id} descriptor is absent from evidence")
        required = (
            "descriptor_semantic_sha256", "source_identity",
            "source_compiled_semantic_sha256", "deployed_semantic_sha256",
            "model_raw_sha256", "model_xml_sha256", "base_type", "action_type",
            "transmission", "actuation", "actuator_contract", "gain_source",
            "joint_names", "kp", "kd", "home", "reset_source", "reset_qpos",
            "native_timestep", "control_timestep", "physics_timestep",
            "physics_substeps", "actuator_names", "actuators")
        missing = [field for field in required if field not in contract]
        if missing:
            raise CompareError(
                f"body {robot_id} contract is missing fields: {missing}")
        for field in ("joint_names", "home", "reset_qpos", "actuator_names",
                      "actuators"):
            if not isinstance(contract[field], list):
                raise CompareError(f"body {robot_id} contract {field} must be a list")
        projection = _v2_body_projection(entry)
        result[robot_id] = {"entry": entry, "projection": projection,
                            "limits": _v2_body_limits(contract)}
    if set(result) != robot_ids:
        raise CompareError("manifest bodies do not match the config robots")
    return result


def _v2_body_projection(entry: dict) -> dict:
    contract = entry["contract"]
    return {
        "id": entry["id"],
        "descriptor_id": entry["descriptor_id"],
        "descriptor_sha256": entry["raw_sha256"],
        "descriptor_canonical_sha256": entry["canonical_sha256"],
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
        "contract_sha256": entry["contract_sha256"],
    }


def _v2_body_limits(contract: dict) -> dict:
    actuators = contract.get("actuators")
    if not isinstance(actuators, list) or not actuators:
        raise CompareError("manifest body contract has no actuator limits")
    limits = []
    for actuator in actuators:
        actuator = _require_mapping(actuator, "body actuator binding")
        limits.append({field: actuator.get(field) for field in (
            "index", "actuator_name", "joint_name", "transmission",
            "qpos_address", "dof_address", "limited", "lower", "upper",
            "home", "gain", "gear")})
    return {"actuator_names": list(contract.get("actuator_names", [])),
            "actuator_contract": contract.get("actuator_contract"),
            "actuators": limits}


def _v2_load_tasks(manifest: dict, config: dict,
                   plugin_shas: set[str]) -> dict[str, dict]:
    definitions = manifest.get("tasks")
    if not isinstance(definitions, list):
        raise CompareError("experiment-v2 manifest tasks must be a list")
    task_ids = {entry["id"] for entry in config["tasks"]}
    result = {}
    for definition in definitions:
        definition = _require_mapping(definition, "manifest task definition")
        task_id = _require_str(definition.get("id"), "manifest task id")
        if task_id in result:
            raise CompareError(f"duplicate manifest task {task_id!r}")
        record = _require_mapping(definition.get("record"), f"task {task_id} record")
        expected_identity = {
            "task_id": record.get("task_id"),
            "protocol": record.get("protocol"),
            "contract_version": record.get("contract_version"),
            "description": record.get("description"),
            "command_fields": record.get("command_fields"),
            "required_capabilities": record.get("required_capabilities"),
            "declared_parameters": record.get("declared_parameters"),
            "factory_name": record.get("factory_name"),
        }
        identity = _require_mapping(definition.get("canonical_identity"),
                                    f"task {task_id} canonical identity")
        if identity != expected_identity:
            raise CompareError(f"task {task_id} canonical identity is path-derived or stale")
        canonical_sha = _require_sha256(definition.get("canonical_sha256"),
                                        f"task {task_id} canonical_sha256")
        if _v2_sha(identity) != canonical_sha:
            raise CompareError(f"task {task_id} canonical identity hash disagrees")
        spec = _require_mapping(definition.get("spec"), f"task {task_id} spec")
        _finite(spec, f"task {task_id} spec")
        parameters = _require_mapping(definition.get("parameters", {}),
                                      f"task {task_id} parameters")
        _finite(parameters, f"task {task_id} parameters")
        parameters_sha = _require_sha256(definition.get("parameters_sha256"),
                                         f"task {task_id} parameters_sha256")
        if _v2_sha(parameters) != parameters_sha:
            raise CompareError(f"task {task_id} parameter hash disagrees")
        implementation = _require_mapping(definition.get("implementation"),
                                          f"task {task_id} implementation")
        kind = implementation.get("kind")
        if kind == "builtin":
            _require_sha256(implementation.get("source_sha256"),
                            f"task {task_id} source_sha256")
        elif kind == "plugin":
            digest = _require_sha256(implementation.get("plugin_sha256"),
                                     f"task {task_id} plugin_sha256")
            if digest not in plugin_shas:
                raise CompareError(f"task {task_id} plugin bytes are absent from evidence")
        else:
            raise CompareError(f"task {task_id} implementation kind is unsupported")
        metrics_version = _require_str(definition.get("metrics_version"),
                                       f"task {task_id} metrics_version")
        result[task_id] = {
            "definition": definition, "record": record, "spec": spec,
            "identity": identity, "canonical_sha256": canonical_sha,
            "parameters": parameters, "parameters_sha256": parameters_sha,
            "implementation": implementation, "metrics_version": metrics_version,
        }
    if set(result) != task_ids:
        raise CompareError("manifest tasks do not match the config tasks")
    for entry in config["tasks"]:
        if result[entry["id"]]["parameters"] != entry.get("parameters", {}):
            raise CompareError(
                f"task {entry['id']} manifest parameters disagree with the config")
    return result


def _v2_source_semantics(source: dict, where: str,
                         plugin_shas: set[str]) -> dict:
    kind = source.get("kind")
    if kind == "builtin":
        return {"kind": kind,
                "sha256": _require_sha256(source.get("source_sha256"),
                                          f"{where}.source_sha256")}
    if kind == "plugin":
        digest = _require_sha256(source.get("plugin_sha256"),
                                 f"{where}.plugin_sha256")
        if digest not in plugin_shas:
            raise CompareError(f"{where} plugin bytes are absent from evidence")
        return {"kind": kind, "sha256": digest}
    raise CompareError(f"{where}.kind must be builtin or plugin")


def _v2_state_hash(qpos: Any, qvel: Any, time: float) -> str:
    digest = hashlib.sha256()
    for name, values in (("qpos", qpos), ("qvel", qvel)):
        array = np.asarray(values, dtype=np.float64)
        digest.update(name.encode("ascii"))
        digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
        digest.update(array.tobytes())
    digest.update(np.float64(time).tobytes())
    return digest.hexdigest()


def _v2_check_deployed(row: dict, where: str) -> None:
    deployed = row.get("deployed_after_setup")
    if row["reset_state_sha256"] is not None:
        deployed = _require_mapping(deployed, f"{where}.deployed_after_setup")
        _finite(deployed, f"{where}.deployed_after_setup")
        _require_sha256(deployed.get("semantic_model_sha256"),
                        f"{where}.deployed_after_setup.semantic_model_sha256")
        _require_sha256(deployed.get("compiled_model_sha256"),
                        f"{where}.deployed_after_setup.compiled_model_sha256")
        _require_sha256(deployed.get("adapter_deployed_semantic_sha256"),
                        f"{where}.deployed_after_setup.adapter_deployed_semantic_sha256")
        if deployed.get("matches_adapter_contract") is not True:
            raise CompareError(
                f"{where}.deployed_after_setup does not match the adapter contract")
        body = row["body"]
        if deployed.get("semantic_model_sha256") != body["deployed_semantic_sha256"]:
            raise CompareError(
                f"{where}.deployed_after_setup semantic model differs from the body")
        if deployed.get("adapter_deployed_semantic_sha256") != body[
                "deployed_semantic_sha256"]:
            raise CompareError(
                f"{where}.deployed_after_setup adapter identity differs from the body")
        for field in ("control_timestep", "physics_timestep", "physics_substeps"):
            if deployed.get(field) != body[field]:
                raise CompareError(
                    f"{where}.deployed_after_setup {field} differs from the body")
        if deployed.get("adapter_declared_native_timestep") != body["native_timestep"]:
            raise CompareError(
                f"{where}.deployed_after_setup declared native timestep disagrees")
        joint_names = deployed.get("joint_names")
        home = deployed.get("home")
        if (not isinstance(joint_names, list)
                or any(not isinstance(name, str) for name in joint_names)):
            raise CompareError(
                f"{where}.deployed_after_setup joint_names must be strings")
        if not isinstance(home, list) or len(home) != len(joint_names):
            raise CompareError(
                f"{where}.deployed_after_setup home must follow action order")
        _finite(home, f"{where}.deployed_after_setup.home")
        for field in ("kp", "kd"):
            gains = deployed.get(field)
            if gains is not None:
                if (not isinstance(gains, list)
                        or len(gains) != len(joint_names)):
                    raise CompareError(
                        f"{where}.deployed_after_setup {field} must follow "
                        "action order")
                _finite(gains, f"{where}.deployed_after_setup.{field}")
        qpos = deployed.get("actual_qpos")
        qvel = deployed.get("actual_qvel")
        if not isinstance(qpos, list) or not isinstance(qvel, list):
            raise CompareError(
                f"{where}.deployed_after_setup actual state must be lists")
        _finite(qpos, f"{where}.deployed_after_setup.actual_qpos")
        _finite(qvel, f"{where}.deployed_after_setup.actual_qvel")
        actual_time = _require_number(deployed.get("actual_time"),
                                      f"{where}.deployed_after_setup.actual_time")
        actual = _v2_state_hash(qpos, qvel, actual_time)
        if actual != row["reset_state_sha256"]:
            raise CompareError(
                f"{where}.reset_state_sha256 does not match the post-setup state")
    elif deployed is not None:
        raise CompareError(
            f"{where}.deployed_after_setup is present without a recorded reset state")


def _v2_check_trace(row: dict, root: Path) -> None:
    where = f"runs.jsonl row {row['_index']}"
    relative = _require_str(row.get("trace"), f"{where}.trace")
    path = _inside(root, relative)
    if not path.is_file():
        raise CompareError(f"{where}.trace does not exist: {relative!r}")
    declared = row.get("trace_sha256")
    if declared is not None:
        if _sha256(path).lower() != _require_sha256(declared, f"{where}.trace_sha256"):
            raise CompareError(f"{where}.trace_sha256 does not match {relative!r}")
    action_types = {"joint-position-offset": ("joint_position_offset_from_home_rad", "position-offset", "rad"),
                    "joint-torque": ("joint_torque_Nm", "torque", "N.m"),
                    "joint-velocity": ("joint_velocity_rad_s", "velocity", "rad/s")}
    action_type = row["body"]["action_type"]
    if action_type not in action_types:
        raise CompareError(f"{where}: unsupported body action type {action_type!r}")
    semantics, mode, unit = action_types[action_type]
    if row["action_semantics"] != semantics:
        raise CompareError(f"{where}: action semantics disagree with body contract")
    typed = mode != "position-offset"
    if typed:
        contract = row.get("action_contract")
        expected = {"schema": "openmotion-joint-action-v1", "action_mode": mode,
                    "action_unit": unit, "joint_names": row["body"]["joint_names"],
                    "control_dt": row["body"]["control_timestep"],
                    "hold": "constant-through-physics-substeps"}
        if contract != expected:
            raise CompareError(f"{where}: typed action contract disagrees with body")
    action_name = "action_values" if typed else "action_offset_rad"
    required = ("completed_steps", "time_s", action_name, "task_command_json")
    if typed:
        required += ("actuator_ctrl", "joint_actuator_force_Nm", "control_target_after_limits", "control_saturated", "unclamped_joint_actuator_force_Nm", "force_saturated")
    try:
        with np.load(path, allow_pickle=False) as trace:
            for name in required:
                if name not in trace:
                    raise CompareError(f"{where}.trace is missing array {name!r}")
            if typed:
                for key, value in (("action_trace_schema", "openmotion-joint-action-v1"),
                                   ("action_mode", mode), ("action_unit", unit)):
                    if key not in trace or np.asarray(trace[key]).shape != () or str(trace[key].item()) != value:
                        raise CompareError(f"{where}.trace {key} disagrees with action contract")
                if "action_offset_rad" in trace:
                    raise CompareError(f"{where}.trace typed action incorrectly carries position offsets")
            completed = np.asarray(trace["completed_steps"])
            if completed.size != 1 or int(completed.reshape(-1)[0]) != row["steps"]:
                raise CompareError(f"{where}.trace completed_steps disagrees with steps")
            observations = row["steps"] + (
                1 if row["reset_state_sha256"] is not None else 0)
            for name in required[1:]:
                array = np.asarray(trace[name])
                expected = row["steps"] if name in {
                    action_name, "task_command_json", "actuator_ctrl", "joint_actuator_force_Nm", "control_target_after_limits", "control_saturated", "unclamped_joint_actuator_force_Nm", "force_saturated"} else observations
                if array.ndim == 0 or array.shape[0] != expected:
                    raise CompareError(
                        f"{where}.trace {name} length disagrees with steps")
                if name != "task_command_json" and not np.isfinite(array).all():
                    raise CompareError(f"{where}.trace {name} is not finite")
            if row["steps"]:
                deployed = row.get("deployed_after_setup") or {}
                joints = deployed.get("joint_names") or row["body"]["joint_names"]
                actions = np.asarray(trace[action_name])
                if actions.ndim != 2 or actions.shape[1] != len(joints):
                    raise CompareError(
                        f"{where}.trace action width disagrees with action order")
                if typed:
                    for name in ("actuator_ctrl", "joint_actuator_force_Nm", "control_target_after_limits", "control_saturated", "unclamped_joint_actuator_force_Nm", "force_saturated"):
                        if np.asarray(trace[name]).shape != actions.shape:
                            raise CompareError(f"{where}.trace {name} shape disagrees with action order")
                    for flag in ("control_saturated", "force_saturated"):
                        if np.asarray(trace[flag]).dtype != np.dtype(bool):
                            raise CompareError(f"{where}.trace {flag} must be boolean")
    except CompareError:
        raise
    except Exception as error:
        raise CompareError(f"{where}.trace is not a readable numpy archive: {error}") from error


def _normalise_v2_row(row: dict, *, index: int, root: Path,
                      bodies: dict, tasks: dict,
                      plugin_shas: set[str]) -> dict:
    where = f"runs.jsonl row {index}"
    if type(row.get("schema_version")) is not int or row.get("schema_version") != 2:
        raise CompareError(f"{where}.schema_version must be 2")
    robot = _require_str(row.get("robot"), f"{where}.robot")
    controller = _require_str(row.get("controller"), f"{where}.controller")
    task = _require_str(row.get("task"), f"{where}.task")
    seed = _require_int(row.get("seed"), f"{where}.seed")
    status = row.get("status")
    if status not in {"completed", "error"}:
        raise CompareError(f"{where}.status must be completed or error, got {status!r}")
    terminal = row.get("terminal_reason")
    if terminal not in _V2_TERMINAL_REASONS:
        raise CompareError(f"{where}.terminal_reason is unsupported: {terminal!r}")
    success = row.get("success")
    error = row.get("error")
    error_stage = row.get("error_stage")
    steps = _require_int(row.get("steps"), f"{where}.steps")
    horizon = _require_int(row.get("horizon_steps"), f"{where}.horizon_steps")
    if steps < 0 or horizon < 0 or steps > horizon:
        raise CompareError(f"{where}.steps/horizon_steps are inconsistent")
    if status == "completed":
        if not isinstance(success, bool):
            raise CompareError(f"{where}.success must be boolean for a completed trial")
        if terminal == "error":
            raise CompareError(f"{where} is completed but reports an error terminal")
        if error is not None:
            raise CompareError(f"{where} is completed but records an error")
        if steps < 1 or horizon < 1:
            raise CompareError(f"{where} completed without a completed step")
        if terminal == "task_success" and success is not True:
            raise CompareError(f"{where} task_success must report success")
        if terminal in {"task_failure", "physics_fall"} and success is not False:
            raise CompareError(f"{where} {terminal} cannot report success")
    else:
        if terminal != "error":
            raise CompareError(f"{where} is an error row but terminal_reason is {terminal!r}")
        if success is not False:
            raise CompareError(f"{where} is an error row but claims success")
        if not isinstance(error, str) or not error:
            raise CompareError(f"{where}.error must describe the explicit failure")
        if error_stage not in {"setup", "runtime"}:
            raise CompareError(f"{where}.error_stage must be setup or runtime")
    metrics = _require_mapping(row.get("metrics"), f"{where}.metrics")
    _finite(metrics, f"{where}.metrics")
    metrics_version = _require_str(row.get("metrics_version"), f"{where}.metrics_version")
    controller_parameters = _require_mapping(row.get("controller_parameters"),
                                             f"{where}.controller_parameters")
    _finite(controller_parameters, f"{where}.controller_parameters")
    if robot not in bodies:
        raise CompareError(f"{where}.robot has no frozen body")
    body = _require_mapping(row.get("body"), f"{where}.body")
    if body != bodies[robot]["projection"]:
        raise CompareError(f"{where}.body disagrees with the frozen manifest body")
    if task not in tasks:
        raise CompareError(f"{where}.task has no frozen task definition")
    definition = tasks[task]
    if metrics_version != definition["metrics_version"]:
        raise CompareError(f"{where}.metrics_version disagrees with the task definition")
    if row.get("task_parameters") != definition["parameters"]:
        raise CompareError(f"{where}.task_parameters disagree with the frozen task")
    if row.get("task_parameters_sha256") != definition["parameters_sha256"]:
        raise CompareError(f"{where}.task_parameters_sha256 disagrees")
    if row.get("task_spec") != definition["spec"]:
        raise CompareError(f"{where}.task_spec disagrees with the frozen task")
    if row.get("task_record") != definition["record"]:
        raise CompareError(f"{where}.task_record disagrees with the frozen task")
    if row.get("task_canonical_identity") != definition["identity"]:
        raise CompareError(f"{where}.task_canonical_identity disagrees")
    if row.get("task_canonical_sha256") != definition["canonical_sha256"]:
        raise CompareError(f"{where}.task_canonical_sha256 disagrees")
    task_source = _require_mapping(row.get("task_source"), f"{where}.task_source")
    if task_source != definition["implementation"]:
        raise CompareError(f"{where}.task_source disagrees with the frozen task")
    task_semantics = _v2_source_semantics(task_source, f"{where}.task_source",
                                         plugin_shas)
    controller_source = _require_mapping(row.get("controller_source"),
                                         f"{where}.controller_source")
    controller_semantics = _v2_source_semantics(
        controller_source, f"{where}.controller_source", plugin_shas)
    provenance = _require_mapping(row.get("provenance"), f"{where}.provenance")
    if provenance.get("body_descriptor_sha256") != body.get("descriptor_sha256"):
        raise CompareError(f"{where}.provenance body descriptor hash disagrees")
    if provenance.get("body_capture_sha256") != body.get("model_xml_sha256"):
        raise CompareError(f"{where}.provenance body capture hash disagrees")
    if provenance.get("controller") != controller_source:
        raise CompareError(f"{where}.provenance controller disagrees")
    if provenance.get("task") != task_source:
        raise CompareError(f"{where}.provenance task disagrees")
    plugins = provenance.get("plugins")
    if not isinstance(plugins, list) or any(not isinstance(item, str) for item in plugins):
        raise CompareError(f"{where}.provenance.plugins must be a list of hashes")
    expected_plugins = {item["sha256"] for item in (task_semantics, controller_semantics)
                        if item["kind"] == "plugin"}
    if set(plugins) != expected_plugins:
        raise CompareError(f"{where}.provenance.plugins disagree with row sources")
    for digest in plugins:
        if _require_sha256(digest, f"{where}.provenance.plugins") not in plugin_shas:
            raise CompareError(f"{where}.provenance plugin is absent from evidence")
    reset_hash = row.get("reset_state_sha256")
    if status == "completed":
        reset_hash = _require_sha256(reset_hash, f"{where}.reset_state_sha256")
    elif reset_hash is not None:
        reset_hash = _require_sha256(reset_hash, f"{where}.reset_state_sha256")
    if not isinstance(row.get("action_semantics"), str) or not row["action_semantics"]:
        raise CompareError(f"{where}.action_semantics must be a non-empty string")
    normal_reset = dict(row)
    normal_reset["reset_state_sha256"] = reset_hash
    normal_reset["body"] = body
    _v2_check_deployed(normal_reset, where)
    if row.get("wall_time_s") is not None:
        wall = _require_number(row.get("wall_time_s"), f"{where}.wall_time_s")
        if wall < 0:
            raise CompareError(f"{where}.wall_time_s must be non-negative")
    normal = dict(row)
    normal.update({
        "robot": robot, "controller": controller, "terrain": None, "task": task,
        "seed": seed, "status": status, "success": success, "error": error,
        "terminal_reason": terminal, "error_stage": error_stage,
        "steps": steps, "horizon_steps": horizon, "metrics": metrics,
        "metrics_version": metrics_version, "trace": row.get("trace"),
        "trace_sha256": row.get("trace_sha256"),
        "body": body, "body_limits": bodies[robot]["limits"],
        "deployed_after_setup": row.get("deployed_after_setup"),
        "reset_state_sha256": reset_hash,
        "task_source_semantics": task_semantics,
        "controller_source_semantics": controller_semantics,
        "forward_m": metrics.get("forward_m"),
        "upright_s": metrics.get("upright_time"),
        "_index": index,
    })
    _v2_check_trace(normal, root)
    normal.pop("_index", None)
    return normal


def _expected_v4(manifest: dict, rows: list[dict]) -> None:
    requests = _require_int(manifest.get("requests"), "manifest requests")
    seeds = manifest.get("seeds")
    if not isinstance(seeds, list) or any(type(seed) is not int for seed in seeds):
        raise CompareError("terrain-matrix manifest seeds must be integers")
    if len(set(seeds)) != len(seeds):
        raise CompareError("terrain-matrix manifest has duplicate seeds")
    if requests != len(rows):
        raise CompareError(
            f"manifest requests={requests} but runs.jsonl has {len(rows)} rows")
    seed_set = set(seeds)
    cells: dict[tuple, set[int]] = defaultdict(set)
    for row in rows:
        cell = (row.get("robot"), row.get("controller"), row.get("terrain"))
        cells[cell].add(row.get("seed"))
    for field, key in (("robots", "robot"), ("methods", "controller"),
                       ("terrains", "terrain")):
        declared = manifest.get(field)
        if not isinstance(declared, list) or not declared:
            raise CompareError(f"terrain-matrix manifest {field} must be a non-empty list")
        observed_values = {row.get(key) for row in rows}
        missing = sorted(set(declared) - observed_values)
        if missing:
            raise CompareError(
                f"terrain-matrix rows omit declared {field}: {missing}")
    for cell, observed in cells.items():
        if observed != seed_set:
            missing = sorted(seed_set - observed)
            extra = sorted(observed - seed_set)
            raise CompareError(
                f"incomplete seed set for {cell}: missing={missing}, extra={extra}")


def _metric_or_row(row: dict, name: str):
    metrics = row.get("metrics") if isinstance(row.get("metrics"), dict) else {}
    if name in metrics:
        return metrics.get(name)
    return row.get(name)


def _normalise_row(row: dict, *, schema: int, index: int, root: Path) -> dict:
    where = f"runs.jsonl row {index}"
    robot = _require_str(row.get("robot"), f"{where}.robot")
    if schema == 1:
        controller = _require_str(row.get("controller"), f"{where}.controller")
        terrain = None
    else:
        controller = _require_str(row.get("method"), f"{where}.method")
        terrain = _require_str(row.get("terrain"), f"{where}.terrain")
    seed = _require_int(row.get("seed"), f"{where}.seed")
    status = row.get("status")
    if status not in {"completed", "error"}:
        raise CompareError(f"{where}.status must be completed or error, got {status!r}")
    success = row.get("success")
    if status == "completed":
        if not isinstance(success, bool):
            raise CompareError(f"{where}.success must be boolean for a completed trial")
        if schema == 1:
            metrics = _require_mapping(row.get("metrics"), f"{where}.metrics")
        else:
            metrics = row.get("metrics")
            if metrics is not None:
                metrics = _require_mapping(metrics, f"{where}.metrics")
            else:
                metrics = {}
        _finite(metrics, f"{where}.metrics")
        forward = metrics.get("forward_m", row.get("forward_m"))
        _require_number(forward, f"{where}.forward_m")
        trace = _require_str(row.get("trace"), f"{where}.trace")
        trace_path = _inside(root, trace)
        if not trace_path.is_file():
            raise CompareError(f"{where}.trace does not exist: {trace!r}")
        declared = row.get("trace_sha256")
        if declared is not None:
            if not isinstance(declared, str) or len(declared) != 64:
                raise CompareError(f"{where}.trace_sha256 must be a hex digest")
            actual = _sha256(trace_path)
            if actual.lower() != declared.lower():
                raise CompareError(f"{where}.trace_sha256 does not match {trace!r}")
        row = dict(row)
        row["metrics"] = metrics
    else:
        if success is True:
            raise CompareError(f"{where} is an error row but claims success")
        if success is not None and not isinstance(success, bool):
            raise CompareError(f"{where}.success must be boolean or null on error")
        if row.get("trace") is not None:
            _inside(root, _require_str(row.get("trace"), f"{where}.trace"))
    error = row.get("error")
    if status == "error" and not isinstance(error, str):
        raise CompareError(f"{where}.error must describe the explicit failure")
    for field in ("control_dt_s", "physics_dt_s", "wall_time_s"):
        if row.get(field) is not None:
            value = _require_number(row.get(field), f"{where}.{field}")
            if value <= 0 and field != "wall_time_s":
                raise CompareError(f"{where}.{field} must be positive")
    return {
        "robot": robot,
        "controller": controller,
        "terrain": terrain,
        "seed": seed,
        "status": status,
        "success": success,
        "error": error,
        "metrics": row.get("metrics") if status == "completed" else None,
        "trace": row.get("trace"),
        "trace_sha256": row.get("trace_sha256"),
        "model_path": row.get("model_path"),
        "scene_sha256": row.get("scene_sha256"),
        "compiled_model_sha256": row.get("compiled_model_sha256"),
        "control_dt_s": row.get("control_dt_s"),
        "physics_dt_s": row.get("physics_dt_s"),
        "joint_names": row.get("joint_names"),
        "home": row.get("home"),
        "actuator_contract": row.get("actuator_contract"),
        "reset_qpos_sha256": row.get("reset_qpos_sha256"),
        "scene": row.get("scene"),
        "task": row.get("task"),
        "forward_m": _metric_or_row(row, "forward_m"),
        "upright_s": (row.get("survived_s")
                      if schema == 4 and _metric_or_row(row, "upright_time") is None
                      else _metric_or_row(row, "upright_time")),
    }


def _group_key(row: dict) -> tuple:
    return (row["robot"], row["controller"], row.get("terrain"), row.get("task"))


def _summarise(rows: list[dict]) -> list[dict]:
    buckets = defaultdict(list)
    for row in rows:
        buckets[_group_key(row)].append(row)
    groups = []
    for key, cells in sorted(buckets.items(), key=lambda item: tuple(str(x) for x in item[0])):
        cells.sort(key=lambda row: row["seed"])
        complete = [row for row in cells if row["status"] == "completed"]
        successes = sum(1 for row in cells if row["success"] is True)
        errors = sum(1 for row in cells if row["status"] == "error")
        forward = [float(row["forward_m"]) for row in complete
                   if isinstance(row.get("forward_m"), (int, float))
                   and not isinstance(row.get("forward_m"), bool)]
        upright = [float(row["upright_s"]) for row in complete
                   if isinstance(row.get("upright_s"), (int, float))
                   and not isinstance(row.get("upright_s"), bool)]
        terminal_reasons = defaultdict(int)
        for row in cells:
            if row.get("terminal_reason") is not None:
                terminal_reasons[row["terminal_reason"]] += 1
        groups.append({
            "robot": key[0],
            "controller": key[1],
            "terrain": key[2],
            "task": key[3],
            "metrics_version": (cells[0].get("metrics_version")
                                if cells else None),
            "requested": len(cells),
            "completed": len(complete),
            "errors": errors,
            "successes": successes,
            "success_rate_requested": successes / len(cells) if cells else 0.0,
            "success_rate_completed": successes / len(complete) if complete else None,
            "mean_forward_m_completed": sum(forward) / len(forward) if forward else None,
            "mean_upright_s_completed": sum(upright) / len(upright) if upright else None,
            "terminal_reasons": dict(sorted(terminal_reasons.items())),
            "seeds": [row["seed"] for row in cells],
            "success_seeds": [row["seed"] for row in cells if row["success"] is True],
            "error_seeds": [row["seed"] for row in cells if row["status"] == "error"],
        })
    return groups


def _protocol(experiment: dict) -> dict:
    manifest = experiment["manifest"]
    if experiment["schema"] == "experiment-v1":
        config = manifest["config"]
        evaluation = config.get("evaluation", {})
        simulation = config.get("simulation", {})
        return {
            "schema": experiment["schema"],
            "metrics_version": experiment["metrics_version"],
            "seeds": sorted({row["seed"] for row in experiment["rows"]}),
            "duration_s": float(evaluation.get("duration_s", 3.0)),
            "task": evaluation.get("task", "walk"),
            "control_dt_s": float(simulation.get("dt", 0.005)),
            "physics_dt_s": None,
            "settle_time_s": float(simulation.get("settle_time", 0.3)),
            "joint_noise_std": float(evaluation.get("joint_noise_std", 0.0)),
            "stop_on_fall": bool(evaluation.get("stop_on_fall", True)),
            "max_tilt_rad": float(evaluation.get("max_tilt_rad", 0.6)),
            "min_forward_height_ratio": float(evaluation.get("min_forward_height_ratio", 0.5)),
            "command_scale": None,
        }
    if experiment["schema"] == "experiment-v2":
        config = manifest["config"]
        simulation = config.get("simulation", {})
        evaluation = config.get("evaluation", {})
        return {
            "schema": experiment["schema"],
            "metrics_version": experiment["metrics_version"],
            "seeds": sorted({row["seed"] for row in experiment["rows"]}),
            "duration_s": float(evaluation.get("duration_s", 3.0)),
            "task": None,
            "control_dt_s": float(simulation.get("dt", 0.005)),
            "physics_dt_s": None,
            "settle_time_s": float(simulation.get("settle_time", 0.3)),
            "joint_noise_std": float(evaluation.get("joint_noise_std", 0.0)),
            "stop_on_fall": bool(evaluation.get("stop_on_fall", True)),
            "max_tilt_rad": None,
            "min_forward_height_ratio": None,
            "command_scale": None,
            "body_profile": None,
            "terrain_protocol": None,
        }
    protocol = manifest.get("protocol", {})
    return {
        "schema": experiment["schema"],
        "metrics_version": experiment["metrics_version"],
        "seeds": sorted({row["seed"] for row in experiment["rows"]}),
        "duration_s": float(manifest.get("duration_s", 0.0)),
        "task": "terrain",
        "control_dt_s": None,
        "physics_dt_s": protocol.get("physics_control_dt"),
        "settle_time_s": protocol.get("settle_time_s"),
        "joint_noise_std": protocol.get("noise_std_rad"),
        "stop_on_fall": True,
        "max_tilt_rad": protocol.get("success_max_tilt_rad", protocol.get("fall_tilt_rad")),
        "min_forward_height_ratio": None,
        "command_scale": manifest.get("command_scale"),
        "body_profile": manifest.get("body_profile"),
        "terrain_protocol": json.dumps(protocol, sort_keys=True, ensure_ascii=False),
    }


def _canonical_json(value: Any) -> str | None:
    if value is None:
        return None
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _actual_hash(row: dict, field: str) -> str | None:
    value = row.get(field)
    if not isinstance(value, str) or not value:
        return None
    return value.lower()


def _scene_identity(row: dict) -> str | None:
    scene_hash = _actual_hash(row, "scene_sha256")
    if scene_hash is not None:
        return f"sha256:{scene_hash}"
    scene = row.get("scene")
    if scene is not None:
        return f"json:{_canonical_json(scene)}"
    return None


def _actual_identity(experiment: dict, *, robot: str, controller: str,
                     terrain: str | None) -> dict:
    rows_by_seed = {
        row["seed"]: row for row in experiment["rows"]
        if row["robot"] == robot and row["controller"] == controller
        and row["terrain"] == terrain
    }
    completed = {seed: row for seed, row in rows_by_seed.items()
                 if row["status"] == "completed"}
    return {
        "rows_by_seed": rows_by_seed,
        "completed_by_seed": completed,
        "compiled_by_seed": {
            seed: _actual_hash(row, "compiled_model_sha256")
            for seed, row in completed.items()},
        "scene_by_seed": {
            seed: _scene_identity(row) for seed, row in completed.items()},
        "home_by_seed": {
            seed: _canonical_json(row.get("home")) for seed, row in completed.items()},
        "joints_by_seed": {
            seed: _canonical_json(row.get("joint_names"))
            for seed, row in completed.items()},
        "actuators_by_seed": {
            seed: _canonical_json(row.get("actuator_contract"))
            for seed, row in completed.items()},
        "control_by_seed": {
            seed: _canonical_json(row.get("control_dt_s"))
            for seed, row in completed.items()},
        "physics_by_seed": {
            seed: _canonical_json(row.get("physics_dt_s"))
            for seed, row in completed.items()},
        "reset_by_seed": {
            seed: _actual_hash(row, "reset_qpos_sha256")
            for seed, row in completed.items()},
        "model_paths": sorted({
            str(row["model_path"]) for row in completed.values()
            if row.get("model_path")}),
    }


def _compare_actual_identity(baseline: dict, candidate: dict, base_group: dict,
                             group: dict, reasons: list[str]) -> None:
    left = _actual_identity(
        baseline, robot=group["robot"], controller=base_group["controller"],
        terrain=base_group["terrain"])
    right = _actual_identity(
        candidate, robot=group["robot"], controller=group["controller"],
        terrain=group["terrain"])

    left_seeds = set(left["rows_by_seed"])
    right_seeds = set(right["rows_by_seed"])
    if left_seeds != right_seeds:
        reasons.append(
            f"group seed sets differ ({sorted(left_seeds)} vs {sorted(right_seeds)})")

    for side, identity in (("baseline", left), ("candidate", right)):
        if not identity["completed_by_seed"]:
            reasons.append(
                f"actual model/scene identity unavailable for {side} "
                "(no completed trials)")
            continue
        missing_models = sorted(
            seed for seed in identity["completed_by_seed"]
            if identity["compiled_by_seed"].get(seed) is None)
        if missing_models:
            reasons.append(
                f"actual compiled model hash unavailable for {side} seeds "
                f"{missing_models}")
        missing_scenes = sorted(
            seed for seed in identity["completed_by_seed"]
            if identity["scene_by_seed"].get(seed) is None)
        if missing_scenes:
            reasons.append(
                f"actual scene identity unavailable for {side} seeds "
                f"{missing_scenes}")

    common = sorted(left_seeds & right_seeds)
    compiled_mismatch = []
    scene_mismatch = []
    reset_mismatch = []
    field_mismatches: dict[str, list[int]] = {
        "joint order": [], "home pose": [], "actuator contract": [],
        "control dt": [], "physics dt": []}
    for seed in common:
        left_row = left["rows_by_seed"][seed]
        right_row = right["rows_by_seed"][seed]
        if (left_row["status"] != "completed"
                or right_row["status"] != "completed"):
            continue
        left_hash = left["compiled_by_seed"].get(seed)
        right_hash = right["compiled_by_seed"].get(seed)
        if left_hash is not None and right_hash is not None and left_hash != right_hash:
            compiled_mismatch.append(seed)
        left_scene = left["scene_by_seed"].get(seed)
        right_scene = right["scene_by_seed"].get(seed)
        if (left_scene is not None and right_scene is not None
                and left_scene != right_scene):
            scene_mismatch.append(seed)
        left_reset = left["reset_by_seed"].get(seed)
        right_reset = right["reset_by_seed"].get(seed)
        if (left_reset is not None and right_reset is not None
                and left_reset != right_reset):
            reset_mismatch.append(seed)
        for field, label in (("joints_by_seed", "joint order"),
                             ("home_by_seed", "home pose"),
                             ("actuators_by_seed", "actuator contract"),
                             ("control_by_seed", "control dt"),
                             ("physics_by_seed", "physics dt")):
            left_value = left[field].get(seed)
            right_value = right[field].get(seed)
            if (left_value is not None and right_value is not None
                    and left_value != right_value):
                field_mismatches[label].append(seed)

    if compiled_mismatch:
        reasons.append(
            f"compiled model hash differs for seeds {compiled_mismatch}")
    if scene_mismatch:
        reasons.append(
            f"scene/model XML hash/parameters differs for seeds {scene_mismatch}")
    if reset_mismatch:
        reasons.append(
            f"seeded reset state hash differs for seeds {reset_mismatch}")
    for label, seeds in field_mismatches.items():
        if seeds:
            reasons.append(f"{label} differs for seeds {seeds}")


def load_experiment(path: str | Path) -> dict:
    """Load one artifact directory strictly, rejecting malformed inputs."""
    root = Path(path).expanduser().resolve()
    if not root.is_dir():
        raise CompareError(f"experiment directory does not exist: {path}")
    manifest_path = root / "manifest.json"
    rows_path = root / "runs.jsonl"
    if not manifest_path.is_file():
        raise CompareError(f"missing manifest.json in {path}")
    if not rows_path.is_file():
        raise CompareError(f"missing runs.jsonl in {path}")
    manifest = _require_mapping(_load_json(manifest_path, "manifest.json"), "manifest.json")
    schema_number, schema_name = _schema_name(manifest)
    _finite(manifest.get("config", {}), "manifest.config")
    summary = None
    if schema_number == 1:
        config = manifest["config"]
        expected = _expected_v1(config)
        raw_rows = _rows_from_jsonl(rows_path)
        observed = {}
        for index, row in enumerate(raw_rows, 1):
            normal = _normalise_row(row, schema=1, index=index, root=root)
            key = (normal["robot"], normal["controller"], normal["seed"])
            if key in observed:
                raise CompareError(f"duplicate trial key {key} in runs.jsonl")
            observed[key] = normal
        if set(observed) != set(expected):
            missing = sorted(set(expected) - set(observed))[:_REQUIRED_REASON_LIMIT]
            extra = sorted(set(observed) - set(expected))[:_REQUIRED_REASON_LIMIT]
            raise CompareError(
                f"trial keys do not match manifest config: missing={missing}, extra={extra}")
        rows = list(observed.values())
        declared = manifest.get("config_sha256")
        if declared is not None:
            frozen = json.dumps(config, sort_keys=True, ensure_ascii=False)
            actual = hashlib.sha256(frozen.encode("utf-8")).hexdigest()
            if not isinstance(declared, str) or actual != declared:
                raise CompareError("manifest.config_sha256 does not match the frozen config")
        metrics_version = manifest.get("metrics_version", "unknown")
        summary_path = root / "summary.json"
        if not summary_path.is_file():
            raise CompareError(f"missing summary.json in {path}")
        summary = _require_mapping(_load_json(summary_path, "summary.json"), "summary.json")
    elif schema_number == 2:
        config = _require_mapping(manifest["config"], "experiment-v2 config")
        expected = _expected_v2(config)
        frozen = json.dumps(config, sort_keys=True, ensure_ascii=False, allow_nan=False)
        declared = _require_sha256(manifest.get("config_sha256"),
                                   "manifest.config_sha256")
        if hashlib.sha256(frozen.encode("utf-8")).hexdigest() != declared:
            raise CompareError("manifest.config_sha256 does not match the frozen config")
        robot_ids = {entry["id"] for entry in config["robots"]}
        _, evidence_bodies, evidence_plugins = _v2_load_evidence(
            root, manifest, robot_ids)
        _, plugin_shas = _v2_load_plugins(manifest, evidence_plugins)
        bodies = _v2_load_bodies(manifest, config, robot_ids, evidence_bodies)
        tasks = _v2_load_tasks(manifest, config, plugin_shas)
        raw_rows = _rows_from_jsonl(rows_path)
        observed = {}
        for index, row in enumerate(raw_rows, 1):
            normal = _normalise_v2_row(row, index=index, root=root,
                                       bodies=bodies, tasks=tasks,
                                       plugin_shas=plugin_shas)
            expected_parameters = dict(
                next(item.get("parameters") for item in config["controllers"]
                     if item["id"] == normal["controller"]) or {})
            robot_config = next(item for item in config["robots"]
                                if item["id"] == normal["robot"])
            expected_parameters.update(
                (robot_config.get("controller_parameters") or {}).get(
                    normal["controller"]) or {})
            if normal["controller_parameters"] != expected_parameters:
                raise CompareError(
                    f"runs.jsonl row {index}.controller_parameters disagree "
                    "with the frozen config")
            control_dt = normal["body"]["control_timestep"]
            duration = float(config.get("evaluation", {}).get("duration_s", 3.0))
            expected_horizon = round(duration / control_dt)
            if normal["horizon_steps"] and normal["horizon_steps"] != expected_horizon:
                raise CompareError(
                    f"runs.jsonl row {index}.horizon_steps disagrees with "
                    "the frozen evaluation duration")
            key = (normal["robot"], normal["controller"], normal["task"],
                   normal["seed"])
            if key in observed:
                raise CompareError(f"duplicate trial key {key} in runs.jsonl")
            observed[key] = normal
        if set(observed) != set(expected):
            missing = sorted(set(expected) - set(observed))[:_REQUIRED_REASON_LIMIT]
            extra = sorted(set(observed) - set(expected))[:_REQUIRED_REASON_LIMIT]
            raise CompareError(
                "trial keys do not match manifest config: "
                f"missing={missing}, extra={extra}")
        rows = list(observed.values())
        metrics_version = _require_str(manifest.get("metrics_version"),
                                       "manifest.metrics_version")
        summary_path = root / "summary.json"
        if not summary_path.is_file():
            raise CompareError(f"missing summary.json in {path}")
        summary = _require_mapping(_load_json(summary_path, "summary.json"),
                                   "summary.json")
    else:
        raw_rows = _rows_from_jsonl(rows_path)
        rows = []
        seen = set()
        for index, row in enumerate(raw_rows, 1):
            normal = _normalise_row(row, schema=4, index=index, root=root)
            key = (normal["robot"], normal["controller"], normal["terrain"], normal["seed"])
            if key in seen:
                raise CompareError(f"duplicate trial key {key} in runs.jsonl")
            seen.add(key)
            rows.append(normal)
        _expected_v4(manifest, rows)
        metrics_version = manifest.get(
            "metrics_version", manifest.get("protocol", {}).get("metrics_version", "terrain-matrix-v4"))
        preflight = manifest.get("preflight_sha256")
        preflight_path = root / "preflight.json"
        if preflight is not None:
            if not preflight_path.is_file():
                raise CompareError(
                    "manifest declares preflight_sha256 but preflight.json is missing")
            actual = _sha256(preflight_path)
            if actual.lower() != str(preflight).lower():
                raise CompareError("manifest.preflight_sha256 does not match preflight.json")

    rows.sort(key=lambda row: (row["robot"], row["controller"],
                               "" if row["terrain"] is None else row["terrain"],
                               row.get("task") or "", row["seed"]))
    groups = _summarise(rows)
    experiment = {
        "id": root.name,
        "path": str(root),
        "schema": schema_name,
        "metrics_version": metrics_version,
        "manifest": manifest,
        "rows": rows,
        "groups": groups,
    }
    if summary is not None:
        if schema_number == 2:
            _check_summary_v2(experiment, summary)
        else:
            _check_summary(experiment, summary)
    return experiment


def _check_summary(experiment: dict, summary: dict) -> None:
    if summary.get("schema_version") != 1:
        raise CompareError("summary.json has an unsupported schema_version")
    if summary.get("runs") != len(experiment["rows"]):
        raise CompareError(
            f"summary.runs={summary.get('runs')} does not match {len(experiment['rows'])} rows")
    declared = summary.get("groups")
    if not isinstance(declared, list):
        raise CompareError("summary.groups must be a list")
    declared_by_key = {}
    for group in declared:
        group = _require_mapping(group, "summary group")
        key = (group.get("robot"), group.get("controller"))
        if key in declared_by_key:
            raise CompareError(f"duplicate summary group {key}")
        declared_by_key[key] = group
    actual_by_key = {(group["robot"], group["controller"]): group
                     for group in experiment["groups"]}
    if set(declared_by_key) != set(actual_by_key):
        raise CompareError("summary groups do not match the trial rows")
    for key, group in actual_by_key.items():
        declared_group = declared_by_key[key]
        for field in ("requested", "completed", "errors", "successes"):
            if declared_group.get(field) != group[field]:
                raise CompareError(
                    f"summary group {key} field {field} disagrees with runs.jsonl")
        for field in ("success_rate_requested", "mean_forward_m_completed",
                      "mean_upright_s_completed"):
            expected = declared_group.get(field)
            actual = group[field]
            if expected is None and actual is None:
                continue
            if expected is None or actual is None:
                raise CompareError(f"summary group {key} field {field} disagrees with runs.jsonl")
            if not math.isclose(float(expected), float(actual), rel_tol=1e-9, abs_tol=1e-12):
                raise CompareError(f"summary group {key} field {field} disagrees with runs.jsonl")


def _check_summary_v2(experiment: dict, summary: dict) -> None:
    if type(summary.get("schema_version")) is not int or summary.get("schema_version") != 2:
        raise CompareError("schema-2 summary.json has an unsupported schema_version")
    if summary.get("runs") != len(experiment["rows"]):
        raise CompareError(
            f"summary.runs={summary.get('runs')} does not match "
            f"{len(experiment['rows'])} rows")
    declared = summary.get("groups")
    if not isinstance(declared, list):
        raise CompareError("summary.groups must be a list")
    declared_by_key = {}
    for group in declared:
        group = _require_mapping(group, "summary group")
        key = (group.get("robot"), group.get("controller"), group.get("task"))
        if key in declared_by_key:
            raise CompareError(f"duplicate summary group {key}")
        declared_by_key[key] = group
    actual_by_key = {(group["robot"], group["controller"], group["task"]): group
                     for group in experiment["groups"]}
    if set(declared_by_key) != set(actual_by_key):
        raise CompareError("summary groups do not match the trial rows")
    for key, group in actual_by_key.items():
        declared_group = declared_by_key[key]
        for field in ("requested", "completed", "errors", "successes",
                      "metrics_version", "terminal_reasons"):
            if declared_group.get(field) != group[field]:
                raise CompareError(
                    f"summary group {key} field {field} disagrees with runs.jsonl")
        expected = declared_group.get("success_rate_requested")
        actual = group["success_rate_requested"]
        if expected is None or not math.isclose(
                float(expected), float(actual), rel_tol=1e-9, abs_tol=1e-12):
            raise CompareError(
                f"summary group {key} field success_rate_requested disagrees "
                "with runs.jsonl")


_GATE_FIELDS = (
    ("duration_s", "horizon (duration_s)"),
    ("task", "task"),
    ("settle_time_s", "reset settle_time_s"),
    ("joint_noise_std", "reset joint_noise_std"),
    ("stop_on_fall", "stop_on_fall gate"),
    ("max_tilt_rad", "max_tilt_rad gate"),
    ("min_forward_height_ratio", "min_forward_height_ratio gate"),
    ("command_scale", "command scale"),
    ("body_profile", "body profile"),
    ("terrain_protocol", "terrain success/protocol settings"),
)


def _v2_identity_rows(experiment: dict, robot: str, controller: str,
                      task: str) -> dict[int, dict]:
    return {row["seed"]: row for row in experiment["rows"]
            if row["robot"] == robot and row["controller"] == controller
            and row["terrain"] is None and row["task"] == task}


def _v2_body_components(row: dict) -> dict[str, Any]:
    body = row["body"]
    limits = row["body_limits"]
    deployed = row.get("deployed_after_setup")
    actual = deployed if isinstance(deployed, dict) else {}
    return {
        "body descriptor raw/canonical bytes": {
            "descriptor_id": body["descriptor_id"],
            "raw_sha256": body["descriptor_sha256"],
            "canonical_sha256": body["descriptor_canonical_sha256"],
            "semantic_sha256": body["descriptor_semantic_sha256"],
        },
        "model source/deployed semantic identity": {
            "source_identity": body["source_identity"],
            "model_raw_sha256": body["model_raw_sha256"],
            "model_xml_sha256": body["model_xml_sha256"],
            "source_compiled_semantic_sha256": body[
                "source_compiled_semantic_sha256"],
            "deployed_semantic_sha256": body["deployed_semantic_sha256"],
            "actual_semantic_model_sha256": actual.get("semantic_model_sha256"),
            "actual_compiled_model_sha256": actual.get("compiled_model_sha256"),
            "base_type": body["base_type"],
        },
        "action order/home/gains/limits": {
            "action_type": body["action_type"],
            "transmission": body["transmission"],
            "actuation": body["actuation"],
            "gain_source": body["gain_source"],
            "joint_names": actual.get("joint_names", body["joint_names"]),
            "kp": actual.get("kp", body["kp"]),
            "kd": actual.get("kd", body["kd"]),
            "home": actual.get("home", body["home"]),
            "reset_source": body["reset_source"],
            "reset_keyframe": body["reset_keyframe"],
            "reset_qpos": body["reset_qpos"],
            "body_limits": limits,
        },
        "native/control/physics timestep": {
            "native_timestep": body["native_timestep"],
            "control_timestep": actual.get("control_timestep",
                                           body["control_timestep"]),
            "physics_timestep": actual.get("physics_timestep",
                                           body["physics_timestep"]),
            "physics_substeps": actual.get("physics_substeps",
                                           body["physics_substeps"]),
        },
    }


def _v2_task_components(row: dict) -> dict[str, Any]:
    return {
        "task contract": {
            "canonical_identity": row["task_canonical_identity"],
            "canonical_sha256": row["task_canonical_sha256"],
            "metrics_version": row["metrics_version"],
        },
        "task parameters": {
            "parameters": row["task_parameters"],
            "parameters_sha256": row["task_parameters_sha256"],
        },
        "task source bytes": dict(row["task_source_semantics"]),
    }


def _compare_v2_identity(baseline: dict, candidate: dict, base_group: dict,
                         group: dict, reasons: list[str]) -> None:
    left = _v2_identity_rows(baseline, group["robot"],
                             base_group["controller"], base_group["task"])
    right = _v2_identity_rows(candidate, group["robot"], group["controller"],
                              group["task"])
    left_completed = {seed for seed, row in left.items()
                      if row["status"] == "completed"}
    right_completed = {seed for seed, row in right.items()
                       if row["status"] == "completed"}
    for side, completed in (("baseline", left_completed),
                            ("candidate", right_completed)):
        if not completed:
            reasons.append(
                f"actual body/task identity unavailable for {side} "
                "(no completed trials)")
    body_differences = defaultdict(list)
    task_differences = defaultdict(list)
    reset_differences = []
    for seed in sorted(left_completed & right_completed):
        left_row, right_row = left[seed], right[seed]
        left_body = _v2_body_components(left_row)
        right_body = _v2_body_components(right_row)
        for label in left_body:
            if _v2_canonical(left_body[label]) != _v2_canonical(right_body[label]):
                body_differences[label].append(seed)
        left_task = _v2_task_components(left_row)
        right_task = _v2_task_components(right_row)
        for label in left_task:
            if _v2_canonical(left_task[label]) != _v2_canonical(right_task[label]):
                task_differences[label].append(seed)
        if left_row["reset_state_sha256"] != right_row["reset_state_sha256"]:
            reset_differences.append(seed)
    for label, seeds in body_differences.items():
        reasons.append(f"{label} differs for seeds {seeds}")
    for label, seeds in task_differences.items():
        reasons.append(f"{label} differs for seeds {seeds}")
    if reset_differences:
        reasons.append(
            f"post-setup reset state hash differs for seeds {reset_differences}")


def _compare_group(baseline: dict, candidate: dict, group: dict) -> dict:
    reasons = []
    if baseline["schema"] != candidate["schema"]:
        reasons.append(f"artifact schema differs ({baseline['schema']} vs "
                       f"{candidate['schema']}); v1/v2 artifacts are incompatible")
    base_group = next((item for item in baseline["groups"]
                       if _group_key(item) == _group_key(group)), None)
    if base_group is None:
        candidates = [item for item in baseline["groups"]
                      if item["robot"] == group["robot"]
                      and item["terrain"] == group["terrain"]
                      and item.get("task") == group.get("task")]
        if len(candidates) == 1:
            base_group = candidates[0]
        elif not candidates:
            reasons.append("no baseline group with the same robot/task/terrain")
        else:
            reasons.append("baseline has multiple controller groups for this "
                           "robot/task; no unambiguous pairing")
    paired = None
    if base_group is not None:
        base_protocol = _protocol(baseline)
        cand_protocol = _protocol(candidate)
        if baseline["metrics_version"] != candidate["metrics_version"]:
            reasons.append(f"metric version differs ({baseline['metrics_version']} vs "
                           f"{candidate['metrics_version']})")
        if base_protocol["seeds"] != cand_protocol["seeds"]:
            reasons.append(f"seed sets differ ({base_protocol['seeds']} vs {cand_protocol['seeds']})")
        for field, label in _GATE_FIELDS:
            left, right = base_protocol.get(field), cand_protocol.get(field)
            if left != right:
                if field == "terrain_protocol":
                    before, after = json.loads(left), json.loads(right)
                    changed = sorted(key for key in set(before) | set(after)
                                     if before.get(key) != after.get(key))
                    reasons.append(f"{label} differs: " + ", ".join(changed))
                else:
                    reasons.append(f"{label} differs ({left} vs {right})")
        if (baseline["schema"] == candidate["schema"] == "experiment-v2"):
            _compare_v2_identity(baseline, candidate, base_group, group, reasons)
        else:
            _compare_actual_identity(baseline, candidate, base_group, group, reasons)

    compatible = base_group is not None and not reasons
    if compatible:
        base_rows = {row["seed"]: row for row in baseline["rows"]
                     if _group_key(row) == _group_key(base_group)}
        cand_rows = {row["seed"]: row for row in candidate["rows"]
                     if _group_key(row) == _group_key(group)}
        common = sorted(set(base_rows) & set(cand_rows))
        transitions = {"both_success": 0, "gained": 0, "lost": 0,
                       "both_failure": 0, "baseline_error": 0, "candidate_error": 0,
                       "unknown_pairs": 0}
        evaluated_pairs = 0
        forward = []
        upright = []
        for seed in common:
            left, right = base_rows[seed], cand_rows[seed]
            if left["status"] == "error":
                transitions["baseline_error"] += 1
            if right["status"] == "error":
                transitions["candidate_error"] += 1
            if left["status"] != "completed" or right["status"] != "completed":
                transitions["unknown_pairs"] += 1
                continue
            evaluated_pairs += 1
            left_ok = left["success"] is True
            right_ok = right["success"] is True
            if left_ok and right_ok:
                transitions["both_success"] += 1
            elif right_ok and not left_ok:
                transitions["gained"] += 1
            elif left_ok and not right_ok:
                transitions["lost"] += 1
            else:
                transitions["both_failure"] += 1
            if (left["status"] == "completed" and right["status"] == "completed"
                    and isinstance(left.get("forward_m"), (int, float))
                    and isinstance(right.get("forward_m"), (int, float))):
                forward.append(float(right["forward_m"]) - float(left["forward_m"]))
            if (left["status"] == "completed" and right["status"] == "completed"
                    and isinstance(left.get("upright_s"), (int, float))
                    and isinstance(right.get("upright_s"), (int, float))):
                upright.append(float(right["upright_s"]) - float(left["upright_s"]))
        paired = {
            "seeds": common,
            "evaluated_pairs": evaluated_pairs,
            "outcomes": transitions,
            "mean_forward_delta_m": sum(forward) / len(forward) if forward else None,
            "mean_upright_delta_s": sum(upright) / len(upright) if upright else None,
            "forward_pairs": len(forward),
            "upright_pairs": len(upright),
        }
    return {
        "baseline_experiment": baseline["id"],
        "candidate_experiment": candidate["id"],
        "is_baseline": baseline is candidate,
        "robot": group["robot"],
        "controller": group["controller"],
        "terrain": group["terrain"],
        "task": group.get("task"),
        "baseline_controller": base_group["controller"] if base_group else None,
        "compatible": compatible,
        "reasons": reasons,
        "baseline": base_group,
        "candidate": group,
        "success_delta": ((group["successes"] - base_group["successes"])
                           if compatible else None),
        "success_delta_scope": "requested_runs",
        "success_delta_requested": ((group["successes"] - base_group["successes"])
                                    if compatible else None),
        "paired": paired if compatible else None,
    }


def compare_experiments(paths: Sequence[str | Path], *,
                        baseline: str | Path | None = None) -> dict:
    """Load and compare one or more artifact directories."""
    if not paths:
        raise CompareError("at least one experiment directory is required")
    experiments = [load_experiment(path) for path in paths]
    resolved = {}
    for experiment, original in zip(experiments, paths):
        key = str(Path(original).expanduser().resolve())
        if key in resolved:
            raise CompareError(f"duplicate experiment input: {original}")
        resolved[key] = experiment
    used = {}
    for experiment in experiments:
        base = Path(experiment["path"]).name
        used[base] = used.get(base, 0) + 1
        experiment["id"] = base if used[base] == 1 else f"{base}#{used[base]}"
    baseline_key = str(Path(baseline if baseline is not None else paths[0])
                       .expanduser().resolve())
    if baseline_key not in resolved:
        raise CompareError("baseline must be one of the input experiment directories")
    base_experiment = resolved[baseline_key]
    comparisons = []
    for experiment in experiments:
        for group in experiment["groups"]:
            comparisons.append(_compare_group(base_experiment, experiment, group))
    return {
        "schema_version": SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "baseline": base_experiment["id"],
        "compatible": all(item["compatible"] for item in comparisons),
        "experiments": [_public_experiment(experiment) for experiment in experiments],
        "comparisons": comparisons,
    }


def _public_experiment(experiment: dict) -> dict:
    manifest = experiment["manifest"]
    source = manifest.get("source", {}) if isinstance(manifest.get("source"), dict) else {}
    return {
        "id": experiment["id"],
        "path": experiment["path"],
        "schema": experiment["schema"],
        "metrics_version": experiment["metrics_version"],
        "created_utc": manifest.get("created_utc"),
        "git_head": source.get("git_head") if isinstance(source, dict) else None,
        "git_dirty": source.get("git_dirty") if isinstance(source, dict) else None,
        "protocol": _protocol(experiment),
        "groups": experiment["groups"],
        "rows": experiment["rows"],
    }


def _esc(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def _number(value: Any, digits: int = 3) -> str:
    if value is None:
        return "&mdash;"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (int, float)):
        if not math.isfinite(float(value)):
            return "&mdash;"
        return f"{float(value):.{digits}f}"
    return _esc(value)


def _rate(value: Any) -> str:
    return "&mdash;" if value is None else f"{100.0 * float(value):.1f}%"


def render_comparison_html(report: dict) -> str:
    """Render a completely self-contained, network-free HTML report."""
    comparisons = report["comparisons"]
    compatible_rows = sum(1 for item in comparisons if item["compatible"])
    overall = "COMPATIBLE" if report["compatible"] else "INCOMPATIBLE"
    overall_class = "ok" if report["compatible"] else "warn"
    rows_html = []
    for item in comparisons:
        cand = item["candidate"]
        if item["compatible"]:
            delta = f"{item['success_delta']:+d}"
            outcome = item["paired"]["outcomes"]
            paired = (f"+{outcome['gained']} / -{outcome['lost']} "
                      f"({outcome['both_success']} both success, "
                      f"{outcome['both_failure']} both failure; "
                      f"{outcome['unknown_pairs']} unknown/error)")
        else:
            delta = "&mdash;"
            paired = "&mdash;"
        rows_html.append(
            "<tr>"
            f"<td>{_esc(item['candidate_experiment'])}</td>"
            f"<td>{_esc(item['robot'])}</td>"
            f"<td>{_esc(item['controller'])}</td>"
            f"<td>{_esc(item['terrain'] or '')}</td>"
            f"<td>{_esc(item.get('task') or '')}</td>"
            f"<td class=\"{'ok' if item['compatible'] else 'warn'}\">"
            f"{'compatible' if item['compatible'] else 'incompatible'}</td>"
            f"<td>{cand['requested']}</td>"
            f"<td>{cand['completed']}</td>"
            f"<td>{cand['errors']}</td>"
            f"<td>{cand['successes']}</td>"
            f"<td>{_rate(cand['success_rate_requested'])}</td>"
            f"<td>{_rate(cand['success_rate_completed'])}</td>"
            f"<td>{delta}</td>"
            f"<td>{paired}</td>"
            "</tr>")
        if item["reasons"]:
            rows_html.append(
                "<tr class=\"reason\"><td colspan=\"14\">Incompatible: "
                f"{_esc('; '.join(item['reasons']))}</td></tr>")
    detail_parts = []
    for experiment in report["experiments"]:
        detail_parts.append(
            "<details><summary>"
            f"{_esc(experiment['id'])} &middot; {_esc(experiment['schema'])} "
            f"&middot; metric version {_esc(experiment['metrics_version'])}"
            "</summary><div class=\"meta\">")
        detail_parts.append(f"<div>Path: {_esc(experiment['path'])}</div>")
        detail_parts.append(
            f"<div>Created: {_esc(experiment['created_utc'] or 'unknown')}</div>")
        if experiment.get("git_head"):
            detail_parts.append(
                f"<div>Source revision: {_esc(experiment['git_head'])}"
                f"{' (dirty)' if experiment.get('git_dirty') else ''}</div>")
        detail_parts.append("</div>")
        for group in experiment["groups"]:
            heading = f"{_esc(group['robot'])} / {_esc(group['controller'])}"
            if group.get("task"):
                heading += f" / {_esc(group['task'])}"
            if group["terrain"]:
                heading += f" / {_esc(group['terrain'])}"
            detail_parts.append(f"<h3>{heading}</h3>")
            detail_parts.append(
                "<table class=\"trials\"><thead><tr><th>Seed</th><th>Status</th>"
                "<th>Success</th><th>Terminal</th><th>Forward m</th><th>Upright s</th>"
                "<th>Metrics (raw)</th><th>Failure</th><th>Trace</th>"
                "</tr></thead><tbody>")
            for row in experiment["rows"]:
                if (row["robot"], row["controller"], row["terrain"]) != (
                        group["robot"], group["controller"], group["terrain"]):
                    continue
                trace = Path(row["trace"]).name if row.get("trace") else ""
                success = ("yes" if row["success"] is True
                           else ("no" if row["status"] == "completed" else "&mdash;"))
                detail_parts.append(
                    "<tr>"
                    f"<td>{row['seed']}</td>"
                    f"<td>{_esc(row['status'])}</td>"
                    f"<td>{success}</td>"
                    f"<td>{_esc(row.get('terminal_reason') or '')}</td>"
                    f"<td>{_number(row.get('forward_m'))}</td>"
                    f"<td>{_number(row.get('upright_s'))}</td>"
                    f"<td>{_esc(json.dumps(row.get('metrics') or {}, sort_keys=True, ensure_ascii=False))}</td>"
                    f"<td>{_esc(row.get('error') or '')}</td>"
                    f"<td>{_esc(trace)}</td>"
                    "</tr>")
            detail_parts.append("</tbody></table>")
        detail_parts.append("</details>")
    baseline_path = next(item["path"] for item in report["experiments"]
                         if item["id"] == report["baseline"])
    repro = ("python -m openmotion.cli compare "
             + " ".join(item["path"] for item in report["experiments"])
             + f" --baseline {baseline_path} --output <OUT>")
    css = """
    :root { color-scheme: light; }
    body { margin: 0; background: #ffffff; color: #10243e;
      font-family: "Times New Roman", "SimSun", "宋体", serif; font-size: 19px;
      line-height: 1.45; }
    header { background: #10243e; color: #ffffff; padding: 26px 32px;
      border-bottom: 5px solid #0f8b8d; }
    h1 { margin: 0 0 6px; font-size: 34px; font-weight: 700; letter-spacing: .2px; }
    h2 { margin: 30px 0 10px; font-size: 25px; color: #10243e;
      border-bottom: 2px solid #0f8b8d; padding-bottom: 4px; }
    h3 { margin: 18px 0 6px; font-size: 20px; color: #0b5f61; }
    .subtle { color: #c8d7e6; font-size: 17px; }
    main { padding: 22px 32px 42px; max-width: 1400px; }
    .banner { display: inline-block; padding: 7px 14px; border-radius: 3px;
      font-weight: 700; letter-spacing: .6px; margin: 12px 0 4px; }
    .banner.ok { background: #e4f4f2; color: #08605f; border: 1px solid #0f8b8d; }
    .banner.warn { background: #fff1e2; color: #8a4a00; border: 1px solid #c67a1e; }
    .ok { color: #08605f; font-weight: 700; }
    .warn { color: #9a5200; font-weight: 700; }
    .meta { color: #42566d; font-size: 15px; margin: 4px 0 10px; }
    table { border-collapse: collapse; width: 100%; margin: 10px 0 22px;
      font-size: 16px; }
    th { background: #eaf1f5; color: #10243e; text-align: left; padding: 8px 9px;
      border-bottom: 2px solid #0f8b8d; white-space: nowrap; }
    td { padding: 7px 9px; border-bottom: 1px solid #d9e3ea; vertical-align: top; }
    tr.reason td { color: #8a4a00; background: #fff8ef; font-size: 15px; }
    details { margin: 12px 0; border: 1px solid #d9e3ea; border-radius: 3px;
      padding: 10px 14px; }
    summary { cursor: pointer; font-weight: 700; color: #10243e; }
    .foot { margin-top: 28px; color: #5b6d80; font-size: 14px; }
    code { font-size: 14px; background: #f3f6f8; padding: 2px 5px; }
    """
    return (
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
        "<title>OpenMotion experiment comparison</title>"
        f"<style>{css}</style></head><body>"
        "<header><h1>OpenMotion experiment comparison</h1>"
        f"<div class=\"subtle\">Baseline: {_esc(report['baseline'])} &middot; "
        f"{len(report['experiments'])} experiment(s) &middot; generated "
        f"{_esc(report['created_utc'])}</div>"
        "</header><main>"
        f"<div class=\"banner {overall_class}\">{overall}</div>"
        f"<div class=\"subtle\">Compatible group comparisons: {compatible_rows} / "
        f"{len(comparisons)}</div>"
        "<h2>Group comparison</h2>"
        "<table><thead><tr><th>Experiment</th><th>Robot</th><th>Controller</th>"
        "<th>Terrain</th><th>Task</th><th>Compatibility</th><th>Requested</th><th>Completed</th>"
        "<th>Errors</th><th>Successes</th><th>Success / requested</th>"
        "<th>Success / completed</th><th>&Delta; successes (requested runs) "
        "vs baseline</th><th>Paired gains / losses (completed pairs)</th>"
        "</tr></thead><tbody>"
        + "".join(rows_html) + "</tbody></table>"
        "<h2>Per-trial details</h2>" + "".join(detail_parts) +
        "<details><summary>Reproduction and provenance</summary><div class=\"meta\">"
        f"<div>Comparison command: <code>{_esc(repro)}</code></div>"
        "<div>Compatibility excludes controller identity and controller parameters. "
        "It requires matching actual model/scene hashes, reset configuration and seed set, "
        "control/physics time step, horizon, success gates and metric version.</div>"
        "<div>The success delta compares requested-run success counts. Paired outcome "
        "changes count only seeds completed on both sides; error/non-completed pairs are "
        "reported as unknown.</div>"
        "<div>Synthetic significance is not computed; only absolute counts and paired "
        "outcome changes are reported.</div></div></details>"
        "<div class=\"foot\">Offline report. No external scripts, fonts, images or network "
        "requests are used.</div>"
        "</main></body></html>")


def _comparison_csv(report: dict) -> str:
    buffer = io.StringIO()
    columns = ["baseline_experiment", "candidate_experiment", "robot", "controller",
               "terrain", "task", "compatible", "reasons", "baseline_requested",
               "baseline_completed", "baseline_errors", "baseline_successes",
               "baseline_success_rate_requested", "baseline_success_rate_completed",
               "candidate_requested", "candidate_completed", "candidate_errors",
               "candidate_successes", "candidate_success_rate_requested",
               "candidate_success_rate_completed", "success_delta",
               "success_delta_scope", "success_delta_requested", "paired_gained",
               "paired_lost", "paired_both_success", "paired_both_failure",
               "paired_unknown", "paired_evaluated",
               "paired_baseline_errors", "paired_candidate_errors",
               "paired_mean_forward_delta_m", "paired_mean_upright_delta_s"]
    writer = csv.DictWriter(buffer, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for item in report["comparisons"]:
        base = item["baseline"] or {}
        cand = item["candidate"]
        paired = item["paired"] or {}
        outcomes = paired.get("outcomes", {})
        writer.writerow({
            "baseline_experiment": item["baseline_experiment"],
            "candidate_experiment": item["candidate_experiment"],
            "robot": item["robot"],
            "controller": item["controller"],
            "terrain": item["terrain"] or "",
            "task": item.get("task") or "",
            "compatible": item["compatible"],
            "reasons": "; ".join(item["reasons"]),
            "baseline_requested": base.get("requested", ""),
            "baseline_completed": base.get("completed", ""),
            "baseline_errors": base.get("errors", ""),
            "baseline_successes": base.get("successes", ""),
            "baseline_success_rate_requested": base.get("success_rate_requested", ""),
            "baseline_success_rate_completed": base.get("success_rate_completed", ""),
            "candidate_requested": cand.get("requested", ""),
            "candidate_completed": cand.get("completed", ""),
            "candidate_errors": cand.get("errors", ""),
            "candidate_successes": cand.get("successes", ""),
            "candidate_success_rate_requested": cand.get("success_rate_requested", ""),
            "candidate_success_rate_completed": cand.get("success_rate_completed", ""),
            "success_delta": (item["success_delta"]
                              if item["success_delta"] is not None else ""),
            "success_delta_scope": item["success_delta_scope"],
            "success_delta_requested": (item["success_delta_requested"]
                                        if item["success_delta_requested"] is not None
                                        else ""),
            "paired_gained": outcomes.get("gained", ""),
            "paired_lost": outcomes.get("lost", ""),
            "paired_both_success": outcomes.get("both_success", ""),
            "paired_both_failure": outcomes.get("both_failure", ""),
            "paired_unknown": outcomes.get("unknown_pairs", ""),
            "paired_evaluated": paired.get("evaluated_pairs", ""),
            "paired_baseline_errors": outcomes.get("baseline_error", ""),
            "paired_candidate_errors": outcomes.get("candidate_error", ""),
            "paired_mean_forward_delta_m": paired.get("mean_forward_delta_m", ""),
            "paired_mean_upright_delta_s": paired.get("mean_upright_delta_s", ""),
        })
    return buffer.getvalue()


def write_comparison(report: dict, output: str | Path) -> dict:
    """Write comparison.json, comparison.csv and index.html."""
    destination = Path(output).expanduser()
    if destination.exists() and not destination.is_dir():
        raise CompareError(f"comparison output is not a directory: {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    json_path = destination / "comparison.json"
    csv_path = destination / "comparison.csv"
    html_path = destination / "index.html"
    json_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    csv_path.write_text(_comparison_csv(report), encoding="utf-8")
    html_path.write_text(render_comparison_html(report), encoding="utf-8")
    return {"json": str(json_path), "csv": str(csv_path), "html": str(html_path)}
