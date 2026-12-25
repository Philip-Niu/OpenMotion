"""Portable, integrity-checked experiment evidence bundles.

An experiment bundle contains the original evidence bytes and the exact bytes of
explicit single-file controller plugins.  External robot model files and imported
plugin dependencies are *requirements*, not silently redistributed assets.

The functions in this module never execute a plugin unless :func:`run_bundle`
explicitly reaches the ordinary experiment runner after every integrity and model
preflight check has passed.

SHA-256 and inventory checks establish byte integrity relative to ``bundle.json``.
They do not authenticate the exporter or the original source.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import math
import os
import platform
import shutil
import tempfile
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

import numpy as np

from openmotion.bench.compare import CompareError, load_experiment
from openmotion.experiments import validate_config
from openmotion.runtime import RobotSession, list_controllers, project_root
from openmotion.policies.onnx import (
    CONTRACT_SCHEMA, PROVENANCE_SCHEMA, STORAGE_SELF_CONTAINED, STORAGE_STATUSES,
    contract_sha256, normalize_contract,
)

BUNDLE_SCHEMA = "openmotion-experiment-bundle"
BUNDLE_SCHEMA_VERSION = 1
BUNDLE_SCHEMA_VERSION_V1 = 1
BUNDLE_SCHEMA_VERSION_V2 = 2
BUNDLE_SCHEMA_VERSION_V3 = 3
_EXPERIMENT_SCHEMA = "experiment-v1"
_SHA256_LEN = 64
_PLUGIN_DEPENDENCY_NOTE = (
    "Only this single Python source file was packaged. Its imports and any sibling "
    "modules, native libraries, data, or credentials must be provisioned by the caller; "
    "completeness is not inferred."
)
_EXTERNAL_RESOURCE_NOTES = (
    "Robot scene files, XML includes, meshes, and compiled model assets are not packaged.",
    "Plugin imports, sibling modules, native libraries, data, and credentials are not inferred or packaged.",
    "This is a requirement manifest, not a claim that every runtime dependency is present.",
)
_SOURCE_IDENTITY_EVIDENCE = "evidence/manifest.json#source"
_AUTHENTICATION_LIMITATION = (
    "SHA-256 values detect changed bytes relative to bundle.json, but do not authenticate "
    "the exporter or original source."
)
_POLICY_EXTERNAL_RESOURCE_NOTE = (
    "ONNX policy checkpoints are not packaged; bind them with --policy ROBOT_ID=PATH. "
    "Bundle replay requires self-contained checkpoint bytes whose SHA-256 matches the "
    "original evidence."
)
_EXTERNAL_CONTROLLER_REQUIREMENTS = {
    "onnx": "controller 'onnx' reads an external ONNX model from its 'spec' parameter; "
            "this bundle does not package arbitrary model assets",
    "playground": "controller 'playground' requires an external MuJoCo Playground "
                  "checkpoint and deployment profile that this bundle does not package",
    "agile": "controller 'agile' requires an external AGILE checkpoint and native "
             "AGILE execution contract that this bundle does not package",
}
_BASE_CONTROLLER_DEPENDENCIES = {
    "kinematic_qp": ["scipy"],
}
_TOP_LEVEL_KEYS = {
    "schema", "schema_version", "created_utc", "experiment", "config",
    "source_experiment", "replay_config", "replay_config_sha256", "evidence",
    "plugins", "models", "controller_requirements", "external_resources",
    "runtime", "inventory", "limitations",
}


class BundleError(ValueError):
    """Raised when a bundle cannot be exported, validated, or replayed safely."""


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      allow_nan=False, separators=(",", ":"))


def _reject_constant(token: str):
    raise BundleError(f"non-finite JSON constant {token!r}")


def _no_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise BundleError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _check_finite(value: Any, where: str) -> None:
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return
    if isinstance(value, (int, float)):
        if not math.isfinite(float(value)):
            raise BundleError(f"non-finite number at {where}")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            _check_finite(item, f"{where}.{key}")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _check_finite(item, f"{where}[{index}]")
        return
    raise BundleError(f"unsupported JSON value at {where}")


def _evidence_rows(path: Path) -> list[dict]:
    if path.is_symlink():
        raise BundleError("runs.jsonl must not be a symlink")
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise BundleError(f"cannot read runs.jsonl at {path}: {error}") from error
    rows = []
    for number, line in enumerate(lines, 1):
        if not line.strip():
            raise BundleError(f"blank line {number} in runs.jsonl")
        try:
            row = json.loads(line, parse_constant=_reject_constant,
                             object_pairs_hook=_no_duplicate_keys)
        except BundleError:
            raise
        except (ValueError, TypeError) as error:
            raise BundleError(
                f"invalid JSON on runs.jsonl line {number}: {error}") from error
        _check_finite(row, f"runs.jsonl line {number}")
        rows.append(_require_mapping(row, f"runs.jsonl line {number}"))
    if not rows:
        raise BundleError("runs.jsonl contains no rows")
    return rows


def _load_strict_json(path: Path, what: str) -> Any:
    if path.is_symlink():
        raise BundleError(f"{what} must not be a symlink: {path}")
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        raise BundleError(f"cannot read {what} at {path}: {error}") from error
    try:
        value = json.loads(text, parse_constant=_reject_constant,
                           object_pairs_hook=_no_duplicate_keys)
    except BundleError:
        raise
    except (ValueError, TypeError) as error:
        raise BundleError(f"invalid JSON in {what} at {path}: {error}") from error
    _check_finite(value, what)
    return value


def _require_mapping(value: Any, where: str) -> dict:
    if not isinstance(value, dict):
        raise BundleError(f"{where} must be a JSON object")
    return value


def _require_list(value: Any, where: str) -> list:
    if not isinstance(value, list):
        raise BundleError(f"{where} must be a JSON array")
    return value


def _require_str(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise BundleError(f"{where} must be a non-empty string")
    return value


def _require_sha(value: Any, where: str) -> str:
    text = _require_str(value, where).lower()
    if len(text) != _SHA256_LEN or any(ch not in "0123456789abcdef" for ch in text):
        raise BundleError(f"{where} must be a 64-character hex SHA-256 digest")
    return text


def _require_number(value: Any, where: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BundleError(f"{where} must be a finite number")
    number = float(value)
    if not math.isfinite(number) or (positive and number <= 0):
        raise BundleError(f"{where} must be finite{' and positive' if positive else ''}")
    return number


def _safe_relpath(value: Any, where: str) -> str:
    text = _require_str(value, where)
    if "\\" in text or ":" in text:
        raise BundleError(f"{where} must be a POSIX relative path: {text!r}")
    pure = PurePosixPath(text)
    if pure.is_absolute() or not pure.parts:
        raise BundleError(f"{where} must be relative: {text!r}")
    if any(part in ("", ".", "..") for part in pure.parts):
        raise BundleError(f"{where} contains an unsafe path component: {text!r}")
    if pure.as_posix() != text:
        raise BundleError(f"{where} is not a normalized relative path: {text!r}")
    return text


def _contained_path(root: Path, relative: str, where: str) -> Path:
    relative = _safe_relpath(relative, where)
    candidate = root
    for part in PurePosixPath(relative).parts:
        candidate = candidate / part
        if candidate.is_symlink():
            raise BundleError(f"{where} traverses a symlink: {relative!r}")
    try:
        candidate.resolve().relative_to(root.resolve())
    except (OSError, ValueError) as error:
        raise BundleError(f"{where} escapes the bundle directory: {relative!r}") from error
    return candidate


def _walk_relpaths(root: Path) -> list[str]:
    paths: list[str] = []
    for directory, names, files in os.walk(root, followlinks=False):
        current = Path(directory)
        for name in names:
            path = current / name
            if path.is_symlink():
                raise BundleError(f"bundle contains a symlinked directory: {path}")
        for name in files:
            path = current / name
            if path.is_symlink():
                raise BundleError(f"bundle contains a symlinked file: {path}")
            if not path.is_file():
                raise BundleError(f"bundle contains a non-regular file: {path}")
            paths.append(path.relative_to(root).as_posix())
    return sorted(paths)


def _inventory(root: Path) -> list[dict]:
    records = []
    for relative in _walk_relpaths(root):
        if relative == "bundle.json":
            continue
        path = root / relative
        role = ("evidence" if relative.startswith("evidence/")
                else "plugin" if relative.startswith("plugins/")
                else "other")
        records.append({"path": relative, "sha256": _sha256_file(path),
                        "size": path.stat().st_size, "role": role})
    return records


def _versions() -> dict:
    result = {"python": platform.python_version(), "platform": platform.platform()}
    for name in ("numpy", "mujoco", "PyYAML"):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result


def _resolve_declared(path: str, base: Path) -> Path:
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = base / candidate
    return candidate.resolve()


def _imports_from_source(source: bytes, where: str) -> list[str]:
    try:
        tree = ast.parse(source, filename=where)
    except SyntaxError as error:
        raise BundleError(f"{where} is not valid Python: {error}") from error
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            prefix = "." * int(node.level or 0)
            modules.add(prefix + (node.module or ""))
    return sorted(module for module in modules if module)


def _plugin_records(experiment: dict, base: Path) -> tuple[list[dict], list[str]]:
    config = experiment["manifest"]["config"]
    declared = config.get("plugins", [])
    if not isinstance(declared, list) or any(not isinstance(item, str) or not item.strip()
                                              for item in declared):
        raise BundleError("frozen config plugins must be a list of non-empty file paths")
    recorded = experiment["manifest"].get("plugins", [])
    if not isinstance(recorded, list):
        raise BundleError("evidence manifest plugins must be a JSON array")
    if len(declared) != len(recorded):
        raise BundleError(
            "plugin provenance conflict: frozen config declares "
            f"{len(declared)} plugin(s) but evidence manifest records {len(recorded)}")

    resolved_declared = [_resolve_declared(item, base) for item in declared]
    if len(set(resolved_declared)) != len(resolved_declared):
        raise BundleError("frozen config declares the same plugin path more than once")

    by_path: dict[str, dict] = {}
    for index, record in enumerate(recorded):
        record = _require_mapping(record, f"evidence manifest plugins[{index}]")
        record_path = _require_str(record.get("path"), f"plugins[{index}].path")
        resolved = _resolve_declared(record_path, base)
        key = str(resolved)
        if key in by_path:
            raise BundleError(f"evidence manifest records duplicate plugin path: {record_path}")
        by_path[key] = record

    expected_paths = {str(path) for path in resolved_declared}
    if set(by_path) != expected_paths:
        missing = sorted(expected_paths - set(by_path))
        extra = sorted(set(by_path) - expected_paths)
        raise BundleError(
            f"plugin provenance mismatch: missing manifest records={missing}, "
            f"unexpected records={extra}")

    plugins: list[dict] = []
    bundled_paths: list[str] = []
    for index, (declaration, resolved) in enumerate(zip(declared, resolved_declared)):
        record = by_path[str(resolved)]
        recorded_sha = _require_sha(record.get("sha256"), f"plugins[{index}].sha256")
        if resolved.is_symlink() or not resolved.is_file():
            raise BundleError(f"declared plugin is missing or is a symlink: {declaration}")
        source = resolved.read_bytes()
        current_sha = _sha256_bytes(source)
        if current_sha != recorded_sha:
            raise BundleError(
                f"plugin source drift for {declaration}: recorded {recorded_sha}, "
                f"current bytes {current_sha}")
        registered = record.get("registered_controllers", [])
        if (not isinstance(registered, list)
                or any(not isinstance(item, str) or not item for item in registered)):
            raise BundleError(f"plugins[{index}].registered_controllers must be strings")
        original_path = _require_str(record.get("path"), f"plugins[{index}].path")
        bundled_relative = f"plugins/{index:04d}_{resolved.name}"
        bundled_paths.append(bundled_relative)
        plugins.append({
            "declared": declaration,
            "original_path": original_path,
            "sha256": current_sha,
            "registered_controllers": list(registered),
            "bundled_path": bundled_relative,
            "imports": _imports_from_source(source, declaration),
            "dependencies_note": _PLUGIN_DEPENDENCY_NOTE,
            "source_match_at_export": True,
        })
    return plugins, bundled_paths


def _consistent_completed_rows(robot_id: str, rows: list[dict]) -> dict:
    completed = [row for row in rows
                 if row["robot"] == robot_id and row["status"] == "completed"]
    if not completed:
        raise BundleError(
            f"robot {robot_id!r} has no completed trial; a replay contract cannot be derived")

    fields = ("model_path", "scene_sha256", "compiled_model_sha256", "joint_names",
              "home", "actuator_contract", "control_dt_s", "physics_dt_s",
              "action_semantics")
    values: dict[str, Any] = {}
    for field in fields:
        present = [row for row in completed if row.get(field) is not None]
        if len(present) != len(completed):
            raise BundleError(
                f"robot {robot_id!r} completed rows do not all record {field}")
        first = present[0][field]
        canonical = _canonical(first)
        for row in present[1:]:
            if _canonical(row[field]) != canonical:
                raise BundleError(
                    f"robot {robot_id!r} has inconsistent {field} across completed rows")
        values[field] = first
    return values


def _policy_requirement(robot_id: str, provenance: dict) -> dict:
    provenance = _require_mapping(provenance, f"robot {robot_id} ONNX provenance")
    if provenance.get("provenance_schema") != PROVENANCE_SCHEMA:
        raise BundleError(
            f"robot {robot_id}: unsupported ONNX provenance schema "
            f"{provenance.get('provenance_schema')!r}")
    if provenance.get("policy_contract_schema") != CONTRACT_SCHEMA:
        raise BundleError(f"robot {robot_id}: unsupported ONNX policy contract schema")
    try:
        contract = normalize_contract(provenance.get("policy_contract"))
    except (TypeError, ValueError) as error:
        raise BundleError(f"robot {robot_id}: invalid ONNX policy contract: {error}") from error
    contract_hash = _require_sha(provenance.get("policy_contract_sha256"),
                                 f"robot {robot_id} policy_contract_sha256")
    if contract_hash != contract_sha256(contract):
        raise BundleError(f"robot {robot_id}: ONNX policy contract hash is inconsistent")
    checkpoint_path = _require_str(provenance.get("model_path"),
                                   f"robot {robot_id} ONNX checkpoint path")
    checkpoint_sha = _require_sha(provenance.get("model_sha256"),
                                  f"robot {robot_id} ONNX checkpoint sha256")
    checkpoint = provenance.get("checkpoint")
    if checkpoint is not None:
        checkpoint = _require_mapping(checkpoint, f"robot {robot_id} checkpoint")
        if _require_str(checkpoint.get("path"), "checkpoint.path") != checkpoint_path:
            raise BundleError(f"robot {robot_id}: ONNX checkpoint path is inconsistent")
        if _require_sha(checkpoint.get("sha256"), "checkpoint.sha256") != checkpoint_sha:
            raise BundleError(f"robot {robot_id}: ONNX checkpoint hash is inconsistent")
        size = checkpoint.get("size")
        if size is not None and (type(size) is not int or size < 0):
            raise BundleError(f"robot {robot_id}: ONNX checkpoint size is invalid")
    storage = _require_mapping(provenance.get("storage"), f"robot {robot_id} ONNX storage")
    if set(storage) != {"status", "reason"}:
        raise BundleError(f"robot {robot_id}: ONNX storage has an unexpected field set")
    status = storage.get("status")
    if status not in STORAGE_STATUSES:
        raise BundleError(f"robot {robot_id}: unsupported ONNX storage status {status!r}")
    reason = storage.get("reason")
    if reason is not None and not isinstance(reason, str):
        raise BundleError(f"robot {robot_id}: ONNX storage reason must be a string or null")
    runtime = _require_mapping(provenance.get("runtime"), f"robot {robot_id} ONNX runtime")
    expected_runtime = {"onnxruntime", "onnx", "providers_requested", "providers_effective"}
    if set(runtime) != expected_runtime:
        raise BundleError(f"robot {robot_id}: ONNX runtime has an unexpected field set")
    for key in ("onnxruntime", "onnx"):
        value = runtime.get(key)
        if value is not None and not isinstance(value, str):
            raise BundleError(f"robot {robot_id}: ONNX runtime {key} must be a string or null")
    for key in ("providers_requested", "providers_effective"):
        value = runtime.get(key)
        if (not isinstance(value, list) or not value
                or any(not isinstance(item, str) or not item for item in value)):
            raise BundleError(f"robot {robot_id}: ONNX runtime {key} must be string names")
    return {
        "robot": robot_id,
        "controller": "onnx",
        "required": True,
        "packaged": False,
        "binding_cli": f"--policy {robot_id}=PATH",
        "contract": contract,
        "contract_sha256": contract_hash,
        "checkpoint": {"path": checkpoint_path, "sha256": checkpoint_sha},
        "storage": {"status": status, "reason": reason},
        "runtime": {
            "onnxruntime": runtime.get("onnxruntime"),
            "onnx": runtime.get("onnx"),
            "providers_requested": list(runtime["providers_requested"]),
            "providers_effective": list(runtime["providers_effective"]),
        },
    }


def _policy_requirements(experiment: dict, rows: list[dict]) -> list[dict] | None:
    """Derive per-robot ONNX requirements; None keeps legacy v1 evidence."""
    config = experiment["manifest"]["config"]
    if not any(entry.get("id") == "onnx" for entry in config["controllers"]):
        return None
    requirements: list[dict] = []
    for robot in config["robots"]:
        robot_id = _require_str(robot.get("id"), "frozen config robot id")
        completed = [row for row in rows
                     if row.get("robot") == robot_id
                     and row.get("controller") == "onnx"
                     and row.get("status") == "completed"]
        if not completed:
            return None
        identities: list[str] = []
        requirement = None
        for row in completed:
            provenance = row.get("controller_provenance")
            if (not isinstance(provenance, dict)
                    or provenance.get("provenance_schema") != PROVENANCE_SCHEMA):
                return None
            current = _policy_requirement(robot_id, provenance)
            identity = _canonical({
                "contract": current["contract"],
                "contract_sha256": current["contract_sha256"],
                "checkpoint": current["checkpoint"],
                "storage": current["storage"],
            })
            if identities and identity != identities[0]:
                raise BundleError(
                    f"robot {robot_id}: completed ONNX trials disagree on policy contract, "
                    "checkpoint identity, or storage")
            identities.append(identity)
            if requirement is None:
                requirement = current
        requirements.append(requirement)
    return requirements


def _derive_models(experiment: dict, rows: list[dict]) -> list[dict]:
    config = experiment["manifest"]["config"]
    control_dt = float(config.get("simulation", {}).get("dt", 0.005))
    models = []
    for robot in config["robots"]:
        robot_id = _require_str(robot.get("id"), "frozen config robot id")
        values = _consistent_completed_rows(robot_id, rows)
        model_path = _require_str(values["model_path"], f"robot {robot_id} model_path")
        scene_sha = _require_sha(values["scene_sha256"], f"robot {robot_id} scene_sha256")
        compiled_sha = _require_sha(values["compiled_model_sha256"],
                                    f"robot {robot_id} compiled_model_sha256")
        joint_names = values["joint_names"]
        if (not isinstance(joint_names, list) or not joint_names
                or any(not isinstance(name, str) or not name for name in joint_names)
                or len(set(joint_names)) != len(joint_names)):
            raise BundleError(f"robot {robot_id} joint_names must be unique non-empty strings")
        home = values["home"]
        if (not isinstance(home, list)
                or any(isinstance(item, bool) or not isinstance(item, (int, float))
                       for item in home)):
            raise BundleError(f"robot {robot_id} home must be a numeric array")
        if len(home) != len(joint_names):
            raise BundleError(f"robot {robot_id} home length does not match joint_names")
        if not np.isfinite(np.asarray(home, dtype=float)).all():
            raise BundleError(f"robot {robot_id} home contains non-finite values")
        actuator = values["actuator_contract"]
        if not isinstance(actuator, (str, dict, list)):
            raise BundleError(f"robot {robot_id} actuator_contract has an unsupported type")
        recorded_dt = _require_number(values["control_dt_s"],
                                      f"robot {robot_id} control_dt_s", positive=True)
        physics_dt = _require_number(values["physics_dt_s"],
                                     f"robot {robot_id} physics_dt_s", positive=True)
        if not math.isclose(recorded_dt, control_dt, rel_tol=0.0, abs_tol=1e-12):
            raise BundleError(
                f"robot {robot_id} completed control_dt_s={recorded_dt} does not match "
                f"frozen simulation.dt={control_dt}")
        semantics = _require_str(values["action_semantics"],
                                 f"robot {robot_id} action_semantics")
        if semantics != "joint_position_offset_from_home_rad":
            raise BundleError(
                f"robot {robot_id}: unsupported action semantics {semantics!r}")
        models.append({
            "robot": robot_id,
            "required": True,
            "packaged": False,
            "original_model_path": model_path,
            "scene_sha256": scene_sha,
            "compiled_model_sha256": compiled_sha,
            "joint_names": list(joint_names),
            "home": [float(item) for item in home],
            "actuator_contract": actuator,
            "control_dt_s": recorded_dt,
            "physics_dt_s": physics_dt,
            "action_semantics": semantics,
            "binding_cli": f"--model {robot_id}=PATH",
            "note": "External robot scene and all includes/meshes must be provided by the caller.",
        })
    return models


def _controller_requirements(config: dict, plugins: list[dict], *,
                             policies: list[dict] | None = None) -> list[dict]:
    plugin_sources: dict[str, dict] = {}
    for plugin in plugins:
        for key in plugin["registered_controllers"]:
            if key in plugin_sources:
                raise BundleError(
                    f"controller {key!r} is registered by more than one bundled plugin")
            plugin_sources[key] = plugin
    base_keys = {entry.key for entry in list_controllers()}
    requirements = []
    for controller in config["controllers"]:
        controller_id = _require_str(controller.get("id"), "frozen config controller id")
        if controller_id == "onnx" and policies is not None:
            requirements.append({
                "id": controller_id, "source": "builtin", "supported": True,
                "dependencies": ["onnxruntime"],
                "dependencies_provisioned": False,
                "policy_requirements": True,
                "reason": ("External ONNX checkpoints are bound with --policy ROBOT_ID=PATH "
                           "and verified against the recorded policy contract and checkpoint "
                           "SHA-256; onnxruntime is not packaged."),
            })
        elif controller_id in _EXTERNAL_CONTROLLER_REQUIREMENTS:
            requirements.append({
                "id": controller_id, "source": "builtin", "supported": False,
                "reason": _EXTERNAL_CONTROLLER_REQUIREMENTS[controller_id],
                "dependencies_provisioned": False,
            })
        elif controller_id in plugin_sources:
            plugin = plugin_sources[controller_id]
            requirements.append({
                "id": controller_id, "source": "bundled_plugin", "supported": True,
                "plugin": plugin["bundled_path"],
                "imports": plugin["imports"],
                "dependencies_provisioned": False,
                "reason": _PLUGIN_DEPENDENCY_NOTE,
            })
        elif controller_id in base_keys:
            dependencies = _BASE_CONTROLLER_DEPENDENCIES.get(controller_id, [])
            requirements.append({
                "id": controller_id, "source": "builtin", "supported": True,
                "dependencies": list(dependencies),
                "dependencies_provisioned": False if dependencies else True,
                "reason": ("Runtime packages are part of the caller environment; "
                           "they are not packaged as Python wheels in this bundle."),
            })
        else:
            requirements.append({
                "id": controller_id, "source": "unknown", "supported": False,
                "reason": "controller is not registered in this process or a bundled plugin",
                "dependencies_provisioned": False,
            })
    return requirements


def _expected_replay_config(config: dict, bundled_paths: list[str], *,
                            policies: list[dict] | None = None) -> dict:
    replay = copy.deepcopy(config)
    if "plugins" in replay or bundled_paths:
        replay["plugins"] = list(bundled_paths)
    for robot in replay["robots"]:
        robot.pop("model_path", None)
    if policies is not None:
        for controller in replay["controllers"]:
            if controller.get("id") == "onnx":
                parameters = controller.get("parameters")
                if isinstance(parameters, dict):
                    parameters.pop("spec", None)
        for robot in replay["robots"]:
            overrides = robot.get("controller_parameters")
            if isinstance(overrides, dict):
                onnx_parameters = overrides.get("onnx")
                if isinstance(onnx_parameters, dict):
                    onnx_parameters.pop("spec", None)
    return replay


def _source_hashes(run: Path, summary_csv: bool) -> dict:
    hashes = {
        "manifest_sha256": _sha256_file(run / "manifest.json"),
        "runs_sha256": _sha256_file(run / "runs.jsonl"),
        "summary_sha256": _sha256_file(run / "summary.json"),
    }
    hashes["summary_csv_sha256"] = (
        _sha256_file(run / "summary.csv") if summary_csv else None)
    return hashes


def _copy_byte_exact(source: Path, destination: Path) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as source_stream, destination.open("wb") as dest_stream:
        shutil.copyfileobj(source_stream, dest_stream, length=1024 * 1024)
    return _sha256_file(destination)


def export_bundle(run: str | Path, output: str | Path, *, root: str | Path | None = None) -> dict:
    """Export one validated experiment directory without executing plugins."""
    run_path = Path(run).expanduser().resolve()
    manifest_candidate = _require_mapping(
        _load_strict_json(run_path / "manifest.json", "manifest.json"), "manifest.json")
    if manifest_candidate.get("schema") == 4:
        from openmotion.terrain_bundle import export_terrain_bundle
        return export_terrain_bundle(run_path, output)
    if manifest_candidate.get("schema_version") == 2:
        from openmotion.contribution_bundle import export_contribution_bundle
        return export_contribution_bundle(run_path, output, root=root)
    try:
        experiment = load_experiment(run_path)
    except CompareError as error:
        raise BundleError(f"experiment validation failed: {error}") from error
    if experiment["schema"] != _EXPERIMENT_SCHEMA:
        raise BundleError(
            f"unsupported experiment schema {experiment['schema']!r}; "
            f"only {_EXPERIMENT_SCHEMA} can be bundled")
    manifest = experiment["manifest"]
    config = manifest["config"]

    rows = _evidence_rows(run_path / "runs.jsonl")
    base = project_root(root)
    plugins, bundled_paths = _plugin_records(experiment, base)
    models = _derive_models(experiment, rows)
    policies = _policy_requirements(experiment, rows)
    controllers = _controller_requirements(config, plugins, policies=policies)
    replay = _expected_replay_config(config, bundled_paths, policies=policies)
    validate_config(replay)
    replay_sha = _sha256_bytes(_canonical(replay).encode("utf-8"))

    destination = Path(output).expanduser()
    if destination.is_symlink():
        raise BundleError(f"bundle output must not be a symlink: {destination}")
    destination_abs = destination.resolve()
    try:
        destination_abs.relative_to(run_path)
    except ValueError:
        pass
    else:
        raise BundleError("bundle output must not be inside the source experiment")

    if destination_abs.exists():
        if not destination_abs.is_dir():
            raise FileExistsError(f"bundle output exists and is not a directory: {destination}")
        if any(destination_abs.iterdir()):
            raise FileExistsError(f"refusing to overwrite non-empty bundle output: {destination}")
    destination_abs.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{destination_abs.name}.tmp-",
                                    dir=destination_abs.parent))
    try:
        evidence_dir = staging / "evidence"
        evidence_dir.mkdir()
        for name in ("manifest.json", "runs.jsonl", "summary.json"):
            _copy_byte_exact(run_path / name, evidence_dir / name)
        summary_csv = (run_path / "summary.csv").is_file()
        if summary_csv:
            _copy_byte_exact(run_path / "summary.csv", evidence_dir / "summary.csv")

        trace_records = []
        copied_traces: set[str] = set()
        for row in rows:
            trace = row.get("trace")
            if trace is None:
                continue
            relative = _safe_relpath(trace, "runs.jsonl trace")
            source_trace = _contained_path(run_path, relative, "runs.jsonl trace")
            if not source_trace.is_file():
                raise BundleError(f"referenced trace is missing: {relative}")
            if relative not in copied_traces:
                _copy_byte_exact(source_trace, _contained_path(
                    evidence_dir, relative, "trace destination"))
                copied_traces.add(relative)
            trace_records.append({
                "robot": row["robot"], "controller": row["controller"], "seed": row["seed"],
                "path": f"evidence/{relative}", "sha256": _sha256_file(source_trace),
            })

        for plugin in plugins:
            source = Path(plugin["original_path"])
            target = _contained_path(staging, plugin["bundled_path"], "plugin destination")
            target.parent.mkdir(parents=True, exist_ok=True)
            copied_sha = _copy_byte_exact(source, target)
            if copied_sha != plugin["sha256"]:
                raise BundleError(
                    f"plugin source changed while it was being exported: {plugin['declared']}")

        inventory = _inventory(staging)
        bundle = {
            "schema": BUNDLE_SCHEMA,
            "schema_version": (BUNDLE_SCHEMA_VERSION_V2 if policies is not None
                               else BUNDLE_SCHEMA_VERSION_V1),
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "experiment": {
                "id": run_path.name,
                "schema": experiment["schema"],
                "metrics_version": experiment["metrics_version"],
                "created_utc": manifest.get("created_utc"),
                "config_sha256": manifest.get("config_sha256"),
            },
            "config": config,
            "source_experiment": _source_hashes(run_path, summary_csv),
            "replay_config": replay,
            "replay_config_sha256": replay_sha,
            "evidence": {
                "directory": "evidence",
                "manifest": "evidence/manifest.json",
                "runs": "evidence/runs.jsonl",
                "summary": "evidence/summary.json",
                "summary_csv": "evidence/summary.csv" if summary_csv else None,
                "traces": trace_records,
            },
            "plugins": plugins,
            "models": models,
            "controller_requirements": controllers,
            "external_resources": _expected_external_resources(models, policies),
            "runtime": {
                "export_versions": _versions(),
                "original_versions": manifest.get("versions"),
                "source_identity_evidence": _SOURCE_IDENTITY_EVIDENCE,
            },
            "inventory": inventory,
            "limitations": [
                "Only explicit single-file Python controller plugins are packaged.",
                "External model bindings are required and are verified by scene bytes before replay.",
                "Controller imports are ordinary Python code and are not sandboxed.",
                _AUTHENTICATION_LIMITATION,
            ],
        }
        if policies is not None:
            bundle["policies"] = policies
        bundle_path = staging / "bundle.json"
        bundle_path.write_text(json.dumps(bundle, indent=2, ensure_ascii=False,
                                          allow_nan=False) + "\n", encoding="utf-8")
        _load_and_check(staging)
        if destination_abs.exists():
            destination_abs.rmdir()
        staging.rename(destination_abs)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return bundle


def _validate_bundle_shape(bundle: dict, bundle_root: Path) -> None:
    version = bundle.get("schema_version")
    if version not in (BUNDLE_SCHEMA_VERSION_V1, BUNDLE_SCHEMA_VERSION_V2):
        raise BundleError(f"unsupported bundle schema_version {version!r}")
    allowed = set(_TOP_LEVEL_KEYS)
    if version == BUNDLE_SCHEMA_VERSION_V2:
        allowed.add("policies")
    unknown = set(bundle) - allowed
    if unknown:
        raise BundleError(f"bundle.json has unknown keys: {sorted(unknown)}")
    missing = sorted(allowed - set(bundle))
    if missing:
        raise BundleError(f"bundle.json is missing keys: {missing}")
    if bundle.get("schema") != BUNDLE_SCHEMA:
        raise BundleError(f"unsupported bundle schema {bundle.get('schema')!r}")
    _require_str(bundle.get("created_utc"), "bundle.created_utc")
    experiment = _require_mapping(bundle.get("experiment"), "bundle.experiment")
    if experiment.get("schema") != _EXPERIMENT_SCHEMA:
        raise BundleError("only experiment-v1 evidence can be bundled")
    _require_mapping(bundle.get("config"), "bundle.config")
    _require_mapping(bundle.get("replay_config"), "bundle.replay_config")
    _require_sha(bundle.get("replay_config_sha256"), "bundle.replay_config_sha256")
    _require_mapping(bundle.get("source_experiment"), "bundle.source_experiment")
    _require_list(bundle.get("plugins"), "bundle.plugins")
    _require_list(bundle.get("models"), "bundle.models")
    _require_list(bundle.get("controller_requirements"), "bundle.controller_requirements")
    _require_mapping(bundle.get("external_resources"), "bundle.external_resources")
    _require_mapping(bundle.get("runtime"), "bundle.runtime")
    _require_list(bundle.get("inventory"), "bundle.inventory")
    limitations = _require_list(bundle.get("limitations"), "bundle.limitations")
    if any(not isinstance(item, str) for item in limitations):
        raise BundleError("bundle.limitations must be strings")
    if version == BUNDLE_SCHEMA_VERSION_V2:
        policies = _require_list(bundle.get("policies"), "bundle.policies")
        if not policies:
            raise BundleError("bundle.policies must contain at least one ONNX requirement")


def _verify_inventory(bundle_root: Path, inventory: list[dict]) -> None:
    declared: dict[str, dict] = {}
    for index, item in enumerate(inventory):
        item = _require_mapping(item, f"inventory[{index}]")
        if set(item) != {"path", "sha256", "size", "role"}:
            raise BundleError(f"inventory[{index}] must have path/sha256/size/role")
        relative = _safe_relpath(item.get("path"), f"inventory[{index}].path")
        if relative == "bundle.json":
            raise BundleError("inventory must not include bundle.json itself")
        digest = _require_sha(item.get("sha256"), f"inventory[{index}].sha256")
        size = item.get("size")
        if type(size) is not int or size < 0:
            raise BundleError(f"inventory[{index}].size must be a non-negative integer")
        role = item.get("role")
        if role not in {"evidence", "plugin", "other"}:
            raise BundleError(f"inventory[{index}].role is unsupported: {role!r}")
        if relative in declared:
            raise BundleError(f"inventory has duplicate path: {relative}")
        declared[relative] = {"sha256": digest, "size": size, "role": role}

    actual = set(_walk_relpaths(bundle_root)) - {"bundle.json"}
    missing = sorted(set(declared) - actual)
    extra = sorted(actual - set(declared))
    if missing or extra:
        raise BundleError(f"inventory mismatch: missing={missing}, unexpected={extra}")
    for relative, record in declared.items():
        path = _contained_path(bundle_root, relative, "inventory path")
        if path.stat().st_size != record["size"]:
            raise BundleError(f"inventory size mismatch for {relative}")
        if _sha256_file(path) != record["sha256"]:
            raise BundleError(f"inventory checksum mismatch for {relative}")
        expected_role = ("evidence" if relative.startswith("evidence/")
                         else "plugin" if relative.startswith("plugins/")
                         else "other")
        if record["role"] != expected_role:
            raise BundleError(f"inventory role mismatch for {relative}")


def _verify_plugins(bundle: dict, bundle_root: Path, experiment: dict) -> list[dict]:
    config_plugins = bundle["config"].get("plugins", [])
    plugins = bundle["plugins"]
    if len(plugins) != len(config_plugins):
        raise BundleError("bundle plugin count does not match frozen config declarations")
    evidence_plugins = experiment["manifest"].get("plugins", [])
    if len(evidence_plugins) != len(plugins):
        raise BundleError("bundle plugin count does not match evidence manifest records")

    evidence_by_original: dict[str, dict] = {}
    for index, record in enumerate(evidence_plugins):
        record = _require_mapping(record, f"evidence plugins[{index}]")
        recorded_path = _require_str(
            record.get("path"), f"evidence plugins[{index}].path")
        if recorded_path in evidence_by_original:
            raise BundleError(f"evidence manifest records duplicate plugin path: {recorded_path}")
        evidence_by_original[recorded_path] = record

    seen_paths = set()
    seen_original = set()
    verified = []
    for index, plugin in enumerate(plugins):
        plugin = _require_mapping(plugin, f"plugins[{index}]")
        required = {"declared", "original_path", "sha256", "registered_controllers",
                    "bundled_path", "imports", "dependencies_note",
                    "source_match_at_export"}
        if set(plugin) != required:
            raise BundleError(f"plugins[{index}] has an unexpected field set")
        declared = _require_str(plugin.get("declared"), f"plugins[{index}].declared")
        if declared != config_plugins[index]:
            raise BundleError(f"plugins[{index}] does not match frozen config declaration")
        original_path = _require_str(plugin.get("original_path"), f"plugins[{index}].original_path")
        digest = _require_sha(plugin.get("sha256"), f"plugins[{index}].sha256")
        bundled = _safe_relpath(plugin.get("bundled_path"), f"plugins[{index}].bundled_path")
        if not bundled.startswith("plugins/"):
            raise BundleError(f"plugins[{index}].bundled_path must be under plugins/")
        if bundled in seen_paths or original_path in seen_original:
            raise BundleError("bundle contains duplicate plugin provenance")
        seen_paths.add(bundled)
        seen_original.add(original_path)
        path = _contained_path(bundle_root, bundled, f"plugins[{index}].bundled_path")
        if not path.is_file():
            raise BundleError(f"bundled plugin is missing: {bundled}")
        if _sha256_file(path) != digest:
            raise BundleError(f"bundled plugin checksum mismatch: {bundled}")
        imports = _imports_from_source(path.read_bytes(), bundled)
        if plugin.get("imports") != imports:
            raise BundleError(f"bundled plugin imports are inconsistent: {bundled}")
        registered = plugin.get("registered_controllers")
        if (not isinstance(registered, list)
                or any(not isinstance(item, str) or not item for item in registered)):
            raise BundleError(f"plugins[{index}].registered_controllers must be strings")
        if plugin.get("dependencies_note") != _PLUGIN_DEPENDENCY_NOTE:
            raise BundleError(f"plugins[{index}] dependency boundary note is inconsistent")
        if plugin.get("source_match_at_export") is not True:
            raise BundleError(f"plugins[{index}] was not exported from verified source bytes")

        evidence = evidence_by_original.get(original_path)
        if evidence is None:
            raise BundleError(
                f"plugins[{index}] original path is not recorded in the evidence manifest")
        if _require_sha(evidence.get("sha256"), f"evidence plugins[{index}].sha256") != digest:
            raise BundleError(f"plugins[{index}] checksum conflicts with evidence")
        if evidence.get("registered_controllers") != registered:
            raise BundleError(f"plugins[{index}] controllers conflict with evidence")
        verified.append(plugin)
    return verified


def _verify_evidence(bundle: dict, bundle_root: Path, rows: list[dict]) -> None:
    evidence = _require_mapping(bundle.get("evidence"), "bundle.evidence")
    if _safe_relpath(evidence.get("directory"), "evidence.directory") != "evidence":
        raise BundleError("evidence.directory must be 'evidence'")
    for key, name in (("manifest", "manifest.json"), ("runs", "runs.jsonl"),
                      ("summary", "summary.json")):
        if evidence.get(key) != f"evidence/{name}":
            raise BundleError(f"evidence.{key} must be evidence/{name}")
    summary_csv = evidence.get("summary_csv")
    if summary_csv is not None and summary_csv != "evidence/summary.csv":
        raise BundleError("evidence.summary_csv must be evidence/summary.csv or null")

    expected_traces = []
    for row in rows:
        if row.get("trace") is None:
            continue
        relative = _safe_relpath(row["trace"], "evidence row trace")
        expected_traces.append({
            "robot": row["robot"], "controller": row["controller"], "seed": row["seed"],
            "path": f"evidence/{relative}",
            "sha256": _sha256_file(_contained_path(
                bundle_root / "evidence", relative, "evidence trace")),
        })
    if _canonical(expected_traces) != _canonical(evidence.get("traces")):
        raise BundleError("evidence trace declarations do not match runs.jsonl")

    hashes = _require_mapping(bundle.get("source_experiment"), "bundle.source_experiment")
    expected_hashes = {
        "manifest_sha256": _sha256_file(bundle_root / "evidence/manifest.json"),
        "runs_sha256": _sha256_file(bundle_root / "evidence/runs.jsonl"),
        "summary_sha256": _sha256_file(bundle_root / "evidence/summary.json"),
        "summary_csv_sha256": (_sha256_file(bundle_root / "evidence/summary.csv")
                              if summary_csv else None),
    }
    if _canonical(hashes) != _canonical(expected_hashes):
        raise BundleError("source_experiment hashes do not match evidence bytes")


def _verify_experiment_metadata(bundle: dict, experiment: dict) -> None:
    record = _require_mapping(bundle["experiment"], "bundle.experiment")
    expected_keys = {"id", "schema", "metrics_version", "created_utc", "config_sha256"}
    if set(record) != expected_keys:
        raise BundleError("bundle.experiment has an unexpected field set")
    _require_str(record.get("id"), "bundle.experiment.id")
    manifest = experiment["manifest"]
    expected = {
        "schema": experiment["schema"],
        "metrics_version": experiment["metrics_version"],
        "created_utc": manifest.get("created_utc"),
        "config_sha256": manifest.get("config_sha256"),
    }
    for key, value in expected.items():
        if _canonical(record.get(key)) != _canonical(value):
            raise BundleError(f"bundle.experiment.{key} conflicts with nested evidence")


def _verify_runtime_metadata(bundle: dict, experiment: dict) -> None:
    runtime = _require_mapping(bundle["runtime"], "bundle.runtime")
    expected_keys = {"export_versions", "original_versions", "source_identity_evidence"}
    if set(runtime) != expected_keys:
        raise BundleError("bundle.runtime has an unexpected field set")
    export_versions = _require_mapping(
        runtime.get("export_versions"), "bundle.runtime.export_versions")
    version_keys = {"python", "platform", "numpy", "mujoco", "PyYAML"}
    if set(export_versions) != version_keys:
        raise BundleError("bundle.runtime.export_versions has an unexpected field set")
    for key in ("python", "platform"):
        _require_str(export_versions.get(key), f"bundle.runtime.export_versions.{key}")
    for key in ("numpy", "mujoco", "PyYAML"):
        value = export_versions.get(key)
        if value is not None and not isinstance(value, str):
            raise BundleError(f"bundle.runtime.export_versions.{key} must be a string or null")

    original_versions = experiment["manifest"].get("versions")
    if _canonical(runtime.get("original_versions")) != _canonical(original_versions):
        raise BundleError("bundle.runtime.original_versions conflicts with nested evidence")
    if original_versions is not None:
        _require_mapping(original_versions, "evidence manifest versions")
    if runtime.get("source_identity_evidence") != _SOURCE_IDENTITY_EVIDENCE:
        raise BundleError("bundle.runtime.source_identity_evidence is inconsistent")


def _expected_external_resources(models: list[dict],
                                 policies: list[dict] | None = None) -> dict:
    if policies is None:
        return {
            "models_required": [model["robot"] for model in models],
            "model_assets_packaged": False,
            "plugin_dependencies_provisioned": False,
            "notes": list(_EXTERNAL_RESOURCE_NOTES),
        }
    return {
        "models_required": [model["robot"] for model in models],
        "model_assets_packaged": False,
        "policies_required": [policy["robot"] for policy in policies],
        "policy_assets_packaged": False,
        "plugin_dependencies_provisioned": False,
        "notes": [*_EXTERNAL_RESOURCE_NOTES, _POLICY_EXTERNAL_RESOURCE_NOTE],
    }


def _verify_external_resources(bundle: dict, models: list[dict],
                               policies: list[dict] | None = None) -> None:
    declared = _require_mapping(bundle["external_resources"], "bundle.external_resources")
    expected = _expected_external_resources(models, policies)
    if _canonical(declared) != _canonical(expected):
        raise BundleError(
            "bundle.external_resources conflicts with derived model/policy requirements")


def _load_and_check(bundle_dir: str | Path) -> tuple[dict, dict]:
    root = Path(bundle_dir).expanduser()
    if root.is_symlink():
        raise BundleError(f"bundle directory must not be a symlink: {root}")
    root = root.resolve()
    if not root.is_dir():
        raise BundleError(f"bundle directory does not exist: {bundle_dir}")
    bundle_path = root / "bundle.json"
    if bundle_path.is_symlink():
        raise BundleError("bundle.json must not be a symlink")
    if not bundle_path.is_file():
        raise BundleError(f"missing bundle.json in {bundle_dir}")
    bundle = _require_mapping(_load_strict_json(bundle_path, "bundle.json"), "bundle.json")
    _validate_bundle_shape(bundle, root)
    _verify_inventory(root, _require_list(bundle["inventory"], "bundle.inventory"))

    evidence_root = root / "evidence"
    try:
        experiment = load_experiment(evidence_root)
    except CompareError as error:
        raise BundleError(f"nested evidence is invalid: {error}") from error
    if experiment["schema"] != _EXPERIMENT_SCHEMA:
        raise BundleError("nested evidence is not experiment-v1")
    if _canonical(bundle["config"]) != _canonical(experiment["manifest"]["config"]):
        raise BundleError("bundle config does not match the original evidence config")
    config_sha = experiment["manifest"].get("config_sha256")
    if config_sha is not None and not isinstance(config_sha, str):
        raise BundleError("evidence config_sha256 is not a string")
    _verify_experiment_metadata(bundle, experiment)
    _verify_runtime_metadata(bundle, experiment)

    rows = _evidence_rows(evidence_root / "runs.jsonl")
    models = _derive_models(experiment, rows)
    if _canonical(models) != _canonical(bundle["models"]):
        raise BundleError("bundle model requirements are inconsistent with completed evidence")
    if bundle["schema_version"] == BUNDLE_SCHEMA_VERSION_V1:
        # v1 reads keep their exact legacy-derived controller requirements. Structured
        # provenance is never auto-upgraded and legacy ONNX remains unsupported.
        policy_values = None
    else:
        policies = _policy_requirements(experiment, rows)
        if policies is None:
            raise BundleError(
                "v2 bundles require complete structured ONNX provenance for every robot")
        if _canonical(policies) != _canonical(bundle["policies"]):
            raise BundleError(
                "bundle policy requirements are inconsistent with completed evidence")
        policy_values = policies
    _verify_external_resources(bundle, models, policy_values)
    plugins = _verify_plugins(bundle, root, experiment)
    _verify_evidence(bundle, root, rows)
    expected_replay = _expected_replay_config(
        bundle["config"], [plugin["bundled_path"] for plugin in plugins],
        policies=policy_values)
    if _canonical(expected_replay) != _canonical(bundle["replay_config"]):
        raise BundleError("replay_config is inconsistent with the original config and plugins")
    replay_sha = _sha256_bytes(_canonical(bundle["replay_config"]).encode("utf-8"))
    if replay_sha != bundle["replay_config_sha256"]:
        raise BundleError("replay_config_sha256 does not match replay_config")
    controllers = _controller_requirements(bundle["config"], plugins,
                                           policies=policy_values)
    if _canonical(controllers) != _canonical(bundle["controller_requirements"]):
        raise BundleError("controller_requirements are inconsistent with the bundle")
    return bundle, {
        "path": str(root),
        "experiment": bundle["experiment"],
        "files_checked": len(bundle["inventory"]),
        "plugins": [plugin["bundled_path"] for plugin in plugins],
        "models": [model["robot"] for model in models],
        "policies": [policy["robot"] for policy in policy_values or []],
    }


def _parse_bindings(values: Iterable[str] | None, kind: str) -> dict[str, Path]:
    bindings: dict[str, Path] = {}
    for value in values or []:
        if not isinstance(value, str) or "=" not in value:
            raise BundleError(f"{kind} binding must be ROBOT_ID=PATH, got {value!r}")
        robot, path_text = value.split("=", 1)
        robot = robot.strip()
        path_text = path_text.strip()
        if not robot or not path_text:
            raise BundleError(f"{kind} binding must be ROBOT_ID=PATH, got {value!r}")
        if robot in bindings:
            raise BundleError(f"duplicate {kind} binding for robot {robot!r}")
        bindings[robot] = Path(path_text).expanduser().resolve()
    return bindings


def parse_model_bindings(values: Iterable[str] | None) -> dict[str, Path]:
    """Parse repeated 'ROBOT_ID=PATH' model bindings, rejecting ambiguity."""
    return _parse_bindings(values, "model")


def parse_policy_bindings(values: Iterable[str] | None) -> dict[str, Path]:
    """Parse repeated 'ROBOT_ID=PATH' ONNX policy bindings, rejecting ambiguity."""
    return _parse_bindings(values, "policy")


def _resolve_resources(bundle: dict, bindings: dict[str, Path],
                       policy_bindings: dict[str, Path] | None = None) -> dict:
    policy_bindings = policy_bindings or {}
    models = []
    expected = {model["robot"]: model for model in bundle["models"]}
    unknown = sorted(set(bindings) - set(expected))
    for robot, model in expected.items():
        path = bindings.get(robot)
        entry = {
            "robot": robot,
            "status": "unbound",
            "path": str(path) if path is not None else None,
            "expected_scene_sha256": model["scene_sha256"],
            "actual_scene_sha256": None,
        }
        if path is None:
            entry["reason"] = f"provide {model['binding_cli']}"
        elif not path.is_file():
            entry["status"] = "missing"
            entry["reason"] = f"model binding does not exist: {path}"
        else:
            actual = _sha256_file(path)
            entry["actual_scene_sha256"] = actual
            if actual != model["scene_sha256"]:
                entry["status"] = "scene_hash_mismatch"
                entry["reason"] = "bound scene bytes do not match the original scene_sha256"
            else:
                entry["status"] = "verified"
        models.append(entry)
    expected_policies = {policy["robot"]: policy for policy in bundle.get("policies", [])}
    unknown_policy = sorted(set(policy_bindings) - set(expected_policies))
    policy_entries = []
    unsupported_storage = []
    for robot, policy in expected_policies.items():
        path = policy_bindings.get(robot)
        storage_status = policy["storage"]["status"]
        entry = {
            "robot": robot,
            "controller": policy["controller"],
            "status": "unbound",
            "path": str(path) if path is not None else None,
            "expected_checkpoint_sha256": policy["checkpoint"]["sha256"],
            "actual_checkpoint_sha256": None,
            "storage": storage_status,
        }
        if storage_status != STORAGE_SELF_CONTAINED:
            unsupported_storage.append(robot)
        if path is None:
            entry["reason"] = f"provide {policy['binding_cli']}"
        elif not path.is_file():
            entry["status"] = "missing"
            entry["reason"] = f"policy binding does not exist: {path}"
        else:
            actual = _sha256_file(path)
            entry["actual_checkpoint_sha256"] = actual
            if actual != policy["checkpoint"]["sha256"]:
                entry["status"] = "checkpoint_sha256_mismatch"
                entry["reason"] = ("bound policy bytes do not match the original "
                                   "checkpoint_sha256")
            elif storage_status != STORAGE_SELF_CONTAINED:
                entry["status"] = "unsupported_storage"
                entry["reason"] = (policy["storage"].get("reason")
                                   or f"checkpoint storage is {storage_status}")
            else:
                entry["status"] = "verified"
        policy_entries.append(entry)
    controllers = []
    for requirement in bundle["controller_requirements"]:
        controllers.append({
            "id": requirement["id"],
            "supported": bool(requirement.get("supported")),
            "reason": requirement.get("reason"),
        })
    missing = [entry["robot"] for entry in models
               if entry["status"] in {"unbound", "missing"}]
    mismatched = [entry["robot"] for entry in models
                  if entry["status"] == "scene_hash_mismatch"]
    missing_policy = [entry["robot"] for entry in policy_entries
                      if entry["status"] in {"unbound", "missing"}]
    mismatched_policy = [entry["robot"] for entry in policy_entries
                         if entry["status"] == "checkpoint_sha256_mismatch"]
    unsupported = [entry["id"] for entry in controllers if not entry["supported"]]
    ok = (not unknown and not missing and not mismatched and not unsupported
          and not unknown_policy and not missing_policy and not mismatched_policy
          and not unsupported_storage)
    return {
        "ok": ok,
        "models": models,
        "missing_bindings": missing,
        "mismatched_bindings": mismatched,
        "unknown_bindings": unknown,
        "policies": policy_entries,
        "missing_policy_bindings": missing_policy,
        "mismatched_policy_bindings": mismatched_policy,
        "unknown_policy_bindings": unknown_policy,
        "unsupported_policy_storage": unsupported_storage,
        "controllers": controllers,
        "unsupported_controllers": unsupported,
        "note": "bundle-check verifies scene and policy weight bytes only; "
                "compiled-model identity is verified by bundle-run before policy execution.",
    }


def check_bundle(bundle_dir: str | Path, *, models: Iterable[str] | None = None,
                 policies: Iterable[str] | None = None,
                 resources: Iterable[str] | None = None) -> dict:
    """Check package integrity and bindings without certifying execution."""
    bundle_path = Path(bundle_dir).expanduser().resolve() / "bundle.json"
    candidate = _require_mapping(_load_strict_json(bundle_path, "bundle.json"), "bundle.json")
    if candidate.get("schema") == "openmotion-terrain-bundle":
        if models or policies:
            raise BundleError("terrain bundles use --resource KEY=PATH, not --model/--policy")
        from openmotion.terrain_bundle import check_terrain_bundle
        return check_terrain_bundle(bundle_dir, resources=resources)
    if (candidate.get("schema") == BUNDLE_SCHEMA
            and candidate.get("schema_version") == BUNDLE_SCHEMA_VERSION_V3):
        from openmotion.contribution_bundle import check_contribution_bundle
        return check_contribution_bundle(
            bundle_dir, models=models, resources=resources, policies=policies)
    if resources:
        raise BundleError("ordinary experiment bundles do not accept --resource bindings")
    bundle, summary = _load_and_check(bundle_dir)
    bindings = parse_model_bindings(models)
    policy_bindings = parse_policy_bindings(policies)
    resources = _resolve_resources(bundle, bindings, policy_bindings)
    return {
        "bundle": summary,
        "integrity": {"ok": True, "errors": []},
        "resources": resources,
        "ready_for_preflight": bool(resources["ok"]),
        "runtime_dependencies": "unchecked",
        "compiled_model_identity": "unchecked",
    }


def _preflight_models(bundle: dict, bindings: dict[str, Path]) -> None:
    settle = float(bundle["config"].get("simulation", {}).get("settle_time", 0.3))
    for model in bundle["models"]:
        robot_id = model["robot"]
        path = bindings[robot_id]
        try:
            robot = RobotSession(
                path, name=robot_id, dt=float(model["control_dt_s"]),
                settle_time=settle)
            from openmotion.experiments import compiled_model_sha256
            compiled = compiled_model_sha256(robot)
            if compiled != model["compiled_model_sha256"]:
                raise BundleError(
                    f"robot {robot_id}: compiled model hash differs from the original "
                    f"({compiled} != {model['compiled_model_sha256']}); an XML include, "
                    "mesh, or build option changed")
            if tuple(robot.joint_names) != tuple(model["joint_names"]):
                raise BundleError(f"robot {robot_id}: joint order differs from the original")
            if not np.allclose(np.asarray(robot.home, dtype=float),
                               np.asarray(model["home"], dtype=float),
                               rtol=0.0, atol=1e-12):
                raise BundleError(f"robot {robot_id}: home pose differs from the original")
            if _canonical(robot.actuator_contract) != _canonical(model["actuator_contract"]):
                raise BundleError(
                    f"robot {robot_id}: actuator contract differs from the original")
            if not math.isclose(robot.dt, float(model["control_dt_s"]),
                                rel_tol=0.0, abs_tol=1e-12):
                raise BundleError(f"robot {robot_id}: control dt differs from the original")
            if not math.isclose(float(robot.env.model.opt.timestep),
                                float(model["physics_dt_s"]),
                                rel_tol=0.0, abs_tol=1e-12):
                raise BundleError(f"robot {robot_id}: physics dt differs from the original")
        except BundleError:
            raise
        except Exception as error:  # noqa: BLE001 - preflight must be actionable
            raise BundleError(
                f"robot {robot_id}: model preflight failed: {type(error).__name__}: {error}"
            ) from error


def _verify_replayed_policies(bundle: dict, policy_bindings: dict[str, Path],
                              rows: list[dict]) -> None:
    for policy in bundle["policies"]:
        robot_id = policy["robot"]
        expected_path = policy_bindings[robot_id].resolve()
        matching = [row for row in rows
                    if row.get("robot") == robot_id and row.get("controller") == "onnx"]
        if not matching:
            raise BundleError(f"new run did not record an ONNX row for robot {robot_id!r}")
        for row in matching:
            provenance = row.get("controller_provenance")
            if row.get("status") == "completed" and not isinstance(provenance, dict):
                raise BundleError(
                    f"new run did not record structured ONNX provenance for {robot_id!r}")
            if not isinstance(provenance, dict):
                continue
            if provenance.get("provenance_schema") != PROVENANCE_SCHEMA:
                raise BundleError(
                    f"new run recorded an unexpected ONNX provenance schema for {robot_id!r}")
            try:
                contract = normalize_contract(provenance.get("policy_contract"))
            except (TypeError, ValueError) as error:
                raise BundleError(
                    f"new run recorded an invalid ONNX contract for {robot_id!r}: {error}"
                ) from error
            if contract_sha256(contract) != policy["contract_sha256"]:
                raise BundleError(
                    f"new run recorded a different ONNX contract for {robot_id!r}")
            if provenance.get("policy_contract_sha256") != policy["contract_sha256"]:
                raise BundleError(
                    f"new run recorded a different ONNX contract hash for {robot_id!r}")
            if (_require_sha(provenance.get("model_sha256"), "new ONNX checkpoint sha256")
                    != policy["checkpoint"]["sha256"]):
                raise BundleError(
                    f"new run recorded a different ONNX checkpoint hash for {robot_id!r}")
            if (Path(str(provenance.get("model_path"))).expanduser().resolve()
                    != expected_path):
                raise BundleError(
                    f"new run did not record the bound ONNX checkpoint path for {robot_id!r}")
            storage = _require_mapping(provenance.get("storage"), "new ONNX storage")
            if storage.get("status") != policy["storage"]["status"]:
                raise BundleError(
                    f"new run recorded different ONNX storage for {robot_id!r}")
        for row in matching:
            if row.get("status") != "completed":
                continue
            parameters = row.get("parameters")
            spec = parameters.get("spec") if isinstance(parameters, dict) else None
            if not isinstance(spec, dict):
                raise BundleError(
                    f"new run did not use the bound inline ONNX spec for {robot_id!r}")
            if Path(str(spec.get("model", ""))).expanduser().resolve() != expected_path:
                raise BundleError(f"new run used an unexpected ONNX path for {robot_id!r}")
            contract_values = {key: value for key, value in spec.items() if key != "model"}
            try:
                inline_contract = normalize_contract(contract_values)
            except (TypeError, ValueError) as error:
                raise BundleError(
                    f"new run recorded an invalid inline ONNX contract for {robot_id!r}: "
                    f"{error}") from error
            if _canonical(inline_contract) != _canonical(policy["contract"]):
                raise BundleError(
                    f"new run recorded a different inline ONNX contract for {robot_id!r}")


def run_bundle(bundle_dir: str | Path, *, models: Iterable[str] | None = None,
               policies: Iterable[str] | None = None, output: str | Path,
               root: str | Path | None = None,
               resources: Iterable[str] | None = None) -> dict:
    """Preflight and replay a bundle into a new experiment directory."""
    bundle_root = Path(bundle_dir).expanduser().resolve()
    destination = Path(output).expanduser()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"refusing to overwrite existing run output: {destination}")
    destination_abs = destination.resolve()
    try:
        destination_abs.relative_to(bundle_root)
    except ValueError:
        pass
    else:
        raise BundleError("new run output must not be inside the source bundle")
    bundle_path = bundle_root / "bundle.json"
    candidate = _require_mapping(_load_strict_json(bundle_path, "bundle.json"), "bundle.json")
    if candidate.get("schema") == "openmotion-terrain-bundle":
        if models or policies:
            raise BundleError("terrain bundles use --resource KEY=PATH, not --model/--policy")
        from openmotion.terrain_bundle import run_terrain_bundle
        return run_terrain_bundle(bundle_dir, resources=resources or [], output=output, root=root)
    if (candidate.get("schema") == BUNDLE_SCHEMA
            and candidate.get("schema_version") == BUNDLE_SCHEMA_VERSION_V3):
        from openmotion.contribution_bundle import run_contribution_bundle
        return run_contribution_bundle(
            bundle_dir, models=models, resources=resources, policies=policies,
            output=output, root=root)
    if resources:
        raise BundleError("ordinary experiment bundles do not accept --resource bindings")
    bundle, _summary = _load_and_check(bundle_dir)
    bindings = parse_model_bindings(models)
    policy_bindings = parse_policy_bindings(policies)
    resources = _resolve_resources(bundle, bindings, policy_bindings)
    if not resources["ok"]:
        parts = []
        if resources["missing_bindings"]:
            parts.append(f"missing model bindings {resources['missing_bindings']}")
        if resources["mismatched_bindings"]:
            parts.append(f"scene hash mismatches {resources['mismatched_bindings']}")
        if resources["unknown_bindings"]:
            parts.append(f"unknown model bindings {resources['unknown_bindings']}")
        if resources["missing_policy_bindings"]:
            parts.append(f"missing policy bindings {resources['missing_policy_bindings']}")
        if resources["mismatched_policy_bindings"]:
            parts.append(
                f"policy hash mismatches {resources['mismatched_policy_bindings']}")
        if resources["unknown_policy_bindings"]:
            parts.append(f"unknown policy bindings {resources['unknown_policy_bindings']}")
        if resources["unsupported_policy_storage"]:
            parts.append(
                f"unsupported policy storage {resources['unsupported_policy_storage']}")
        if resources["unsupported_controllers"]:
            parts.append(f"unsupported controller resources {resources['unsupported_controllers']}")
        raise BundleError("bundle is not ready for preflight: " + "; ".join(parts))

    _preflight_models(bundle, bindings)
    bundle_json_sha = _sha256_file(bundle_root / "bundle.json")
    config = copy.deepcopy(bundle["replay_config"])
    for plugin in bundle["plugins"]:
        plugin_path = _contained_path(bundle_root, plugin["bundled_path"], "bundled plugin")
        if _sha256_file(plugin_path) != plugin["sha256"]:
            raise BundleError(f"bundled plugin changed after integrity check: {plugin['bundled_path']}")
    config["plugins"] = [
        str(_contained_path(bundle_root, plugin["bundled_path"], "bundled plugin"))
        for plugin in bundle["plugins"]
    ]
    policy_by_robot = {policy["robot"]: policy for policy in bundle.get("policies", [])}
    for robot in config["robots"]:
        robot_id = robot["id"]
        if robot_id not in bindings:
            raise BundleError(f"missing model binding for robot {robot_id!r}")
        robot["model_path"] = str(bindings[robot_id])
        if bundle["schema_version"] == BUNDLE_SCHEMA_VERSION_V2:
            policy = policy_by_robot.get(robot_id)
            if policy is None or robot_id not in policy_bindings:
                raise BundleError(f"missing policy binding for robot {robot_id!r}")
            overrides = robot.get("controller_parameters")
            if not isinstance(overrides, dict):
                overrides = {}
                robot["controller_parameters"] = overrides
            onnx_parameters = overrides.get("onnx")
            if not isinstance(onnx_parameters, dict):
                onnx_parameters = {}
                overrides["onnx"] = onnx_parameters
            onnx_parameters["spec"] = {
                **policy["contract"], "model": str(policy_bindings[robot_id]),
            }
    validate_config(config)

    from openmotion.experiments import run_experiment
    summary = run_experiment(config, destination, root=root)
    manifest_path = destination / "manifest.json"
    manifest = _require_mapping(_load_strict_json(manifest_path, "new manifest.json"),
                                "new manifest.json")
    actual_plugins = manifest.get("plugins", [])
    if len(actual_plugins) != len(bundle["plugins"]):
        raise BundleError("new run manifest did not record every bundled plugin")
    expected_by_path = {
        str(_contained_path(bundle_root, plugin["bundled_path"], "bundled plugin")): plugin
        for plugin in bundle["plugins"]
    }
    for record in actual_plugins:
        record = _require_mapping(record, "new manifest plugin")
        path = str(Path(record.get("path", "")).expanduser().resolve())
        plugin = expected_by_path.get(path)
        if plugin is None:
            raise BundleError(f"new run loaded an unexpected plugin: {path}")
        if record.get("sha256") != plugin["sha256"]:
            raise BundleError(f"new run recorded different plugin bytes for {path}")
        if list(record.get("registered_controllers", [])) != plugin["registered_controllers"]:
            raise BundleError(f"new run plugin registrations differ for {path}")
    _verify_inventory(bundle_root, bundle["inventory"])
    if _sha256_file(bundle_root / "bundle.json") != bundle_json_sha:
        raise BundleError("bundle.json changed while the replay was running")
    rows = _read_rows(destination / "runs.jsonl")
    for model in bundle["models"]:
        row = next((item for item in rows if item.get("robot") == model["robot"]
                    and item.get("status") == "completed"), None)
        if row is not None and row.get("model_path") != str(bindings[model["robot"]]):
            raise BundleError(
                f"new run did not record the bound model path for {model['robot']}")
    if bundle["schema_version"] == BUNDLE_SCHEMA_VERSION_V2:
        _verify_replayed_policies(bundle, policy_bindings, rows)
    return summary


def _read_rows(path: Path) -> list[dict]:
    rows = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(_require_mapping(json.loads(line), "new run row"))
    except (OSError, ValueError) as error:
        raise BundleError(f"cannot inspect new run rows at {path}: {error}") from error
    return rows
