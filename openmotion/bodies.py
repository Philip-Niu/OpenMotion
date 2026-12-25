"""Declarative bodies for position, direct motor torque and velocity-servo control.

The v1 position interface is preserved. Version 2 declares action units and
adds direct-motor torque and standard velocity servos. This is a narrow boundary for a contributor-supplied
MJCF file. It validates a versioned descriptor, compiles the exact declared
source (never the legacy ``scene.xml`` -> ``scene_pos.xml`` fallback), verifies
the compiled actuator contract, and returns a real ``RobotSession`` plus a
deterministic resolved contract.

The source descriptor is data only. Loading it never imports or executes a
Python module from the contributed directory.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, fields, is_dataclass, replace
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import yaml

from openmotion.model_assets import (
    capture_xml_model,
    compile_captured_model,
    sha256_bytes,
    sha256_file,
)
from openmotion.runtime import RobotSession
from openmotion.sim.model_identity import semantic_model_sha256

__all__ = [
    "BODY_DESCRIPTOR_SCHEMA",
    "BODY_DESCRIPTOR_SCHEMA_V2",
    "BODY_RUNTIME_SCHEMA",
    "BodyDescriptor",
    "BodyDescriptorError",
    "BodyRuntime",
    "ActuatorBinding",
    "ResolvedBodyContract",
    "load_body_descriptor",
    "validate_body_descriptor",
    "build_body_runtime",
]

BODY_DESCRIPTOR_SCHEMA = "openmotion-body-v1"
BODY_DESCRIPTOR_SCHEMA_V2 = "openmotion-body-v2"
_ACTION_MODES = {"joint-position-offset": "position-offset", "joint-torque": "torque", "joint-velocity": "velocity"}
_ACTION_UNITS = {"joint-position-offset": "rad", "joint-torque": "N.m", "joint-velocity": "rad/s"}
BODY_RUNTIME_SCHEMA = "openmotion-body-runtime-v1"

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_SHA_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_TOP_KEYS = {"schema", "id", "model", "units", "action", "reset", "expected"}
_MODEL_KEYS = {"path", "sha256"}
_UNIT_KEYS = {"length", "angle", "angular_velocity", "time"}
_REQUIRED_UNITS = {"length": "m", "angle": "rad", "angular_velocity": "rad/s"}
_GAIN_KEYS = {"kp", "kd"}
_RESET_KEYS = {"keyframe"}
_EXPECTED_KEYS = {"root_body", "bodies", "timestep"}

_ACTION_TYPE = "joint-position-offset"
_TRANSMISSION = "position-servo"
_TRANSMISSION_MOTOR = "motor-pd"
_TRANSMISSIONS = {_TRANSMISSION, _TRANSMISSION_MOTOR}
_BASE = "floating"


class BodyDescriptorError(ValueError):
    """A descriptor is malformed, inconsistent, or unsupported by adapter v1."""


class _UniqueKeyLoader(yaml.SafeLoader):
    pass


def _construct_unique_mapping(loader: _UniqueKeyLoader, node, deep: bool = False) -> dict:
    loader.flatten_mapping(node)
    result: dict = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if not isinstance(key, str):
            raise BodyDescriptorError("descriptor mapping keys must be strings")
        if key in result:
            raise BodyDescriptorError(f"duplicate descriptor field {key!r}")
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_unique_mapping)


@dataclass(frozen=True)
class BodyAction:
    type: str
    transmission: str
    base: str
    joint_names: tuple[str, ...]
    kp: tuple[float, ...] | None = None
    kd: tuple[float, ...] | None = None
    unit: str = "rad"


@dataclass(frozen=True)
class BodyDescriptor:
    """Validated input declaration, distinct from the resolved implementation."""

    schema: str
    id: str
    model_path: str
    resolved_model_path: Path | None
    model_sha256: str | None
    descriptor_sha256: str | None
    semantic_sha256: str
    canonical_json: str
    units: tuple[tuple[str, str], ...]
    action: BodyAction
    reset_keyframe: str | None
    expected_root_body: str | None
    expected_bodies: tuple[str, ...]
    expected_timestep: float | None


@dataclass(frozen=True)
class ActuatorBinding:
    index: int
    actuator_name: str
    joint_name: str
    joint_id: int
    joint_type: str
    transmission: str
    qpos_address: int
    dof_address: int
    limited: bool
    lower: float | None
    upper: float | None
    home: float
    gain: float
    gear: float


@dataclass(frozen=True)
class ResolvedBodyContract:
    """Deterministic description of the implementation actually built."""

    schema: str
    id: str
    descriptor_sha256: str | None
    descriptor_semantic_sha256: str
    source_mode: str
    source_path: str | None
    model_raw_sha256: str | None
    model_xml_sha256: str | None
    source_identity: str
    original_source_sha256: str | None
    source_compiled_semantic_sha256: str
    deployed_semantic_sha256: str
    source_hash_verified: bool
    base_type: str
    root_body: str
    root_body_id: int
    free_joint: str
    free_joint_id: int
    body_count: int
    expected_bodies: tuple[tuple[str, int], ...]
    action_type: str
    transmission: str
    actuation: str
    actuator_contract: str
    gain_source: str
    kp: tuple[float, ...] | None
    kd: tuple[float, ...] | None
    joint_names: tuple[str, ...]
    actuator_names: tuple[str, ...]
    actuators: tuple[ActuatorBinding, ...]
    home: tuple[float, ...]
    reset_source: str
    reset_keyframe: str | None
    reset_qpos: tuple[float, ...]
    stand_hip_height: float
    native_timestep: float
    control_timestep: float
    physics_timestep: float
    # Compatibility aliases: session_dt is the control timestep, and
    # session_timestep is the physics timestep actually executed by mj_step.
    session_dt: float
    session_timestep: float
    physics_substeps: int

    def as_dict(self) -> dict[str, Any]:
        """JSON-safe projection; declaration remains in ``BodyDescriptor``."""
        result = _json_safe(self)
        if self.action_type != "joint-position-offset":
            result["action_unit"] = _ACTION_UNITS[self.action_type]
            result["action_hold"] = "constant-through-physics-substeps"
        return result


@dataclass(frozen=True)
class BodyRuntime:
    descriptor: BodyDescriptor
    session: RobotSession
    contract: ResolvedBodyContract

    def as_dict(self) -> dict[str, Any]:
        return self.contract.as_dict()


def _mapping(value: Any, label: str) -> Mapping:
    if not isinstance(value, Mapping):
        raise BodyDescriptorError(f"{label} must be a mapping")
    return value


def _strict_keys(mapping: Mapping, *, label: str, allowed: set[str],
                 required: set[str]) -> None:
    keys = set(mapping)
    if any(not isinstance(key, str) for key in keys):
        raise BodyDescriptorError(f"{label} keys must be strings")
    unknown = keys - allowed
    if unknown:
        raise BodyDescriptorError(f"unknown {label} fields: {sorted(unknown)}")
    missing = required - keys
    if missing:
        raise BodyDescriptorError(f"missing {label} fields: {sorted(missing)}")


def _text(value: Any, label: str, *, pattern: re.Pattern[str] | None = None) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise BodyDescriptorError(
            f"{label} must be a non-empty string without surrounding whitespace")
    if "\x00" in value:
        raise BodyDescriptorError(f"{label} must not contain NUL")
    if pattern is not None and pattern.fullmatch(value) is None:
        raise BodyDescriptorError(f"{label} has invalid format: {value!r}")
    return value


def _sha(value: Any, label: str) -> str:
    text = _text(value, label)
    if _SHA_RE.fullmatch(text) is None:
        raise BodyDescriptorError(f"{label} must be a 64-character hex SHA-256")
    return text.lower()


def _number(value: Any, label: str, *, positive: bool = False,
            nonnegative: bool = False) -> float:
    if isinstance(value, bool) or type(value) not in (int, float):
        raise BodyDescriptorError(f"{label} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise BodyDescriptorError(f"{label} must be finite")
    if positive and result <= 0.0:
        raise BodyDescriptorError(f"{label} must be positive")
    if nonnegative and result < 0.0:
        raise BodyDescriptorError(f"{label} must be non-negative")
    return result


def _gain_vector(value: Any, label: str, length: int, *,
                 positive: bool = False,
                 nonnegative: bool = False) -> tuple[float, ...]:
    if not isinstance(value, list):
        raise BodyDescriptorError(
            f"{label} must be a list of finite numbers in native action order")
    if len(value) != length:
        raise BodyDescriptorError(
            f"{label} must have exactly {length} entries to match "
            f"action.joints/native action order; got {len(value)}")
    return tuple(_number(item, f"{label}[{index}]", positive=positive,
                         nonnegative=nonnegative)
                 for index, item in enumerate(value))


def _names(value: Any, label: str, *, nonempty: bool = True) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise BodyDescriptorError(f"{label} must be a list of names")
    names = tuple(_text(item, f"{label}[{index}]") for index, item in enumerate(value))
    if nonempty and not names:
        raise BodyDescriptorError(f"{label} must not be empty")
    if len(set(names)) != len(names):
        duplicates = sorted({name for name in names if names.count(name) > 1})
        raise BodyDescriptorError(f"{label} contains duplicate names: {duplicates}")
    return names


def _canonical(data: Mapping) -> tuple[str, str]:
    text = json.dumps(data, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)
    return text, hashlib.sha256(text.encode("utf-8")).hexdigest()


def _resolve_model_path(model_path: str, base_dir: str | Path | None) -> Path | None:
    declared = Path(model_path).expanduser()
    if base_dir is None:
        if not declared.is_absolute():
            return None
        resolved = declared.resolve()
    else:
        base = Path(base_dir).expanduser().resolve()
        if not base.is_dir():
            raise BodyDescriptorError(
                f"descriptor base directory does not exist: {base}")
        resolved = (declared.resolve() if declared.is_absolute()
                    else (base / declared).resolve())
    if not resolved.is_file():
        raise FileNotFoundError(f"declared model does not exist: {resolved}")
    return resolved


def validate_body_descriptor(
        data: Mapping | BodyDescriptor, *,
        base_dir: str | Path | None = None,
        descriptor_sha256: str | None = None,
        resolve_model: bool = True) -> BodyDescriptor:
    """Validate parsed data; source files are only read when resolution is enabled."""
    if type(resolve_model) is not bool:
        raise BodyDescriptorError("resolve_model must be boolean")
    if isinstance(data, BodyDescriptor):
        return data
    root = _mapping(data, "descriptor")
    _strict_keys(root, label="descriptor", allowed=_TOP_KEYS,
                 required={"schema", "id", "model", "units", "action"})
    schema = _text(root["schema"], "schema")
    if schema not in {BODY_DESCRIPTOR_SCHEMA, BODY_DESCRIPTOR_SCHEMA_V2}:
        raise BodyDescriptorError(
            f"unsupported descriptor schema {schema!r}; "
            f"expected {BODY_DESCRIPTOR_SCHEMA!r}")
    body_id = _text(root["id"], "id", pattern=_ID_RE)

    model = _mapping(root["model"], "model")
    _strict_keys(model, label="model", allowed=_MODEL_KEYS, required={"path"})
    model_path = _text(model["path"], "model.path")
    model_sha = _sha(model["sha256"], "model.sha256") if "sha256" in model else None

    units_map = _mapping(root["units"], "units")
    _strict_keys(units_map, label="units", allowed=_UNIT_KEYS,
                 required=set(_REQUIRED_UNITS))
    for unit, expected in _REQUIRED_UNITS.items():
        value = _text(units_map[unit], f"units.{unit}")
        if value != expected:
            raise BodyDescriptorError(
                f"units.{unit} must be {expected!r}; v1 has no unit conversion")
    if "time" in units_map:
        time_unit = _text(units_map["time"], "units.time")
        if time_unit != "s":
            raise BodyDescriptorError("units.time must be 's'")

    action_map = _mapping(root["action"], "action")
    missing_action = {"type", "transmission", "base", "joints"} - set(action_map)
    if missing_action:
        raise BodyDescriptorError(
            f"missing action fields: {sorted(missing_action)}")
    action_type = _text(action_map["type"], "action.type")
    if action_type not in (_ACTION_MODES if schema == BODY_DESCRIPTOR_SCHEMA_V2 else {_ACTION_TYPE}):
        raise BodyDescriptorError(
            f"unsupported action.type {action_type!r}; v1 requires {_ACTION_TYPE!r}")
    transmission = _text(action_map["transmission"], "action.transmission")
    transmissions = (_TRANSMISSIONS | {"direct-motor", "velocity-servo"}) if schema == BODY_DESCRIPTOR_SCHEMA_V2 else _TRANSMISSIONS
    if transmission not in transmissions:
        raise BodyDescriptorError(
            f"unsupported action.transmission {transmission!r}; "
            f"v1 requires one of {sorted(_TRANSMISSIONS)!r}")
    base = _text(action_map["base"], "action.base")
    if base != _BASE:
        raise BodyDescriptorError(
            f"unsupported action.base {base!r}; v1 requires {_BASE!r}")
    base_keys = {"type", "transmission", "base", "joints"}
    unit = _ACTION_UNITS[action_type]
    if schema == BODY_DESCRIPTOR_SCHEMA_V2:
        base_keys.add("unit")
        if action_map.get("unit") != unit:
            raise BodyDescriptorError(f"action.unit must be {unit!r}")
        expected = {"joint-torque": {"direct-motor"}, "joint-velocity": {"velocity-servo"},
                    "joint-position-offset": _TRANSMISSIONS}
        if transmission not in expected[action_type]:
            raise BodyDescriptorError("Action type and transmission are incompatible")
    if transmission == _TRANSMISSION_MOTOR:
        allowed_action_keys = base_keys | {"gains"}
        required_action_keys = allowed_action_keys
    else:
        if "gains" in action_map:
            raise BodyDescriptorError(
                "action.gains is only valid for motor-pd transmission")
        allowed_action_keys = base_keys
        required_action_keys = base_keys
    _strict_keys(action_map, label="action", allowed=allowed_action_keys,
                 required=required_action_keys)
    joints = _names(action_map["joints"], "action.joints")
    kp: tuple[float, ...] | None = None
    kd: tuple[float, ...] | None = None
    if transmission == _TRANSMISSION_MOTOR:
        gains = _mapping(action_map["gains"], "action.gains")
        _strict_keys(gains, label="action.gains", allowed=_GAIN_KEYS,
                     required=_GAIN_KEYS)
        kp = _gain_vector(gains["kp"], "action.gains.kp", len(joints),
                          positive=True)
        kd = _gain_vector(gains["kd"], "action.gains.kd", len(joints),
                          nonnegative=True)

    reset_keyframe = None
    if "reset" in root:
        reset = _mapping(root["reset"], "reset")
        _strict_keys(reset, label="reset", allowed=_RESET_KEYS,
                     required=_RESET_KEYS)
        reset_keyframe = _text(reset["keyframe"], "reset.keyframe")

    expected_root_body = None
    expected_bodies: tuple[str, ...] = ()
    expected_timestep = None
    if "expected" in root:
        expected = _mapping(root["expected"], "expected")
        _strict_keys(expected, label="expected", allowed=_EXPECTED_KEYS,
                     required=set())
        if "root_body" in expected:
            expected_root_body = _text(
                expected["root_body"], "expected.root_body")
        if "bodies" in expected:
            expected_bodies = _names(
                expected["bodies"], "expected.bodies", nonempty=False)
        if "timestep" in expected:
            expected_timestep = _number(
                expected["timestep"], "expected.timestep", positive=True)

    unit_keys = ["length", "angle", "angular_velocity"]
    if "time" in units_map:
        unit_keys.append("time")
    canonical_data: dict[str, Any] = {
        "schema": schema,
        "id": body_id,
        "model": {"path": model_path, **({"sha256": model_sha} if model_sha else {})},
        "units": {key: units_map[key] for key in unit_keys},
        "action": {
            "type": action_type,
            "transmission": transmission,
            "base": base,
            "joints": list(joints),
        },
    }
    if schema == BODY_DESCRIPTOR_SCHEMA_V2:
        canonical_data["action"]["unit"] = unit
    if kp is not None:
        canonical_data["action"]["gains"] = {"kp": list(kp), "kd": list(kd)}
    if reset_keyframe is not None:
        canonical_data["reset"] = {"keyframe": reset_keyframe}
    expected_data: dict[str, Any] = {}
    if expected_root_body is not None:
        expected_data["root_body"] = expected_root_body
    if expected_bodies:
        expected_data["bodies"] = list(expected_bodies)
    if expected_timestep is not None:
        expected_data["timestep"] = expected_timestep
    if expected_data:
        canonical_data["expected"] = expected_data
    canonical_json, semantic_sha = _canonical(canonical_data)

    raw_descriptor_sha = None
    if descriptor_sha256 is not None:
        raw_descriptor_sha = _sha(descriptor_sha256, "descriptor_sha256")

    resolved = _resolve_model_path(model_path, base_dir) if resolve_model else None
    if resolved is not None and model_sha is not None:
        actual = sha256_file(resolved)
        if actual != model_sha:
            raise BodyDescriptorError(
                f"model.sha256 mismatch for {resolved}: "
                f"expected {model_sha}, got {actual}")

    return BodyDescriptor(
        schema=schema,
        id=body_id,
        model_path=model_path,
        resolved_model_path=resolved,
        model_sha256=model_sha,
        descriptor_sha256=raw_descriptor_sha,
        semantic_sha256=semantic_sha,
        canonical_json=canonical_json,
        units=tuple(sorted((key, str(units_map[key])) for key in units_map)),
        action=BodyAction(action_type, transmission, base, joints, kp, kd, unit),
        reset_keyframe=reset_keyframe,
        expected_root_body=expected_root_body,
        expected_bodies=expected_bodies,
        expected_timestep=expected_timestep,
    )


def load_body_descriptor(path: str | Path) -> BodyDescriptor:
    """Load YAML/JSON bytes, hash them, and resolve the exact declared MJCF."""
    descriptor_path = Path(path).expanduser()
    if not descriptor_path.is_file():
        raise FileNotFoundError(descriptor_path)
    descriptor_path = descriptor_path.resolve()
    raw = descriptor_path.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise BodyDescriptorError("descriptor must be UTF-8") from error
    try:
        data = yaml.load(text, Loader=_UniqueKeyLoader)
    except BodyDescriptorError:
        raise
    except yaml.YAMLError as error:
        raise BodyDescriptorError(f"cannot parse descriptor: {error}") from error
    return validate_body_descriptor(
        data, base_dir=descriptor_path.parent,
        descriptor_sha256=sha256_bytes(raw))


def _validate_assets(assets: Mapping | None) -> dict[str, bytes]:
    if assets is None:
        return {}
    if not isinstance(assets, Mapping):
        raise BodyDescriptorError(
            "model_assets must be a mapping of logical names to bytes")
    result: dict[str, bytes] = {}
    for key, value in assets.items():
        name = _text(key, "model_assets key")
        if not isinstance(value, (bytes, bytearray)):
            raise BodyDescriptorError(f"model_assets[{name!r}] must be bytes")
        result[name] = bytes(value)
    return result


def _free_joint_ids(model) -> list[int]:
    import mujoco
    return [jid for jid in range(model.njnt)
            if int(model.jnt_type[jid]) == int(mujoco.mjtJoint.mjJNT_FREE)]


def _name(model, object_type: int, index: int) -> str:
    import mujoco
    return mujoco.mj_id2name(model, object_type, index) or f"{object_type}:{index}"


def _stand_height(model, qpos: np.ndarray, trunk_body: int,
                  feet: list[int]) -> float:
    import mujoco
    if not feet:
        return 0.0
    data = mujoco.MjData(model)
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)
    foot_z = float(np.mean([data.xpos[body][2] for body in feet]))
    return float(data.xpos[trunk_body][2] - foot_z)


def _json_safe(value: Any) -> Any:
    if is_dataclass(value):
        return {field.name: _json_safe(getattr(value, field.name))
                for field in fields(value)}
    if hasattr(value, "as_dict"):
        return value.as_dict()
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    return value


def build_body_runtime(
        body: BodyDescriptor | Mapping, *,
        base_dir: str | Path | None = None,
        dt: float = 0.005,
        settle_time: float = 0.3,
        model=None,
        model_xml: str | None = None,
        model_assets: Mapping | None = None) -> BodyRuntime:
    """Build a real floating-base session from the exact declared or bound model.

    Normal mode compiles and verifies the declared file. Bound mode accepts a
    caller-supplied compiled ``MjModel`` or XML+VFS bytes and never reads the
    descriptor's model path.
    """
    import mujoco

    descriptor = (body if isinstance(body, BodyDescriptor)
                  else validate_body_descriptor(body, base_dir=base_dir))
    dt_value = _number(dt, "dt", positive=True)
    settle_value = _number(settle_time, "settle_time", nonnegative=True)
    if model is not None and model_xml is not None:
        raise BodyDescriptorError(
            "supply either a compiled model or model_xml+VFS, not both")
    if model is not None and model_assets is not None:
        raise BodyDescriptorError("model_assets only apply to model_xml")

    capture = None
    source_path: Path | None = None
    model_raw_sha: str | None = None
    model_xml_sha: str | None = None
    source_hash_verified = False
    source_identity = "unknown-original-source"
    original_source_sha: str | None = None
    if model is not None:
        source_mode = "bound-model"
        effective_path = descriptor.resolved_model_path or Path(descriptor.model_path)
        assets = None
    elif model_xml is not None:
        source_mode = "bound-xml"
        assets = _validate_assets(model_assets)
        model = mujoco.MjModel.from_xml_string(model_xml, assets=assets)
        model_xml_sha = sha256_bytes(model_xml.encode("utf-8"))
        effective_path = descriptor.resolved_model_path or Path(descriptor.model_path)
    else:
        source_mode = "declared-file"
        source_path = descriptor.resolved_model_path
        if source_path is None:
            raise BodyDescriptorError(
                "relative model path needs a descriptor base directory; "
                "bound replay must supply model or model_xml")
        if not source_path.is_file():
            raise FileNotFoundError(source_path)
        actual_raw = sha256_file(source_path)
        if descriptor.model_sha256 is not None:
            if actual_raw != descriptor.model_sha256:
                raise BodyDescriptorError(
                    f"model.sha256 mismatch for {source_path}: "
                    f"expected {descriptor.model_sha256}, got {actual_raw}")
            source_hash_verified = True
        capture = capture_xml_model(
            source_path, key_prefix=f"body:{descriptor.id}", verify_native=True)
        if (descriptor.model_sha256 is not None
                and capture["source_sha256"] != descriptor.model_sha256):
            raise BodyDescriptorError("model.sha256 changed during capture")
        model_raw_sha = capture["source_sha256"]
        original_source_sha = model_raw_sha
        source_identity = "declared-file-bytes"
        model_xml_sha = capture["xml_sha256"]
        model = compile_captured_model(capture)
        model_xml = capture["xml"]
        assets = capture["assets"]
        effective_path = source_path

    if not isinstance(model, mujoco.MjModel):
        raise BodyDescriptorError("bound model must be a compiled mujoco.MjModel")
    native_timestep = float(model.opt.timestep)
    # Identity before RobotSession subdivides the physics timestep. This is the
    # source-compiled model, not the dynamics that will be executed.
    source_compiled_semantic_sha = semantic_model_sha256(model)
    if descriptor.expected_timestep is not None:
        if not math.isclose(native_timestep, descriptor.expected_timestep,
                            rel_tol=0.0, abs_tol=1e-12):
            raise BodyDescriptorError(
                f"expected.timestep mismatch: declared "
                f"{descriptor.expected_timestep}, compiled {native_timestep}")

    free_joints = _free_joint_ids(model)
    if len(free_joints) != 1:
        raise BodyDescriptorError(
            "v1 requires exactly one floating base free joint; "
            f"found {len(free_joints)}")

    session = RobotSession(
        effective_path, name=descriptor.id, dt=dt_value, settle_time=settle_value,
        model=model, model_xml=model_xml, model_assets=assets,
        action_mode=_ACTION_MODES[descriptor.action.type])
    profile = session.env.profile
    if not profile.has_free_base:
        raise BodyDescriptorError("v1 requires a floating-base model")
    actuator_contract = session.env.actuator_contract
    if descriptor.action.transmission == _TRANSMISSION:
        if actuator_contract != "position":
            raise BodyDescriptorError(
                "position-servo descriptor requires position actuators; "
                "the position-servo adapter does not support torque/motor "
                f"actuators ({actuator_contract!r})")
    elif descriptor.action.transmission == "velocity-servo":
        if actuator_contract != "velocity":
            raise BodyDescriptorError("velocity-servo descriptor requires standard velocity actuators")
    elif actuator_contract != "motor":
        raise BodyDescriptorError(
            f"{descriptor.action.transmission} descriptor requires scalar motor actuators; compiled "
            f"model exposes {actuator_contract!r} actuators")

    root_name = _name(model, mujoco.mjtObj.mjOBJ_BODY, profile.trunk_body)
    if (descriptor.expected_root_body is not None
            and descriptor.expected_root_body != root_name):
        raise BodyDescriptorError(
            f"expected.root_body {descriptor.expected_root_body!r} does not "
            f"match compiled floating base {root_name!r}")
    expected_bodies: list[tuple[str, int]] = []
    for name in descriptor.expected_bodies:
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if body_id < 0:
            raise BodyDescriptorError(
                f"expected body {name!r} is absent from compiled model")
        expected_bodies.append((name, int(body_id)))

    if tuple(session.joint_names) != descriptor.action.joint_names:
        raise BodyDescriptorError(
            "declared action joint order does not match compiled actuator "
            f"order: declared {descriptor.action.joint_names}, "
            f"compiled {tuple(session.joint_names)}")

    if descriptor.action.transmission == _TRANSMISSION_MOTOR:
        kp_array = np.asarray(descriptor.action.kp, dtype=float)
        kd_array = np.asarray(descriptor.action.kd, dtype=float)
        expected_shape = (model.nu,)
        if kp_array.shape != expected_shape or kd_array.shape != expected_shape:
            raise BodyDescriptorError(
                "action.gains must match native action length/order "
                f"{expected_shape}; got kp {kp_array.shape}, "
                f"kd {kd_array.shape}")
        if not np.isfinite(kp_array).all() or not np.isfinite(kd_array).all():
            raise BodyDescriptorError("action.gains must be finite")
        if not (kp_array > 0.0).all():
            raise BodyDescriptorError("action.gains.kp must be positive")
        if not (kd_array >= 0.0).all():
            raise BodyDescriptorError("action.gains.kd must be non-negative")
        # RobotEnv uses these arrays in _apply(). Set them before the caller
        # can call reset(), so no auto-gain fallback is ever executed.
        session.env.kp = kp_array.copy()
        session.env.kd = kd_array.copy()
        deployed_kp = tuple(float(value) for value in kp_array)
        deployed_kd = tuple(float(value) for value in kd_array)
        gain_source = "descriptor-motor-pd"
        actuation = "motor-pd"
    else:
        deployed_kp = None
        deployed_kd = None
        gain_source = "mjcf-actuator-model"
        actuation = descriptor.action.transmission

    adr = session.env.joint_qpos_adr()
    dof = session.env.joint_dof_adr()
    actuators: list[ActuatorBinding] = []
    for index in range(model.nu):
        transmission_type = int(model.actuator_trntype[index])
        if transmission_type not in (int(mujoco.mjtTrn.mjTRN_JOINT),
                                     int(mujoco.mjtTrn.mjTRN_JOINTINPARENT)):
            raise BodyDescriptorError(
                f"actuator {index} uses a non-scalar joint transmission")
        joint_id = int(model.actuator_trnid[index, 0])
        if int(model.jnt_type[joint_id]) != int(mujoco.mjtJoint.mjJNT_HINGE):
            raise BodyDescriptorError(
                f"actuator {index} drives a non-hinge joint; v1 is hinge-only")
        joint_name = _name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
        actuator_name = _name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, index)
        limited = bool(model.jnt_limited[joint_id])
        lower = float(model.jnt_range[joint_id, 0]) if limited else None
        upper = float(model.jnt_range[joint_id, 1]) if limited else None
        actuators.append(ActuatorBinding(
            index=index,
            actuator_name=actuator_name,
            joint_name=joint_name,
            joint_id=joint_id,
            joint_type="hinge",
            transmission=("joint-in-parent"
                          if transmission_type == int(
                              mujoco.mjtTrn.mjTRN_JOINTINPARENT)
                          else "joint"),
            qpos_address=int(adr[index]),
            dof_address=int(dof[index]),
            limited=limited,
            lower=lower,
            upper=upper,
            home=float(session.home[index]),
            gain=float(model.actuator_gainprm[index, 0]),
            gear=float(model.actuator_gear[index, 0]),
        ))

    if descriptor.reset_keyframe is not None:
        key_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_KEY, descriptor.reset_keyframe)
        if key_id < 0:
            raise BodyDescriptorError(
                f"reset.keyframe {descriptor.reset_keyframe!r} is absent "
                "from compiled model")
        reset_qpos = np.array(model.key_qpos[key_id], dtype=float, copy=True)
        if reset_qpos.shape != (model.nq,) or not np.isfinite(reset_qpos).all():
            raise BodyDescriptorError(
                f"reset.keyframe {descriptor.reset_keyframe!r} has invalid qpos")
        session.env.profile.standing_qpos = reset_qpos.copy()
        session.home = reset_qpos[adr].copy()
        session.env.profile.stand_hip_height = _stand_height(
            model, reset_qpos, profile.trunk_body, profile.feet)
        reset_source = "declared-keyframe"
        reset_name: str | None = descriptor.reset_keyframe
    else:
        reset_qpos = np.array(profile.standing_qpos, dtype=float, copy=True)
        reset_source = "native-profile"
        reset_name = None

    # Per-actuator offsets use the selected pose, including a declared keyframe.
    actuators = [replace(binding, home=float(session.home[index]))
                 for index, binding in enumerate(actuators)]
    if not np.isfinite(session.home).all():
        raise BodyDescriptorError(
            "resolved home contains non-finite joint positions")
    for binding in actuators:
        if not math.isfinite(binding.home):
            raise BodyDescriptorError(
                f"resolved home for {binding.joint_name!r} is non-finite")

    # Actual executed identity: RobotSession has already replaced the native
    # timestep with dt/n_sub on this same model object.
    deployed_semantic_sha = semantic_model_sha256(session.env.model)
    physics_timestep = float(session.env.model.opt.timestep)
    contract = ResolvedBodyContract(
        schema=BODY_RUNTIME_SCHEMA,
        id=descriptor.id,
        descriptor_sha256=descriptor.descriptor_sha256,
        descriptor_semantic_sha256=descriptor.semantic_sha256,
        source_mode=source_mode,
        source_path=str(source_path) if source_path is not None else None,
        model_raw_sha256=model_raw_sha,
        model_xml_sha256=model_xml_sha,
        source_identity=source_identity,
        original_source_sha256=original_source_sha,
        source_compiled_semantic_sha256=source_compiled_semantic_sha,
        deployed_semantic_sha256=deployed_semantic_sha,
        source_hash_verified=source_hash_verified,
        base_type="floating",
        root_body=root_name,
        root_body_id=int(profile.trunk_body),
        free_joint=_name(model, mujoco.mjtObj.mjOBJ_JOINT, free_joints[0]),
        free_joint_id=free_joints[0],
        body_count=int(model.nbody),
        expected_bodies=tuple(expected_bodies),
        action_type=descriptor.action.type,
        transmission=descriptor.action.transmission,
        actuation=actuation,
        actuator_contract=actuator_contract,
        gain_source=gain_source,
        kp=deployed_kp,
        kd=deployed_kd,
        joint_names=tuple(session.joint_names),
        actuator_names=tuple(binding.actuator_name for binding in actuators),
        actuators=tuple(actuators),
        home=tuple(float(value) for value in session.home),
        reset_source=reset_source,
        reset_keyframe=reset_name,
        reset_qpos=tuple(float(value) for value in reset_qpos),
        stand_hip_height=float(profile.stand_hip_height),
        native_timestep=native_timestep,
        control_timestep=dt_value,
        physics_timestep=physics_timestep,
        session_dt=dt_value,
        session_timestep=physics_timestep,
        physics_substeps=int(session.env.n_sub),
    )
    return BodyRuntime(descriptor=descriptor, session=session, contract=contract)




