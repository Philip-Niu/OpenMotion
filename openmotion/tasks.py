"""Versioned runtime contribution layer for trusted task plugins.

This module is deliberately separate from openmotion.bench.task_registry. That
module is a frozen protocol/catalog. This module owns executable task factories,
their command contract, and the stepping loop used to evaluate them.

A task is ordinary Python with the privileges of this process. Registration is
discoverability plus contract validation, never an operating-system sandbox.
"""
from __future__ import annotations

import math
import numbers
import re
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, is_dataclass
from typing import Any, Protocol

import numpy as np

TASK_PROTOCOL = "openmotion.task"
TASK_PROTOCOL_VERSION = 1
TASK_COMMAND_OBSERVATION_FIELD = "task_command"

TERMINATION_TASK_SUCCESS = "task_success"
TERMINATION_TASK_FAILURE = "task_failure"
TERMINATION_PHYSICS_FALL = "physics_fall"
TERMINATION_HORIZON = "horizon"
TERMINATION_ERROR = "error"

_TERMINAL_REASONS = frozenset({
    TERMINATION_TASK_SUCCESS, TERMINATION_TASK_FAILURE,
    TERMINATION_PHYSICS_FALL, TERMINATION_HORIZON, TERMINATION_ERROR,
})

_ID_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_CAPABILITY_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.:-]*$")


class TaskContractError(ValueError):
    """A task specification, command, hook, or metric violates the contract."""


class DuplicateTaskError(TaskContractError):
    """A task id was registered twice, including attempts to override a built-in."""


class UnsupportedTaskCommand(TaskContractError):
    """A controller cannot consume the capabilities a task requires."""


@dataclass(frozen=True)
class CommandField:
    """One value supplied under observation['task_command'].

    The tuple order in TaskSpec is the canonical record order and is
    independent of the plugin's returned mapping order.
    """

    name: str
    unit: str
    description: str = ""

    def as_dict(self) -> dict[str, str]:
        return {"name": self.name, "unit": self.unit, "description": self.description}


@dataclass(frozen=True)
class TaskSpec:
    """A versioned executable task declaration.

    factory is called with exactly the task parameters declared in
    declared_parameters. Tasks with command fields must declare the
    task_command controller capability.
    """

    task_id: str
    factory: Callable[..., "Task"]
    description: str
    command_fields: tuple[CommandField, ...] = ()
    required_capabilities: tuple[str, ...] = ()
    declared_parameters: tuple[str, ...] = ()
    contract_version: int = TASK_PROTOCOL_VERSION

    def as_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "protocol": TASK_PROTOCOL,
            "contract_version": self.contract_version,
            "description": self.description,
            "command_fields": [field.as_dict() for field in self.command_fields],
            "required_capabilities": list(self.required_capabilities),
            "declared_parameters": list(self.declared_parameters),
        }


class Task(Protocol):
    """Runtime hook protocol; trusted plugin code is not sandboxed."""

    def reset(self, robot: Any, observation: dict) -> None: ...
    def start(self, robot: Any, observation: dict) -> None: ...
    def commands(self, observation: dict, step: int) -> Mapping[str, float]: ...
    def monitor(self, observation: dict, step: int) -> "StepMonitor | None": ...
    def finalize(self, robot: Any, observation: dict, *, terminal_reason: str,
                 steps: int, horizon_steps: int) -> "TaskEvaluation": ...


@dataclass(frozen=True)
class StepMonitor:
    """Per-step task decision. success is meaningful only on termination."""

    terminate: bool = False
    success: bool = False
    reason: str = ""


@dataclass(frozen=True)
class TaskEvaluation:
    """Final task judgement and JSON-finite task-specific metrics."""

    success: bool
    metrics: Mapping[str, Any]
    reason: str = ""


@dataclass(frozen=True)
class StepResult:
    """Outcome of the reusable post-step monitor hook."""

    terminal: bool = False
    terminal_reason: str | None = None
    reason: str = ""
    success_hint: bool = False


class TaskCommand(Mapping[str, float]):
    """Immutable, canonically ordered command values for one control step."""

    __slots__ = ("_values", "_fields")

    def __init__(self, values: Mapping[str, float], fields: tuple[CommandField, ...]):
        self._values = dict(values)
        self._fields = fields

    def __getitem__(self, key: str) -> float:
        return self._values[key]

    def __iter__(self) -> Iterator[str]:
        return iter(field.name for field in self._fields)

    def __len__(self) -> int:
        return len(self._fields)

    def as_dict(self) -> dict[str, float]:
        return {field.name: self._values[field.name] for field in self._fields}

    def __repr__(self) -> str:
        return f"TaskCommand({self.as_dict()!r})"


@dataclass(frozen=True)
class TaskRecord:
    """Serialisable provenance for one registration."""

    task_id: str
    protocol: str
    contract_version: int
    description: str
    command_fields: tuple[CommandField, ...]
    required_capabilities: tuple[str, ...]
    declared_parameters: tuple[str, ...]
    factory_module: str
    factory_name: str
    registration_index: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "protocol": self.protocol,
            "contract_version": self.contract_version,
            "description": self.description,
            "command_fields": [field.as_dict() for field in self.command_fields],
            "required_capabilities": list(self.required_capabilities),
            "declared_parameters": list(self.declared_parameters),
            "factory_module": self.factory_module,
            "factory_name": self.factory_name,
            "registration_index": self.registration_index,
        }


@dataclass(frozen=True)
class TaskRegistrySnapshot:
    """Opaque registry state for loader-style transactional imports."""

    _entries: tuple[tuple[str, TaskSpec, TaskRecord], ...]
    _next_index: int


@dataclass(frozen=True)
class TaskRegistryDelta:
    added: tuple[str, ...]
    removed: tuple[str, ...]


@dataclass(frozen=True)
class TaskRunConfig:
    duration_s: float
    stop_on_fall: bool = True
    seed: int = 0
    joint_noise_std: float = 0.0

    def validate(self) -> "TaskRunConfig":
        if isinstance(self.duration_s, bool) or not isinstance(
                self.duration_s, numbers.Real):
            raise ValueError("duration_s must be a finite real number")
        duration = float(self.duration_s)
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("duration_s must be finite and positive")
        if not isinstance(self.stop_on_fall, bool):
            raise ValueError("stop_on_fall must be boolean")
        if isinstance(self.seed, bool) or type(self.seed) is not int:
            raise ValueError("seed must be an integer")
        if isinstance(self.joint_noise_std, bool) or not isinstance(
                self.joint_noise_std, numbers.Real):
            raise ValueError("joint_noise_std must be a finite real number")
        noise = float(self.joint_noise_std)
        if not math.isfinite(noise) or noise < 0:
            raise ValueError("joint_noise_std must be finite and non-negative")
        return self


@dataclass(frozen=True)
class TaskOutcome:
    task_id: str
    terminal_reason: str
    success: bool
    metrics: Mapping[str, Any]
    steps: int
    horizon_steps: int
    reason: str = ""
    error: str | None = None
    error_stage: str | None = None

    def __post_init__(self) -> None:
        if self.terminal_reason not in _TERMINAL_REASONS:
            raise TaskContractError(f"unknown terminal reason: {self.terminal_reason}")
        if self.terminal_reason in {TERMINATION_ERROR, TERMINATION_PHYSICS_FALL,
                                    TERMINATION_TASK_FAILURE} and self.success:
            raise TaskContractError(f"{self.terminal_reason} cannot report success")

    def as_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "terminal_reason": self.terminal_reason,
            "success": self.success,
            "metrics": dict(self.metrics),
            "steps": self.steps,
            "horizon_steps": self.horizon_steps,
            "reason": self.reason,
            "error": self.error,
            "error_stage": self.error_stage,
        }


@dataclass(frozen=True)
class TaskRunResult:
    outcome: TaskOutcome
    spec: TaskSpec
    commands: tuple[Mapping[str, float], ...]

    def as_dict(self) -> dict[str, Any]:
        record = self.spec.as_dict()
        record.update(self.outcome.as_dict())
        record["commands"] = [dict(command) for command in self.commands]
        return record


@dataclass(frozen=True)
class _Entry:
    spec: TaskSpec
    record: TaskRecord


_TASKS: dict[str, _Entry] = {}
_NEXT_INDEX = 0


def _normalise_spec(spec: TaskSpec) -> TaskSpec:
    if not isinstance(spec, TaskSpec):
        raise TypeError("register_task expects a TaskSpec")
    if spec.contract_version != TASK_PROTOCOL_VERSION:
        raise TaskContractError(
            f"task {spec.task_id!r} uses contract version {spec.contract_version!r}; "
            f"this runtime supports {TASK_PROTOCOL_VERSION}")
    if not isinstance(spec.task_id, str) or not _ID_RE.fullmatch(spec.task_id):
        raise TaskContractError(
            f"task id must match {_ID_RE.pattern}, got {spec.task_id!r}")
    if not callable(spec.factory):
        raise TaskContractError(f"task {spec.task_id!r} factory must be callable")
    if not isinstance(spec.description, str) or not spec.description.strip():
        raise TaskContractError(f"task {spec.task_id!r} requires a non-empty description")

    fields = tuple(spec.command_fields)
    seen: set[str] = set()
    for field in fields:
        if not isinstance(field, CommandField):
            raise TaskContractError(f"task {spec.task_id!r} command fields must be CommandField")
        if not isinstance(field.name, str) or not _ID_RE.fullmatch(field.name):
            raise TaskContractError(
                f"task {spec.task_id!r} command field name {field.name!r} is invalid")
        if field.name in seen:
            raise TaskContractError(
                f"task {spec.task_id!r} declares duplicate command field {field.name!r}")
        seen.add(field.name)
        if not isinstance(field.unit, str) or not field.unit.strip():
            raise TaskContractError(
                f"task {spec.task_id!r} command field {field.name!r} needs a unit")
        if not isinstance(field.description, str):
            raise TaskContractError(
                f"task {spec.task_id!r} command field {field.name!r} description must be text")

    capabilities = tuple(spec.required_capabilities)
    if len(set(capabilities)) != len(capabilities):
        raise TaskContractError(f"task {spec.task_id!r} has duplicate required capabilities")
    for capability in capabilities:
        if not isinstance(capability, str) or not _CAPABILITY_RE.fullmatch(capability):
            raise TaskContractError(
                f"task {spec.task_id!r} has invalid capability {capability!r}")
    if fields and TASK_COMMAND_OBSERVATION_FIELD not in capabilities:
        raise TaskContractError(
            f"task {spec.task_id!r} declares command fields but not the "
            f"{TASK_COMMAND_OBSERVATION_FIELD!r} capability")

    parameters = tuple(spec.declared_parameters)
    if len(set(parameters)) != len(parameters):
        raise TaskContractError(f"task {spec.task_id!r} declares duplicate parameters")
    for parameter in parameters:
        if not isinstance(parameter, str) or not parameter.isidentifier():
            raise TaskContractError(
                f"task {spec.task_id!r} has invalid parameter name {parameter!r}")

    return TaskSpec(
        task_id=spec.task_id,
        factory=spec.factory,
        description=spec.description,
        command_fields=fields,
        required_capabilities=capabilities,
        declared_parameters=parameters,
        contract_version=spec.contract_version,
    )


def _factory_identity(factory: Callable[..., Any]) -> tuple[str, str]:
    module = getattr(factory, "__module__", type(factory).__module__)
    name = getattr(factory, "__qualname__", type(factory).__qualname__)
    return str(module), str(name)


def register_task(spec: TaskSpec) -> TaskRecord:
    """Register one task factory. Duplicate ids, including built-ins, are rejected."""
    global _NEXT_INDEX
    normalised = _normalise_spec(spec)
    if normalised.task_id in _TASKS:
        raise DuplicateTaskError(
            f"Task {normalised.task_id!r} already registered; built-ins and other "
            "tasks cannot be overridden in place")
    module, name = _factory_identity(normalised.factory)
    record = TaskRecord(
        task_id=normalised.task_id,
        protocol=TASK_PROTOCOL,
        contract_version=normalised.contract_version,
        description=normalised.description,
        command_fields=normalised.command_fields,
        required_capabilities=normalised.required_capabilities,
        declared_parameters=normalised.declared_parameters,
        factory_module=module,
        factory_name=name,
        registration_index=_NEXT_INDEX,
    )
    _TASKS[normalised.task_id] = _Entry(normalised, record)
    _NEXT_INDEX += 1
    return record


def task_ids() -> tuple[str, ...]:
    return tuple(_TASKS)


def task_records() -> tuple[TaskRecord, ...]:
    return tuple(entry.record for entry in _TASKS.values())


def get_task_spec(task_id: str) -> TaskSpec:
    try:
        return _TASKS[task_id].spec
    except KeyError:
        raise KeyError(f"unknown task {task_id!r}; available: {', '.join(_TASKS)}") from None


def get_task_record(task_id: str) -> TaskRecord:
    try:
        return _TASKS[task_id].record
    except KeyError:
        raise KeyError(f"unknown task {task_id!r}; available: {', '.join(_TASKS)}") from None


def task_manifest() -> dict[str, Any]:
    return {
        "protocol": TASK_PROTOCOL,
        "contract_version": TASK_PROTOCOL_VERSION,
        "tasks": [record.as_dict() for record in task_records()],
    }


def make_task(task_id: str, **parameters: Any) -> Task:
    """Instantiate a registered task, rejecting undeclared parameters."""
    spec = get_task_spec(task_id)
    unknown = set(parameters) - set(spec.declared_parameters)
    if unknown:
        raise TaskContractError(
            f"task {task_id!r} does not declare parameters {sorted(unknown)}; "
            f"declared: {list(spec.declared_parameters)}")
    return spec.factory(**parameters)


def snapshot_tasks() -> TaskRegistrySnapshot:
    """Capture every registration and the next provenance index."""
    entries = tuple(
        (task_id, entry.spec, entry.record) for task_id, entry in _TASKS.items())
    return TaskRegistrySnapshot(entries, _NEXT_INDEX)


def restore_tasks(snapshot: TaskRegistrySnapshot) -> TaskRegistryDelta:
    """Restore an exact registry snapshot and report the difference."""
    global _NEXT_INDEX
    if not isinstance(snapshot, TaskRegistrySnapshot):
        raise TypeError("restore_tasks expects a TaskRegistrySnapshot")
    before = set(_TASKS)
    after = {task_id for task_id, _, _ in snapshot._entries}
    _TASKS.clear()
    for task_id, spec, record in snapshot._entries:
        _TASKS[task_id] = _Entry(spec, record)
    _NEXT_INDEX = snapshot._next_index
    return TaskRegistryDelta(
        added=tuple(sorted(after - before)),
        removed=tuple(sorted(before - after)),
    )


def task_records_since(snapshot: TaskRegistrySnapshot) -> tuple[TaskRecord, ...]:
    """Records added since a snapshot; this is what a loader should record."""
    previous = {task_id for task_id, _, _ in snapshot._entries}
    added = []
    for entry in _TASKS.values():
        if entry.record.task_id not in previous:
            added.append(entry.record)
    return tuple(added)


@contextmanager
def transactional_task_registry() -> Iterator[TaskRegistrySnapshot]:
    """Roll back task registrations if the guarded import raises."""
    snapshot = snapshot_tasks()
    try:
        yield snapshot
    except BaseException:
        restore_tasks(snapshot)
        raise


def controller_capabilities(controller: Any) -> frozenset[str]:
    """Read optional controller capability declarations.

    Supported declarations are capabilities, task_capabilities, or
    command_capabilities (a collection or mapping), plus the boolean
    accepts_task_command. A non-empty task_command_fields/supported_task_commands
    declaration also implies the task_command capability. Undeclared controllers
    have no capabilities.
    """
    capabilities: set[str] = set()
    for attribute in ("capabilities", "task_capabilities", "command_capabilities"):
        value = getattr(controller, attribute, None)
        if value is None:
            continue
        if isinstance(value, Mapping):
            values = value.keys()
        elif isinstance(value, str):
            raise TaskContractError(
                f"controller {attribute} must be a collection, not a string")
        else:
            try:
                values = list(iter(value))
            except TypeError:
                raise TaskContractError(
                    f"controller {attribute} must be an iterable of strings") from None
        for capability in values:
            if not isinstance(capability, str):
                raise TaskContractError(
                    f"controller capability {capability!r} must be a string")
            capabilities.add(capability)
    if getattr(controller, "accepts_task_command", False):
        capabilities.add(TASK_COMMAND_OBSERVATION_FIELD)
    if controller_command_fields(controller):
        capabilities.add(TASK_COMMAND_OBSERVATION_FIELD)
    return frozenset(capabilities)


def _command_field_unit(value: Any) -> str:
    if isinstance(value, CommandField):
        unit = value.unit
    elif isinstance(value, str):
        unit = value
    else:
        raise TaskContractError(
            "controller command field declarations must map names to units or CommandField")
    if not isinstance(unit, str) or not unit.strip():
        raise TaskContractError("controller command field units must be non-empty text")
    return unit


def controller_command_fields(controller: Any) -> dict[str, str]:
    """Return explicitly supported task command fields and units.

    Declarations may use task_command_fields or supported_task_commands as a
    mapping name -> unit (or CommandField), or command_fields as an iterable of
    CommandField. Generic capability/boolean flags alone are not field support.
    """
    supported: dict[str, str] = {}
    for attribute in ("task_command_fields", "supported_task_commands", "command_fields"):
        value = getattr(controller, attribute, None)
        if value is None:
            continue
        if isinstance(value, Mapping):
            if any(not isinstance(name, str) for name in value):
                raise TaskContractError(
                    f"controller {attribute} keys must be field-name strings")
            items = value.items()
        elif isinstance(value, str):
            raise TaskContractError(
                f"controller {attribute} must declare fields, not a string")
        else:
            try:
                items = ((item.name, item) for item in value)
            except TypeError:
                raise TaskContractError(
                    f"controller {attribute} must be a mapping or CommandField iterable") from None
        for name, item in items:
            if not isinstance(name, str) or not _ID_RE.fullmatch(name):
                raise TaskContractError(
                    f"controller {attribute} has invalid command field {name!r}")
            unit = _command_field_unit(item)
            if name in supported and supported[name] != unit:
                raise TaskContractError(
                    f"controller declares command field {name!r} with conflicting units")
            supported[name] = unit
    return supported


def check_task_controller_compatibility(spec: TaskSpec, controller: Any) -> None:
    """Refuse a task/controller pair instead of silently ignoring commands.

    Body/other required capabilities must be declared. For every declared task
    command field the controller must declare the same field and exact unit.
    """
    required = set(spec.required_capabilities)
    declared = set(controller_capabilities(controller))
    missing = required - declared
    supported = controller_command_fields(controller)
    missing_fields = [field.name for field in spec.command_fields
                      if field.name not in supported]
    wrong_units = [
        f"{field.name}: task={field.unit!r}, controller={supported[field.name]!r}"
        for field in spec.command_fields
        if field.name in supported and supported[field.name] != field.unit
    ]
    if missing or missing_fields or wrong_units:
        raise UnsupportedTaskCommand(
            f"task {spec.task_id!r} requires controller capabilities "
            f"{sorted(missing)} and command fields "
            f"{[(field.name, field.unit) for field in spec.command_fields]}; "
            f"{type(controller).__name__} declares capabilities {sorted(declared)}, "
            f"fields {sorted(supported.items())}. "
            f"missing_fields={missing_fields}, wrong_units={wrong_units}. "
            "The controller cannot consume the declared task command/body contract.")


def validate_task_command(raw: Any, spec: TaskSpec) -> TaskCommand:
    """Validate strict keys, canonical order, finite values, and declared units."""
    if not isinstance(raw, Mapping):
        raise TaskContractError(
            f"task {spec.task_id!r} commands() must return a mapping")
    expected = [field.name for field in spec.command_fields]
    received = list(raw.keys())
    if set(received) != set(expected):
        missing = sorted(set(expected) - set(received))
        extra = sorted(set(received) - set(expected))
        raise TaskContractError(
            f"task {spec.task_id!r} command fields do not match declaration; "
            f"missing={missing}, extra={extra}, expected_order={expected}")
    values: dict[str, float] = {}
    for field in spec.command_fields:
        value = raw[field.name]
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            raise TaskContractError(
                f"task {spec.task_id!r} command {field.name!r} must be a real number "
                f"in {field.unit!r}")
        number = float(value)
        if not math.isfinite(number):
            raise TaskContractError(
                f"task {spec.task_id!r} command {field.name!r} must be finite")
        values[field.name] = number
    return TaskCommand(values, spec.command_fields)


def _validate_monitor(result: Any) -> StepMonitor:
    if result is None:
        return StepMonitor()
    if not isinstance(result, StepMonitor):
        raise TaskContractError("monitor() must return StepMonitor or None")
    if not isinstance(result.terminate, bool) or not isinstance(result.success, bool):
        raise TaskContractError("StepMonitor terminate/success must be booleans")
    if result.terminate and not isinstance(result.reason, str):
        raise TaskContractError("terminal StepMonitor.reason must be text")
    if result.terminate and not result.reason.strip():
        raise TaskContractError("terminal StepMonitor.reason must be non-empty")
    if not result.terminate and result.success:
        raise TaskContractError("StepMonitor cannot report success without termination")
    return result


def json_finite_metrics(metrics: Any) -> dict[str, Any]:
    """Return a JSON-safe copy or raise on non-finite/incompatible values."""
    if not isinstance(metrics, Mapping):
        raise TaskContractError("final metrics must be a mapping")
    result: dict[str, Any] = {}
    for key, value in metrics.items():
        if not isinstance(key, str) or not key:
            raise TaskContractError("metric keys must be non-empty strings")
        result[key] = _finite_json_value(value, key, 0)
    return result


def _finite_json_value(value: Any, path: str, depth: int) -> Any:
    if depth > 16:
        raise TaskContractError(f"metric {path!r} is nested too deeply")
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        number = float(value)
        if not math.isfinite(number):
            raise TaskContractError(f"metric {path!r} is not finite")
        return number
    if isinstance(value, Mapping):
        output = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TaskContractError(f"metric {path!r} has a non-string key")
            output[key] = _finite_json_value(item, f"{path}.{key}", depth + 1)
        return output
    if isinstance(value, (list, tuple)):
        return [_finite_json_value(item, f"{path}[{index}]", depth + 1)
                for index, item in enumerate(value)]
    raise TaskContractError(
        f"metric {path!r} has unsupported type {type(value).__name__}")


def _validate_task_instance(task: Any, spec: TaskSpec) -> None:
    for hook in ("reset", "monitor", "finalize"):
        if not callable(getattr(task, hook, None)):
            raise TaskContractError(f"task {spec.task_id!r} is missing hook {hook}()")
    if spec.command_fields and not callable(getattr(task, "commands", None)):
        raise TaskContractError(
            f"task {spec.task_id!r} declares command fields but has no commands() hook")


def _validate_evaluation(result: Any) -> TaskEvaluation:
    if not isinstance(result, TaskEvaluation):
        raise TaskContractError("finalize() must return TaskEvaluation")
    if not isinstance(result.success, bool):
        raise TaskContractError("TaskEvaluation.success must be boolean")
    if not isinstance(result.reason, str):
        raise TaskContractError("TaskEvaluation.reason must be text")
    return TaskEvaluation(result.success, json_finite_metrics(result.metrics), result.reason)


def _heading_from_robot(robot: Any) -> np.ndarray:
    data = getattr(getattr(robot, "env", None), "data", None)
    profile = getattr(getattr(robot, "env", None), "profile", None)
    trunk = getattr(profile, "trunk_body", None)
    if data is None or trunk is None:
        return np.array([1.0, 0.0])
    matrix = np.asarray(data.xmat[trunk]).reshape(3, 3)
    heading = matrix[:2, 0].astype(float)
    return heading / max(float(np.linalg.norm(heading)), 1e-12)


def _walk_metrics(robot: Any) -> dict[str, Any]:
    metrics = robot.env.metrics()
    data = asdict(metrics) if is_dataclass(metrics) else dict(metrics)
    if isinstance(data.get("final_xy"), np.ndarray):
        data["final_xy"] = data["final_xy"].tolist()
    return data


class StandTask:
    """Built-in stand task with the legacy experiment success equation."""

    def __init__(self, *, max_tilt_rad: float = 0.6,
                 min_forward_height_ratio: float = 0.5):
        self.max_tilt_rad = _non_negative(max_tilt_rad, "max_tilt_rad")
        self.min_forward_height_ratio = _non_negative(
            min_forward_height_ratio, "min_forward_height_ratio")
        self._mode = "stand"
        self._initial_xy = np.zeros(2)
        self._heading = np.array([1.0, 0.0])

    def reset(self, robot: Any, observation: dict) -> None:
        self._initial_xy = np.asarray(observation["base_pos"][:2], dtype=float).copy()
        self._heading = _heading_from_robot(robot)

    def start(self, robot: Any, observation: dict) -> None:
        self._heading = _heading_from_robot(robot)

    def monitor(self, observation: dict, step: int) -> None:
        return None

    def finalize(self, robot: Any, observation: dict, *, terminal_reason: str,
                 steps: int, horizon_steps: int) -> TaskEvaluation:
        return _legacy_finalize(self, robot, observation)


class WalkTask(StandTask):
    """Built-in walk task with the legacy forward-projection equation."""

    def __init__(self, *, max_tilt_rad: float = 0.6,
                 min_forward_height_ratio: float = 0.5):
        super().__init__(max_tilt_rad=max_tilt_rad,
                         min_forward_height_ratio=min_forward_height_ratio)
        self._mode = "walk"

    def start(self, robot: Any, observation: dict) -> None:
        # The forward target is normalized by body height. Missing/zero height
        # cannot be interpreted as a zero-distance successful walk.
        _walk_reference_height(observation)
        super().start(robot, observation)


def _walk_reference_height(observation: Mapping[str, Any]) -> float:
    value = observation.get("stand_height")
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise TaskContractError("walk requires a finite positive stand_height in metres")
    height = float(value)
    if not math.isfinite(height) or height <= 0.0:
        raise TaskContractError("walk requires a finite positive stand_height in metres")
    return height


def _legacy_finalize(task: StandTask, robot: Any, observation: dict) -> TaskEvaluation:
    metrics = _walk_metrics(robot)
    delta = np.asarray(observation["base_pos"][:2], dtype=float) - task._initial_xy
    heading = task._heading
    forward = float(delta @ heading)
    lateral = float(delta @ np.array([-heading[1], heading[0]]))
    minimum = (float(task.min_forward_height_ratio) * _walk_reference_height(observation)
               if task._mode == "walk" else 0.0)
    success = (not bool(metrics["fell"]) and float(metrics["max_tilt"]) < task.max_tilt_rad
               and (task._mode == "stand" or forward >= minimum))
    metrics.update(forward_m=forward, lateral_m=lateral,
                   actual_duration_s=float(observation["t"]))
    if task._mode == "stand":
        reason = "upright_hold" if success else "stand_failed"
    else:
        reason = "forward_target_met" if success else "forward_target_missed"
    return TaskEvaluation(success=bool(success), metrics=metrics, reason=reason)


def _non_negative(value: Any, name: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{name} must be finite and non-negative")
    return number


def _stand_factory(**parameters: Any) -> StandTask:
    return StandTask(**parameters)


def _walk_factory(**parameters: Any) -> WalkTask:
    return WalkTask(**parameters)


class TaskRuntime:
    """Reusable task lifecycle plus one convenience episode loop.

    Integration that owns stepping and trace recording should call setup(),
    enrich_observation(), after_step(), and finalize_episode() directly. The
    run() convenience method calls the same methods and does not duplicate
    lifecycle logic.
    """

    def __init__(self, spec: TaskSpec, task: Task, config: TaskRunConfig):
        self.spec = _normalise_spec(spec)
        self.task = task
        self.config = config.validate()

    @classmethod
    def from_registry(cls, task_id: str, *, config: TaskRunConfig,
                      **parameters: Any) -> "TaskRuntime":
        return cls(get_task_spec(task_id), make_task(task_id, **parameters), config)

    def horizon_steps(self, robot: Any) -> int:
        return _horizon_steps(self.config.duration_s, float(robot.dt))

    def setup(self, robot: Any, controller: Any, observation: dict | None = None, *,
              controller_reset: bool = True) -> dict:
        """Run compatibility, reset, and start hooks; return fresh observation.

        If observation is omitted, robot.reset is called with configured
        seed/noise. After task.reset, controller.reset, and optional task.start,
        the observation is refreshed with robot.observe() when available so the
        first controller action never consumes stale pre-hook sensor data.
        Hooks may make intended RobotSession setup changes only before control.
        """
        check_task_controller_compatibility(self.spec, controller)
        if observation is None:
            observation = robot.reset(seed=self.config.seed,
                                      joint_noise_std=self.config.joint_noise_std)
        if not isinstance(observation, Mapping):
            raise TaskContractError("robot.reset must return an observation mapping")
        _validate_task_instance(self.task, self.spec)
        self.task.reset(robot, observation)
        if controller_reset:
            controller.reset(robot)
        start = getattr(self.task, "start", None)
        if callable(start):
            start(robot, observation)
        return _refresh_observation(robot, observation)

    def command_for(self, observation: dict, step: int) -> TaskCommand | None:
        if not self.spec.command_fields:
            return None
        return validate_task_command(self.task.commands(observation, step), self.spec)

    @staticmethod
    def with_command(observation: dict, command: TaskCommand | None) -> dict:
        if command is None:
            return observation
        if TASK_COMMAND_OBSERVATION_FIELD in observation:
            raise TaskContractError(
                "observation already contains reserved field "
                f"{TASK_COMMAND_OBSERVATION_FIELD!r}")
        controller_observation = dict(observation)
        controller_observation[TASK_COMMAND_OBSERVATION_FIELD] = command
        return controller_observation

    def enrich_observation(self, observation: dict, step: int
                           ) -> tuple[dict, TaskCommand | None]:
        """Validate commands and return a controller observation plus record."""
        command = self.command_for(observation, step)
        return self.with_command(observation, command), command

    def after_step(self, robot: Any, observation: dict, step: int) -> StepResult:
        """Check finite state, physics fall, then the task monitor hook."""
        joint_pos = observation.get("joint_pos")
        if joint_pos is not None and not np.isfinite(np.asarray(joint_pos)).all():
            raise FloatingPointError("Non-finite simulation state")
        if self.config.stop_on_fall and bool(robot.env.metrics().fell):
            return StepResult(True, TERMINATION_PHYSICS_FALL, "physics_fall", False)
        monitor = _validate_monitor(self.task.monitor(observation, step))
        if not monitor.terminate:
            return StepResult()
        terminal_reason = (TERMINATION_TASK_SUCCESS if monitor.success
                           else TERMINATION_TASK_FAILURE)
        return StepResult(True, terminal_reason, monitor.reason, monitor.success)

    def finalize_episode(self, robot: Any, observation: dict, *,
                         terminal_reason: str, steps: int,
                         reason: str = "") -> TaskOutcome:
        """Validate final metrics and build a truthful task outcome."""
        horizon_steps = self.horizon_steps(robot)
        try:
            evaluation = _validate_evaluation(self.task.finalize(
                robot, observation, terminal_reason=terminal_reason,
                steps=steps, horizon_steps=horizon_steps))
        except Exception as error:
            return _error_outcome(self.spec, error, steps=steps,
                                  horizon_steps=horizon_steps, stage="runtime")

        final_reason = evaluation.reason or reason
        if terminal_reason == TERMINATION_TASK_SUCCESS and not evaluation.success:
            error = TaskContractError("task_success was reported but finalize() failed")
            return _error_outcome(self.spec, error, steps=steps,
                                  horizon_steps=horizon_steps, stage="runtime")
        if terminal_reason in {TERMINATION_PHYSICS_FALL, TERMINATION_TASK_FAILURE} \
                and evaluation.success:
            error = TaskContractError(
                f"{terminal_reason} was reported but finalize() claimed success")
            return _error_outcome(self.spec, error, steps=steps,
                                  horizon_steps=horizon_steps, stage="runtime")
        return TaskOutcome(
            task_id=self.spec.task_id,
            terminal_reason=terminal_reason,
            success=bool(evaluation.success),
            metrics=evaluation.metrics,
            steps=steps,
            horizon_steps=horizon_steps,
            reason=final_reason,
        )

    def run(self, robot: Any, controller: Any, observation: dict | None = None, *,
            controller_reset: bool = True) -> TaskRunResult:
        """Convenience single-episode loop built only from the lifecycle methods."""
        check_task_controller_compatibility(self.spec, controller)
        horizon_steps = self.horizon_steps(robot)
        command_records: list[Mapping[str, float]] = []
        try:
            observation = self.setup(robot, controller, observation,
                                     controller_reset=controller_reset)
        except Exception as error:
            return TaskRunResult(
                outcome=_error_outcome(self.spec, error, steps=0,
                                       horizon_steps=horizon_steps, stage="setup"),
                spec=self.spec, commands=tuple(command_records))

        steps = 0
        try:
            for step in range(horizon_steps):
                controller_observation, command = self.enrich_observation(
                    observation, step)
                if command is not None:
                    command_records.append(command.as_dict())
                action = controller.act(controller_observation)
                observation = robot.step(action)
                steps = step + 1
                result = self.after_step(robot, observation, step)
                if result.terminal:
                    terminal_reason = result.terminal_reason
                    reason = result.reason
                    break
            else:
                terminal_reason = TERMINATION_HORIZON
                reason = "requested_horizon"
        except Exception as error:
            return TaskRunResult(
                outcome=_error_outcome(self.spec, error, steps=steps,
                                       horizon_steps=horizon_steps, stage="runtime"),
                spec=self.spec, commands=tuple(command_records))

        outcome = self.finalize_episode(
            robot, observation, terminal_reason=terminal_reason,
            steps=steps, reason=reason)
        return TaskRunResult(outcome=outcome, spec=self.spec,
                             commands=tuple(command_records))


def _refresh_observation(robot: Any, previous: Mapping[str, Any]) -> dict:
    observe = getattr(robot, "observe", None)
    if callable(observe):
        refreshed = observe()
        if not isinstance(refreshed, Mapping):
            raise TaskContractError("robot.observe must return an observation mapping")
        return dict(refreshed)
    return dict(previous)


def _horizon_steps(duration_s: float, dt: float) -> int:
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("robot.dt must be finite and positive")
    ratio = duration_s / dt
    steps = int(round(ratio))
    if steps < 1 or not math.isclose(ratio, steps, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError("duration_s must be a positive integer multiple of robot.dt")
    return steps


def _error_outcome(spec: TaskSpec, error: Exception, *, steps: int,
                   horizon_steps: int, stage: str) -> TaskOutcome:
    return TaskOutcome(
        task_id=spec.task_id,
        terminal_reason=TERMINATION_ERROR,
        success=False,
        metrics={},
        steps=steps,
        horizon_steps=horizon_steps,
        reason="setup_error" if stage == "setup" else "runtime_error",
        error=f"{type(error).__name__}: {error}",
        error_stage=stage,
    )


def run_task(task_id: str, robot: Any, controller: Any, *, config: TaskRunConfig,
             observation: dict | None = None, controller_reset: bool = True,
             **parameters: Any) -> TaskRunResult:
    """Convenience integration entry point for one registered task episode."""
    runtime = TaskRuntime.from_registry(task_id, config=config, **parameters)
    return runtime.run(robot, controller, observation, controller_reset=controller_reset)


register_task(TaskSpec(
    task_id="stand",
    factory=_stand_factory,
    description="Legacy nominal hold; success is upright and below the tilt limit.",
    declared_parameters=("max_tilt_rad", "min_forward_height_ratio"),
))
register_task(TaskSpec(
    task_id="walk",
    factory=_walk_factory,
    description="Legacy forward locomotion; success needs height-scaled forward distance.",
    declared_parameters=("max_tilt_rad", "min_forward_height_ratio"),
))
