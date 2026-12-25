"""Versioned task protocol for cross-body locomotion evaluation.

The registry separates a task specification from its runtime implementation and
from an executed result. Runtime status never implies that a successful cohort
exists.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

__all__ = ["TaskSpec", "TASKS_V1", "get_task", "list_tasks", "validate_task_config", "task_manifest"]


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    family: str
    difficulty: str
    title: str
    description: str
    runtime_key: str | None
    status: str
    default_horizon_s: float
    command_fields: tuple[str, ...]
    required_capabilities: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


_TASKS = (
    TaskSpec("flat", "locomotion", "L0", "Flat walking", "Forward locomotion on a level surface.", "flat", "benchmark_runtime", 12.0, ("forward_speed",), ("floating_base", "position_or_torque")),
    TaskSpec("ramp", "terrain", "L1", "Ramp traversal", "Traverse an 8 degree ramp while preserving the common command.", "ramp", "benchmark_runtime", 12.0, ("forward_speed",), ("floating_base", "terrain_contact")),
    TaskSpec("steps", "terrain", "L2", "Step traversal", "Cross a four-step height profile with fixed task geometry.", "steps", "benchmark_runtime", 12.0, ("forward_speed",), ("floating_base", "terrain_contact")),
    TaskSpec("rough", "terrain", "L2", "Rough tiles", "Traverse seeded height variation without a terrain height map.", "rough", "benchmark_runtime", 12.0, ("forward_speed",), ("floating_base", "terrain_contact")),
    TaskSpec("obstacles", "terrain", "L2", "Lateral bars", "Cross repeated low obstacles with the declared body profile.", "obstacles", "benchmark_runtime", 12.0, ("forward_speed",), ("floating_base", "terrain_contact")),
    TaskSpec("slippery", "robustness", "L3", "Low friction", "Track the command on a surface with the frozen low-friction coefficient.", "slippery", "benchmark_runtime", 12.0, ("forward_speed",), ("floating_base", "terrain_contact", "friction")),
    TaskSpec("push", "recovery", "L3", "Lateral push", "Recover after a seeded lateral velocity impulse.", "push", "benchmark_runtime", 12.0, ("forward_speed",), ("floating_base", "terrain_contact", "external_disturbance")),
    TaskSpec("hard_course_ladder", "terrain", "L0-L9", "Hard-course ladder", "Traverse the ten-level native-contact course with a frozen body, scene and terminal-reason contract.", "hard_course_v3", "protocol_only", 30.0, ("forward_speed",), ("floating_base", "terrain_contact")),
    TaskSpec("stand", "locomotion", "L0", "Standing", "Maintain an upright pose without counting the result as locomotion.", None, "protocol_only", 12.0, (), ("floating_base", "upright_metric")),
    TaskSpec("velocity_track", "locomotion", "L1", "Velocity tracking", "Track a piecewise constant forward and lateral command.", None, "protocol_only", 20.0, ("forward_speed", "lateral_speed"), ("floating_base", "commanded_velocity")),
    TaskSpec("turn_track", "locomotion", "L1", "Yaw tracking", "Track a bounded yaw-rate command while maintaining support.", None, "protocol_only", 20.0, ("forward_speed", "yaw_rate"), ("floating_base", "commanded_yaw")),
    TaskSpec("push_recovery", "recovery", "L3", "Repeated perturbations", "Recover from a sequence of impulses with fixed timing and magnitude.", None, "protocol_only", 20.0, ("forward_speed",), ("floating_base", "external_disturbance", "recovery_metric")),
    TaskSpec("carry_load", "task_coupled", "L3", "Load carriage", "Maintain locomotion while carrying a declared mass offset.", None, "protocol_only", 20.0, ("forward_speed", "load_mass"), ("floating_base", "payload", "terrain_contact")),
    TaskSpec("foothold", "contact", "L4", "Restricted footholds", "Traverse a surface with explicitly constrained support regions.", None, "protocol_only", 20.0, ("forward_speed",), ("floating_base", "terrain_contact", "foothold_constraint")),
)

TASKS_V1: tuple[TaskSpec, ...] = _TASKS
_INDEX = {task.task_id: task for task in TASKS_V1}


def get_task(task_id: str) -> TaskSpec:
    try:
        return _INDEX[task_id]
    except KeyError as exc:
        known = ", ".join(sorted(_INDEX))
        raise KeyError(f"Unknown task {task_id!r}; choose one of {known}") from exc


def list_tasks(*, status: str | None = None) -> list[TaskSpec]:
    tasks = TASKS_V1 if status is None else tuple(t for t in TASKS_V1 if t.status == status)
    return list(tasks)


def validate_task_config(config: Mapping[str, Any]) -> TaskSpec:
    if not isinstance(config, Mapping):
        raise TypeError("task config must be a mapping")
    task_id = config.get("task_id")
    if not isinstance(task_id, str):
        raise ValueError("task_id must be a string")
    task = get_task(task_id)
    horizon = config.get("horizon_s", task.default_horizon_s)
    if not isinstance(horizon, (int, float)) or horizon <= 0:
        raise ValueError("horizon_s must be a positive number")
    command = config.get("command", {})
    if not isinstance(command, Mapping):
        raise ValueError("command must be a mapping")
    missing = [field for field in task.command_fields if field not in command]
    if missing:
        raise ValueError(f"{task_id} is missing command fields: {missing}")
    difficulty = config.get("difficulty", task.difficulty)
    if difficulty != task.difficulty:
        raise ValueError(f"{task_id} is frozen at difficulty {task.difficulty}")
    return task


def task_manifest() -> dict[str, Any]:
    return {
        "schema": 1,
        "purpose": "task protocol registry; not an execution result",
        "tasks": [task.as_dict() for task in TASKS_V1],
        "runtime_statuses": {
            "benchmark_runtime": "runtime key exists in the current terrain matrix",
            "protocol_only": "specification exists; no current production result is implied",
        },
    }
