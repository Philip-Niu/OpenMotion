"""Trusted external task plugin: body-height-normalized corridor traversal.

This task consumes a controller that declares the task_command capability. It
demonstrates per-step state, early termination, and final tracking metrics
rather than only a static label table.

The task factory is ordinary Python in this process; registration is not an OS
sandbox. Import it through openmotion.plugins.load_plugin; the loader snapshots
both controller and task registries and reports registered task provenance.
"""
from __future__ import annotations

import math
import numbers
from dataclasses import asdict, is_dataclass

import numpy as np

from openmotion.tasks import (
    CommandField,
    StepMonitor,
    TaskEvaluation,
    TaskSpec,
    register_task,
)


class CorridorTraversal:
    def __init__(self, *, target_height_ratio: float = 2.0,
                 corridor_half_width_ratio: float = 0.1,
                 success_radius_ratio: float = 0.1,
                 max_tilt_rad: float = 0.6):
        self.target_height_ratio = _positive(target_height_ratio, "target_height_ratio")
        self.corridor_half_width_ratio = _positive(
            corridor_half_width_ratio, "corridor_half_width_ratio")
        self.success_radius_ratio = _positive(
            success_radius_ratio, "success_radius_ratio")
        self.max_tilt_rad = _positive(max_tilt_rad, "max_tilt_rad")
        if self.success_radius_ratio >= self.target_height_ratio:
            raise ValueError(
                "success_radius_ratio must be less than target_height_ratio; "
                "otherwise the target can be satisfied without moving")
        self._initial_xy = np.zeros(2)
        self._heading = np.array([1.0, 0.0])
        self._lateral_axis = np.array([0.0, 1.0])
        self._stand_height = 1.0
        self._target_forward_m = 0.0
        self._corridor_half_width_m = 0.0
        self._success_radius_m = 0.0
        self._lateral_errors: list[float] = []
        self._final_forward_m = 0.0
        self._final_lateral_m = 0.0
        self._violations = 0

    def reset(self, robot, observation) -> None:
        self._initial_xy = np.asarray(observation["base_pos"][:2], dtype=float).copy()
        self._stand_height = _positive(observation["stand_height"], "stand_height")
        self._set_heading(robot)
        self._target_forward_m = self.target_height_ratio * self._stand_height
        self._corridor_half_width_m = (
            self.corridor_half_width_ratio * self._stand_height)
        self._success_radius_m = self.success_radius_ratio * self._stand_height
        self._lateral_errors.clear()
        self._violations = 0
        self._final_forward_m = 0.0
        self._final_lateral_m = 0.0

    def start(self, robot, observation):
        self._set_heading(robot)

    def commands(self, observation, step):
        return {"forward_target_m": self._target_forward_m}

    def monitor(self, observation, step):
        forward, lateral = self._relative(observation)
        self._final_forward_m = forward
        self._final_lateral_m = lateral
        self._lateral_errors.append(lateral)
        if bool(observation.get("fell", False)):
            return None
        if _observed_tilt(observation) >= self.max_tilt_rad:
            return StepMonitor(True, False, "tilt_exceeded")
        if abs(lateral) > self._corridor_half_width_m:
            self._violations += 1
            return StepMonitor(True, False, "corridor_violation")
        if forward < -0.5 * self._stand_height:
            return StepMonitor(True, False, "backward_exit")
        if forward >= self._target_forward_m - self._success_radius_m:
            return StepMonitor(True, True, "target_reached")
        return None

    def finalize(self, robot, observation, *, terminal_reason: str,
                 steps: int, horizon_steps: int) -> TaskEvaluation:
        forward, lateral = self._relative(observation)
        self._final_forward_m = forward
        self._final_lateral_m = lateral
        if steps and (not self._lateral_errors or self._lateral_errors[-1] != lateral):
            self._lateral_errors.append(lateral)
        rmse = (math.sqrt(sum(value * value for value in self._lateral_errors)
                          / len(self._lateral_errors))
                if self._lateral_errors else 0.0)
        reached = forward >= self._target_forward_m - self._success_radius_m
        native = _native_metrics(robot)
        fell = bool(native.get("fell", False))
        observed_tilt = _tilt_from_metrics(native, observation)
        tilt_exceeded = observed_tilt >= self.max_tilt_rad
        success = (terminal_reason in {"task_success", "horizon"}
                   and reached and not fell and not tilt_exceeded
                   and self._violations == 0)
        metrics = {
            "final_forward_m": forward,
            "final_lateral_m": lateral,
            "target_forward_m": self._target_forward_m,
            "target_height_ratio": self.target_height_ratio,
            "body_height_m": self._stand_height,
            "forward_error_m": self._target_forward_m - forward,
            "max_lateral_error_m": max((abs(value) for value in self._lateral_errors),
                                       default=0.0),
            "lateral_rmse_m": rmse,
            "corridor_half_width_m": self._corridor_half_width_m,
            "corridor_violations": self._violations,
            "steps": steps,
            "horizon_steps": horizon_steps,
            "terminal_reason": terminal_reason,
            "target_reached": bool(reached),
            "fell": fell,
            "max_tilt_rad": self.max_tilt_rad,
            "observed_max_tilt_rad": observed_tilt,
            "tilt_exceeded": tilt_exceeded,
        }
        if success:
            reason = "corridor_complete"
        elif terminal_reason in {"physics_fall", "error"}:
            reason = ""
        elif tilt_exceeded:
            reason = "tilt_exceeded"
        elif terminal_reason == "horizon":
            reason = "corridor_not_complete"
        else:
            reason = ""
        return TaskEvaluation(success=bool(success), metrics=metrics, reason=reason)

    def _set_heading(self, robot):
        xmat = np.asarray(robot.env.data.xmat[robot.env.profile.trunk_body]).reshape(3, 3)
        heading = xmat[:2, 0].astype(float)
        self._heading = heading / max(float(np.linalg.norm(heading)), 1e-12)
        self._lateral_axis = np.array([-self._heading[1], self._heading[0]])

    def _relative(self, observation):
        delta = np.asarray(observation["base_pos"][:2], dtype=float) - self._initial_xy
        return float(delta @ self._heading), float(delta @ self._lateral_axis)


def _native_metrics(robot):
    metrics = getattr(getattr(robot, "env", None), "metrics", None)
    if callable(metrics):
        metrics = metrics()
    data = asdict(metrics) if is_dataclass(metrics) else metrics
    return data if isinstance(data, dict) else {}


def _tilt_from_metrics(metrics, observation):
    value = metrics.get("max_tilt")
    if value is not None:
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("native metric max_tilt must be finite")
        return abs(number)
    return _observed_tilt(observation)


def _observed_tilt(observation):
    quat = observation.get("base_quat")
    if quat is not None:
        w, x, y, z = (float(item) for item in np.asarray(quat, dtype=float)[:4])
        norm = math.sqrt(w * w + x * x + y * y + z * z)
        if not math.isfinite(norm) or norm <= 0.0:
            raise ValueError("base_quat must be finite with non-zero norm")
        # Angle between the body z axis and world z.
        cosine = (w * w - x * x - y * y + z * z) / (norm * norm)
        return math.acos(max(-1.0, min(1.0, cosine)))
    raise ValueError("observation must expose native base_quat or max_tilt")


def _positive(value, name):
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a finite real number")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return number


def corridor_factory(**parameters):
    return CorridorTraversal(**parameters)


register_task(TaskSpec(
    task_id="corridor_traversal",
    factory=corridor_factory,
    description="Traverse a height-scaled forward corridor without lateral violation.",
    command_fields=(CommandField(
        "forward_target_m", "m",
        "Absolute forward target from the reset pose along the reset heading."),),
    required_capabilities=("task_command",),
    declared_parameters=("target_height_ratio", "corridor_half_width_ratio",
                         "success_radius_ratio", "max_tilt_rad"),
))
