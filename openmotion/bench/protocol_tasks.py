"""Pure metrics for protocol-only tasks.

This module evaluates recorded traces only.  It does not run a controller and
does not turn a protocol specification into an execution result.
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from openmotion.bench.task_registry import validate_task_config


def _schedule(config: Mapping[str, Any]) -> list[dict[str, float]]:
    raw = config.get("command_schedule")
    if not isinstance(raw, (list, tuple)) or not raw:
        raise ValueError("command_schedule must be a non-empty list")
    result: list[dict[str, float]] = []
    for index, segment in enumerate(raw):
        if not isinstance(segment, Mapping):
            raise ValueError(f"command_schedule[{index}] must be a mapping")
        values = {key: segment.get(key) for key in ("start_s", "end_s", "forward_speed", "lateral_speed")}
        if any(not isinstance(value, (int, float)) or not np.isfinite(value) for value in values.values()):
            raise ValueError(f"command_schedule[{index}] contains a non-finite value")
        item = {key: float(value) for key, value in values.items()}
        if item["end_s"] <= item["start_s"]:
            raise ValueError(f"command_schedule[{index}] must have end_s > start_s")
        result.append(item)
    result.sort(key=lambda item: item["start_s"])
    return result


def validate_velocity_track_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a frozen velocity-tracking protocol configuration."""
    if not isinstance(config, Mapping):
        raise TypeError("velocity-track config must be a mapping")
    task = validate_task_config({
        "task_id": "velocity_track",
        "difficulty": config.get("difficulty", "L1"),
        "horizon_s": config.get("horizon_s", 20.0),
        "command": {"forward_speed": 0.0, "lateral_speed": 0.0},
    })
    horizon = float(config.get("horizon_s", task.default_horizon_s))
    schedule = _schedule(config)
    if abs(schedule[0]["start_s"]) > 1e-9:
        raise ValueError("command_schedule must start at 0 s")
    if abs(schedule[-1]["end_s"] - horizon) > 1e-9:
        raise ValueError("command_schedule must end at horizon_s")
    for previous, current in zip(schedule, schedule[1:]):
        if abs(previous["end_s"] - current["start_s"]) > 1e-9:
            raise ValueError("command_schedule must be contiguous")
    thresholds = {
        "forward_rmse_max": config.get("forward_rmse_max", 0.25),
        "lateral_rmse_max": config.get("lateral_rmse_max", 0.25),
        "max_abs_tilt_rad": config.get("max_abs_tilt_rad", 0.8),
        # A controller that remains stationary can satisfy an absolute RMSE
        # bound when the requested speed is small.  Require improvement over
        # the zero-response baseline so the task measures command following.
        "min_forward_relative_improvement": config.get("min_forward_relative_improvement", 0.1),
        "min_lateral_relative_improvement": config.get("min_lateral_relative_improvement", 0.1),
    }
    for name, value in thresholds.items():
        if not isinstance(value, (int, float)) or not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be a finite non-negative number")
    return {
        "task_id": task.task_id,
        "difficulty": task.difficulty,
        "horizon_s": horizon,
        "command_schedule": schedule,
        **{name: float(value) for name, value in thresholds.items()},
    }


def _command_at(times: np.ndarray, schedule: list[dict[str, float]]) -> np.ndarray:
    command = np.full((len(times), 2), np.nan, dtype=float)
    for index, time_s in enumerate(times):
        for segment in schedule:
            if segment["start_s"] - 1e-9 <= time_s <= segment["end_s"] + 1e-9:
                command[index] = (segment["forward_speed"], segment["lateral_speed"])
                break
    if not np.isfinite(command).all():
        raise ValueError("trace contains samples outside command_schedule")
    return command


def evaluate_velocity_track(trace: Mapping[str, Any], config: Mapping[str, Any]) -> dict[str, Any]:
    """Compute velocity-tracking metrics from one recorded trace.

    ``velocity_world[:, :2]`` is interpreted as forward and lateral velocity in
    the frozen world frame.  A trace that ends early remains a completed
    failure candidate and is never silently padded to the requested horizon.
    """
    frozen = validate_velocity_track_config(config)
    try:
        times = np.asarray(trace["time_s"], dtype=float)
        velocity = np.asarray(trace["velocity_world"], dtype=float)
    except KeyError as exc:
        raise ValueError(f"trace is missing {exc.args[0]}") from exc
    if times.ndim != 1 or len(times) < 2 or not np.isfinite(times).all():
        raise ValueError("time_s must contain at least two finite samples")
    if velocity.ndim != 2 or velocity.shape[0] != len(times) or velocity.shape[1] < 2:
        raise ValueError("velocity_world must be an N x 2-or-more array")
    if not np.isfinite(velocity[:, :2]).all() or np.any(np.diff(times) <= 0):
        raise ValueError("trace times must increase and velocities must be finite")
    command = _command_at(times, frozen["command_schedule"])
    error = velocity[:, :2] - command
    duration = float(times[-1] - times[0])
    survival_s = duration
    forward_rmse = float(np.sqrt(np.mean(error[:, 0] ** 2)))
    lateral_rmse = float(np.sqrt(np.mean(error[:, 1] ** 2)))
    zero_baseline_rmse = np.sqrt(np.mean(command ** 2, axis=0))
    relative_improvement = np.ones(2, dtype=float)
    np.divide(
        np.array([forward_rmse, lateral_rmse]),
        zero_baseline_rmse,
        out=relative_improvement,
        where=zero_baseline_rmse > 1e-9,
    )
    relative_improvement = 1.0 - relative_improvement
    forward_improvement = float(relative_improvement[0])
    lateral_improvement = float(relative_improvement[1])
    tilt = trace.get("tilt")
    max_tilt = None
    if tilt is not None:
        tilt_array = np.asarray(tilt, dtype=float)
        if tilt_array.shape != times.shape or not np.isfinite(tilt_array).all():
            raise ValueError("tilt must match time_s and contain finite values")
        max_tilt = float(np.max(np.abs(tilt_array)))
    complete = survival_s >= frozen["horizon_s"] - 1e-6
    success = (
        complete
        and forward_rmse <= frozen["forward_rmse_max"]
        and lateral_rmse <= frozen["lateral_rmse_max"]
        and forward_improvement >= frozen["min_forward_relative_improvement"]
        and lateral_improvement >= frozen["min_lateral_relative_improvement"]
    )
    if max_tilt is not None:
        success = success and max_tilt <= frozen["max_abs_tilt_rad"]
    if not complete:
        failure_reason = "incomplete_horizon"
    elif forward_improvement < frozen["min_forward_relative_improvement"]:
        failure_reason = "insufficient_forward_response"
    elif lateral_improvement < frozen["min_lateral_relative_improvement"]:
        failure_reason = "insufficient_lateral_response"
    elif forward_rmse > frozen["forward_rmse_max"]:
        failure_reason = "forward_tracking_error"
    elif lateral_rmse > frozen["lateral_rmse_max"]:
        failure_reason = "lateral_tracking_error"
    elif max_tilt is not None and max_tilt > frozen["max_abs_tilt_rad"]:
        failure_reason = "tilt_limit"
    else:
        failure_reason = None
    return {
        "task_id": "velocity_track",
        "horizon_s": frozen["horizon_s"],
        "trace_duration_s": duration,
        "survival_s": survival_s,
        "forward_rmse_mps": forward_rmse,
        "lateral_rmse_mps": lateral_rmse,
        "zero_baseline_forward_rmse_mps": float(zero_baseline_rmse[0]),
        "zero_baseline_lateral_rmse_mps": float(zero_baseline_rmse[1]),
        "forward_relative_improvement": forward_improvement,
        "lateral_relative_improvement": lateral_improvement,
        "max_abs_tilt_rad": max_tilt,
        "completed": bool(complete),
        "success": bool(success),
        "failure_reason": failure_reason,
    }


def _turn_schedule(config: Mapping[str, Any]) -> list[dict[str, float]]:
    raw = config.get("command_schedule")
    if not isinstance(raw, (list, tuple)) or not raw:
        raise ValueError("command_schedule must be a non-empty list")
    schedule: list[dict[str, float]] = []
    for index, segment in enumerate(raw):
        if not isinstance(segment, Mapping):
            raise ValueError(f"command_schedule[{index}] must be a mapping")
        values = {key: segment.get(key) for key in ("start_s", "end_s", "yaw_rate")}
        if any(not isinstance(value, (int, float)) or not np.isfinite(value) for value in values.values()):
            raise ValueError(f"command_schedule[{index}] contains a non-finite value")
        item = {key: float(value) for key, value in values.items()}
        if item["end_s"] <= item["start_s"]:
            raise ValueError(f"command_schedule[{index}] must have end_s > start_s")
        schedule.append(item)
    schedule.sort(key=lambda item: item["start_s"])
    return schedule


def validate_turn_track_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a frozen yaw-rate tracking protocol configuration."""
    if not isinstance(config, Mapping):
        raise TypeError("turn-track config must be a mapping")
    task = validate_task_config({
        "task_id": "turn_track",
        "difficulty": config.get("difficulty", "L1"),
        "horizon_s": config.get("horizon_s", 20.0),
        "command": {"forward_speed": 0.0, "yaw_rate": 0.0},
    })
    horizon = float(config.get("horizon_s", task.default_horizon_s))
    schedule = _turn_schedule(config)
    if abs(schedule[0]["start_s"]) > 1e-9:
        raise ValueError("command_schedule must start at 0 s")
    if abs(schedule[-1]["end_s"] - horizon) > 1e-9:
        raise ValueError("command_schedule must end at horizon_s")
    for previous, current in zip(schedule, schedule[1:]):
        if abs(previous["end_s"] - current["start_s"]) > 1e-9:
            raise ValueError("command_schedule must be contiguous")
    thresholds = {
        "yaw_rate_rmse_max": config.get("yaw_rate_rmse_max", 0.35),
        "max_abs_tilt_rad": config.get("max_abs_tilt_rad", 0.8),
        "min_yaw_relative_improvement": config.get("min_yaw_relative_improvement", 0.1),
    }
    for name, value in thresholds.items():
        if not isinstance(value, (int, float)) or not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be a finite non-negative number")
    return {
        "task_id": task.task_id,
        "difficulty": task.difficulty,
        "horizon_s": horizon,
        "command_schedule": schedule,
        **{name: float(value) for name, value in thresholds.items()},
    }


def evaluate_turn_track(trace: Mapping[str, Any], config: Mapping[str, Any]) -> dict[str, Any]:
    """Compute yaw-rate tracking metrics from one recorded trace.

    The trace uses ``yaw_rate`` in rad/s.  A relative-improvement gate keeps a
    stationary controller from passing a low-amplitude turn schedule.
    """
    frozen = validate_turn_track_config(config)
    try:
        times = np.asarray(trace["time_s"], dtype=float)
        yaw_rate = np.asarray(trace["yaw_rate"], dtype=float)
    except KeyError as exc:
        raise ValueError(f"trace is missing {exc.args[0]}") from exc
    if times.ndim != 1 or len(times) < 2 or not np.isfinite(times).all():
        raise ValueError("time_s must contain at least two finite samples")
    if yaw_rate.ndim != 1 or yaw_rate.shape[0] != len(times) or not np.isfinite(yaw_rate).all():
        raise ValueError("yaw_rate must be a finite one-dimensional array matching time_s")
    if np.any(np.diff(times) <= 0):
        raise ValueError("trace times must increase")
    command = np.full(len(times), np.nan, dtype=float)
    for index, time_s in enumerate(times):
        for segment in frozen["command_schedule"]:
            if segment["start_s"] - 1e-9 <= time_s <= segment["end_s"] + 1e-9:
                command[index] = segment["yaw_rate"]
                break
    if not np.isfinite(command).all():
        raise ValueError("trace contains samples outside command_schedule")
    error = yaw_rate - command
    duration = float(times[-1] - times[0])
    rmse = float(np.sqrt(np.mean(error ** 2)))
    zero_baseline = float(np.sqrt(np.mean(command ** 2)))
    improvement = float(1.0 - rmse / zero_baseline) if zero_baseline > 1e-9 else 1.0
    max_tilt = None
    if trace.get("tilt") is not None:
        tilt = np.asarray(trace["tilt"], dtype=float)
        if tilt.shape != times.shape or not np.isfinite(tilt).all():
            raise ValueError("tilt must match time_s and contain finite values")
        max_tilt = float(np.max(np.abs(tilt)))
    complete = duration >= frozen["horizon_s"] - 1e-6
    success = complete and rmse <= frozen["yaw_rate_rmse_max"] and improvement >= frozen["min_yaw_relative_improvement"]
    if max_tilt is not None:
        success = success and max_tilt <= frozen["max_abs_tilt_rad"]
    if not complete:
        failure_reason = "incomplete_horizon"
    elif improvement < frozen["min_yaw_relative_improvement"]:
        failure_reason = "insufficient_yaw_response"
    elif rmse > frozen["yaw_rate_rmse_max"]:
        failure_reason = "yaw_tracking_error"
    elif max_tilt is not None and max_tilt > frozen["max_abs_tilt_rad"]:
        failure_reason = "tilt_limit"
    else:
        failure_reason = None
    return {
        "task_id": "turn_track",
        "horizon_s": frozen["horizon_s"],
        "trace_duration_s": duration,
        "survival_s": duration,
        "yaw_rate_rmse_rad_s": rmse,
        "zero_baseline_yaw_rate_rmse_rad_s": zero_baseline,
        "yaw_relative_improvement": improvement,
        "max_abs_tilt_rad": max_tilt,
        "completed": bool(complete),
        "success": bool(success),
        "failure_reason": failure_reason,
    }
