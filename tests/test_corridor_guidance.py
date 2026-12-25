"""Unit tests for openmotion.control.corridor_guidance."""
from __future__ import annotations

import math
import pytest

from openmotion.control.corridor_guidance import (
    CorridorGuidanceConfig,
    CorridorGuidanceWrapper,
    compute_corridor_yaw_rate,
    wrap_angle_rad,
    yaw_from_quat_wxyz,
)


class _DummyController:
    action_mode = "position-offset"
    control_dt = 0.02

    def __init__(self) -> None:
        self.reset_called = False
        self.last_obs = None

    def reset(self, robot) -> None:
        self.reset_called = True

    def act(self, observation):
        self.last_obs = dict(observation)
        return {"cmd_seen": list(observation.get("command", []))}


class _DummyRobot:
    def root_position(self):
        return (1.0, 0.25, 0.79)

    def root_orientation(self):
        return (1.0, 0.0, 0.0, 0.0)


def test_wrap_angle_and_quat_yaw():
    assert math.isclose(wrap_angle_rad(math.pi * 2.0 + 0.1), 0.1, abs_tol=1e-9)
    assert math.isclose(wrap_angle_rad(-math.pi * 2.0 - 0.2), -0.2, abs_tol=1e-9)
    half = 0.35 / 2.0
    quat = (math.cos(half), 0.0, 0.0, math.sin(half))
    assert math.isclose(yaw_from_quat_wxyz(quat), 0.35, abs_tol=1e-9)


def test_compute_corridor_yaw_rate_formula_and_clamp():
    cfg = CorridorGuidanceConfig(k_yaw=1.4, k_lat=0.65, max_yaw_rate=0.6)
    # Exact analytical check: -1.4 * 0.1 - 0.65 * (0.2 / 0.5) = -0.14 - 0.26 = -0.40
    val = compute_corridor_yaw_rate(yaw_rad=0.1, lateral_y_m=0.2, nominal_height_m=0.5, config=cfg)
    assert math.isclose(val, -0.40, abs_tol=1e-9)
    # Saturation clamp check
    clamped = compute_corridor_yaw_rate(yaw_rad=1.0, lateral_y_m=1.0, nominal_height_m=0.5, config=cfg)
    assert math.isclose(clamped, -0.6, abs_tol=1e-9)
    # Disabled passthrough
    off = compute_corridor_yaw_rate(
        yaw_rad=0.5, lateral_y_m=0.5, nominal_height_m=0.5, config=CorridorGuidanceConfig(enabled=False)
    )
    assert off == 0.0


def test_wrapper_preserves_contract_and_injects_yaw_rate():
    inner = _DummyController()
    wrapper = CorridorGuidanceWrapper(inner, nominal_height_m=0.5)
    assert wrapper.action_mode == "position-offset"
    assert wrapper.control_dt == 0.02

    wrapper.reset(_DummyRobot())
    assert inner.reset_called

    # y = 0.75 -> delta y = 0.50 m -> lat_err_h = 1.0 -> -0.65 clamped to -0.60
    obs = {"base_pos": [2.0, 0.75, 0.79], "base_quat": [1.0, 0.0, 0.0, 0.0], "command": [0.3, 0.0, 0.0]}
    out = wrapper.act(obs)
    assert math.isclose(wrapper.last_yaw_rate_cmd, -0.6, abs_tol=1e-9)
    assert math.isclose(out["cmd_seen"][2], -0.6, abs_tol=1e-9)
    # Original input observation must not be mutated
    assert obs["command"][2] == 0.0


def test_invalid_config_rejected():
    with pytest.raises(ValueError):
        CorridorGuidanceConfig(k_yaw=-0.1)
    with pytest.raises(ValueError):
        compute_corridor_yaw_rate(yaw_rad=0.0, lateral_y_m=0.0, nominal_height_m=0.0)
