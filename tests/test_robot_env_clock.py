"""Clock-contract tests: control interval is fixed at construction and physics/observation/
planning clocks advance together.

These tests need a real robot model; they are skipped on machines without the platform
assets (supplied by the user).
"""
from __future__ import annotations

import numpy as np
import pytest

from openmotion.runtime import JointCommand, RobotSession, resolve_model


def _session(dt: float = 0.02) -> RobotSession:
    try:
        path = resolve_model('unitree_h1')
    except Exception as exc:  # no local assets on the Windows analysis host
        pytest.skip(f'robot assets unavailable: {type(exc).__name__}: {exc}')
    return RobotSession(path, name='unitree_h1', dt=dt, settle_time=0.0)


def test_control_interval_is_immutable_after_construction():
    session = _session()
    with pytest.raises(AttributeError):
        session.dt = 0.04
    with pytest.raises(AttributeError):
        session.env.dt = 0.04


def test_physics_observation_and_planning_clocks_agree():
    session = _session(dt=0.02)
    session.reset(seed=7)
    home = session.home + 0.0
    for _ in range(50):
        session.step(JointCommand(offsets=np.zeros_like(home), joint_names=session.joint_names))
        session.assert_clock()
    clock = session.clock_state()
    assert clock['steps'] == 50
    assert clock['control_dt_s'] == pytest.approx(0.02)
    assert clock['physics_time_s'] == pytest.approx(1.0, abs=1e-6)
    assert clock['observation_time_s'] == pytest.approx(1.0, abs=1e-9)
    assert clock['expected_time_s'] == pytest.approx(1.0, abs=1e-9)
    assert clock['n_sub'] * clock['physics_dt_s'] == pytest.approx(clock['control_dt_s'], abs=1e-12)


def test_decimation_for_a_different_control_interval():
    session = _session(dt=0.04)
    session.reset(seed=11)
    for _ in range(10):
        session.step(JointCommand(offsets=np.zeros_like(session.home), joint_names=session.joint_names))
        session.assert_clock()
    clock = session.clock_state()
    assert clock['n_sub'] >= 2
    assert clock['physics_time_s'] == pytest.approx(0.4, abs=1e-6)
    assert clock['n_sub'] * clock['physics_dt_s'] == pytest.approx(0.04, abs=1e-12)


def test_clock_rejects_runtime_mutation_attempt_via_terrain_style_access():
    session = _session()
    # This is the exact pattern that produced the historical 20x timing error.
    with pytest.raises(AttributeError):
        session.env.dt = 0.02
