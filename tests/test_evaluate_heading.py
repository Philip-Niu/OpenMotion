"""Quaternion/heading semantics for the N1 evaluator (wxyz, MuJoCo order)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))

from evaluate_n1_checkpoint import gravity_tilt_wxyz, normalize_wxyz, yaw_wxyz  # noqa: E402


def test_identity_is_zero_tilt_and_yaw():
    q = np.array([1.0, 0.0, 0.0, 0.0])
    assert yaw_wxyz(q) == 0.0
    assert gravity_tilt_wxyz(q) == 0.0


def test_pure_yaw_preserves_zero_gravity_tilt():
    q = np.array([math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)])
    assert abs(yaw_wxyz(q) - math.pi / 2) < 1e-12
    assert abs(gravity_tilt_wxyz(q)) < 1e-12


def test_roll_and_pitch_give_expected_gravity_tilt():
    roll = np.array([math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0])
    pitch = np.array([math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0])
    assert abs(gravity_tilt_wxyz(roll) - math.pi / 2) < 1e-12
    assert abs(gravity_tilt_wxyz(pitch) - math.pi / 2) < 1e-12


def test_negative_quaternion_equivalence():
    q = normalize_wxyz([0.7, 0.1, -0.2, 0.3])
    assert abs(yaw_wxyz(q) - yaw_wxyz(-q)) < 1e-12
    assert abs(gravity_tilt_wxyz(q) - gravity_tilt_wxyz(-q)) < 1e-12


def test_nonfinite_and_zero_quaternions_rejected():
    for q in ([float('nan'), 0, 0, 0], [0, 0, 0, 0]):
        try:
            normalize_wxyz(q)
        except ValueError:
            pass
        else:
            raise AssertionError('invalid quaternion accepted')
