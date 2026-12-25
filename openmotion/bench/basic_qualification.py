"""Predeclared, body-scaled basic walking qualification protocol (v2).

This is separate from the six task-success thresholds. It answers only whether a controller
can produce a real, upright, commanded forward walk with alternating support over a fixed
development horizon. All thresholds are frozen before candidate evaluation.
"""
from __future__ import annotations

PROTOCOL = {
    'schema': 'openmotion.basic_walking_qualification.v2',
    'version': 'basic-walk-v2',
    'horizon_s': 20.0,
    'development_initial_states': 3,
    'min_forward_body_heights': 2.0,
    'max_tilt_rad': 0.8,
    'min_alternating_support_transfers': 4,
    'contact_debounce_samples': 2,
    'command_consumption_required': True,
    'tracking_ratio_reported_not_used_for_basic_gate': True,
    'height_definition': 'standing root/hip height measured from the native model nominal state',
}

def evaluate_basic_walk(*, forward_m: float, height_m: float, max_tilt_rad: float,
                        alternating_support_transfers: int, command_consumed: bool,
                        requested_speed_mps: float | None = None,
                        actual_speed_mps: float | None = None) -> dict:
    if not (height_m and height_m > 0):
        raise ValueError('positive standing height is required')
    forward_H = forward_m / height_m
    tracking_ratio = None
    if requested_speed_mps and requested_speed_mps > 0 and actual_speed_mps is not None:
        tracking_ratio = actual_speed_mps / requested_speed_mps
    checks = {
        'forward_progress': forward_H >= PROTOCOL['min_forward_body_heights'],
        'upright_tilt': max_tilt_rad <= PROTOCOL['max_tilt_rad'],
        'alternating_support': alternating_support_transfers >= PROTOCOL['min_alternating_support_transfers'],
        'command_consumed': bool(command_consumed),
    }
    return {'protocol': PROTOCOL['version'], 'forward_H': forward_H,
            'tracking_ratio': tracking_ratio, 'checks': checks,
            'qualified_basic_walking': all(checks.values())}
