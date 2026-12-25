"""Explicit inertial payload perturbation for a compiled MuJoCo robot.

The payload is a solid sphere centered at the trunk's existing inertial COM.
It changes mass and inertia, not contact geometry or sensor/actuator order.
This is an inertial load-carriage condition, not grasping a physical object.
"""
from __future__ import annotations

import math

import numpy as np


def add_centered_payload(model, data, body_id: int, mass_fraction: float,
                         radius_m: float) -> dict:
    """Attach one declared load and recompute MuJoCo's derived constants.

    Call after native-controller configuration, before the trial reset. The
    model object and all indices remain unchanged. The caller saves this
    modified compiled model with its trial, and must not reapply on resume.
    """
    import mujoco

    fraction, radius = float(mass_fraction), float(radius_m)
    if not math.isfinite(fraction) or fraction <= 0:
        raise ValueError('mass_fraction must be positive and finite')
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError('radius_m must be positive and finite')
    if not 0 < int(body_id) < model.nbody:
        raise ValueError('payload requires a non-world body')
    body_id = int(body_id)
    # Restrict reference mass to the articulated tree carrying the load; an
    # unrelated object in the same scene must not increase the requested load.
    root = body_id
    while int(model.body_parentid[root]) != 0:
        root = int(model.body_parentid[root])
    robot_bodies = []
    for candidate in range(1, model.nbody):
        ancestor = candidate
        while ancestor != 0 and ancestor != root:
            ancestor = int(model.body_parentid[ancestor])
        if ancestor == root:
            robot_bodies.append(candidate)
    reference_mass = float(np.sum(model.body_mass[robot_bodies]))
    payload_mass = fraction * reference_mass
    before_mass = float(model.body_mass[body_id])
    before_inertia = model.body_inertia[body_id].copy()
    added_inertia = .4 * payload_mass * radius**2
    model.body_mass[body_id] += payload_mass
    # An isotropic sphere about the existing COM preserves the principal axes.
    model.body_inertia[body_id] += added_inertia
    mujoco.mj_setConst(model, data)
    mujoco.mj_forward(model, data)
    return {
        'type': 'solid_sphere_at_existing_trunk_inertial_com',
        'body_id': body_id, 'body_name': model.body(body_id).name,
        'reference_robot_mass_kg': reference_mass,
        'mass_fraction': fraction, 'payload_mass_kg': payload_mass,
        'radius_m': radius, 'inertial_com_body_m': model.body_ipos[body_id].tolist(),
        'body_mass_before_kg': before_mass,
        'body_mass_after_kg': float(model.body_mass[body_id]),
        'inertia_before_kg_m2': before_inertia.tolist(),
        'inertia_after_kg_m2': model.body_inertia[body_id].tolist(),
        'contact_geometry': 'unchanged; inertial payload has no collision geometry',
    }
