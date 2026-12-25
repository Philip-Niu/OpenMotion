"""Auditable reset randomization primitives for simulation runners.

The reset policy is deliberately small and explicit.  ``deterministic_reset_v1``
keeps the historical runner behavior (the caller does not invoke this module),
while ``stochastic_reset_v1`` applies a seed-driven Gaussian perturbation to
hinge/slide joints after the model keyframe has been restored.  The resulting
state hash is recorded so that a trial can be replayed or audited without
guessing which reset was used.
"""
from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

__all__ = [
    "reset_state_hash",
    "apply_stochastic_reset",
]


def _array_bytes(value: Any) -> bytes:
    """Return a shape-tagged, little-endian float64 representation."""
    array = np.asarray(value, dtype="<f8")
    # Shape and a separator prevent concatenation ambiguities between arrays.
    shape = np.asarray(array.shape, dtype="<i8").tobytes()
    return shape + b"\0" + np.ascontiguousarray(array).tobytes(order="C") + b"\0"


def reset_state_hash(data: Any) -> str:
    """Hash the simulator state that defines a reset.

    ``qpos``/``qvel`` are always included.  MuJoCo's mocap arrays are included
    when present because a moving target or a kinematic object can change the
    effective initial condition.  The function only consumes public numpy-like
    attributes and is therefore straightforward to unit test without a GPU.
    """
    hasher = hashlib.sha256()
    for name in ("qpos", "qvel", "mocap_pos", "mocap_quat"):
        value = getattr(data, name, None)
        if value is None:
            continue
        hasher.update(name.encode("ascii"))
        hasher.update(b"\0")
        hasher.update(_array_bytes(value))
    return hasher.hexdigest()


def apply_stochastic_reset(model: Any, data: Any, *, seed: int,
                           joint_noise_std_rad: float) -> dict[str, Any]:
    """Apply the registered stochastic reset perturbation in-place.

    The current v1 contract randomizes actuated hinge/slide coordinates only;
    floating-base pose, velocities, geometry and external disturbances remain
    fixed.  A non-positive or non-finite noise scale is rejected so a caller
    cannot accidentally label a deterministic replay as stochastic evidence.
    Ball/free joints are rejected rather than perturbed as raw quaternion
    components, which would violate MuJoCo's unit-quaternion invariant.
    """
    try:
        seed = int(seed)
    except (TypeError, ValueError) as exc:
        raise ValueError("stochastic reset seed must be an integer") from exc
    if not np.isfinite(joint_noise_std_rad) or joint_noise_std_rad <= 0:
        raise ValueError("stochastic reset requires joint_noise_std_rad > 0")

    rng = np.random.default_rng(seed)
    randomized: list[str] = []
    # MuJoCo enum values are stable (free=0, ball=1, slide=2, hinge=3), but
    # use the model constants where available to keep this adapter portable.
    free = 0
    ball = 1
    slide = 2
    hinge = 3
    for joint_id in range(int(model.njnt)):
        joint_type = int(model.jnt_type[joint_id])
        if joint_type == free:
            continue
        if joint_type == ball:
            raise ValueError("stochastic_reset_v1 does not perturb ball joints")
        if joint_type not in (slide, hinge):
            raise ValueError(f"unsupported joint type {joint_type} at joint {joint_id}")
        address = int(model.jnt_qposadr[joint_id])
        data.qpos[address] += float(rng.normal(0.0, joint_noise_std_rad))
        randomized.append(str(joint_id))

    # v1 intentionally starts from zero joint velocity and leaves the base
    # pose/geometry fixed.  The caller performs mj_forward and contact
    # clearance after this function before computing the final state hash.
    data.qvel[:] = 0.0
    return {
        "mode": "stochastic_reset",
        "seed": seed,
        "joint_noise_std_rad": float(joint_noise_std_rad),
        "randomized_joint_ids": randomized,
        "base_pose": "fixed keyframe",
        "joint_velocity": "zero",
        "disturbance": "none",
        "terrain_randomization": "fixed geometry",
    }
