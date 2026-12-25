"""Explicit signal contracts for controller adapters; no implicit conversion."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Mapping

import numpy as np


@dataclass(frozen=True)
class ObservationField:
    name: str
    shape: tuple[int, ...]
    unit: str
    frame: str
    point: str
    source: str
    clock: str = "simulation"

    def __post_init__(self):
        if not isinstance(self.shape, tuple) or any(type(n) is not int or n < 0 for n in self.shape):
            raise ValueError("Observation shape must be a tuple of non-negative integers")
        if any(not isinstance(getattr(self, k), str) or not getattr(self, k).strip()
               for k in ("name", "unit", "frame", "point", "source", "clock")):
            raise ValueError("Observation semantics must be explicit nonempty strings")


@dataclass(frozen=True)
class ObservationSpec:
    fields: tuple[ObservationField, ...]
    joint_names: tuple[str, ...] = ()

    def __post_init__(self):
        if not isinstance(self.fields, tuple) or any(not isinstance(f, ObservationField) for f in self.fields):
            raise ValueError("fields must be a tuple of ObservationField")
        if len({f.name for f in self.fields}) != len(self.fields):
            raise ValueError("Duplicate observation field")
        if (not isinstance(self.joint_names, tuple)
                or any(not isinstance(n, str) or not n for n in self.joint_names)
                or len(set(self.joint_names)) != len(self.joint_names)):
            raise ValueError("joint_names must be unique ordered strings")
        if any(f.frame == "joint" and (not self.joint_names or f.shape != (len(self.joint_names),))
               for f in self.fields):
            raise ValueError("Joint observations require the exact ordered joint_names and shape")

    def require(self, required: ObservationSpec) -> None:
        if not isinstance(required, ObservationSpec):
            raise ValueError("required_observation_spec must be an ObservationSpec")
        actual = {f.name: f for f in self.fields}
        for field in required.fields:
            if field.name not in actual:
                raise ValueError(f"Required observation {field.name!r} is unavailable")
            if actual[field.name] != field:
                raise ValueError(f"Observation semantics differ for {field.name!r}: "
                                 f"available={actual[field.name]}, required={field}")
        if required.joint_names and required.joint_names != self.joint_names:
            raise ValueError("Observation joint order differs from the controller requirement")

    def validate(self, observation: Mapping) -> None:
        for field in self.fields:
            if field.name not in observation:
                raise ValueError(f"Missing observation {field.name!r}")
            value = np.asarray(observation[field.name])
            if value.shape != field.shape or value.dtype.kind not in "fiu" or not np.isfinite(value).all():
                raise ValueError(f"Observation {field.name!r} must be finite numeric shape {field.shape}")
        if self.joint_names and tuple(observation.get("joint_names", ())) != self.joint_names:
            raise ValueError("Observed joint order differs from the declared contract")

    def to_dict(self) -> dict:
        return {"schema": "openmotion-observation-v1", "fields": [asdict(f) for f in self.fields],
                "joint_names": list(self.joint_names)}


def mujoco_session_spec(robot) -> ObservationSpec:
    """Describe existing RobotSession signals without altering legacy values.

    mj_objectVelocity(BODY) measures the body's inertial COM, whereas base_vel
    uses mj_jacBody at the body origin. Keeping these distinct matters whenever
    the body rotates and its inertial frame has an offset.
    """
    fields = [
        ObservationField("t", (), "s", "none", "none", "session_elapsed_time"),
        ObservationField("dt", (), "s", "none", "none", "session_control_interval"),
        ObservationField("base_pos", (3,), "m", "world", "trunk_origin", "mujoco_state"),
        ObservationField("base_quat", (4,), "1", "trunk_to_world_wxyz", "trunk", "mujoco_state"),
        ObservationField("base_vel", (3,), "m/s", "world", "trunk_origin", "mujoco_state"),
        ObservationField("projected_gravity", (3,), "1", "trunk", "direction", "world_minus_z"),
        ObservationField("angular_velocity", (3,), "rad/s", "trunk", "trunk", "mujoco_state"),
        ObservationField("linear_velocity_body", (3,), "m/s", "trunk", "trunk_inertial_com", "mujoco_state"),
        ObservationField("linear_velocity_origin_body", (3,), "m/s", "trunk", "trunk_origin", "mujoco_state"),
    ]
    model = robot.env.model
    hinge = int(robot.env.mujoco.mjtJoint.mjJNT_HINGE)
    joints = model.actuator_trnid[:, 0].astype(int)
    if all(int(model.jnt_type[j]) == hinge for j in joints):
        for name, unit, point in (("joint_pos", "rad", "joint_coordinate"),
                                  ("joint_vel", "rad/s", "joint_coordinate"),
                                  ("joint_pos_rel_home", "rad", "home_offset")):
            fields.append(ObservationField(name, (len(joints),), unit, "joint", point, "mujoco_state"))
    return ObservationSpec(tuple(fields), tuple(robot.joint_names))


def validate_controller_observation(controller, observation) -> None:
    """Opt-in numeric checks at inference; controllers without a spec are unchanged."""
    required = getattr(controller, "required_observation_spec", None)
    if required is not None:
        if not isinstance(required, ObservationSpec):
            raise ValueError("required_observation_spec must be an ObservationSpec")
        required.validate(observation)
