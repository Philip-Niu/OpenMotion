"""Reviewed body-specific control contracts; no inferred passive-joint adapters.

ToddlerBot 2XC uses q_driven = -(6/7) q_drive for each hip yaw in its
published MJCF. Cassie's spring and linkage joints are deliberately excluded.
CPG aliases below name only hip flexion and knee flexion joints whose axes
were checked in the compiled Berkeley Humanoid and PAL Talos models.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class AffineJointCoupling:
    declaration: str
    equality: int
    driven_joint: int
    drive_joint: int
    actuator: int
    offset: float
    slope: float

    def drive_position(self, driven_position: float) -> float:
        return (driven_position - self.offset) / self.slope

    def synchronize(self, model, qpos) -> None:
        qpos[model.jnt_qposadr[self.drive_joint]] = self.drive_position(
            qpos[model.jnt_qposadr[self.driven_joint]])

    def driven_limits(self, model) -> tuple[float, float]:
        lo, hi = -np.inf, np.inf
        if model.jnt_limited[self.drive_joint]:
            lo, hi = model.jnt_range[self.drive_joint]
        # The declared gear driver is a unit-gear position servo; its control
        # range therefore also limits the realizable drive-joint position.
        if model.actuator_ctrllimited[self.actuator]:
            lo = max(lo, model.actuator_ctrlrange[self.actuator, 0])
            hi = min(hi, model.actuator_ctrlrange[self.actuator, 1])
        mapped = sorted((self.offset + self.slope * lo,
                         self.offset + self.slope * hi))
        return float(mapped[0]), float(mapped[1])


_TODDLER_HIP_YAW = tuple((f'{side}_hip_yaw_driven', f'{side}_hip_yaw_drive')
                         for side in ('left', 'right'))


def declared_leg_couplings(model, profile) -> tuple[AffineJointCoupling, ...]:
    """Resolve the exact declared ToddlerBot signature and validate its MJCF.

    Matching joint names allows the same model to be opened by an arbitrary
    session name. A partial or changed signature fails explicitly; no arbitrary
    equality constraint is promoted to a controllable transmission.
    """
    import mujoco
    known = {name for pair in _TODDLER_HIP_YAW for name in pair}
    ids = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j): j
           for j in range(model.njnt)}
    if not known.intersection(ids):
        return ()
    if not known.issubset(ids):
        raise ValueError('Incomplete ToddlerBot hip-yaw coupling signature')
    legs = {j for chain in profile.leg_joints for j in chain}
    out = []
    for driven_name, drive_name in _TODDLER_HIP_YAW:
        driven, drive = ids[driven_name], ids[drive_name]
        eqs = [k for k in range(model.neq)
               if int(model.eq_type[k]) == int(mujoco.mjtEq.mjEQ_JOINT)
               and int(model.eq_obj1id[k]) == driven and int(model.eq_obj2id[k]) == drive]
        if len(eqs) != 1 or not model.eq_active0[eqs[0]]:
            raise ValueError(f'{driven_name}: requires one active declared joint equality')
        k = eqs[0]
        coef = model.eq_data[k, :5]
        if not np.allclose(coef, [0, -6/7, 0, 0, 0], rtol=0, atol=1e-9):
            raise ValueError(f'{driven_name}: unsupported coupling polynomial {coef.tolist()}')
        if driven not in legs or any(int(model.jnt_type[j]) != int(mujoco.mjtJoint.mjJNT_HINGE)
                                     for j in [driven, drive]):
            raise ValueError(f'{driven_name}: declared coupling must drive a scalar leg hinge')
        acts = [a for a in range(model.nu) if int(model.actuator_trntype[a]) in (0, 1)
                and int(model.actuator_trnid[a, 0]) == drive]
        direct = [a for a in range(model.nu) if int(model.actuator_trntype[a]) in (0, 1)
                  and int(model.actuator_trnid[a, 0]) == driven]
        if len(acts) != 1 or direct:
            raise ValueError(f'{driven_name}: ambiguous actuator mapping')
        a = acts[0]
        gain = float(model.actuator_gainprm[a, 0])
        if (int(model.actuator_gaintype[a]) != int(mujoco.mjtGain.mjGAIN_FIXED)
                or int(model.actuator_biastype[a]) != int(mujoco.mjtBias.mjBIAS_AFFINE)
                or gain <= 0 or not np.isclose(model.actuator_biasprm[a, 1], -gain)
                or not np.allclose(model.actuator_gear[a], [1, 0, 0, 0, 0, 0])):
            raise ValueError(f'{drive_name}: declared adapter requires a unit-gear position servo')
        # MuJoCo joint equalities are expressed relative to qpos0.
        slope = float(coef[1])
        offset = (float(model.qpos0[model.jnt_qposadr[driven]]) + float(coef[0])
                  - slope * float(model.qpos0[model.jnt_qposadr[drive]]))
        out.append(AffineJointCoupling('toddlerbot_2xc_hip_yaw_v1', k, driven, drive, a, offset, slope))
    return tuple(out)


# All declared pitch axes project positively onto trunk y in the nominal pose.
# Preserve the existing knee/hip naming behavior for every other body.
_CPG_ROLE_SIGNATURES = (
    {'LL_HFE': 'hip', 'LR_HFE': 'hip', 'LL_KFE': 'knee', 'LR_KFE': 'knee'},
    {'leg_left_3_joint': 'hip', 'leg_right_3_joint': 'hip',
     'leg_left_4_joint': 'knee', 'leg_right_4_joint': 'knee'},
)


def declared_cpg_roles(profile) -> dict[int, str]:
    names = profile.joint_names
    leg_ids = {j for chain in profile.leg_joints for j in chain}
    for declared in _CPG_ROLE_SIGNATURES:
        if set(declared).issubset(names):
            result = {names.index(name): role for name, role in declared.items()}
            if not set(result).issubset(leg_ids):
                raise ValueError('Declared CPG pitch roles are outside the leg chains')
            return result
    return {}