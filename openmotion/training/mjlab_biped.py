"""Register an OpenMotion biped as an mjlab rough-terrain velocity task.

mjlab ships a rough-terrain velocity task with a height-scan observation and a
terrain curriculum, but only for the Unitree G1 and Go1. This module turns any
biped whose MuJoCo model already exists in the project into the same kind of
task, so a terrain-aware controller can be trained for it without Isaac Sim and
without downloading new assets.

What is derived automatically from the model:

* the joint list, its order and the initial keyframe pose;
* position-servo stiffness, damping and reflected armature from the model's own
  actuators (the XML actuator block is cleared first so mjlab can re-declare it
  through its own configuration, exactly as it does for the G1);
* effort limits from the joints' ``actuatorfrcrange``;
* the action scale ``0.25 * effort_limit / stiffness`` used by mjlab's G1 task.

What the caller supplies is only the anatomy that a model file cannot express:
which body is the trunk, which two sites are the feet, which bodies carry the
ankles, and which geoms are the foot collision geoms.

Training a body costs about an hour of GPU time per 3000 iterations at 4096
environments. A trained policy is deployed through
``tools/run_mjlab_hard_course.py``.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

__all__ = ['BipedSpec', 'BIPEDS', 'build_entity_cfg', 'build_env_cfg', 'register_biped_tasks',
           'read_model_summary']


def _menagerie_model(relative: str) -> str:
    """Resolve a Menagerie model below a configurable cache root.

    The cache is a local acquisition artifact, not part of the package. Set
    ``OPENMOTION_MENAGERIE_ROOT`` (default ``~/.cache/mujoco_menagerie/models``) to the
    directory containing the model revisions.
    """
    root = Path(os.environ.get('OPENMOTION_MENAGERIE_ROOT',
                               str(Path.home() / '.cache' / 'mujoco_menagerie' / 'models')))
    return str((root / relative).expanduser())


@dataclass(frozen=True)
class BipedSpec:
    """Anatomy of one biped that a MuJoCo model file cannot express by itself."""

    key: str
    label: str
    model: str
    root_body: str
    foot_sites: tuple[str, str]
    model_absolute: str = ''
    """Absolute model path used when the model is outside the project root (Menagerie cache)."""
    manual_pose: tuple[float, ...] = ()
    """Initial joint angles in model joint order for bodies without a keyframe/controller.

    The tuple length must equal the number of non-free joints. Gains and limits still come
    from the model's own actuator block.
    """
    manual_effort: dict[str, float] = field(default_factory=dict)
    """Explicit effort limits (Nm) for actuator joints whose MJCF declares no force limit.

    Required by mjlab's action scale for models that leave ``actuatorfrcrange`` zeroed.
    These are declared engineering limits, not values read from the model.
    """
    manual_kp: dict[str, float] = field(default_factory=dict)
    """Position-servo stiffness overrides for torque-actuated model files.

    A torque actuator's ``gainprm[0]`` is not a position stiffness. Bodies whose MJCF
    declares direct torque motors must supply explicit PD gains here before mjlab can
    re-declare them as position servos.
    """
    manual_kd: dict[str, float] = field(default_factory=dict)
    """Position-servo damping overrides paired with ``manual_kp``."""
    trunk_body: str = ''
    """Trunk body for the height scan, upright reward and centre of mass.

    Defaults to ``root_body``. Berkeley Humanoid Lite's free-root origin sits
    near the ground with the trunk as a child body, so a scan attached to the
    root would see almost no terrain.
    """
    foot_bodies: tuple[str, ...] = ()
    """Bodies that own the foot sites. Required when the model declares no such sites."""
    ankle_bodies: tuple[str, str] = ()
    """Contact bodies for the feet; empty means derive them from the foot sites."""
    foot_geoms: tuple[str, ...] = ()
    joints_without_actuators: tuple[str, ...] = ()
    """Joints deliberately left unactuated (for example a waist the policy must not move)."""
    angular_velocity_sensor: str = 'robot/gyro'
    """Scene sensor giving body-frame angular velocity; validated against the model."""
    linear_velocity_sensor: str = 'robot/local_linvel'
    """Scene sensor giving body-frame linear velocity; validated against the model."""
    controller: str = ''
    """OpenMotion controller key to source the nominal pose and servo gains from.

    Motor-driven bodies (H1, H1-2, Cassie, Berkeley Humanoid Lite) keep their
    position gains and standing pose in the controller rather than the MJCF, and
    have no keyframe, so the entity configuration cannot be built from the model
    alone.
    """
    foot_site_offset: tuple[float, float, float] = (0.0, 0.0, -0.03)
    """Local offset applied when foot sites have to be created on the foot bodies."""
    imu_site: str = 'imu'
    """Site the velocity sensors attach to when the model does not declare any."""
    imu_site_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    notes: str = ''


BIPEDS: dict[str, BipedSpec] = {
    'booster_t1': BipedSpec(
        key='booster_t1', label='Booster T1',
        model='.cache/openmotion/playground/booster_t1/*/scene.xml',
        root_body='Trunk',
        foot_sites=('left_foot', 'right_foot'),
        notes='MuJoCo Playground asset; actuator gains come from the XML position servos.'),
    'berkeley_humanoid': BipedSpec(
        key='berkeley_humanoid', label='Berkeley Humanoid',
        model='.cache/openmotion/playground/berkeley_humanoid/*/scene.xml',
        root_body='torso',
        foot_sites=('l_foot', 'r_foot'),
        notes='12 actuated joints; no waist or arms.'),
    'apptronik_apollo': BipedSpec(
        key='apptronik_apollo', label='Apptronik Apollo',
        model='.cache/openmotion/playground/apptronik_apollo/*/scene.xml',
        root_body='base_link',
        foot_sites=('l_foot', 'r_foot'),
        notes='32 actuated joints including neck and wrists.'),
    'unitree_h1': BipedSpec(
        key='unitree_h1', label='Unitree H1',
        model='', root_body='pelvis',
        foot_sites=('left_foot', 'right_foot'),
        foot_bodies=('left_ankle_link', 'right_ankle_link'),
        controller='native_legacy:unitree_h1',
        imu_site='imu',
        notes='Motor actuators with no keyframe: pose and gains come from the controller; '
              'foot sites and IMU sensors are created on the model.'),
    'unitree_h1_2': BipedSpec(
        key='unitree_h1_2', label='Unitree H1-2',
        model='', root_body='pelvis',
        foot_sites=('left_foot', 'right_foot'),
        foot_bodies=('left_ankle_roll_link', 'right_ankle_roll_link'),
        controller='native_legacy:unitree_h1_2',
        imu_site='imu',
        notes='12 actuated joints, IMU site present, no keyframe.'),
    'berkeley_humanoid_lite': BipedSpec(
        key='berkeley_humanoid_lite', label='Berkeley Humanoid Lite',
        model='', root_body='base', trunk_body='imu_2',
        foot_sites=('left_foot', 'right_foot'),
        foot_bodies=('leg_left_ankle_roll', 'leg_right_ankle_roll'),
        controller='native_bhl',
        imu_site='imu',
        notes='12 actuated joints; the free-root origin sits near the ground, so the scan '
              'must follow the imu_2 trunk body instead of the root.'),
    'fourier_n1': BipedSpec(
        key='fourier_n1', label='Fourier N1',
        model='', root_body='base_link', trunk_body='torso_link',
        model_absolute=_menagerie_model('fourier_n1-28ffaee512aa2df6/scene.xml'),
        foot_sites=('left_foot', 'right_foot'),
        foot_bodies=('left_foot_pitch_link', 'right_foot_pitch_link'),
        imu_site='imu_sensor', foot_site_offset=(0.0, 0.0, -0.0445),
        manual_kp={
            'left_hip_pitch_joint': 80.0, 'left_hip_roll_joint': 60.0,
            'left_hip_yaw_joint': 60.0, 'left_knee_pitch_joint': 100.0,
            'left_ankle_roll_joint': 30.0, 'left_ankle_pitch_joint': 40.0,
            'right_hip_pitch_joint': 80.0, 'right_hip_roll_joint': 60.0,
            'right_hip_yaw_joint': 60.0, 'right_knee_pitch_joint': 100.0,
            'right_ankle_roll_joint': 30.0, 'right_ankle_pitch_joint': 40.0,
            'waist_yaw_joint': 60.0,
            'left_shoulder_pitch_joint': 40.0, 'left_shoulder_roll_joint': 40.0,
            'left_shoulder_yaw_joint': 30.0, 'left_elbow_pitch_joint': 30.0,
            'left_wrist_yaw_joint': 10.0,
            'right_shoulder_pitch_joint': 40.0, 'right_shoulder_roll_joint': 40.0,
            'right_shoulder_yaw_joint': 30.0, 'right_elbow_pitch_joint': 30.0,
            'right_wrist_yaw_joint': 10.0,
        },
        manual_kd={
            'left_hip_pitch_joint': 2.0, 'left_hip_roll_joint': 1.5,
            'left_hip_yaw_joint': 1.5, 'left_knee_pitch_joint': 2.0,
            'left_ankle_roll_joint': 0.8, 'left_ankle_pitch_joint': 1.0,
            'right_hip_pitch_joint': 2.0, 'right_hip_roll_joint': 1.5,
            'right_hip_yaw_joint': 1.5, 'right_knee_pitch_joint': 2.0,
            'right_ankle_roll_joint': 0.8, 'right_ankle_pitch_joint': 1.0,
            'waist_yaw_joint': 1.5,
            'left_shoulder_pitch_joint': 1.0, 'left_shoulder_roll_joint': 1.0,
            'left_shoulder_yaw_joint': 1.0, 'left_elbow_pitch_joint': 0.8,
            'left_wrist_yaw_joint': 0.3,
            'right_shoulder_pitch_joint': 1.0, 'right_shoulder_roll_joint': 1.0,
            'right_shoulder_yaw_joint': 1.0, 'right_elbow_pitch_joint': 0.8,
            'right_wrist_yaw_joint': 0.3,
        },
        notes='Menagerie Fourier N1; keyframe present, 23 actuators, no foot/IMU sites in the '
              'MJCF, so foot sites and velocity sensors are created on the named bodies.'),
    'pnd_adam_lite': BipedSpec(
        key='pnd_adam_lite', label='PND Adam Lite',
        model='', root_body='pelvis', trunk_body='torso',
        model_absolute=_menagerie_model('pndbotics_adam_lite-fd6d43a296b05247/scene.xml'),
        foot_sites=('left_foot', 'right_foot'),
        foot_bodies=('toeLeft', 'toeRight'),
        imu_site='imu', foot_site_offset=(0.0, 0.0, -0.159),
        manual_pose=(0.0,) * 25,
        manual_kp={
            'hipPitch_Left': 80.0, 'hipRoll_Left': 80.0, 'hipYaw_Left': 60.0,
            'kneePitch_Left': 100.0, 'anklePitch_Left': 40.0, 'ankleRoll_Left': 30.0,
            'hipPitch_Right': 80.0, 'hipRoll_Right': 80.0, 'hipYaw_Right': 60.0,
            'kneePitch_Right': 100.0, 'anklePitch_Right': 40.0, 'ankleRoll_Right': 30.0,
            'waistRoll': 80.0, 'waistPitch': 80.0, 'waistYaw': 60.0,
            'shoulderPitch_Left': 40.0, 'shoulderRoll_Left': 40.0, 'shoulderYaw_Left': 40.0,
            'elbow_Left': 30.0, 'wristYaw_Left': 10.0,
            'shoulderPitch_Right': 40.0, 'shoulderRoll_Right': 40.0, 'shoulderYaw_Right': 40.0,
            'elbow_Right': 30.0, 'wristYaw_Right': 10.0,
        },
        manual_kd={
            'hipPitch_Left': 2.0, 'hipRoll_Left': 2.0, 'hipYaw_Left': 1.5,
            'kneePitch_Left': 2.0, 'anklePitch_Left': 1.0, 'ankleRoll_Left': 0.8,
            'hipPitch_Right': 2.0, 'hipRoll_Right': 2.0, 'hipYaw_Right': 1.5,
            'kneePitch_Right': 2.0, 'anklePitch_Right': 1.0, 'ankleRoll_Right': 0.8,
            'waistRoll': 2.0, 'waistPitch': 2.0, 'waistYaw': 1.5,
            'shoulderPitch_Left': 1.0, 'shoulderRoll_Left': 1.0, 'shoulderYaw_Left': 1.0,
            'elbow_Left': 0.8, 'wristYaw_Left': 0.3,
            'shoulderPitch_Right': 1.0, 'shoulderRoll_Right': 1.0, 'shoulderYaw_Right': 1.0,
            'elbow_Right': 0.8, 'wristYaw_Right': 0.3,
        },
        notes='Menagerie PND Adam Lite; no keyframe and no OpenMotion controller, so the '
              'initial pose is the manual zero pose while gains/limits come from the model '
              'actuators. The zero pose must pass the reset smoke before training.'),
    'toddlerbot_2xc': BipedSpec(
        key='toddlerbot_2xc', label='ToddlerBot 2XC',
        model='', root_body='torso', trunk_body='torso',
        model_absolute=_menagerie_model('toddlerbot_2xc-cf152e3533e35c62/scene_pos.xml'),
        foot_sites=('left_foot_center', 'right_foot_center'),
        imu_site='imu', foot_site_offset=(0.0, 0.0, -0.03),
        manual_effort={
            'neck_yaw_drive': 5.0, 'neck_pitch_act': 5.0, 'waist_act_1': 10.0, 'waist_act_2': 10.0,
            'left_hip_pitch': 25.0, 'left_hip_roll': 25.0, 'left_hip_yaw_drive': 15.0,
            'left_knee': 25.0, 'left_ankle_roll': 12.0, 'left_ankle_pitch': 12.0,
            'right_hip_pitch': 25.0, 'right_hip_roll': 25.0, 'right_hip_yaw_drive': 15.0,
            'right_knee': 25.0, 'right_ankle_roll': 12.0, 'right_ankle_pitch': 12.0,
            'left_shoulder_pitch': 8.0, 'left_shoulder_roll': 8.0, 'left_shoulder_yaw_drive': 8.0,
            'left_elbow_roll': 8.0, 'left_elbow_yaw_drive': 8.0, 'left_wrist_pitch_drive': 5.0,
            'left_wrist_roll': 5.0, 'right_shoulder_pitch': 8.0, 'right_shoulder_roll': 8.0,
            'right_shoulder_yaw_drive': 8.0, 'right_elbow_roll': 8.0, 'right_elbow_yaw_drive': 8.0,
            'right_wrist_pitch_drive': 5.0, 'right_wrist_roll': 5.0,
        },
        notes='Menagerie ToddlerBot 2XC; 30 actuators, keyframe present, and several gear-coupled '
              'joints (hip-yaw/shoulder/elbow/wrist drives) are kept as the model declares them; '
              'only the actuator joints enter the action space.'),
}

# Keyword groups used for the pose reward standard deviations. Matching is
# case-insensitive and evaluator order decides priority, so specific patterns
# come before general ones.
_STD_GROUPS = (
    ('ankle_roll', (r'ankle_roll', r'ankle.*roll', r'ankle_ie')),
    ('ankle_pitch', (r'ankle_pitch', r'ankle.*pitch', r'ankle_pd', r'ankle')),
    ('knee', (r'knee', r'kfe')),
    ('hip_roll', (r'hip_roll', r'hip_aa', r'haa')),
    ('hip_yaw', (r'hip_yaw', r'hip_ie', r'hr\b')),
    ('hip_pitch', (r'hip_pitch', r'hip_fe', r'hfe')),
    ('waist', (r'waist', r'torso', r'trunk')),
    ('shoulder', (r'shoulder')),
    ('elbow', (r'elbow')),
    ('wrist', (r'wrist')),
    ('head', (r'head', r'neck')),
    ('foot', (r'ffe', r'faa', r'foot')),
)

STD_WALKING = {
    'ankle_roll': 0.10, 'ankle_pitch': 0.25, 'knee': 0.35, 'hip_roll': 0.15,
    'hip_yaw': 0.15, 'hip_pitch': 0.30, 'waist': 0.15, 'shoulder': 0.15,
    'elbow': 0.15, 'wrist': 0.30, 'head': 0.10, 'foot': 0.20,
}
STD_RUNNING = {
    'ankle_roll': 0.15, 'ankle_pitch': 0.35, 'knee': 0.60, 'hip_roll': 0.20,
    'hip_yaw': 0.20, 'hip_pitch': 0.50, 'waist': 0.20, 'shoulder': 0.20,
    'elbow': 0.35, 'wrist': 0.30, 'head': 0.15, 'foot': 0.30,
}


def resolve_model(spec: BipedSpec, root: Path) -> Path:
    """Resolve the model through the body's controller when one is declared."""
    if spec.model_absolute:
        path = Path(spec.model_absolute).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f'{spec.key}: absolute model path does not exist: {path}')
        return path
    if spec.controller:
        if spec.controller == 'native_bhl':
            from openmotion.policies.native_bhl import NativeBHLController
            return Path(NativeBHLController(root=root).model_path)
        if spec.controller == 'native_cassie':
            from openmotion.policies.native_cassie import NativeCassieController
            return Path(NativeCassieController(root=root).model_path)
        from openmotion.policies.native_legacy import NativeLegacyController
        return Path(NativeLegacyController(spec.controller.removeprefix('native_legacy:'),
                                           root=root).model_path)
    hits = sorted(root.glob(spec.model))
    if not hits:
        raise FileNotFoundError(f'No model for {spec.key} matching {spec.model}')
    if len(hits) > 1:
        raise ValueError(f'Ambiguous model for {spec.key}: {hits}')
    return hits[0]


def controller_summary(spec: BipedSpec, joints: list[str]) -> dict:
    """Read the nominal pose and servo gains from the body's OpenMotion controller.

    The arrays are ordered by the model's joint order, which is also the order
    the action vector uses.
    """
    root = Path(__file__).resolve().parents[2]
    if spec.controller == 'native_bhl':
        from openmotion.policies.native_bhl import NativeBHLController
        controller = NativeBHLController(root=root)
    elif spec.controller == 'native_cassie':
        from openmotion.policies.native_cassie import NativeCassieController
        controller = NativeCassieController(root=root)
    else:
        from openmotion.policies.native_legacy import NativeLegacyController
        controller = NativeLegacyController(spec.controller.removeprefix('native_legacy:'), root=root)
    nominal = np.asarray(controller.nominal_qpos, dtype=float).ravel()
    kp = np.asarray(controller.kp, dtype=float).ravel()
    kd = np.asarray(controller.kd, dtype=float).ravel()
    limits = (np.asarray(controller.limits, dtype=float).ravel()
              if getattr(controller, 'limits', None) is not None else None)
    if nominal.size < len(joints) + 7:
        raise ValueError(f'{spec.key}: nominal pose {nominal.size} shorter than 7 + {len(joints)} joints')
    pose = {name: float(value) for name, value in zip(joints, nominal[-len(joints):])}
    gains = {'kp': kp, 'kd': kd, 'limits': limits, 'controller': type(controller).__name__}
    return {'pose': pose, 'gains': gains}


def read_model_summary(spec: BipedSpec, root: Path) -> dict:
    """Read gains, limits and the initial pose from the body's own model."""
    path = resolve_model(spec, root)
    model = mujoco.MjModel.from_xml_path(str(path))
    free = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
    if len(free) != 1:
        raise ValueError(f'{spec.key}: expected exactly one free joint, found {len(free)}')
    joints = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(model.njnt)
              if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE]
    actuators = {}
    for actuator in range(model.nu):
        joint = int(model.actuator_trnid[actuator, 0])
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint)
        actuators[name] = {
            'stiffness': float(model.actuator_gainprm[actuator, 0]),
            'damping': float(-model.actuator_biasprm[actuator, 2]),
            'ctrllimited': bool(model.actuator_ctrllimited[actuator]),
            'ctrlrange': model.actuator_ctrlrange[actuator].tolist(),
        }
    effort = {}
    for name in joints:
        joint = model.joint(name).id
        value = float(model.jnt_actfrcrange[joint, 1])
        effort[name] = value if value > 0 else None
    if spec.manual_effort:
        for name, value in spec.manual_effort.items():
            effort[name] = float(value)
    damping = {}
    for name in joints:
        joint = model.joint(name).id
        damping[name] = float(model.dof_damping[int(model.jnt_dofadr[joint])])
    keyframe = {}
    if model.nkey:
        for name in joints:
            keyframe[name] = float(model.key_qpos[0, model.jnt_qposadr[model.joint(name).id]])
    if spec.manual_pose:
        if len(spec.manual_pose) != len(joints):
            raise ValueError(f'{spec.key}: manual_pose has {len(spec.manual_pose)} values '
                             f'for {len(joints)} joints')
        keyframe = {name: float(value) for name, value in zip(joints, spec.manual_pose)}
    key = spec.key
    sensors = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SENSOR, s) for s in range(model.nsensor)}
    needs_created_sensors = []
    for label, wanted in (('angular', spec.angular_velocity_sensor),
                          ('linear', spec.linear_velocity_sensor)):
        bare = wanted.split('/', 1)[-1]
        if bare not in sensors:
            needs_created_sensors.append(bare)
    existing_sites = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, s) for s in range(model.nsite)}
    missing_sites = [name for name in spec.foot_sites if name not in existing_sites]
    if missing_sites and len(spec.foot_bodies) != len(missing_sites):
        raise ValueError(f'{spec.key}: model lacks foot sites {missing_sites}; supply one '
                         f'foot_bodies entry per missing site')
    foot_site_bodies = {}
    for site_name in spec.foot_sites:
        if site_name in existing_sites:
            site = model.site(site_name)
            foot_site_bodies[site_name] = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY,
                                                            int(model.site_bodyid[site.id]))
    for site_name, body_name in zip(missing_sites, spec.foot_bodies):
        foot_site_bodies[site_name] = body_name
    source = {'pose_source': 'manual_pose (model has no keyframe/controller)' if spec.manual_pose
              else 'model keyframe', 'gain_source': 'model actuators'}
    if spec.controller:
        summary = controller_summary(spec, joints)
        keyframe = summary['pose']
        gains = summary['gains']
        for index, name in enumerate(joints):
            actuators[name] = {
                'stiffness': float(gains['kp'][index]) if index < gains['kp'].size else 0.0,
                'damping': float(gains['kd'][index]) if index < gains['kd'].size else 0.0,
                'ctrllimited': False, 'ctrlrange': [0.0, 0.0],
            }
            if gains['limits'] is not None and index < gains['limits'].size:
                effort[name] = float(gains['limits'][index])
        source = {'pose_source': f"{gains['controller']} nominal pose",
                  'gain_source': f"{gains['controller']} kp/kd"}
    if not model.nkey and not keyframe:
        raise ValueError(f'{spec.key}: no keyframe and no controller pose; cannot define an initial state')
    root_z = None
    if model.nkey:
        root_z = float(model.key_qpos[0, int(model.jnt_qposadr[free[0]]) + 2])
    if root_z is None or not np.isfinite(root_z) or root_z <= 0:
        root_z = grounded_root_z(model, free[0], joints, keyframe, foot_site_bodies)
        source['root_z_source'] = 'forward kinematics, lowest collision foot surface placed on the ground'
    else:
        # Authored model keyframes are trusted: collision-only measurement showed N1 qpos0
        # lowest foot surface at +0.0005 m and Toddler at contact, so blanket visual-bounds
        # adjustment was wrong. Only bodies without a keyframe are grounded here.
        source['root_z_source'] = 'model keyframe (authored)'
    return {'path': path, 'model': model, 'joints': joints, 'actuators': actuators,
            'effort': effort, 'joint_damping': damping, 'keyframe': keyframe, 'source': source,
            'foot_site_bodies': foot_site_bodies, 'missing_foot_sites': missing_sites,
            'needs_created_sensors': needs_created_sensors, 'root_z': float(root_z)}


def collision_geom_low_z(model, data, geom) -> float:
    """Lowest world-z point of a collision geom (mesh vertices for meshes)."""
    kind = model.geom_type[geom]
    if kind == mujoco.mjtGeom.mjGEOM_MESH:
        mesh_id = int(model.geom_dataid[geom])
        start = int(model.mesh_vertadr[mesh_id])
        count = int(model.mesh_vertnum[mesh_id])
        verts = np.asarray(model.mesh_vert[start:start + count], dtype=float)
        rotation = data.geom_xmat[geom].reshape(3, 3)
        world = verts @ rotation.T + data.geom_xpos[geom]
        return float(world[:, 2].min())
    return lowest_surface_z(model, data, geom)


def grounded_root_z(model, free_joint, joints, pose, foot_site_bodies) -> float:
    """Root height that puts the lowest *collision* foot surface on the ground.

    Authored keyframes are trusted separately; this path is used for bodies without a
    keyframe (e.g. PND). Visual meshes are ignored because they can extend below the
    collision sole and falsely lift the spawn pose (N1 measured a +0.0005 m collision
    sole but a visual bound that appeared to penetrate the floor).
    """
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    data.qpos[:] = 0.0
    data.qpos[int(model.jnt_qposadr[free_joint]) + 2] = 0.5
    data.qpos[int(model.jnt_qposadr[free_joint]) + 3] = 1.0
    for name, value in pose.items():
        data.qpos[model.jnt_qposadr[model.joint(name).id]] = value
    mujoco.mj_forward(model, data)
    foot_bodies = {model.body(name).id for name in foot_site_bodies.values() if name}
    if not foot_bodies:
        raise ValueError('No foot bodies known; cannot derive a grounded root height')
    descendants = {b for b in range(model.nbody) if int(model.body_parentid[b]) in foot_bodies}
    candidates = [g for g in range(model.ngeom)
                  if int(model.geom_bodyid[g]) in (foot_bodies | descendants)
                  and (int(model.geom_contype[g]) or int(model.geom_conaffinity[g]))]
    if not candidates:
        raise ValueError('No collision geoms on foot bodies; cannot derive grounded root height')
    lowest = min(collision_geom_low_z(model, data, geom) for geom in candidates)
    return round(0.5 - lowest, 6)


def geom_half_extents(model, geom) -> np.ndarray:
    """Half extents of a geom's local bounding box along its own axes."""
    kind = model.geom_type[geom]
    size = model.geom_size[geom]
    if kind == mujoco.mjtGeom.mjGEOM_BOX:
        return np.asarray(size, dtype=float)
    if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        return np.full(3, float(size[0]))
    if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
        return np.array([size[0], size[0], size[1] + size[0]])
    if kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
        return np.array([size[0], size[0], size[1]])
    if kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
        return np.asarray(size, dtype=float)
    return np.full(3, float(model.geom_rbound[geom]))


def lowest_surface_z(model, data, geom) -> float:
    """Lowest world z reachable by a geom's bounding box, ignoring its rotation sign."""
    half = geom_half_extents(model, geom)
    rotation = data.geom_xmat[geom].reshape(3, 3)
    reach = np.abs(rotation[2, :]) @ half
    return float(data.geom_xpos[geom, 2] - reach)


def _std_dict(joints):
    result = {}
    for name in joints:
        lowered = name.lower()
        for group, patterns in _STD_GROUPS:
            if any(re.search(pattern, lowered) for pattern in patterns):
                result[name] = STD_WALKING[group]
                break
        else:
            result[name] = 0.2
    return result


def _std_dict_running(joints):
    result = {}
    for name in joints:
        lowered = name.lower()
        for group, patterns in _STD_GROUPS:
            if any(re.search(pattern, lowered) for pattern in patterns):
                result[name] = STD_RUNNING[group]
                break
        else:
            result[name] = 0.3
    return result


def build_entity_cfg(spec: BipedSpec, root: Path, summary: dict | None = None):
    """Entity configuration with actuators re-declared through mjlab."""
    from mjlab.actuator import BuiltinPositionActuatorCfg
    from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

    summary = summary or read_model_summary(spec, root)
    path = summary['path']
    actuators = summary['actuators']
    for joint in actuators:
        if joint in spec.manual_kp:
            actuators[joint]['stiffness'] = float(spec.manual_kp[joint])
        if joint in spec.manual_kd:
            actuators[joint]['damping'] = float(spec.manual_kd[joint])

    def spec_fn():
        built = mujoco.MjSpec.from_file(str(path))
        # The XML's own actuators are dropped; mjlab re-declares them from the
        # configuration below, matching how its G1 task is built.
        for actuator in list(built.actuators):
            built.delete(actuator)
        for key in built.keys:
            key.ctrl = []
        # The velocity task's angular-momentum penalty reads a subtree angular
        # momentum sensor that mjlab's G1 asset declares in its XML. Bodies that
        # do not declare it get an equivalent sensor on their root body so the
        # same reward set applies to every body.
        existing = {sensor.name for sensor in built.sensors}
        if 'root_angmom' not in existing:
            built.add_sensor(name='root_angmom', type=mujoco.mjtSensor.mjSENS_SUBTREEANGMOM,
                             objtype=mujoco.mjtObj.mjOBJ_BODY, objname=spec.root_body)
        # mjlab's foot rewards need sites. Bodies that only name foot bodies get
        # a site at a small local offset, so every body trains on the same terms.
        present = {site.name for site in built.sites}
        for site_name, body_name in zip(summary['missing_foot_sites'], spec.foot_bodies):
            if site_name in present:
                continue
            built.body(body_name).add_site(name=site_name, pos=list(spec.foot_site_offset))
        # Bodies whose MJCF declares no IMU get a gyro and a velocimeter on their
        # imu site, so every body exposes the observation contract the velocity
        # task expects.
        if summary['needs_created_sensors']:
            if spec.imu_site not in present:
                built.body(spec.root_body).add_site(name=spec.imu_site,
                                                    pos=list(spec.imu_site_offset))
            sensor_types = {'gyro': mujoco.mjtSensor.mjSENS_GYRO,
                            'local_linvel': mujoco.mjtSensor.mjSENS_VELOCIMETER}
            for bare in summary['needs_created_sensors']:
                if bare not in sensor_types:
                    raise ValueError(f'{spec.key}: cannot create sensor {bare!r} automatically')
                built.add_sensor(name=bare, type=sensor_types[bare],
                                 objtype=mujoco.mjtObj.mjOBJ_SITE, objname=spec.imu_site)
        return built

    groups = {}
    for joint, values in actuators.items():
        if joint in spec.joints_without_actuators:
            continue
        effort_limit = summary['effort'].get(joint)
        if effort_limit is None:
            raise ValueError(f'{spec.key}: joint {joint} has no actuatorfrcrange; cannot set an action scale')
        key = (round(values['stiffness'], 6), round(values['damping'], 6), round(effort_limit, 6))
        groups.setdefault(key, []).append(joint)
    actuator_cfgs = tuple(
        BuiltinPositionActuatorCfg(target_names_expr=tuple(names), stiffness=key[0],
                                   damping=key[1], effort_limit=key[2])
        for key, names in sorted(groups.items()))
    init = EntityCfg.InitialStateCfg(
        pos=(0., 0., float(summary['root_z'])),
        joint_pos={name: value for name, value in summary['keyframe'].items()
                   if name not in spec.joints_without_actuators},
        joint_vel={'.*': 0.})
    return EntityCfg(init_state=init, spec_fn=spec_fn,
                     articulation=EntityArticulationInfoCfg(actuators=actuator_cfgs))


def action_scale(spec: BipedSpec, summary: dict) -> dict:
    scale = {}
    for joint, values in summary['actuators'].items():
        if joint in spec.joints_without_actuators:
            continue
        effort_limit = summary['effort'].get(joint)
        stiffness = float(spec.manual_kp.get(joint, values['stiffness']))
        if stiffness <= 0:
            raise ValueError(f'{spec.key}: non-positive effective stiffness for {joint}')
        scale[joint] = 0.25 * effort_limit / stiffness
    return scale


def build_env_cfg(spec: BipedSpec, root: Path, play: bool = False, summary: dict | None = None):
    """Generalize mjlab's G1 rough velocity task to another biped."""
    from mjlab.envs.mdp.actions import JointPositionActionCfg
    from mjlab.managers.event_manager import EventTermCfg
    from mjlab.managers.reward_manager import RewardTermCfg
    from mjlab.sensor import ContactMatch, ContactSensorCfg, ObjRef, RayCastSensorCfg, RingPatternCfg
    from mjlab.tasks.velocity import mdp as velocity_mdp
    from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
    from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg

    summary = summary or read_model_summary(spec, root)
    trunk = spec.trunk_body or spec.root_body
    cfg = make_velocity_env_cfg()
    cfg.sim.mujoco.ccd_iterations = 500
    cfg.sim.contact_sensor_maxmatch = 500
    # PND's self-collision/contact set exceeds the upstream 70-contact default and the
    # smoke path already needed 400 contacts; without this the training step can overflow
    # MuJoCo's contact buffer and produce non-finite observations.
    cfg.sim.nconmax = 400 if spec.key == 'pnd_adam_lite' else 70
    cfg.scene.entities = {'robot': build_entity_cfg(spec, root, summary)}

    for sensor in cfg.scene.sensors or ():
        if sensor.name == 'terrain_scan':
            assert isinstance(sensor, RayCastSensorCfg) and isinstance(sensor.frame, ObjRef)
            sensor.frame.name = trunk
        if sensor.name == 'foot_height_scan':
            sensor.frame = tuple(ObjRef(type='site', name=name, entity='robot')
                                 for name in spec.foot_sites)
            sensor.pattern = RingPatternCfg.single_ring(radius=0.03, num_samples=6)

    # Ankle bodies are the parents of the foot sites, so joint and body naming
    # differences (T1 names its ankle bodies ``Ankle_Cross_Left``) cannot
    # silently break the contact sensor.
    ankle_bodies = spec.ankle_bodies or tuple(summary['foot_site_bodies'][name]
                                              for name in spec.foot_sites)
    ankle_pattern = '^(' + '|'.join(re.escape(name) for name in ankle_bodies) + ')$'
    feet_ground_cfg = ContactSensorCfg(
        name='feet_ground_contact',
        primary=ContactMatch(mode='subtree', pattern=ankle_pattern, entity='robot'),
        secondary=ContactMatch(mode='body', pattern='terrain'),
        fields=('found', 'force'), reduce='netforce', num_slots=1, track_air_time=True)
    self_collision_cfg = ContactSensorCfg(
        name='self_collision',
        primary=ContactMatch(mode='subtree', pattern=re.escape(spec.root_body), entity='robot'),
        secondary=ContactMatch(mode='subtree', pattern=re.escape(spec.root_body), entity='robot'),
        fields=('found', 'force'), reduce='none', num_slots=1, history_length=4)
    cfg.scene.sensors = (cfg.scene.sensors or ()) + (feet_ground_cfg, self_collision_cfg)

    for group in ('actor', 'critic'):
        terms = cfg.observations[group].terms
        for name, sensor in (('base_ang_vel', spec.angular_velocity_sensor),
                             ('base_lin_vel', spec.linear_velocity_sensor)):
            if name in terms:
                terms[name].params['sensor_name'] = sensor

    if cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None:
        cfg.scene.terrain.terrain_generator.curriculum = True

    action = cfg.actions['joint_pos']
    assert isinstance(action, JointPositionActionCfg)
    action.scale = action_scale(spec, summary)

    cfg.viewer.body_name = trunk
    twist = cfg.commands['twist']
    assert isinstance(twist, UniformVelocityCommandCfg)
    twist.viz.z_offset = 1.15
    if os.environ.get('OPENMOTION_TRAIN_NARROW_COMMAND') == '1':
        # Diagnostic/pilot protocol: a narrow forward command range makes the tracking
        # objective learnable for bodies that otherwise settle into a standing local optimum.
        twist.ranges.lin_vel_x = (0.10, 0.60)
        twist.ranges.lin_vel_y = (-0.10, 0.10)
        twist.ranges.ang_vel_z = (-0.20, 0.20)
        twist.ranges.heading = (-0.40, 0.40)
        if hasattr(twist, 'rel_standing_envs'):
            twist.rel_standing_envs = 0.0
        if hasattr(twist, 'rel_heading_envs'):
            twist.rel_heading_envs = 0.0
        if 'track_linear_velocity' in cfg.rewards:
            cfg.rewards['track_linear_velocity'].weight = 4.0
    if os.environ.get('OPENMOTION_TRAIN_FORWARD_ONLY') == '1':
        # Learnability-first curriculum: forward only, no lateral/turn command and no
        # command curriculum expansion until the body can sustain forward episodes.
        twist.ranges.lin_vel_x = (0.10, 0.35)
        if os.environ.get('OPENMOTION_TRAIN_FORWARD_FIXED') == '1':
            twist.ranges.lin_vel_x = (0.30, 0.30)
        twist.ranges.lin_vel_y = (0.0, 0.0)
        twist.ranges.ang_vel_z = (0.0, 0.0)
        twist.ranges.heading = (0.0, 0.0)
        if hasattr(twist, 'rel_standing_envs'):
            twist.rel_standing_envs = 0.0
        if hasattr(twist, 'rel_heading_envs'):
            twist.rel_heading_envs = 0.0
        cfg.curriculum.pop('command_vel', None)
        if 'track_linear_velocity' in cfg.rewards:
            cfg.rewards['track_linear_velocity'].weight = 8.0
    if os.environ.get('OPENMOTION_TRAIN_FIXED_COMMAND') == '1':
        # Training protocol for the failed N1 standing local optimum: disable the
        # command curriculum (it expands to ±2/3 m/s within a few iterations) and use a
        # single fixed forward command. This is a research protocol, not the default task.
        twist.ranges.lin_vel_x = (0.30, 0.30)
        twist.ranges.lin_vel_y = (0.0, 0.0)
        twist.ranges.ang_vel_z = (0.0, 0.0)
        twist.ranges.heading = (0.0, 0.0)
        if hasattr(twist, 'rel_standing_envs'):
            twist.rel_standing_envs = 0.0
        if hasattr(twist, 'rel_heading_envs'):
            twist.rel_heading_envs = 0.0
        cfg.curriculum.pop('command_vel', None)
        if 'track_linear_velocity' in cfg.rewards:
            cfg.rewards['track_linear_velocity'].weight = 4.0

    for reward_name in ('foot_clearance', 'foot_slip'):
        cfg.rewards[reward_name].params['asset_cfg'].site_names = spec.foot_sites
    for reward_name in ('upright', 'body_ang_vel'):
        cfg.rewards[reward_name].params['asset_cfg'].body_names = (trunk,)
    cfg.rewards['pose'].params['std_standing'] = {'.*': 0.05}
    cfg.rewards['pose'].params['std_walking'] = _std_dict(summary['joints'])
    cfg.rewards['pose'].params['std_running'] = _std_dict_running(summary['joints'])
    cfg.rewards['body_ang_vel'].weight = -0.05
    cfg.rewards['angular_momentum'].weight = -0.02
    cfg.rewards['air_time'].weight = 0.0
    cfg.rewards['self_collisions'] = RewardTermCfg(
        func=velocity_mdp.self_collision_cost, weight=-1.0,
        params={'sensor_name': self_collision_cfg.name, 'force_threshold': 10.0})
    _ = EventTermCfg

    if play:
        cfg.episode_length_s = int(1e9)
        cfg.observations['actor'].enable_corruption = False
        cfg.events.pop('push_robot', None)
        cfg.terminations.pop('out_of_terrain_bounds', None)
        cfg.curriculum = {}
        if cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None:
            cfg.scene.terrain.terrain_generator.curriculum = False
            cfg.scene.terrain.terrain_generator.num_cols = 5
            cfg.scene.terrain.terrain_generator.num_rows = 5
            cfg.scene.terrain.terrain_generator.border_width = 10.0
    return cfg


def register_biped_tasks(spec: BipedSpec, root: Path):
    """Register ``<Label>-Rough`` and ``<Label>-Flat`` velocity tasks."""
    from mjlab.tasks.registry import register_mjlab_task
    from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner
    from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

    runner_cfg = RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(hidden_dims=(512, 256, 128), activation='elu', obs_normalization=True,
                            distribution_cfg={'class_name': 'GaussianDistribution',
                                              'init_std': 1.0, 'std_type': 'scalar'}),
        critic=RslRlModelCfg(hidden_dims=(512, 256, 128), activation='elu', obs_normalization=True),
        algorithm=RslRlPpoAlgorithmCfg(value_loss_coef=1.0, use_clipped_value_loss=True,
                                       clip_param=0.2, entropy_coef=0.01, num_learning_epochs=5,
                                       num_mini_batches=4, learning_rate=1.0e-3, schedule='adaptive',
                                       gamma=0.99, lam=0.95, desired_kl=0.01, max_grad_norm=1.0),
        experiment_name=f'{spec.key}_velocity', save_interval=50, num_steps_per_env=24,
        max_iterations=30_000)

    rough = build_env_cfg(spec, root, play=False)
    flat = build_env_cfg(spec, root, play=False)
    assert flat.scene.terrain is not None
    flat.scene.terrain.terrain_type = 'plane'
    flat.scene.terrain.terrain_generator = None
    # A flat task has no terrain generator, so the terrain-level curriculum and the
    # out-of-terrain termination must not be scheduled (mjlab asserts on reset otherwise).
    if flat.curriculum:
        flat.curriculum.pop('terrain_levels', None)
    flat.terminations.pop('out_of_terrain_bounds', None)
    # The play configuration must be built from the same flat task semantics; using the
    # generic play config would silently evaluate on rough terrain with a terrain generator.
    flat_play = build_env_cfg(spec, root, play=True)
    assert flat_play.scene.terrain is not None
    flat_play.scene.terrain.terrain_type = 'plane'
    flat_play.scene.terrain.terrain_generator = None
    if flat_play.curriculum:
        flat_play.curriculum.pop('terrain_levels', None)
    flat_play.terminations.pop('out_of_terrain_bounds', None)
    register_mjlab_task(task_id=f'OpenMotion-{spec.label}-Rough', env_cfg=rough,
                        play_env_cfg=build_env_cfg(spec, root, play=True),
                        rl_cfg=runner_cfg, runner_cls=VelocityOnPolicyRunner)
    register_mjlab_task(task_id=f'OpenMotion-{spec.label}-Flat', env_cfg=flat,
                        play_env_cfg=flat_play,
                        rl_cfg=runner_cfg, runner_cls=VelocityOnPolicyRunner)
    return [f'OpenMotion-{spec.label}-Rough', f'OpenMotion-{spec.label}-Flat']

