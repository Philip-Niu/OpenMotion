#!/usr/bin/env python3
"""Evaluate an mjlab-trained terrain-aware velocity policy on the hard course.

Deployment follows the exact contract recorded by the mjlab run, not an
approximation:

* actor observation, in manager order:
  ``[base_lin_vel(3), base_ang_vel(3), projected_gravity(3), joint_pos_rel(29),
  joint_vel_rel(29), last_action(29), command(3), height_scan(187)]``
* inference at 50 Hz with a 0.005 s physics step and four physics steps per
  policy step (mjlab ``decimation=4``);
* MuJoCo Newton solver with the positions actuators exported by mjlab, so the
  position servo (``gainprm``/``biasprm``) is the one the policy was trained on;
* height scan reproduced with MuJoCo ray casting: a 1.6 x 1.0 m grid at 0.1 m
  resolution (17 x 11 = 187 rays) on the pelvis, yaw aligned, pointing straight
  down. A ray reports ``min(distance, 5) / 5`` and a miss reports ``1.0``,
  matching mjlab's ``height_scan`` term.

Two information privileges are explicit and logged with every record: the
velocity command comes from a centerline follower that reads the simulator root
state (same layer as the v3 runner), and the policy consumes the base linear
velocity from the model's own velocimeter sensor, which on hardware requires a
state estimator.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
import traceback
from pathlib import Path
import sys

os.environ.setdefault('OMP_NUM_THREADS', '1')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from openmotion.bench.reset import apply_stochastic_reset, reset_state_hash  # noqa: E402
from openmotion.bench.seed_policy import get_seed_policy, seed_policy_digest  # noqa: E402

PREFIX = 'robot/'
ROOT_BODY = 'robot/pelvis'
IMU_LIN_VEL = 'robot/imu_lin_vel'
IMU_ANG_VEL = 'robot/imu_ang_vel'
SIM_DT = 0.005
DECIMATION = 4
RAY_SIZE = (1.6, 1.0)
RAY_RESOLUTION = 0.1
RAY_MAX_DISTANCE = 5.0
DEFAULT_MODEL = ROOT / '.cache' / 'openmotion' / 'mjlab_g1' / 'scene.xml'

# mjlab MujocoCfg defaults plus the G1 rough environment's timestep override.
SIM_OPTIONS = {'integrator': 'implicitfast', 'cone': 'pyramidal', 'solver': 'newton',
               'iterations': 100, 'ls_iterations': 50, 'impratio': 1.0, 'timestep': SIM_DT}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, default=lambda o: o.tolist()
                               if isinstance(o, np.ndarray) else float(o)
                               if isinstance(o, np.generic) else str(o), allow_nan=False) + '\n',
                    encoding='utf8')


def apply_sim_options(model):
    model.opt.timestep = SIM_OPTIONS['timestep']
    model.opt.integrator = getattr(mujoco.mjtIntegrator, 'mjINT_' + SIM_OPTIONS['integrator'].upper())
    model.opt.cone = getattr(mujoco.mjtCone, 'mjCONE_' + SIM_OPTIONS['cone'].upper())
    model.opt.solver = getattr(mujoco.mjtSolver, 'mjSOL_' + SIM_OPTIONS['solver'].upper())
    model.opt.iterations = SIM_OPTIONS['iterations']
    model.opt.ls_iterations = SIM_OPTIONS['ls_iterations']
    model.opt.impratio = SIM_OPTIONS['impratio']
    if hasattr(model.opt, 'ccd_iterations'):
        model.opt.ccd_iterations = 500


def joint_order(model):
    """Model joint order excluding the floating base, i.e. the action order."""
    names = []
    for joint in range(model.njnt):
        if model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_FREE:
            continue
        names.append(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint))
    return names


def ray_grid():
    x = np.arange(-RAY_SIZE[0] / 2, RAY_SIZE[0] / 2 + RAY_RESOLUTION * 0.5, RAY_RESOLUTION)
    y = np.arange(-RAY_SIZE[1] / 2, RAY_SIZE[1] / 2 + RAY_RESOLUTION * 0.5, RAY_RESOLUTION)
    grid_x, grid_y = np.meshgrid(x, y, indexing='xy')
    return np.stack([grid_x.flatten(), grid_y.flatten()], axis=1)


class MjlabPolicy:
    """Height-scan conditioned velocity policy exported from an mjlab run."""

    def __init__(self, onnx_path: Path, model: mujoco.MjModel, command_hz=50.0,
                 fake_linear_velocity=None):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(onnx_path), options,
                                            providers=['CPUExecutionProvider'])
        shape = self.session.get_inputs()[0].shape
        self.expected_obs = int(shape[-1])
        self.action_dim = int(self.session.get_outputs()[0].shape[-1])
        # mjlab's flat velocity task observes proprioception and the command only
        # (99 dims); its rough tasks add a 187-ray height scan (286 dims). The
        # observation is assembled from the policy's declared width so a blind
        # policy is measured as blind instead of being fed a scan it never saw.
        self.uses_height_scan = self.expected_obs == 286
        if self.expected_obs not in (99, 286):
            raise ValueError(f'Unsupported actor observation width {self.expected_obs}; '
                             f'expected 99 (blind) or 286 (height scan)')
        self.joint_names = joint_order(model)
        if len(self.joint_names) != self.action_dim:
            raise ValueError(f'Action dimension {self.action_dim} != model joints {len(self.joint_names)}')
        self.default_qpos = np.zeros(self.action_dim)
        for index, name in enumerate(self.joint_names):
            joint = model.joint(name).id
            self.default_qpos[index] = model.key_qpos[0, model.jnt_qposadr[joint]]
        from mjlab.asset_zoo.robots import G1_ACTION_SCALE
        import re
        compiled = [(re.compile(pattern), value) for pattern, value in G1_ACTION_SCALE.items()]
        self.action_scale = np.ones(self.action_dim)
        matched = np.zeros(self.action_dim, dtype=int)
        for pattern, value in compiled:
            for index, name in enumerate(self.joint_names):
                if pattern.fullmatch(name.removeprefix(PREFIX)):
                    self.action_scale[index] = value
                    matched[index] += 1
        if not np.all(matched == 1):
            unmatched = [name for name, count in zip(self.joint_names, matched) if count != 1]
            raise ValueError(f'Action scale must match each joint exactly once: {unmatched}')
        self.grid = ray_grid()
        self.pelvis = model.body(ROOT_BODY).id
        self.lin_adr = model.sensor(IMU_LIN_VEL).adr[0]
        self.ang_adr = model.sensor(IMU_ANG_VEL).adr[0]
        # ``data.ctrl`` is ordered by actuator, which is not the joint order the
        # policy emits: the exported G1 XML groups the actuators arms-first.
        # Map every policy joint to its actuator index once, at construction.
        joint_to_actuator = {}
        for actuator in range(model.nu):
            joint_to_actuator[int(model.actuator_trnid[actuator, 0])] = actuator
        try:
            self.ctrl_index = np.array([joint_to_actuator[model.joint(name).id]
                                        for name in self.joint_names], dtype=int)
        except KeyError as exc:
            raise ValueError(f'Joint without an actuator, cannot deploy: {exc}') from exc
        if len(set(self.ctrl_index.tolist())) != self.action_dim:
            raise ValueError('Actuator mapping is not one-to-one with the action vector')
        self.last_action = np.zeros(self.action_dim, dtype=np.float32)
        self.action_log = []
        self.command = np.zeros(3, dtype=np.float32)
        # Diagnostic channel probe: a constant offset injected into the observed
        # base linear velocity. A correctly wired policy reacts by moving to
        # cancel the fake velocity, which pins down the channel's sign.
        self.fake_linear_velocity = (None if fake_linear_velocity is None
                                     else np.asarray(fake_linear_velocity, dtype=np.float32))
        self.control_dt = 1.0 / command_hz
        self._next_t = -np.inf
        self.inference_count = 0
        self.provenance = {
            'controller': 'mjlab velocity policy (terrain-aware)',
            'onnx_path': str(onnx_path), 'onnx_sha256': digest(onnx_path),
            'observation': 'base_lin_vel, base_ang_vel, projected_gravity, joint_pos_rel, '
                           'joint_vel_rel, last_action, command, height_scan(187)',
            'observation_dim': self.expected_obs,
            'terrain_perception': ('height scan, 187 rays' if self.uses_height_scan
                                   else 'none: blind proprioceptive policy'),
            'height_scan': 'pelvis grid 1.6x1.0 m, 0.1 m resolution, yaw aligned, '
                           'min(dist,5)/5, miss=1.0',
            'control_hz': command_hz, 'physics_dt_s': SIM_DT, 'decimation': DECIMATION,
            'action_contract': 'q_des = q_default + action_scale * a on exported position actuators',
            'privileges': ['simulator root state for the centerline velocity command',
                           'base linear velocity from the model velocimeter sensor'],
        }

    def set_command(self, command):
        command = np.asarray(command, dtype=np.float32).reshape(3)
        if not np.isfinite(command).all():
            raise ValueError('Command must be finite')
        self.command = command

    def reset(self):
        self.last_action[:] = 0.
        self._next_t = -np.inf
        self.inference_count = 0

    def height_scan(self, model, data):
        pelvis_pos = data.xpos[self.pelvis]
        rotation = data.xmat[self.pelvis].reshape(3, 3)
        yaw = math.atan2(rotation[1, 0], rotation[0, 0])
        cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)
        origin = np.array([pelvis_pos[0], pelvis_pos[1], pelvis_pos[2]])
        direction = np.array([0., 0., -1.])
        geom_id = np.zeros(1, dtype=np.int32)
        values = np.empty(self.grid.shape[0], dtype=np.float32)
        for index, (dx, dy) in enumerate(self.grid):
            point = np.array([origin[0] + cos_yaw * dx - sin_yaw * dy,
                              origin[1] + sin_yaw * dx + cos_yaw * dy,
                              origin[2]])
            distance = mujoco.mj_ray(model, data, point, direction, None, 1, self.pelvis, geom_id)
            values[index] = RAY_MAX_DISTANCE if distance < 0 or distance > RAY_MAX_DISTANCE else distance
        return values / RAY_MAX_DISTANCE

    def observation(self, model, data):
        gravity = data.xmat[self.pelvis].reshape(3, 3).T @ np.array([0., 0., -1.])
        joint_pos = np.array([data.qpos[model.jnt_qposadr[model.joint(name).id]]
                              for name in self.joint_names])
        joint_vel = np.array([data.qvel[model.jnt_dofadr[model.joint(name).id]]
                              for name in self.joint_names])
        linear_velocity = np.asarray(data.sensordata[self.lin_adr:self.lin_adr + 3], dtype=np.float32)
        if self.fake_linear_velocity is not None:
            linear_velocity = linear_velocity + self.fake_linear_velocity
        blocks = [
            linear_velocity,
            data.sensordata[self.ang_adr:self.ang_adr + 3],
            gravity,
            joint_pos - self.default_qpos,
            joint_vel,
            self.last_action,
            self.command,
        ]
        if self.uses_height_scan:
            blocks.append(self.height_scan(model, data))
        observation = np.concatenate(blocks).astype(np.float32)
        if observation.shape != (self.expected_obs,):
            raise ValueError(f'Observation {observation.shape} != declared {self.expected_obs}')
        return observation

    def act(self, model, data):
        """Infer once and write the actuator-space position target.

        The caller owns the 50 Hz decimation.
        """
        observation = self.observation(model, data)
        action = self.session.run(None, {self.session.get_inputs()[0].name:
                                         observation.reshape(1, -1)})[0].reshape(-1)
        if not np.isfinite(action).all():
            raise FloatingPointError('Policy returned a non-finite action')
        self.last_action = np.clip(action, -100., 100.).astype(np.float32)
        self.inference_count += 1
        if self.inference_count <= 3 or self.inference_count % 100 == 0:
            self.action_log.append({
                'inference': self.inference_count,
                'raw_action_absmax': float(np.abs(self.last_action).max()),
                'raw_action_absmean': float(np.abs(self.last_action).mean()),
                'command': self.command.tolist(),
                'obs_lin_vel': observation[0:3].tolist(),
                'obs_ang_vel': observation[3:6].tolist(),
                'obs_gravity': observation[6:9].tolist(),
                'obs_command': observation[96:99].tolist(),
                'obs_scan_mean': (float(observation[99:].mean())
                                  if observation.shape[0] > 99 else None),
            })
        joint_target = self.default_qpos + self.action_scale * self.last_action
        data.ctrl[self.ctrl_index] = joint_target
        return joint_target


def spawn_clearance(model, data, scene):
    native_count = scene['native_dimensions']['nbody']
    environment = set(scene['environment_geom_ids'])
    lift = 0.
    for _ in range(6):
        mujoco.mj_forward(model, data)
        distances = []
        for contact in data.contact:
            first, second = int(contact.geom1), int(contact.geom2)
            if ((first in environment and 0 < int(model.geom_bodyid[second]) < native_count) or
                    (second in environment and 0 < int(model.geom_bodyid[first]) < native_count)):
                distances.append(float(contact.dist))
        minimum = min(distances, default=.002)
        if minimum >= .002 - 1e-7:
            break
        delta = .002 - minimum
        data.qpos[2] += delta
        lift += delta
        mujoco.mj_forward(model, data)
    return {'method': 'deterministic initial root-z contact clearance', 'lift_m': lift, 'clearance_m': .002}


def trial(model_path, onnx_path, level, dest, horizon, speed_froude, goal_default=7.0,
          zero_command=False, fake_linear_velocity=None, heading_correction=True,
          seed=1000, seed_policy_id='deterministic_reset_v1',
          joint_noise_std_rad=None):
    from openmotion.bench.showcase_hard_course import create_arena, apply_motion, support_height, LEVELS
    from openmotion.sim.terrain_contacts import floor_geom_names  # noqa: F401  (contract check)
    slug = LEVELS[level - 1] if isinstance(level, int) else level
    level_index = LEVELS.index(slug) + 1
    policy_suffix = '' if seed_policy_id == 'deterministic_reset_v1' else f'__sp-{seed_policy_id}'
    identifier = f'mjlab_g1__mjlab_velocity__L{level_index:02d}__s{seed}{policy_suffix}'
    record_path = dest / 'runs' / f'{identifier}.json'
    if record_path.is_file():
        return json.loads(record_path.read_text(encoding='utf8'))
    row = {'id': identifier, 'robot': 'unitree_g1_mjlab', 'robot_name': 'Unitree G1 (mjlab)',
           'method': 'mjlab_velocity', 'terrain': f'L{level_index:02d}', 'level': level_index,
           'seed': seed, 'status': 'error', 'success': None,
           'duration_requested_s': horizon, 'command_froude': speed_froude}
    start_clock = time.perf_counter()
    try:
        base = mujoco.MjModel.from_xml_path(str(model_path))
        H = float(base.key_qpos[0, 2])
        if not np.isfinite(H) or H <= 0:
            raise ValueError('Keyframe does not define a positive pelvis height')
        origin = np.zeros(2)
        model, scene = create_arena(model_path, H, origin, slug)
        apply_sim_options(model)
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, 0)
        policy_record = get_seed_policy(seed_policy_id)
        if seed_policy_id == 'stochastic_reset_v1':
            if joint_noise_std_rad is None:
                raise ValueError('stochastic_reset_v1 requires --joint-noise-std')
            reset_randomization = apply_stochastic_reset(
                model, data, seed=seed, joint_noise_std_rad=joint_noise_std_rad)
        elif seed_policy_id == 'deterministic_reset_v1':
            if joint_noise_std_rad not in (None, 0, 0.0):
                raise ValueError('deterministic_reset_v1 requires zero joint noise')
            reset_randomization = {
                'mode': 'deterministic_reset', 'seed': int(seed),
                'joint_noise_std_rad': 0.0, 'base_pose': 'fixed keyframe',
                'joint_velocity': 'keyframe', 'disturbance': 'none',
                'terrain_randomization': 'fixed geometry',
            }
        else:
            raise ValueError(f'unsupported seed policy {seed_policy_id!r}')
        apply_motion(model, data, scene, 0.)
        row['spawn_adaptation'] = spawn_clearance(model, data, scene)
        policy = MjlabPolicy(onnx_path, model, fake_linear_velocity=fake_linear_velocity)
        policy.reset()
        command = speed_froude * math.sqrt(9.81 * H)
        policy.set_command([command, 0., 0.])
        apply_motion(model, data, scene, 0.)
        mujoco.mj_forward(model, data)
        reset_hash = reset_state_hash(data)
        row['seed_policy_id'] = seed_policy_id
        row['seed_policy_sha256'] = seed_policy_digest(policy_record)
        row['reset_randomization'] = reset_randomization
        row['reset_state_hash'] = reset_hash
        goal = float(scene['goal_heights'])
        pelvis = policy.pelvis
        initial = data.qpos.copy()
        initial_pos = data.xpos[pelvis].copy()
        initial_mocap_pos, initial_mocap_quat = data.mocap_pos.copy(), data.mocap_quat.copy()
        native_count = int(scene['native_dimensions']['nbody'])
        render_height = max([H] + [float(data.geom_xpos[g, 2] + model.geom_rbound[g])
                                   for g in range(model.ngeom)
                                   if 0 < int(model.geom_bodyid[g]) < native_count])
        # The renderer locates the exact saved model by the deterministic
        # naming contract; stochastic cohorts add their policy suffix.
        model_file = dest / 'models' / f"{row['robot']}__{row['terrain']}__s{row['seed']}{policy_suffix}.mjb"
        mujoco.mj_saveModel(model, str(model_file))
        saved = {key: [] for key in ('time_s', 'qpos', 'qvel', 'base_pos', 'mocap_pos', 'mocap_quat',
                                     'action_ctrl', 'tilt', 'velocity_world', 'command_vxywz', 'height_scan')}
        stride = round(DECIMATION)
        start_time = float(data.time)
        fall = False
        success = False
        reason = 'timeout'
        max_tilt = 0.
        max_lateral = 0.
        actual_command = np.array([command, 0., 0.])
        steps = round(horizon / SIM_DT)
        for step in range(steps):
            t = float(data.time) - start_time
            apply_motion(model, data, scene, t)
            if step % stride == 0:
                if step > 0 and not zero_command and heading_correction:
                    position = data.xpos[pelvis]
                    rotation = data.xmat[pelvis].reshape(3, 3)
                    yaw = math.atan2(rotation[1, 0], rotation[0, 0])
                    desired = math.atan2(-(float(position[1]) - origin[1]), 1.5 * H)
                    error = (desired - yaw + math.pi) % (2 * math.pi) - math.pi
                    actual_command = np.array([command * max(.35, math.cos(error)), 0.,
                                               float(np.clip(1.5 * error, -.6, .6))])
                    policy.set_command(actual_command)
                policy.act(model, data)
            mujoco.mj_step(model, data)
            t = float(data.time) - start_time
            if any(data.warning[int(w)].number for w in (mujoco.mjtWarning.mjWARN_BADQPOS,
                                                        mujoco.mjtWarning.mjWARN_BADQVEL,
                                                        mujoco.mjtWarning.mjWARN_BADQACC)):
                raise FloatingPointError('MuJoCo reported numerical instability')
            apply_motion(model, data, scene, t)
            mujoco.mj_forward(model, data)
            position = data.xpos[pelvis].copy()
            rotation = data.xmat[pelvis].reshape(3, 3)
            tilt = math.acos(float(np.clip(rotation[2, 2], -1, 1)))
            max_tilt = max(max_tilt, tilt)
            max_lateral = max(max_lateral, abs(float(position[1] - origin[1])) / H)
            ground = float(support_height(scene, float(position[0]), float(position[1]), t))
            receiver_ids = set(scene.get('receiver_geom_ids', []))
            receiver_contact = any(
                contact.dist <= 0 and ((int(contact.geom1) in receiver_ids and
                                        0 < int(model.geom_bodyid[contact.geom2]) < native_count) or
                                       (int(contact.geom2) in receiver_ids and
                                        0 < int(model.geom_bodyid[contact.geom1]) < native_count))
                for contact in data.contact)
            fall = bool(receiver_contact or tilt > 1.0 or position[2] - ground < .42 * H or
                        position[2] < initial_pos[2] - .65 * H)
            success = bool(not fall and position[0] >= origin[0] + goal * H and
                           abs(position[1] - origin[1]) <= H)
            terminal = fall or success or step + 1 == steps
            if (step + 1) % stride == 0 or terminal:
                velocity = np.zeros(6)
                mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, pelvis, velocity, 0)
                values = [t, data.qpos.copy(), data.qvel.copy(), position, data.mocap_pos.copy(),
                          data.mocap_quat.copy(), data.ctrl.copy(), tilt, velocity[3:].copy(),
                          actual_command.copy(), policy.height_scan(model, data)]
                for key, value in zip(saved, values):
                    saved[key].append(value)
            if not np.isfinite(data.qpos).all():
                raise FloatingPointError('Non-finite state')
            if terminal:
                reason = 'goal_reached' if success else ('receiver_contact' if receiver_contact
                                                         else ('fall' if fall else 'timeout'))
                break
        trace = dest / 'traces' / f'{identifier}.npz'
        np.savez_compressed(trace, **{key: np.asarray(value) for key, value in saved.items()},
                            initial_qpos=initial, initial_mocap_pos=initial_mocap_pos,
                            initial_mocap_quat=initial_mocap_quat,
                            seed=np.asarray(seed, dtype=np.int64),
                            reset_state_hash=np.asarray(reset_hash))
        row.update(status='completed', success=success, fell=fall, termination_reason=reason,
                   survived_s=saved['time_s'][-1], height_m=H, render_height_m=render_height,
                   command_mps=command, forward_heights=float((position[0] - origin[0]) / H),
                   goal_heights=goal, max_lateral_heights=max_lateral, max_tilt_rad=max_tilt,
                   physics_dt_s=float(model.opt.timestep), session_dt_s=SIM_DT,
                   root_body_name=ROOT_BODY, scene=scene,
                   model_path=str(model_path), compiled_model_sha256=digest(model_file),
                   trace=str(trace.relative_to(dest)), trace_sha256=digest(trace),
                   controller_provenance=policy.provenance,
                   inference_count=policy.inference_count,
                   action_log=policy.action_log[:8])
        row['route_follower'] = {'enabled': True, 'input': 'simulator world root position and heading',
                                'desired_centerline_y_m': 0., 'lookahead_H': 1.5, 'yaw_gain': 1.5,
                                'yaw_limit_rad_s': .6, 'update_hz': 1 / (stride * SIM_DT),
                                'note': 'identical layer to the v3 runner'}
    except Exception as exc:  # noqa: BLE001 - record every failure in the cohort
        row.update(error=f'{type(exc).__name__}: {exc}', error_traceback=traceback.format_exc())
    row['wall_s'] = time.perf_counter() - start_clock
    write_json(record_path, row)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--levels', default='1,2,3,4,5,6,7,8,9,10')
    parser.add_argument('--duration', type=float, default=30.)
    parser.add_argument('--speed-scale', type=float, default=.16)
    parser.add_argument('--seed', type=int, default=1000,
                        help='integer seed interpreted by the selected reset policy')
    parser.add_argument('--seed-policy', choices=('deterministic_reset_v1', 'stochastic_reset_v1'),
                        default='deterministic_reset_v1',
                        help='versioned reset semantics; stochastic mode requires --joint-noise-std')
    parser.add_argument('--joint-noise-std', type=float, default=None,
                        help='stochastic reset Gaussian joint position noise in radians')
    parser.add_argument('--onnx', type=Path, default=None)
    parser.add_argument('--model', type=Path, default=DEFAULT_MODEL)
    parser.add_argument('--zero-command', action='store_true')
    parser.add_argument('--no-heading-correction', action='store_true',
                        help='Hold the command constant instead of steering toward the centreline')
    parser.add_argument('--fake-lin-vel', type=float, default=None,
                        help='Diagnostic: add this forward velocity to the observed base velocity')
    args = parser.parse_args()
    if args.seed_policy == 'stochastic_reset_v1' and args.joint_noise_std is None:
        parser.error('--joint-noise-std is required with stochastic_reset_v1')
    if args.seed_policy == 'deterministic_reset_v1' and args.joint_noise_std not in (None, 0, 0.0):
        parser.error('--joint-noise-std must be zero with deterministic_reset_v1')
    output = args.output.resolve()
    for sub in ('runs', 'models', 'traces'):
        (output / sub).mkdir(parents=True, exist_ok=True)
    onnx = args.onnx or (ROOT / 'checkpoints' / 'mjlab' / 'g1_rough_4096.onnx')
    levels = [int(item) for item in args.levels.split(',')]
    manifest = {'schema': 1, 'role': 'hard_course_candidate',
                'arena_profile': 'hard_course_v3_native_contacts',
                'policy': str(onnx), 'policy_sha256': digest(onnx),
                'model': str(args.model), 'model_sha256': digest(args.model),
                'levels': levels, 'requested': len(levels), 'seed': args.seed,
                'seed_semantics': 'deterministic reset and fixed geometry; seed is a provenance label only',
                'duration_s': args.duration, 'command_froude': args.speed_scale,
                'zero_command': args.zero_command,
                'heading_correction': not args.no_heading_correction,
                'success': 'reach the course goal distance within horizon, no fall, lateral within 1 H',
                'sim_options': SIM_OPTIONS,
                'source_sha256': {str(path.relative_to(ROOT)): digest(path) for path in
                                  (Path(__file__), ROOT / 'openmotion/bench/showcase_hard_course.py',
                                   ROOT / 'openmotion/bench/arena_builder.py')}}
    # Keep the historical deterministic manifest byte-for-byte compatible.
    # Stochastic cohorts opt into an additive, fully explicit reset contract.
    if args.seed_policy == 'stochastic_reset_v1':
        manifest.update({
            'seed_semantics': ('stochastic joint reset with fixed base pose, zero joint velocity, '
                               'fixed geometry and no external disturbance'),
            'seed_policy_id': args.seed_policy,
            'seed_policy_sha256': seed_policy_digest(get_seed_policy(args.seed_policy)),
            'joint_noise_std_rad': float(args.joint_noise_std),
        })
    manifest_path = output / 'manifest.json'
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding='utf8')) != manifest:
            raise ValueError('Frozen output differs; use a new cohort, never overwrite')
    else:
        write_json(manifest_path, manifest)
    summary = {'requested': 0, 'completed': 0, 'success': 0, 'errors': 0, 'run_ids': []}
    for level in levels:
        fake = None if args.fake_lin_vel is None else [args.fake_lin_vel, 0., 0.]
        row = trial(args.model, onnx, level, output, args.duration, args.speed_scale,
                    zero_command=args.zero_command, fake_linear_velocity=fake,
                    heading_correction=not args.no_heading_correction, seed=args.seed,
                    seed_policy_id=args.seed_policy,
                    joint_noise_std_rad=args.joint_noise_std)
        summary['requested'] += 1
        summary['completed'] += row['status'] == 'completed'
        summary['success'] += row.get('success') is True
        summary['errors'] += row['status'] == 'error'
        summary['run_ids'].append(row['id'])
        print(f"L{level:02d} {row['status']} {row.get('termination_reason', row.get('error'))} "
              f"fwd={row.get('forward_heights', float('nan')):.2f}H ", flush=True)
    write_json(output / 'summary.json', summary)


if __name__ == '__main__':
    main()


