"""Post-process the G1 centroidal-MPC ROS recording into an honest native trace.

The raw recorder did not fill joint velocities or contact flags, and its
physics_step alias was not meaningful. This tool derives qvel by finite
difference and foot contact from ankle-link height, writes trace-v2 with
protocol/deployment/code identity, and records the flat task result. It does not
upgrade this native MPC run to a common-protocol candidate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from openmotion.bench import champion_contract_v2 as cc
from openmotion.bench import run_identity as ri
from openmotion.bench import trace_v2

BODY = 'unitree_g1'
DEPLOYMENT_ID = 'g1_centroidal_mpc_native_v1'
CONTACT_THRESHOLD_M = 0.045


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _quat_omega(q, dt):
    """Approximate body angular velocity from consecutive wxyz quaternions."""
    q = np.asarray(q, dtype=float)
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    omega = np.zeros((len(q), 3), dtype=float)
    for i in range(1, len(q)):
        q0 = q[i - 1]
        q1 = q[i]
        if np.dot(q0, q1) < 0:
            q1 = -q1
        # relative rotation q1 * conj(q0)
        w0, v0 = q0[0], q0[1:]
        w1, v1 = q1[0], q1[1:]
        rel_w = w1 * w0 + np.dot(v1, v0)
        rel_v = w0 * v1 - w1 * v0 - np.cross(v1, v0)
        norm = np.linalg.norm(np.r_[rel_w, rel_v])
        if norm > 0:
            rel_w, rel_v = rel_w / norm, rel_v / norm
        angle = 2 * np.arctan2(np.linalg.norm(rel_v), rel_w)
        axis = rel_v / max(np.linalg.norm(rel_v), 1e-12)
        omega[i] = axis * angle / max(dt[i], 1e-9)
    omega[0] = omega[1] if len(omega) > 1 else 0
    return omega


def _protocol(task: str, command: float, horizon: float) -> dict:
    gates = {'max_tilt_rad': 0.8, 'max_lateral_H': 1.0,
             'flat_min_speed_fraction': 0.5, 'flat_relative_rmse': 0.35,
             'stop_speed_fraction': 0.15, 'restart_forward_H': 1.5,
             'stop_go_final_speed_fraction': 0.5}
    goal = 2.0
    doc = {
        'protocol_id': f'native-mpc-g1-{task}-command300-v1',
        'status': 'frozen',
        'frozen_utc': '2026-11-30T00:00:00Z',
        'native_backend': 'g1_centroidal_mpc',
        'tasks': {task: {'gates': gates, 'duration_s': horizon,
                         'goal_H': goal, 'command_mps': command}},
    }
    doc['protocol_sha256'] = cc.canonical_protocol_digest(doc)
    return doc


def _deployment(xml: Path, raw: Path, task: str, command: float) -> dict:
    config = {
        'backend': 'g1_centroidal_mpc_mujoco',
        'adapter_sha256': _sha(Path(__file__).resolve()),
        'task': task,
        'command_mps': command,
        'contact_source': 'ankle_link_height_threshold',
        'contact_threshold_m': CONTACT_THRESHOLD_M,
        'qvel_source': 'finite_difference',
        'raw_recording_sha256': _sha(raw),
    }
    return {
        'deployment_id': DEPLOYMENT_ID,
        'body_id': BODY,
        'method': 'g1_centroidal_mpc',
        'algorithm_id': 'g1_centroidal_mpc',
        'family': 'model_optimization',
        'backend': 'g1_centroidal_mpc',
        'controller_implementation': 'manumerous_wb_humanoid_mpc_6fb34bb',
        'policy_not_applicable': True,
        'checkpoint_sha256': 'not_applicable',
        'config_sha256': ri.canonical_sha256(config),
        'model_sha256': _sha(xml),
        'resources': [
            {'key': 'mpc:xml', 'role': 'model_xml', 'path': str(xml),
             'sha256': _sha(xml), 'size': xml.stat().st_size},
            {'key': 'mpc:raw_recording', 'role': 'raw_recording', 'path': str(raw),
             'sha256': _sha(raw), 'size': raw.stat().st_size},
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--npz', required=True)
    ap.add_argument('--xml', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--task', choices=('flat_tracking', 'stop_go'),
                    default='flat_tracking')
    ap.add_argument('--command', type=float, default=0.30)
    ap.add_argument('--seed', type=int, default=9001)
    args = ap.parse_args()
    raw = Path(args.npz)
    xml = Path(args.xml)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    with np.load(raw, allow_pickle=False) as z:
        time_s = np.asarray(z['time_s'], dtype=float)
        root = np.asarray(z['root'], dtype=float)
        quat = np.asarray(z['quat_wxyz'], dtype=float)
        qpos = np.asarray(z['qpos'], dtype=float)
        action = np.asarray(z['action'], dtype=float)
        requested = np.asarray(z['requested_command'], dtype=float)
        applied = np.asarray(z['applied_command'], dtype=float)
        consumed = np.asarray(z['consumed_command'], dtype=float)
    dt = np.diff(time_s)
    if np.any(dt <= 0):
        raise ValueError('time_s must be strictly increasing')
    root_lin = np.gradient(root, time_s, axis=0)
    root_omega = _quat_omega(quat, np.r_[dt, dt[-1]])
    joint_vel = np.gradient(qpos[:, 7:], time_s, axis=0)
    qvel = np.concatenate([root_lin, root_omega, joint_vel], axis=1)
    model = mujoco.MjModel.from_xml_path(str(xml))
    data = mujoco.MjData(model)
    foot_ids = [model.body(name).id for name in
                ('left_ankle_roll_link', 'right_ankle_roll_link')]
    contacts = np.zeros((len(qpos), 2), dtype=bool)
    for i, row in enumerate(qpos):
        data.qpos[:] = row
        mujoco.mj_forward(model, data)
        contacts[i, 0] = float(data.xpos[foot_ids[0], 2]) < CONTACT_THRESHOLD_M
        contacts[i, 1] = float(data.xpos[foot_ids[1], 2]) < CONTACT_THRESHOLD_M
    protocol = _protocol(args.task, args.command, float(time_s[-1] - time_s[0]))
    deployment = _deployment(xml, raw, args.task, args.command)
    spec = {'schema': 'openmotion.native_mpc_trace_spec.v1', 'status': 'development',
            'split': 'development', 'backend': 'g1_centroidal_mpc',
            'bodies': [BODY], 'tasks': [args.task], 'seeds': [args.seed],
            'protocol': str(out / 'snapshot/protocol.json')}
    identity = ri.queue_identity(protocol, 'development', {BODY: deployment}, spec)
    snap = out / 'snapshot'
    snap.mkdir(parents=True, exist_ok=True)
    (snap / 'protocol.json').write_text(json.dumps(protocol, indent=2, sort_keys=True) + '\n',
                                        encoding='utf-8')
    (snap / 'deployment.json').write_text(
        json.dumps(ri.deployment_content(deployment), indent=2, sort_keys=True) + '\n',
        encoding='utf-8')
    (out / 'run_identity.json').write_text(json.dumps(identity, indent=2, sort_keys=True) + '\n',
                                           encoding='utf-8')
    key = ri.episode_key(identity, DEPLOYMENT_ID, args.task, args.seed)
    trace_path = out / 'episodes' / key / 'trace.v2.npz'
    initial_qpos = qpos[0].copy()
    initial_qvel = qvel[0].copy()
    metadata = {
        'task_id': args.task, 'deployment_id': DEPLOYMENT_ID,
        'episode_id': key, 'control_dt_s': float(np.median(dt)),
        'physics_dt_s': 0.001, 'horizon_s': float(time_s[-1] - time_s[0]),
        'initial_qpos_sha256': hashlib.sha256(initial_qpos.tobytes()).hexdigest(),
        'initial_qvel_sha256': hashlib.sha256(initial_qvel.tobytes()).hexdigest(),
        'protocol_sha256': protocol['protocol_sha256'],
        'deployment_sha256': ri.deployment_sha256(deployment),
        'code_sha256': identity['code_sha256'], 'split': 'development',
        'reset_seed': args.seed, 'qvel_source': 'finite_difference',
        'contact_source': 'ankle_link_height_threshold',
        'contact_threshold_m': CONTACT_THRESHOLD_M,
        'command_source': 'requested_only',
    }
    arrays = {
        'time_s': time_s, 'control_step': np.arange(len(time_s)),
        'physics_step': np.rint(time_s / 0.001).astype(int),
        'root': root, 'quat_wxyz': quat, 'qpos': qpos, 'qvel': qvel,
        'requested_command': requested, 'applied_command': applied,
        'consumed_command': consumed, 'action': action, 'contacts': contacts,
        'termination_flags': np.zeros((len(time_s), 1), dtype=bool),
        'initial_qpos': initial_qpos, 'initial_qvel': initial_qvel,
    }
    trace_v2.write_trace_v2(trace_path, arrays, metadata)
    check = trace_v2.validate_trace_v2(trace_path)
    if not check['ok']:
        raise ValueError('trace validation failed: ' + ','.join(check['problems']))
    forward = float(root[-1, 0] - root[0, 0])
    lateral = float(np.max(np.abs(root[:, 1] - root[0, 1])))
    tilt_roll = np.arctan2(2 * (quat[:, 0] * quat[:, 1] + quat[:, 2] * quat[:, 3]),
                           1 - 2 * (quat[:, 1] ** 2 + quat[:, 2] ** 2))
    tilt_pitch = np.arcsin(np.clip(2 * (quat[:, 0] * quat[:, 2] -
                                        quat[:, 3] * quat[:, 1]), -1, 1))
    max_tilt = float(np.max(np.hypot(tilt_roll, tilt_pitch)))
    speed = np.diff(root[:, 0]) / dt
    rmse = float(np.sqrt(np.mean((speed - args.command) ** 2)))
    mean_speed = forward / float(time_s[-1] - time_s[0])
    failures = []
    if forward / 0.79 < 2.0:
        failures.append('goal_progress')
    if max_tilt > 0.8:
        failures.append('tilt')
    if lateral / 0.79 > 1.0:
        failures.append('lateral')
    stop_speed = restart = final_error = None
    if args.task == 'flat_tracking':
        if mean_speed < 0.5 * args.command:
            failures.append('mean_speed')
        if rmse > 0.35 * args.command:
            failures.append('speed_error')
    else:
        stop_mask = (time_s[:-1] >= 5.0) & (time_s[:-1] < 9.0)
        stop_speed = (float(np.mean(np.abs(speed[stop_mask])))
                      if stop_mask.any() else None)
        restart_start = np.where(time_s >= 9.0)[0]
        restart = (float(root[-1, 0] - root[restart_start[0], 0])
                   if len(restart_start) else 0.0)
        tail = time_s[:-1] >= time_s[-1] - 2.0
        final_error = (float(abs(np.mean(speed[tail]) - args.command))
                       if tail.any() else None)
        if stop_speed is None or stop_speed > 0.15 * args.command:
            failures.append('stop_speed')
        if restart < 1.5 * 0.79:
            failures.append('restart_progress')
        if final_error is None or final_error > 0.5 * args.command:
            failures.append('final_speed')
    row = {
        'schema': 'openmotion.native_mpc_episode.v1', 'key': key,
        'split': 'development', 'protocol_id': protocol['protocol_id'],
        'protocol_sha256': protocol['protocol_sha256'],
        'code_sha256': identity['code_sha256'],
        'deployment_sha256': ri.deployment_sha256(deployment),
        'deployment_id': DEPLOYMENT_ID, 'body_id': BODY,
        'algorithm_id': deployment['algorithm_id'], 'family': deployment['family'],
        'task_id': args.task, 'reset_seed': args.seed,
        'execution_status': 'completed', 'run_status': 'completed',
        'contract_task_success': not failures,
        'contract_failure_gates': failures,
        'trace_v2_uri': str(trace_path),
        'initial_state': {'qpos_sha256': metadata['initial_qpos_sha256'],
                          'qvel_sha256': metadata['initial_qvel_sha256']},
        'native_row': {'forward_H': forward / 0.79, 'mean_forward_speed_mps': mean_speed,
                       'tracking_rmse_mps': rmse, 'max_tilt_rad': max_tilt,
                       'max_lateral_H': lateral / 0.79,
                       'stop_window_mean_speed_mps': stop_speed,
                       'restart_displacement_m': restart,
                       'final_speed_error_mps': final_error,
                       'samples': len(time_s),
                       'qvel_source': 'finite_difference',
                       'contact_source': 'ankle_link_height_threshold',
                       'contact_true_fraction': contacts.mean(axis=0).tolist(),
                       'command_source': 'requested_only'},
    }
    (out / 'episodes.jsonl').write_text(json.dumps(row) + '\n', encoding='utf-8')
    (out / 'summary.json').write_text(json.dumps(row, indent=2, sort_keys=True) + '\n',
                                      encoding='utf-8')
    print(json.dumps({k: row[k] for k in ('key', 'contract_task_success',
                                          'contract_failure_gates', 'native_row')},
                     indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
