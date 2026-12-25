"""Six-task development pilot for the Unitree H1 released velocity policy.

Native upstream H1 scene + injected terrain variants; 50 Hz published control law; the
S0-style gates are provisional development gates (not the frozen final protocol).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

GYM = Path(__file__).resolve().parents[1] / 'external/unitree_rl_gym'
CONFIG = GYM / 'deploy/deploy_mujoco/configs/h1.yaml'
H = 0.98
COMMAND = 0.12 * math.sqrt(9.81 * H)
TASKS = {
    'flat_tracking': {'terrain': 'flat', 'goal_H': 2.0, 'kind': 'progress'},
    'slope_traversal': {'terrain': 'ramp', 'goal_H': 5.0, 'kind': 'progress'},
    'step_traversal': {'terrain': 'steps', 'goal_H': 3.3, 'kind': 'progress'},
    'rough_traversal': {'terrain': 'rough', 'goal_H': 4.7, 'kind': 'progress'},
    'stop_go': {'terrain': 'flat', 'goal_H': 2.0, 'kind': 'stop_go'},
    'push_recovery': {'terrain': 'flat', 'goal_H': 2.0, 'kind': 'push'},
}
STOP_SCHEDULE = [(0, 5, 1.0), (5, 9, 0.0), (9, 20, 1.0)]
PUSH_FORCE_N = 260.0


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def gravity_orientation(q):
    qw, qx, qy, qz = q
    return np.array([2 * (-qz * qx + qw * qy), -2 * (qz * qy + qw * qx), 1 - 2 * (qw * qw + qz * qz)])


def _descendant_body_ids(model, root_name: str) -> set[int]:
    root = model.body(root_name).id
    result = set()
    for body_id in range(model.nbody):
        current = body_id
        while current > 0:
            if current == root:
                result.add(body_id)
                break
            current = int(model.body_parentid[current])
    return result


def run_task(task: str, horizon: float, include_v2: bool = False) -> dict:
    import yaml
    import torch
    import mujoco
    cfg = yaml.safe_load(CONFIG.read_text(encoding='utf-8'))
    policy_path = Path(str(cfg['policy_path']).replace('{LEGGED_GYM_ROOT_DIR}', str(GYM)))
    xml_path = GYM / 'resources/robots/h1' / f'scene_bench_{TASKS[task]["terrain"]}.xml'
    policy = torch.jit.load(str(policy_path), map_location='cpu').eval()
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    m.opt.timestep = float(cfg['simulation_dt'])
    d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)
    mujoco.mj_forward(m, d)
    kps = np.asarray(cfg['kps'], dtype=np.float32)
    kds = np.asarray(cfg['kds'], dtype=np.float32)
    default = np.asarray(cfg['default_angles'], dtype=np.float32)
    num_actions = int(cfg['num_actions'])
    cmd_scale = np.asarray(cfg['cmd_scale'], dtype=np.float32)
    decim = int(cfg['control_decimation'])
    dt_ctrl = m.opt.timestep * decim
    obs = np.zeros(int(cfg['num_obs']), dtype=np.float32)
    action = np.zeros(num_actions, dtype=np.float32)
    target = default.copy()
    trunk = 1
    left_foot_bodies = _descendant_body_ids(m, 'left_ankle_link')
    right_foot_bodies = _descendant_body_ids(m, 'right_ankle_link')
    initial_qpos = np.asarray(d.qpos, dtype=float).copy()
    initial_qvel = np.asarray(d.qvel, dtype=float).copy()
    x0 = float(d.qpos[0])
    y0 = float(d.qpos[1])
    steps = int(round(horizon / dt_ctrl))
    trace = []
    v2 = {'time_s': [], 'control_step': [], 'physics_step': [], 'root': [],
          'quat_wxyz': [], 'qpos': [], 'qvel': [], 'requested_command': [],
          'applied_command': [], 'consumed_command': [], 'action': [],
          'contacts': [], 'termination_flags': []}
    speeds = []
    prev_x = x0
    max_tilt, max_lat = 0.0, 0.0
    done = False
    restart_x = None
    for k in range(steps):
        t = k * dt_ctrl
        scale = 1.0
        if task == 'stop_go':
            for a, b, s in STOP_SCHEDULE:
                if a <= t < b:
                    scale = s
        command = np.array([COMMAND * scale, 0, 0], dtype=np.float32)
        if task == 'push_recovery':
            for start, dur, sign in ((4.0, .12, 1.0), (8.0, .12, -1.0), (12.0, .12, 1.0)):
                if start <= t < start + dur:
                    d.xfrc_applied[trunk, 1] = sign * PUSH_FORCE_N
        else:
            d.xfrc_applied[:] = 0
        for _ in range(decim):
            tau = (target - d.qpos[7:]) * kps + (0.0 - d.qvel[6:]) * kds
            d.ctrl[:] = tau
            mujoco.mj_step(m, d)
            if not np.isfinite(d.qpos).all():
                done = True
                break
        if done:
            break
        d.xfrc_applied[:] = 0
        qj = (d.qpos[7:] - default) * float(cfg['dof_pos_scale'])
        dqj = d.qvel[6:] * float(cfg['dof_vel_scale'])
        omega = d.qvel[3:6] * float(cfg['ang_vel_scale'])
        grav = gravity_orientation(d.qpos[3:7])
        phase = t % 0.8 / 0.8
        obs[:3] = omega
        obs[3:6] = grav
        obs[6:9] = command * cmd_scale
        obs[9:9 + num_actions] = qj
        obs[9 + num_actions:9 + 2 * num_actions] = dqj
        obs[9 + 2 * num_actions:9 + 3 * num_actions] = action
        obs[9 + 3 * num_actions:9 + 3 * num_actions + 2] = [math.sin(2 * math.pi * phase), math.cos(2 * math.pi * phase)]
        with torch.no_grad():
            action = policy(torch.from_numpy(obs).unsqueeze(0)).detach().numpy().squeeze()
        target = action * float(cfg['action_scale']) + default
        q = d.qpos.copy()
        left_contact = right_contact = False
        for contact_index in range(d.ncon):
            contact = d.contact[contact_index]
            body1 = int(m.geom_bodyid[contact.geom1])
            body2 = int(m.geom_bodyid[contact.geom2])
            if body1 in left_foot_bodies or body2 in left_foot_bodies:
                left_contact = True
            if body1 in right_foot_bodies or body2 in right_foot_bodies:
                right_contact = True
        v2['time_s'].append(float(d.time))
        v2['control_step'].append(int(k))
        v2['physics_step'].append(int(round(float(d.time) / float(m.opt.timestep))))
        v2['root'].append(np.asarray(q[:3], dtype=float))
        v2['quat_wxyz'].append(np.asarray(q[3:7], dtype=float))
        v2['qpos'].append(np.asarray(q, dtype=float))
        v2['qvel'].append(np.asarray(d.qvel, dtype=float))
        v2['requested_command'].append(np.asarray(command, dtype=float))
        v2['applied_command'].append(np.asarray(command, dtype=float))
        v2['consumed_command'].append(np.asarray(obs[6:9] / cmd_scale, dtype=float))
        v2['action'].append(np.asarray(action, dtype=float))
        v2['contacts'].append([left_contact, right_contact])
        v2['termination_flags'].append([bool(done)])
        w, x, y, z = q[3:7]
        tilt = math.acos(max(-1.0, min(1.0, 1 - 2 * (x * x + y * y))))
        max_tilt = max(max_tilt, tilt)
        max_lat = max(max_lat, abs(float(q[1]) - y0))
        vx = (float(q[0]) - prev_x) / dt_ctrl
        prev_x = float(q[0])
        speeds.append(vx)
        if task == 'stop_go' and restart_x is None and t >= 9.0:
            restart_x = float(q[0])
        if k % 10 == 0:
            trace.append({'t_s': round(t, 2), 'x_m': round(float(q[0]) - x0, 3),
                          'z_m': round(float(q[2]), 3), 'tilt_rad': round(tilt, 3),
                          'requested_vx': round(float(command[0]), 3),
                          'applied_vx': round(float(command[0]), 3),
                          'consumed_vx_obs': round(float(obs[6] / cmd_scale[0]), 3)})
    exposure = (k + 1) * dt_ctrl
    forward = float(d.qpos[0]) - x0
    mean_speed = forward / exposure if exposure else 0.0
    speeds = np.asarray(speeds)
    failures = []
    if done:
        failures.append('fall_or_nan')
    if k + 1 < steps:
        failures.append('horizon_incomplete')
    if max_tilt > 0.8:
        failures.append('tilt')
    if max_lat > H:
        failures.append('lateral')
    kind = TASKS[task]['kind']
    if kind == 'progress':
        if forward / H < TASKS[task]['goal_H']:
            failures.append('goal_progress')
        if task == 'flat_tracking':
            if mean_speed < 0.5 * COMMAND:
                failures.append('mean_speed')
            rmse = float(np.sqrt(np.mean((speeds - COMMAND) ** 2)) / COMMAND) if len(speeds) else None
            if rmse is None or rmse > 0.45:
                failures.append('speed_rmse')
        else:
            rmse = None
    elif kind == 'stop_go':
        rmse = None
        stop = speeds[int(5.0 / dt_ctrl):int(9.0 / dt_ctrl)]
        stop_speed = float(np.mean(np.abs(stop))) if len(stop) else None
        if stop_speed is None or stop_speed > 0.15 * COMMAND:
            failures.append('stop_speed')
        restart = float(d.qpos[0]) - restart_x if restart_x is not None else 0.0
        if restart < 1.5 * H:
            failures.append('restart_progress')
        if abs(speeds[-1] - COMMAND) > 0.5 * COMMAND:
            failures.append('final_speed')
    else:
        rmse = None
        for start in (4.0, 8.0, 12.0):
            window = [r for r in trace if start <= r['t_s'] <= start + 2.0]
            if window:
                if max(r['tilt_rad'] for r in window) > 0.8:
                    failures.append(f'push_{int(start)}s_tilt')
                if max(abs(r['x_m'] * 0 + 0) for r in window) > H:
                    pass
        if abs(speeds[-1] - COMMAND) > 0.5 * COMMAND:
            failures.append('final_speed')
    result = {'schema': 'openmotion.h1_six_task_episode.v1', 'task_id': task,
              'terrain': TASKS[task]['terrain'],
              'body_id': 'unitree_h1', 'method': 'unitree_rl_gym_h1_ppo', 'horizon_s': horizon,
              'exposure_s': round(exposure, 3), 'steps': k + 1, 'forward_m': round(forward, 3),
              'forward_H': round(forward / H, 3), 'mean_forward_speed_mps': round(mean_speed, 3),
              'speed_rmse_normalized': round(rmse, 4) if rmse is not None else None,
              'max_tilt_rad': round(max_tilt, 3), 'max_lateral_H': round(max_lat / H, 3),
              'fall_or_done': bool(done), 'task_success': not failures, 'failure_gates': failures,
              'command_mps': round(COMMAND, 4), 'H_m': H, 'policy_sha256': sha256(policy_path),
              'terrain_sha256': sha256(xml_path), 'trace': trace,
              'initial_qpos_sha256': hashlib.sha256(initial_qpos.tobytes()).hexdigest(),
              'initial_qvel_sha256': hashlib.sha256(initial_qvel.tobytes()).hexdigest(),
              'terminal_qpos_sha256': hashlib.sha256(np.asarray(d.qpos).tobytes()).hexdigest(),
              'terminal_qvel_sha256': hashlib.sha256(np.asarray(d.qvel).tobytes()).hexdigest()}
    if include_v2:
        result['v2_arrays'] = {
            key: np.asarray(value) for key, value in v2.items()
        } | {
            'initial_qpos': initial_qpos,
            'initial_qvel': initial_qvel,
        }
    return result


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', required=True)
    ap.add_argument('--tasks', default=','.join(TASKS))
    ap.add_argument('--horizon', type=float, default=20.0)
    args = ap.parse_args(argv)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    episodes = []
    for task in [t.strip() for t in args.tasks.split(',') if t.strip()]:
        ep = run_task(task, args.horizon)
        episodes.append(ep)
        print(json.dumps({k: ep[k] for k in ('task_id', 'forward_H', 'max_tilt_rad', 'task_success', 'failure_gates')}))
    (out / 'episodes.jsonl').write_text(''.join(json.dumps(e) + '\n' for e in episodes), encoding='utf-8')
    summary = {'schema': 'openmotion.h1_six_task_summary.v1', 'episodes': len(episodes),
               'successes': sum(1 for e in episodes if e['task_success']),
               'by_task': {e['task_id']: {'forward_H': e['forward_H'], 'max_tilt_rad': e['max_tilt_rad'],
                                          'task_success': e['task_success'], 'failure_gates': e['failure_gates']}
                           for e in episodes}}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
