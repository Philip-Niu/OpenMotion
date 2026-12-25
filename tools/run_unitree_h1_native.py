"""Native velocity-command deployment of the released Unitree RL Gym H1 policy.

The checkpoint `deploy/pre_train/h1/motion.pt` is a TorchScript velocity-tracking
policy (cmd_scale [2,2,0.25], 50 Hz control, 41 observations). This runner uses the
upstream H1 MuJoCo scene and the published control law, records requested/applied/
consumed commands, and applies the S0 flat-gate semantics for development pilots.
It is an independent native qualification, not a formal protocol run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GYM = Path(__file__).resolve().parents[1] / 'external/unitree_rl_gym'
CONFIG = GYM / 'deploy/deploy_mujoco/configs/h1.yaml'


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def gravity_orientation(q):
    qw, qx, qy, qz = q
    return np.array([2 * (-qz * qx + qw * qy), -2 * (qz * qy + qw * qx), 1 - 2 * (qw * qw + qz * qz)])


def run(cmd_xy, horizon_s, schedule=None, H=1.8, task='flat'):
    import yaml
    import torch
    import mujoco
    cfg = yaml.safe_load(CONFIG.read_text(encoding='utf-8'))
    policy_path = Path(str(cfg['policy_path']).replace('{LEGGED_GYM_ROOT_DIR}', str(GYM)))
    xml_path = Path(str(cfg['xml_path']).replace('{LEGGED_GYM_ROOT_DIR}', str(GYM)))
    policy = torch.jit.load(str(policy_path), map_location='cpu').eval()
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    m.opt.timestep = float(cfg['simulation_dt'])
    d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)
    mujoco.mj_forward(m, d)
    kps = np.asarray(cfg['kps'], dtype=np.float32)
    kds = np.asarray(cfg['kds'], dtype=np.float32)
    default_angles = np.asarray(cfg['default_angles'], dtype=np.float32)
    action_scale = float(cfg['action_scale'])
    cmd_scale = np.asarray(cfg['cmd_scale'], dtype=np.float32)
    num_actions = int(cfg['num_actions'])
    obs = np.zeros(int(cfg['num_obs']), dtype=np.float32)
    action = np.zeros(num_actions, dtype=np.float32)
    target = default_angles.copy()
    x0 = float(d.qpos[0])
    steps = int(round(horizon_s / (m.opt.timestep * int(cfg['control_decimation']))))
    trace = []
    max_tilt, max_lat = 0.0, 0.0
    speeds = []
    prev_x = x0
    restart_x = None
    done = False
    for k in range(steps):
        t = k * m.opt.timestep * int(cfg['control_decimation'])
        command = np.asarray(cmd_xy, dtype=np.float32).copy()
        if schedule:
            for start, end, scale in schedule:
                if start <= t < end:
                    command = np.asarray(cmd_xy, dtype=np.float32) * scale
        for _ in range(int(cfg['control_decimation'])):
            tau = (target - d.qpos[7:]) * kps + (0.0 - d.qvel[6:]) * kds
            d.ctrl[:] = tau
            mujoco.mj_step(m, d)
            if not np.isfinite(d.qpos).all():
                done = True
                break
        if done:
            break
        qj = (d.qpos[7:] - default_angles) * float(cfg['dof_pos_scale'])
        dqj = d.qvel[6:] * float(cfg['dof_vel_scale'])
        omega = d.qvel[3:6] * float(cfg['ang_vel_scale'])
        grav = gravity_orientation(d.qpos[3:7])
        period = 0.8
        phase = (k * m.opt.timestep * int(cfg['control_decimation'])) % period / period
        obs[:3] = omega
        obs[3:6] = grav
        obs[6:9] = command * cmd_scale
        obs[9:9 + num_actions] = qj
        obs[9 + num_actions:9 + 2 * num_actions] = dqj
        obs[9 + 2 * num_actions:9 + 3 * num_actions] = action
        obs[9 + 3 * num_actions:9 + 3 * num_actions + 2] = [math.sin(2 * math.pi * phase), math.cos(2 * math.pi * phase)]
        with torch.no_grad():
            action = policy(torch.from_numpy(obs).unsqueeze(0)).detach().numpy().squeeze()
        target = action * action_scale + default_angles
        q = d.qpos.copy()
        w, x, y, z = q[3:7]
        tilt = math.acos(max(-1.0, min(1.0, 1 - 2 * (x * x + y * y))))
        max_tilt = max(max_tilt, tilt)
        max_lat = max(max_lat, abs(float(q[1])))
        vx = (float(q[0]) - prev_x) / (m.opt.timestep * int(cfg['control_decimation']))
        prev_x = float(q[0])
        speeds.append(vx)
        if schedule and restart_x is None and t >= 12.0:
            restart_x = float(q[0])
        consumed = (obs[6:9] / cmd_scale).copy()
        if k % 10 == 0:
            trace.append({'t_s': round(t, 2), 'x_m': round(float(q[0]) - x0, 3), 'z_m': round(float(q[2]), 3),
                          'tilt_rad': round(tilt, 3), 'requested_vx': round(float(command[0]), 3),
                          'applied_vx': round(float(command[0]), 3),
                          'consumed_vx_obs': round(float(consumed[0]), 3)})
    exposure = (k + 1) * m.opt.timestep * int(cfg['control_decimation'])
    forward = float(d.qpos[0]) - x0
    mean_speed = forward / exposure if exposure else 0.0
    speeds = np.asarray(speeds)
    failures = []
    if done or not np.isfinite(d.qpos).all():
        failures.append('fall_or_nan')
    if exposure < horizon_s - 1e-6:
        failures.append('horizon_incomplete')
    if max_tilt > 0.8:
        failures.append('tilt')
    if max_lat > H:
        failures.append('lateral')
    if task == 'flat':
        if forward / H < 2.0:
            failures.append('goal_progress')
        if mean_speed < 0.5 * float(cmd_xy[0]):
            failures.append('mean_speed')
        rmse = float(np.sqrt(np.mean((speeds - float(cmd_xy[0])) ** 2)) / float(cmd_xy[0])) if len(speeds) else None
        if rmse is None or rmse > 0.45:
            failures.append('speed_rmse')
    else:
        dt_ctrl = m.opt.timestep * int(cfg['control_decimation'])
        stop_slice = speeds[int(8.0 / dt_ctrl):int(12.0 / dt_ctrl)]
        stop_speed = float(np.mean(np.abs(stop_slice))) if len(stop_slice) else None
        if stop_speed is None or stop_speed > 0.15 * float(cmd_xy[0]):
            failures.append('stop_speed')
        restart = (float(d.qpos[0]) - restart_x) if restart_x is not None else 0.0
        if restart < 1.5 * H:
            failures.append('restart_progress')
        if abs(speeds[-1] - float(cmd_xy[0])) > 0.5 * float(cmd_xy[0]):
            failures.append('final_speed')
        rmse = None
    return {'schema': 'openmotion.unitree_gym_h1_episode.v1', 'body_id': 'unitree_h1',
            'method': 'unitree_rl_gym_h1_ppo', 'policy_sha256': sha256(policy_path),
            'xml_sha256': sha256(xml_path), 'horizon_s': horizon_s, 'exposure_s': round(exposure, 3),
            'steps': k + 1, 'forward_m': round(forward, 3), 'forward_H': round(forward / H, 3),
            'mean_forward_speed_mps': round(mean_speed, 3), 'speed_rmse_normalized': round(rmse, 4) if rmse else None,
            'max_tilt_rad': round(max_tilt, 3), 'max_lateral_H': round(max_lat / H, 3),
            'fall_or_done': bool(done), 'task_success': not failures, 'failure_gates': failures,
            'command_mps': float(cmd_xy[0]), 'H_m': H, 'trace': trace}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', required=True)
    ap.add_argument('--command', type=float, default=0.504)
    ap.add_argument('--horizon', type=float, default=20.0)
    args = ap.parse_args(argv)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    flat = run((args.command, 0.0, 0.0), args.horizon)
    stop_go = run((args.command, 0.0, 0.0), args.horizon,
                  schedule=[(0, 8, 1.0), (8, 12, 0.0), (12, 20, 1.0)], task='stop_go')
    payload = {'schema': 'openmotion.unitree_gym_h1_pilot.v1', 'flat': flat, 'stop_go': stop_go}
    (out / 'pilot.json').write_text(json.dumps(payload, indent=2), encoding='utf-8')
    print(json.dumps({k: {kk: v[kk] for kk in ('forward_H', 'mean_forward_speed_mps', 'max_tilt_rad',
                                               'task_success', 'failure_gates')}
                      for k, v in (('flat', flat), ('stop_go', stop_go))}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
