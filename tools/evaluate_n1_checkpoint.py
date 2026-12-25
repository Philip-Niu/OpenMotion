"""Evaluate an mjlab checkpoint by direct rollout with explicit quaternion/time semantics.

MuJoCo ``xquat`` and mjlab ``root_link_pose_w[3:7]`` use **wxyz** order.  The previous
evaluator unpacked xyzw and used total rotation angle as tilt; both are wrong for yaw-only
motion.  This version declares wxyz, normalises, computes yaw about world up and the
gravity tilt from the body-up vector, disables auto-reset for terminal sampling and records
the real final root pose and actual step dt.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def normalize_wxyz(q):
    """Return a finite, normalised wxyz quaternion or raise ValueError."""
    value = np.asarray(q, dtype=float).reshape(4)
    if not np.isfinite(value).all():
        raise ValueError('non-finite quaternion')
    norm = float(np.linalg.norm(value))
    if norm < 1e-12:
        raise ValueError('zero-norm quaternion')
    return value / norm


def yaw_wxyz(q):
    """Yaw about world +z for a wxyz quaternion (MuJoCo order)."""
    w, x, y, z = normalize_wxyz(q)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def gravity_tilt_wxyz(q):
    """Angle between body +z and world +z; pure yaw leaves it unchanged."""
    w, x, y, z = normalize_wxyz(q)
    # R[2,2] for body-to-world rotation.
    r22 = 1.0 - 2.0 * (x * x + y * y)
    return math.acos(float(np.clip(r22, -1.0, 1.0)))


def finite_tree(value):
    """Recursively check tensors/arrays/mappings/TensorDict for finite values."""
    if hasattr(value, 'items'):
        return all(finite_tree(item) for item in value.items())
    if hasattr(value, 'detach'):
        arr = value.detach().cpu().numpy()
        if arr.dtype.kind in 'OUS':
            return all(finite_tree(item) for item in arr.reshape(-1))
        return bool(np.isfinite(arr).all())
    if isinstance(value, (list, tuple)):
        return all(finite_tree(item) for item in value)
    if isinstance(value, str):
        return True
    arr = np.asarray(value)
    if arr.dtype.kind in 'OUS':
        return all(finite_tree(item) for item in arr.reshape(-1))
    try:
        return bool(np.isfinite(arr).all())
    except TypeError:
        return all(finite_tree(item) for item in arr.reshape(-1))


def to_wxyz(q, order='wxyz'):
    value = np.asarray(q, dtype=float).reshape(4)
    if order == 'wxyz':
        return value
    if order == 'xyzw':
        x, y, z, w = value
        return np.array([w, x, y, z], dtype=float)
    raise ValueError(f'unknown quaternion order {order!r}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--body', default='fourier_n1')
    parser.add_argument('--steps', type=int, default=1200)
    parser.add_argument('--num-envs', type=int, default=1)
    parser.add_argument('--out', required=True)
    parser.add_argument('--train-env', action='store_true',
                        help='use the training env config instead of the play config')
    parser.add_argument('--vx', type=float, default=0.334,
                        help='fixed forward command (m/s)')
    args = parser.parse_args()
    if args.num_envs != 1:
        raise ValueError('this evaluator records one environment; use --num-envs 1')

    import torch
    from openmotion.training.mjlab_biped import BIPEDS, register_biped_tasks
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

    spec = BIPEDS[args.body]
    register_biped_tasks(spec, ROOT)
    task = f'OpenMotion-{spec.label}-Flat'
    env_cfg = load_env_cfg(task, play=not args.train_env)
    if args.train_env:
        env_cfg.curriculum = {}
    env_cfg.scene.num_envs = 1
    env_cfg.auto_reset = False
    env_cfg.sim.nconmax = 400
    twist_cfg = env_cfg.commands['twist']
    twist_cfg.ranges.lin_vel_x = (args.vx, args.vx)
    twist_cfg.ranges.lin_vel_y = (0.0, 0.0)
    twist_cfg.ranges.ang_vel_z = (0.0, 0.0)
    twist_cfg.ranges.heading = (0.0, 0.0)
    if hasattr(twist_cfg, 'rel_standing_envs'):
        twist_cfg.rel_standing_envs = 0.0
    if hasattr(twist_cfg, 'resampling_time_range'):
        twist_cfg.resampling_time_range = (1.0e9, 1.0e9)
    agent_cfg = load_rl_cfg(task)
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner_cls = load_runner_cls(task) or MjlabOnPolicyRunner
    runner = runner_cls(env, asdict(agent_cfg), device=device)
    runner.load(args.checkpoint, load_cfg={'actor': True}, strict=True, map_location=device)
    policy = runner.get_inference_policy(device=device)

    reset_result = env.reset()
    obs = reset_result[0] if isinstance(reset_result, tuple) else reset_result
    command_term = env.unwrapped.command_manager.get_term('twist')
    command_target = torch.tensor([args.vx, 0.0, 0.0], device=env.unwrapped.device,
                                  dtype=command_term.command.dtype)
    command_term.command[:] = command_target
    robot = env.unwrapped.scene['robot']
    step_dt = float(env.unwrapped.step_dt)
    if not np.isfinite(step_dt) or step_dt <= 0:
        raise ValueError(f'invalid step_dt {step_dt}')
    first = robot.data.root_link_pose_w[0].detach().cpu().numpy().copy()
    start = first[:3].copy()
    start_quat = normalize_wxyz(first[3:7])
    yaw0 = yaw_wxyz(start_quat)
    cos, sin = math.cos(yaw0), math.sin(yaw0)
    samples = []
    early = False
    done_events = 0
    reset_events = 0
    done_step = None
    done_tilt = None
    done_forward = None
    termination_terms = {}
    torch.set_grad_enabled(False)
    for step in range(args.steps):
        command_term.command[:] = command_target
        actions = policy(obs)
        actions_np = actions.detach().cpu().numpy() if hasattr(actions, 'detach') else np.asarray(actions)
        if not finite_tree(actions_np):
            raise ValueError(f'non-finite action at step {step}')
        obs, rewards, dones, infos = env.step(actions)
        pose = robot.data.root_link_pose_w[0].detach().cpu().numpy().copy()
        if not np.isfinite(pose).all():
            raise ValueError(f'non-finite root pose at step {step}')
        d = pose[:3] - start
        quat = normalize_wxyz(pose[3:7])
        samples.append({
            't': float((step + 1) * step_dt),
            'forward': float(d[0] * cos + d[1] * sin),
            'lateral': float(-d[0] * sin + d[1] * cos),
            'world_x': float(d[0]), 'world_y': float(d[1]),
            'z': float(pose[2]),
            'yaw': float(yaw_wxyz(quat)),
            'tilt': float(gravity_tilt_wxyz(quat)),
        })
        if not finite_tree(obs):
            raise ValueError(f'non-finite observation at step {step}')
        done = bool(torch.as_tensor(dones).reshape(-1).any())
        if done:
            early = True
            done_events += 1
            done_step = step + 1
            done_tilt = samples[-1]['tilt']
            done_forward = samples[-1]['forward']
            # auto_reset is disabled: a done event here is not a physical reset.
            reset_events = 0
            if isinstance(infos, dict):
                for key in ('termination', 'terminations', 'termination_terms', 'log'):
                    if key in infos:
                        value = infos[key]
                        try:
                            if hasattr(value, 'detach'):
                                value = value.detach().cpu().numpy()
                            termination_terms[key] = np.asarray(value).tolist()
                        except Exception:
                            termination_terms[key] = repr(value)
            break
    arr = {key: np.asarray([s[key] for s in samples])
           for key in ('t', 'forward', 'lateral', 'world_x', 'world_y', 'z', 'yaw', 'tilt')}
    final_pose = robot.data.root_link_pose_w[0].detach().cpu().numpy().copy()
    result = {
        'checkpoint': args.checkpoint,
        'body': args.body,
        'quaternion_order': 'wxyz',
        'step_dt': step_dt,
        'requested_steps': args.steps,
        'command_vx': args.vx,
        'nconmax': int(env_cfg.sim.nconmax),
        'auto_reset': False,
        'survived_steps': int(len(samples)),
        'survived_s': float(len(samples) * step_dt),
        'done_early': early,
        'done_events': done_events,
        'done_step': done_step,
        'done_forward_m': done_forward,
        'done_tilt_rad': done_tilt,
        'reset_events': reset_events,
        'auto_reset_disabled': True,
        'termination_terms': termination_terms,
        'start_root': start.tolist(),
        'start_quat_wxyz': start_quat.tolist(),
        'final_root_measured': final_pose[:3].tolist(),
        'final_quat_wxyz': normalize_wxyz(final_pose[3:7]).tolist(),
        'forward_m': float(arr['forward'][-1]) if len(samples) else None,
        'lateral_m': float(arr['lateral'][-1]) if len(samples) else None,
        'world_dx_m': float(arr['world_x'][-1]) if len(samples) else None,
        'world_dy_m': float(arr['world_y'][-1]) if len(samples) else None,
        'min_z': float(arr['z'].min()) if len(samples) else None,
        'max_z': float(arr['z'].max()) if len(samples) else None,
        'min_tilt_rad': float(arr['tilt'].min()) if len(samples) else None,
        'max_tilt_rad': float(arr['tilt'].max()) if len(samples) else None,
        'final_tilt_rad': float(arr['tilt'][-1]) if len(samples) else None,
        'final_yaw_rad': float(arr['yaw'][-1]) if len(samples) else None,
        'nan': False,
    }
    Path(args.out).write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))
    env.close()


if __name__ == '__main__':
    main()
