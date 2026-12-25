#!/usr/bin/env python3
"""Roll out a trained mjlab policy inside mjlab's own environment.

Ground truth for "does this policy actually walk": the same checkpoint is
stepped in the environment it was trained in, with a forced constant velocity
command, and the resulting root motion is reported. Comparing this with the
OpenMotion hard course isolates policy capability from deployment mismatch.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', default='Mjlab-Velocity-Rough-Unitree-G1')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--forward', type=float, default=0.437)
    parser.add_argument('--steps', type=int, default=500)
    parser.add_argument('--num-envs', type=int, default=16)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()

    import mjlab.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

    cfg = load_env_cfg(args.task)
    cfg.scene.num_envs = args.num_envs
    cfg.observations['actor'].enable_corruption = False
    cfg.curriculum = {}
    env = ManagerBasedRlEnv(cfg, device=args.device)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=1.0)
    agent_cfg = load_rl_cfg(args.task)
    runner_cls = load_runner_cls(args.task)
    out = ROOT / 'outputs' / 'mjlab_native_rollout'
    out.mkdir(parents=True, exist_ok=True)
    runner = runner_cls(wrapped, asdict(agent_cfg), str(out), args.device)
    runner.load(str(args.checkpoint))
    policy = runner.get_inference_policy(device=args.device)

    observation, _ = wrapped.reset()
    term = env.command_manager.get_term('twist')
    command = torch.zeros_like(term.command)
    command[:, 0] = args.forward
    term.command[:] = command
    term.is_heading_env[:] = False
    term.is_standing_env[:] = False

    start = env.scene['robot'].data.root_link_pos_w[0, :2].clone()
    trace = []
    with torch.inference_mode():
        for step in range(args.steps):
            term.command[:] = command
            observation, _, _, _ = wrapped.step(policy(observation))
            if step % 50 == 0 or step == args.steps - 1:
                position = env.scene['robot'].data.root_link_pos_w
                velocity = env.scene['robot'].data.root_link_lin_vel_b
                trace.append({'step': step,
                              'forward_m': float((position[0, 0] - start[0]).item()),
                              'lateral_m': float((position[0, 1] - start[1]).item()),
                              'vx_body': float(velocity[0, 0].item()),
                              'mean_vx': float(velocity[:, 0].mean().item()),
                              'mean_abs_vy': float(velocity[:, 1].abs().mean().item())})
    for row in trace:
        print(f"  step {row['step']:>4} forward={row['forward_m']:+.3f} m "
              f"lateral={row['lateral_m']:+.3f} m vx={row['vx_body']:+.3f} "
              f"mean_vx={row['mean_vx']:+.3f} mean|vy|={row['mean_abs_vy']:.3f}")
    target = args.forward * args.steps * cfg.decimation * cfg.sim.mujoco.timestep
    actual = trace[-1]['forward_m']
    print(json.dumps({'task': args.task, 'checkpoint': str(args.checkpoint),
                      'steps': args.steps, 'command_vx': args.forward,
                      'expected_forward_m': round(target, 3), 'actual_forward_m': round(actual, 3),
                      'tracking_ratio': round(actual / target, 3) if target else None,
                      'mean_vx': trace[-1]['mean_vx']}, indent=2))
    env.close()
    _ = np


if __name__ == '__main__':
    main()
