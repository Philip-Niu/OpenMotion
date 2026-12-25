"""Smoke-check the three newly registered biped training tasks.

Registers the tasks, builds a tiny vectorised mjlab environment for each, resets it and
applies a few small random actions, checking finite observations/rewards. This validates
asset mapping, initial pose, action dimensions and the contact/sensor setup before any
training run. Not a training result.
"""
from __future__ import annotations

import json
import traceback
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]



def _finite(value) -> bool:
    if isinstance(value, dict):
        return all(_finite(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return all(_finite(v) for v in value)
    return bool(torch.isfinite(torch.as_tensor(value)).all())


def main():
    from openmotion.training.mjlab_biped import BIPEDS, register_biped_tasks
    from mjlab.tasks.registry import load_env_cfg
    from mjlab.envs import ManagerBasedRlEnv

    results = []
    for key in ('fourier_n1', 'pnd_adam_lite', 'toddlerbot_2xc'):
        spec = BIPEDS[key]
        try:
            task_ids = register_biped_tasks(spec, ROOT)
            task = task_ids[1]  # Flat variant is the cheapest smoke
            cfg = load_env_cfg(task)
            cfg.scene.num_envs = 4
            env = ManagerBasedRlEnv(cfg=cfg, device='cuda:0')
            reset = env.reset()
            obs = reset[0] if isinstance(reset, tuple) else reset
            action_dim = int(getattr(env, 'action_manager').total_action_dim)
            actions = torch.zeros((cfg.scene.num_envs, action_dim), device='cuda:0')
            returns = []
            for step in range(5):
                actions = 0.05 * torch.randn_like(actions)
                out = env.step(actions)
                if isinstance(out, tuple):
                    obs, reward, terminated, truncated, info = out
                else:
                    obs, reward = out
                finite = _finite(obs)
                returns.append({'step': step, 'reward': float(torch.as_tensor(reward).mean()),
                                'finite_obs': finite})
            results.append({'body': key, 'task': task, 'ok': True,
                            'num_envs': int(cfg.scene.num_envs), 'action_dim': action_dim,
                            'steps': returns})
        except Exception as exc:
            results.append({'body': key, 'ok': False,
                            'error': f'{type(exc).__name__}: {exc}'[:400],
                            'traceback': traceback.format_exc()[-800:]})
    path = Path('outputs/training_registration')
    path.mkdir(parents=True, exist_ok=True)
    (path / 'smoke.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
