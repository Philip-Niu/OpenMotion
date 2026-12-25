"""Native Cassie reference runner for the XHN-1/OSU deployment.

This uses the original closed-chain MuJoCo model and the native `CassieSim` C
library, with the released actor checkpoint. Environment requirements (recorded
in Source/docs/cassie_native_reference_20261126.md):
  * prebuilt `libcassiemujoco.so` from the pinned XHN-1 repo loads a legacy
    `libmujoco200nogl.so`; on this host that is provided by a documented symlink
    to the installed MuJoCo 2.1 nogl library,
  * the upstream reference environment needs pandas/lxml; they are installed to
    a separate target dir (`/tmp/cassie_deps`) used only for this path.

The runner is deliberately separate from the modern-MuJoCo hybrid controller:
the hybrid loads the native model but its released policy does not walk under that
physics path, while the original native simulator reproduces stable walking.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import sys
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(__file__).resolve().parents[1] / 'external/cassie_native_source'
CHECKPOINT = 'nodelta_neutral_StateEst_symmetry_speed0-3_freq1-2'
DEPS = '/tmp/cassie_deps'


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_env():
    sys.path.insert(0, str(SOURCE))
    sys.path.insert(0, DEPS)
    import torch
    from cassie import cassiemujoco as cm
    from cassie.trajectory.trajectory import CassieTrajectory
    pkg = types.ModuleType('cassie.deprecated')
    pkg.__path__ = []
    sys.modules['cassie.deprecated'] = pkg
    inner = types.ModuleType('cassie.deprecated.cassiemujoco')
    for key in ('pd_in_t', 'state_out_t', 'CassieSim', 'CassieVis'):
        setattr(inner, key, getattr(cm, key))
    sys.modules['cassie.deprecated.cassiemujoco'] = inner
    traj = types.ModuleType('cassie.deprecated.trajectory')
    traj.CassieTrajectory = CassieTrajectory
    sys.modules['cassie.deprecated.trajectory'] = traj
    env_path = SOURCE / 'cassie/deprecated/speed_no_delta_neutral_foot_env.py'
    spec = importlib.util.spec_from_file_location('cassie.deprecated.speed_no_delta_neutral_foot_env', env_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    env = mod.CassieEnv_speed_no_delta_neutral_foot('walking', simrate=60, clock_based=True, state_est=True)
    actor_path = SOURCE / 'trained_models' / CHECKPOINT / 'actor.pt'
    policy = torch.load(actor_path, map_location='cpu', weights_only=False)
    policy.eval()
    return env, policy, torch, actor_path


def _schedule_value(schedule, t):
    value = schedule[0][2]
    for start, end, speed in schedule:
        if start <= t < end:
            value = speed
    return value


def run(env, policy, torch, schedule, horizon_s):
    obs = env.reset_for_test()
    env.speed = float(schedule[0][2])
    steps = int(round(horizon_s / 0.03))
    x0 = float(env.sim.qpos()[0])
    max_tilt = 0.0
    rows = []
    done = False
    for k in range(steps):
        t = k * 0.03
        command = _schedule_value(schedule, t)
        env.speed = command
        with torch.no_grad():
            action = policy(torch.tensor(obs).float()).numpy()
        obs, reward, done, info = env.step(action)
        q = env.sim.qpos()
        w, x, y, z = q[3], q[4], q[5], q[6]
        tilt = math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * (x * x + y * y))))
        max_tilt = max(max_tilt, tilt)
        if k % 10 == 0:
            rows.append({'t_s': round(t, 2), 'x_m': round(float(q[0]) - x0, 3), 'z_m': round(float(q[2]), 3),
                         'tilt_rad': round(tilt, 3), 'requested_speed_mps': command,
                         'consumed_speed_obs': round(float(obs[-1]), 3)})
        if done:
            break
    q = env.sim.qpos()
    return {'schedule': schedule, 'horizon_s': horizon_s, 'steps': k + 1,
            'exposure_s': round((k + 1) * 0.03, 3),
            'forward_m': round(float(q[0]) - x0, 3), 'z_m': round(float(q[2]), 3),
            'max_tilt_rad': round(max_tilt, 3), 'fall_or_done': bool(done), 'trace': rows}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', required=True)
    args = ap.parse_args(argv)
    env, policy, torch, actor_path = _load_env()
    runs = {
        'flat_20s_0p6': run(env, policy, torch, [(0.0, 20.0, 0.6)], 20.0),
        'flat_20s_protocol_speed': run(env, policy, torch, [(0.0, 20.0, 0.376)], 20.0),
        'stop_go_20s': run(env, policy, torch, [(0.0, 8.0, 0.376), (8.0, 12.0, 0.0), (12.0, 20.0, 0.376)], 20.0),
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'schema': 'openmotion.cassie_native_reference.v1',
        'controller': 'XHN-1/OSU native CassieSim + released Gaussian_FF_Actor',
        'checkpoint': CHECKPOINT,
        'actor_sha256': _sha256(actor_path),
        'model_sha256': _sha256(SOURCE / 'cassie/cassiemujoco/cassie.xml'),
        'library_sha256': _sha256(SOURCE / 'cassie/cassiemujoco/libcassiemujoco.so'),
        'converted_npz_sha256': _sha256(SOURCE / 'converted' / CHECKPOINT / 'actor.npz'),
        'physics': 'native 0.5 ms CassieSim with 4 closed-chain equality constraints; legacy MuJoCo 2.1 nogl ABI shim documented',
        'runs': runs,
    }
    out.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    print(json.dumps({k: {kk: v[kk] for kk in ('forward_m', 'z_m', 'max_tilt_rad', 'fall_or_done', 'exposure_s')}
                      for k, v in runs.items()}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
