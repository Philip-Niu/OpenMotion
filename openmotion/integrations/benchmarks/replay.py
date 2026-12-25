"""Replay recorded actions in one native environment instance.

Usage: python -m openmotion.integrations.benchmarks.replay --repo DIR --task ID \
         --runs RUN_DIR [RUN_DIR ...] --output replay.json

The first reset per run is checked against the recorded initial observation; every
step compares observation, reward, terminated and truncated elementwise. Reusing one
environment forces each reset to clear prior episode state.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .humanoidbench import make_backend


def replay_run(backend, run: Path) -> dict:
    record = json.loads((run / 'record.json').read_text(encoding='utf-8'))
    with np.load(run / 'trace.npz', allow_pickle=False) as trace:
        actions = trace['action']
        obs_ref = trace['observation']
        reward_ref = trace['reward']
        term_ref = trace['terminated']
        trunc_ref = trace['truncated']
    obs, _ = backend.reset(int(record['seed']))
    obs0 = np.asarray(obs, dtype=np.float64).ravel()
    first_error = float(np.max(np.abs(obs0 - obs_ref[0]))) if obs0.size == obs_ref[0].size else None
    max_obs = 0.0 if first_error == 0 else (first_error or float('inf'))
    max_reward, flag_mismatch = 0.0, 0
    for i, action in enumerate(actions):
        step_action = np.array(action, dtype=np.float64, copy=True)
        step_action.setflags(write=False)
        obs, reward, term, trunc, _ = backend.step(step_action)
        flat = np.asarray(obs, dtype=np.float64).ravel()
        if flat.size == obs_ref[i + 1].size:
            max_obs = max(max_obs, float(np.max(np.abs(flat - obs_ref[i + 1]))))
        else:
            max_obs = float('inf')
        max_reward = max(max_reward, abs(float(reward) - float(reward_ref[i])))
        flag_mismatch += int(bool(term) != bool(term_ref[i]) or bool(trunc) != bool(trunc_ref[i]))
    return dict(run=str(run), seed=int(record['seed']), steps=int(len(actions)),
                observation_max_abs_error=max_obs, reward_max_abs_error=max_reward,
                flag_mismatches=flag_mismatch,
                exact=bool(max_obs == 0.0 and max_reward == 0.0 and flag_mismatch == 0))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', required=True)
    parser.add_argument('--task', required=True)
    parser.add_argument('--runs', nargs='+', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args(argv)
    backend = make_backend(Path(args.repo), args.task)
    try:
        results = [replay_run(backend, Path(run)) for run in args.runs]
    finally:
        backend.close()
    report = dict(schema='openmotion.external_benchmark_replay.v1', task=args.task,
                  env_instance=1, runs=results, all_exact=all(r['exact'] for r in results))
    Path(args.output).write_text(json.dumps(report, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report['all_exact'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
