"""External benchmark rollout records with explicit units, clocks and terminal causes.

Importing this module must not import gymnasium, MuJoCo, Torch or any external
benchmark. Backends are injected; the real Gymnasium backend lives in
``humanoidbench`` and imports lazily.
"""
from __future__ import annotations

import hashlib
import json
import math
import platform
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Protocol

import numpy as np

SCHEMA = 'openmotion.external_benchmark.v2'


@dataclass(frozen=True)
class BenchmarkSpec:
    benchmark: str
    version: str
    repo_dir: str
    task_id: str
    body: str | None
    seed: int
    steps: int
    policy: str = 'zero'
    python: str | None = None

    def __post_init__(self):
        if self.seed < 0 or type(self.seed) is not int:
            raise ValueError('seed must be a nonnegative integer')
        if type(self.steps) is not int or self.steps < 1:
            raise ValueError('steps must be a positive integer')
        if not self.benchmark or not self.task_id or not self.version:
            raise ValueError('benchmark, task_id and version must be nonempty')

    def to_dict(self) -> dict[str, Any]:
        return dict(benchmark=self.benchmark, version=self.version, repo_dir=self.repo_dir,
                    task_id=self.task_id, body=self.body, seed=int(self.seed),
                    steps=int(self.steps), policy=self.policy, python=self.python)


class Backend(Protocol):
    """Minimal Gymnasium-like surface used by :func:`rollout`."""

    action_low: np.ndarray
    action_high: np.ndarray

    def reset(self, seed: int) -> tuple[Any, Mapping[str, Any]]: ...
    def step(self, action: np.ndarray) -> tuple[Any, float, bool, bool, Mapping[str, Any]]: ...
    def close(self) -> None: ...
    def metadata(self) -> dict[str, Any]: ...


def flatten_observation(obs: Any) -> tuple[np.ndarray, list[str] | None]:
    """Copy and flatten an observation, never returning a view of caller memory."""
    if isinstance(obs, Mapping):
        keys = sorted(obs)
        parts = [np.array(obs[k], dtype=np.float64, copy=True).ravel() for k in keys]
        return np.concatenate(parts) if parts else np.zeros(0), keys
    return np.array(obs, dtype=np.float64, copy=True).ravel(), None


def policy_action(policy: str, rng: np.random.Generator, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    if policy == 'zero':
        return np.zeros(low.shape, dtype=np.float64)
    if policy == 'random':
        return rng.uniform(low, high, size=low.shape).astype(np.float64)
    raise ValueError(f'unknown policy {policy!r}; expected zero or random')


def metric_key(benchmark: str, task_id: str, name: str) -> str:
    return f'{benchmark}.{task_id}.{name}'


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _canonical_digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _success_from_info(info: Mapping[str, Any]) -> tuple[bool | None, str | None]:
    for key in ('success', 'is_success'):
        if key in info:
            value = info[key]
            if isinstance(value, (bool, np.bool_)):
                return bool(value), key
            if isinstance(value, (int, float)) and value in (0, 1):
                return bool(value), key
            return None, None
    return None, None


def rollout(backend: Backend, spec: BenchmarkSpec, output: Path) -> dict[str, Any]:
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    low = np.asarray(backend.action_low, dtype=np.float64)
    high = np.asarray(backend.action_high, dtype=np.float64)
    if low.shape != high.shape or low.ndim != 1 or low.size == 0:
        raise ValueError('action bounds must be one-dimensional and equal length')
    if not (np.isfinite(low).all() and np.isfinite(high).all()):
        raise ValueError('action bounds must be finite')

    rng = np.random.default_rng(spec.seed)
    start = time.perf_counter()
    obs, info = backend.reset(spec.seed)
    flat, obs_keys = flatten_observation(obs)
    obs_rows = [flat]
    actions, rewards, terminated_flags, truncated_flags, times = [], [], [], [], []
    env_time_limit = None
    terminated = truncated = False
    steps_executed = 0
    for step in range(spec.steps):
        action = policy_action(spec.policy, rng, low, high)
        if not np.isfinite(action).all():
            raise ValueError('policy produced non-finite action')
        if (action < low).any() or (action > high).any():
            raise ValueError('policy action outside the environment bounds')
        action.setflags(write=False)
        obs, reward, term, trunc, info = backend.step(action)
        if not math.isfinite(float(reward)):
            raise ValueError('environment returned a non-finite reward')
        actions.append(np.array(action, dtype=np.float64, copy=True))
        rewards.append(float(reward))
        terminated_flags.append(bool(term))
        truncated_flags.append(bool(trunc))
        times.append(step + 1)
        flat, _ = flatten_observation(obs)
        if flat.size != obs_rows[0].size:
            raise ValueError('observation size changed during the episode')
        obs_rows.append(flat)
        steps_executed += 1
        terminated, truncated = bool(term), bool(trunc)
        if terminated or truncated:
            break
    wall = time.perf_counter() - start

    trace = dict(
        observation=np.stack(obs_rows),
        action=np.stack(actions) if actions else np.zeros((0, low.size)),
        reward=np.asarray(rewards, dtype=np.float64),
        terminated=np.asarray(terminated_flags, dtype=bool),
        truncated=np.asarray(truncated_flags, dtype=bool),
        step=np.asarray(times, dtype=np.int64),
    )
    trace_path = output / 'trace.npz'
    np.savez_compressed(trace_path, **trace)

    success, success_key = _success_from_info(info if actions else {})
    meta = backend.metadata()
    control_dt = meta.get('control_dt')
    sim_time = float(steps_executed * control_dt) if control_dt else None
    horizon_steps = spec.steps
    stop_reason = 'environment' if (terminated or truncated) else 'budget'
    time_limit = info.get('TimeLimit.truncated') if isinstance(info, Mapping) else None
    record: dict[str, Any] = dict(
        schema=SCHEMA,
        status='executed',
        benchmark=spec.benchmark,
        version=spec.version,
        declared_commit=meta.get('declared_commit', spec.version),
        repo_dir=str(spec.repo_dir),
        task_id=spec.task_id,
        body=spec.body,
        seed=int(spec.seed),
        policy=spec.policy,
        requested_steps=int(spec.steps),
        horizon_steps=horizon_steps,
        steps_executed=steps_executed,
        episode_return=float(np.sum(rewards)) if rewards else 0.0,
        reward_sum=float(np.sum(rewards)) if rewards else 0.0,
        reward_unit='upstream task reward (unitless)',
        terminated=terminated,
        truncated=truncated,
        time_limit_reached=bool(time_limit) if isinstance(time_limit, bool) else None,
        truncation_source=('upstream_truncated' if truncated else 'none'),
        time_limit_source=('info["TimeLimit.truncated"]' if isinstance(time_limit, bool) else 'unavailable'),
        terminal_cause=('terminated' if terminated else 'truncated' if truncated else 'step_budget'),
        stop_reason=stop_reason,
        success=success,
        success_defined=success is not None,
        success_source=(success_key if success is not None else None),
        observation_keys=obs_keys,
        observation_size=int(trace['observation'].shape[1]),
        final_observation=trace['observation'][-1].tolist(),
        action_size=int(low.size),
        action_normalized=bool(np.allclose(low, -1.0) and np.allclose(high, 1.0)),
        action_low=low.tolist(),
        action_high=high.tolist(),
        control_dt=control_dt,
        physics_dt=meta.get('physics_dt'),
        max_episode_steps=meta.get('max_episode_steps'),
        sim_time_s=sim_time,
        wall_time_s=wall,
        clock_source=('backend metadata' if control_dt else 'unavailable'),
        source_manifest=meta.get('source_files', {}),
        source_digest=meta.get('source_digest'),
        model_manifest=meta.get('model_files', {}),
        model_digest=meta.get('model_digest'),
        configuration=dict(task_id=spec.task_id, body=spec.body, policy=spec.policy,
                           seed=spec.seed, steps=spec.steps,
                           action_low=low.tolist(), action_high=high.tolist(),
                           control_dt=control_dt, physics_dt=meta.get('physics_dt')),
        configuration_sha256=_canonical_digest(dict(task_id=spec.task_id, body=spec.body,
                                                   policy=spec.policy, seed=spec.seed, steps=spec.steps,
                                                   action_low=low.tolist(), action_high=high.tolist(),
                                                   control_dt=control_dt, physics_dt=meta.get('physics_dt'))),
        protocol_sha256=_canonical_digest(dict(task_id=spec.task_id, action_size=int(low.size),
                                              observation_size=int(trace['observation'].shape[1]),
                                              control_dt=control_dt,
                                              max_episode_steps=meta.get('max_episode_steps'))),
        environment=dict(python=sys.version.split()[0], platform=platform.platform()),
        upstream=meta,
        metric_namespace=metric_key(spec.benchmark, spec.task_id, ''),
        trace_sha256=_sha256(trace_path),
    )
    state = getattr(backend, 'final_state', None)
    if callable(state):
        try:
            extra = state()
            if isinstance(extra, Mapping):
                record['final_state'] = {k: np.asarray(v).tolist() for k, v in extra.items()}
        except Exception as exc:  # optional diagnostics must not fail the record
            record['final_state_error'] = f'{type(exc).__name__}: {exc}'
    (output / 'record.json').write_text(json.dumps(record, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    manifest = dict(
        schema='openmotion.external_benchmark_manifest.v2',
        spec=spec.to_dict(),
        record='record.json',
        trace='trace.npz',
        hashes={name: _sha256(output / name) for name in ('record.json', 'trace.npz')},
    )
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    (output / 'SHA256SUMS.json').write_text(json.dumps(manifest['hashes'], indent=2, sort_keys=True) + '\n', encoding='utf-8')
    return record


def write_error_record(output: Path, spec: BenchmarkSpec, error: str,
                       status: str = 'error', steps_executed: int = 0) -> dict[str, Any]:
    """Write a structured failed attempt; never let an exception disappear."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    record = dict(schema=SCHEMA, status=status, benchmark=spec.benchmark,
                  version=spec.version, task_id=spec.task_id, body=spec.body,
                  seed=int(spec.seed), policy=spec.policy, requested_steps=int(spec.steps),
                  steps_executed=int(steps_executed), error=str(error),
                  episode_return=None, terminated=None, truncated=None,
                  success=None, success_defined=False, success_source=None,
                  trace_sha256=None)
    (output / 'record.json').write_text(json.dumps(record, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    manifest = dict(schema='openmotion.external_benchmark_manifest.v2', spec=spec.to_dict(),
                    record='record.json', trace=None,
                    hashes={'record.json': _sha256(output / 'record.json')})
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    (output / 'SHA256SUMS.json').write_text(json.dumps(manifest['hashes'], indent=2, sort_keys=True) + '\n', encoding='utf-8')
    return record


def verify_output(output: Path) -> list[str]:
    """Re-read a rollout directory and report every integrity problem found."""
    output = Path(output)
    problems: list[str] = []
    for name in ('record.json', 'trace.npz', 'manifest.json', 'SHA256SUMS.json'):
        if not (output / name).is_file():
            problems.append(f'missing {name}')
    if problems:
        return problems
    try:
        record = json.loads((output / 'record.json').read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as exc:
        return [f'record unreadable: {type(exc).__name__}']
    if not isinstance(record, dict) or record.get('schema') != SCHEMA:
        problems.append('record schema mismatch')
    manifest = json.loads((output / 'manifest.json').read_text(encoding='utf-8'))
    sums = json.loads((output / 'SHA256SUMS.json').read_text(encoding='utf-8'))
    for name, expected in manifest.get('hashes', {}).items():
        if sums.get(name) != expected:
            problems.append(f'SHA256SUMS disagrees for {name}')
        if not (output / name).is_file() or _sha256(output / name) != expected:
            problems.append(f'hash mismatch {name}')
    try:
        with np.load(output / 'trace.npz', allow_pickle=False) as trace:
            arrays = {k: trace[k] for k in trace.files}
    except (OSError, ValueError, KeyError) as exc:
        return problems + [f'trace unreadable: {type(exc).__name__}']
    steps = int(record.get('steps_executed', -1))
    if steps < 1:
        problems.append('steps_executed must be positive')
    for key in ('action', 'reward', 'terminated', 'truncated', 'step'):
        if key not in arrays:
            problems.append(f'trace missing {key}')
        elif arrays[key].shape[0] != steps:
            problems.append(f'trace length mismatch {key}: {arrays[key].shape[0]} != {steps}')
    if 'observation' in arrays and arrays['observation'].shape[0] != steps + 1:
        problems.append('observation length must be steps + 1')
    for key in ('reward', 'action'):
        if key in arrays and not np.isfinite(arrays[key]).all():
            problems.append(f'trace {key} contains non-finite values')
    if 'reward' in arrays:
        total = float(np.sum(arrays['reward']))
        if abs(total - float(record.get('episode_return', float('nan')))) > 1e-9:
            problems.append('episode_return does not match the reward trace')
        if abs(total - float(record.get('reward_sum', float('nan')))) > 1e-9:
            problems.append('reward_sum does not match the reward trace')
    if 'step' in arrays and steps:
        if not np.array_equal(arrays['step'], np.arange(1, steps + 1)):
            problems.append('step index must be 1..N')
    for key, flag in (('terminated', 'terminated'), ('truncated', 'truncated')):
        if key in arrays and steps:
            if bool(arrays[key][-1]) != bool(record.get(flag)):
                problems.append(f'{flag} flag disagrees with the trace')
    dt = record.get('control_dt')
    sim = record.get('sim_time_s')
    if dt is not None:
        if not isinstance(dt, (int, float)) or not math.isfinite(dt) or dt <= 0:
            problems.append('control_dt must be positive and finite')
        elif not isinstance(sim, (int, float)) or abs(sim - steps * dt) > 1e-9:
            problems.append('sim_time_s must equal steps * control_dt')
    elif sim is not None:
        problems.append('sim_time_s without a control_dt')
    if record.get('horizon_steps', 0) < steps:
        problems.append('steps exceed horizon_steps')
    if record.get('stop_reason') == 'budget':
        if steps != record.get('horizon_steps') or record.get('terminated') or record.get('truncated'):
            problems.append('budget stop requires full horizon and no environment end flag')
    elif record.get('stop_reason') == 'environment':
        if not (record.get('terminated') or record.get('truncated')):
            problems.append('environment stop requires terminated or truncated')
    else:
        problems.append('stop_reason must be environment or budget')
    if record.get('success') is not None and not isinstance(record.get('success'), bool):
        problems.append('success must be Boolean or null')
    if record.get('success') is None and record.get('success_source') is not None:
        problems.append('unknown success requires success_source=null')
    if not record.get('source_digest'):
        problems.append('source_digest missing')
    if not record.get('model_digest'):
        problems.append('model_digest missing')
    return problems
