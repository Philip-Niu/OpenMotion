"""Trace schema v2: actual initial state, full physics/control timeline and command chain.

v1 trace_evaluator output is retained as historical evidence. This module validates the
replayable arrays rather than accepting runner success booleans.
"""
from __future__ import annotations
import hashlib
import re
from pathlib import Path
import numpy as np

SCHEMA = 'openmotion.trace.v2'
REQUIRED_ARRAYS = (
    'time_s', 'control_step', 'root', 'quat_wxyz', 'qpos', 'qvel',
    'requested_command', 'applied_command', 'consumed_command', 'action',
    'contacts', 'termination_flags', 'initial_qpos', 'initial_qvel',
)
REQUIRED_METADATA = (
    'task_id', 'deployment_id', 'episode_id', 'control_dt_s', 'physics_dt_s',
    'horizon_s', 'initial_qpos_sha256', 'initial_qvel_sha256',
)


def _sha(array) -> str:
    return hashlib.sha256(np.asarray(array, dtype=float).tobytes()).hexdigest()


def write_trace_v2(path, arrays: dict, metadata: dict) -> Path:
    missing = [k for k in REQUIRED_ARRAYS if k not in arrays]
    missing += [k for k in REQUIRED_METADATA if k not in metadata]
    if missing:
        raise ValueError(f'trace-v2 missing fields: {missing}')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{k: np.asarray(v) for k, v in arrays.items()},
                        **{k: np.asarray(v) for k, v in metadata.items()})
    return path


def validate_trace_v2(path) -> dict:
    problems = []
    with np.load(path, allow_pickle=False) as z:
        keys = set(z.files)
        missing = [k for k in REQUIRED_ARRAYS + REQUIRED_METADATA if k not in keys]
        if missing:
            problems.append(f'missing fields: {missing}')
        time = np.asarray(z['time_s'], dtype=float)
        if time.ndim != 1 or len(time) < 2:
            problems.append('time_s must be a 1-D array with >=2 samples')
        else:
            if not np.isfinite(time).all():
                problems.append('time_s contains non-finite values')
            if not np.all(np.diff(time) > 0):
                problems.append('time_s is not strictly increasing')
        if 'task_start_time_s' in keys or 'task_window_schema' in keys:
            from openmotion.bench.physical_preparation import task_window
            try:task_window(z,time)
            except (ValueError,TypeError,IndexError) as exc:problems.append(str(exc))
        for name in ('root', 'quat_wxyz', 'qpos', 'qvel', 'action', 'requested_command',
                     'applied_command', 'consumed_command'):
            if name in keys:
                value = np.asarray(z[name], dtype=float)
                if value.ndim != 2 or value.shape[0] != len(time):
                    problems.append(f'{name} shape {value.shape} does not match time {len(time)}')
                if not np.isfinite(value).all():
                    problems.append(f'{name} contains non-finite values')
        for name in ('control_step', 'physics_step'):
            if name in keys and len(np.asarray(z[name])) != len(time):
                problems.append(f'{name} length does not match time')
        if 'contacts' in keys and np.asarray(z['contacts']).shape[:2] != (len(time), 2):
            problems.append('contacts must be [time,2]')
        if 'termination_flags' in keys:
            flags = np.asarray(z['termination_flags'])
            if flags.ndim != 2 or flags.shape[0] != len(time):
                problems.append('termination_flags must be [time, n_terms]')
        if 'initial_qpos' in keys:
            q = np.asarray(z['initial_qpos'], dtype=float)
            if q.ndim != 1 or not np.isfinite(q).all():
                problems.append('initial_qpos must be a finite vector')
            elif 'initial_qpos_sha256' in keys and _sha(q) != str(z['initial_qpos_sha256'].item()):
                problems.append('initial_qpos hash mismatch')
        if 'initial_qvel' in keys:
            v = np.asarray(z['initial_qvel'], dtype=float)
            if v.ndim != 1 or not np.isfinite(v).all():
                problems.append('initial_qvel must be a finite vector')
            elif 'initial_qvel_sha256' in keys and _sha(v) != str(z['initial_qvel_sha256'].item()):
                problems.append('initial_qvel hash mismatch')
        for name in ('protocol_sha256', 'deployment_sha256', 'code_sha256'):
            if name in keys:
                value = str(z[name].item())
                if not re.fullmatch(r'[0-9a-f]{64}', value):
                    problems.append(f'{name} is not a lowercase sha256 digest')
        if 'split' in keys and not str(z['split'].item()):
            problems.append('split must be non-empty')
        if 'reset_seed' in keys:
            seed = np.asarray(z['reset_seed'])
            if seed.ndim != 0 or not np.isfinite(float(seed)):
                problems.append('reset_seed must be a finite scalar')
    return {'ok': not problems, 'problems': problems, 'path': str(path)}
