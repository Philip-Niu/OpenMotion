"""Shared time-stamped trace evaluator for native/common walking evidence.

The evaluator consumes only measured arrays (time, root position, tilt, foot contacts,
actual command) and computes basic-walk and flat-task metrics. Native success booleans are
never accepted as inputs.
"""
from __future__ import annotations
import json
import math
from pathlib import Path
import numpy as np
from openmotion.bench.basic_qualification import PROTOCOL, evaluate_basic_walk


def _support_transfers(contacts):
    if contacts is None or contacts.ndim != 2 or contacts.shape[1] < 2:
        return 0
    db = np.zeros_like(contacts)
    db[1:] = contacts[1:] & contacts[:-1]
    prev = None
    transfers = 0
    for flags in db:
        if flags[0] and not flags[1]:
            cur = 0
        elif flags[1] and not flags[0]:
            cur = 1
        else:
            continue
        if prev is not None and prev != cur:
            transfers += 1
        prev = cur
    return transfers


def evaluate_trace(trace_path, height_m, requested_speed_mps, duration_s=20.0):
    with np.load(trace_path) as t:
        time_s = np.asarray(t['time_s'], dtype=float)
        root = np.asarray(t['root'], dtype=float)
        tilt = np.asarray(t['tilt'], dtype=float)
        contacts = np.asarray(t['contacts'], dtype=bool) if 'contacts' in t else None
        command = np.asarray(t['applied_command'], dtype=float) if 'applied_command' in t else None
    if len(time_s) < 2:
        raise ValueError('trace has fewer than two time samples')
    elapsed = float(time_s[-1] - time_s[0])
    forward = float(root[-1, 0] - root[0, 0])
    speed = forward / elapsed if elapsed else 0.0
    speeds = np.diff(root[:, 0]) / np.maximum(np.diff(time_s), 1e-9)
    rmse = float(np.sqrt(np.mean((speeds - requested_speed_mps) ** 2))) if len(speeds) else None
    support = _support_transfers(contacts)
    command_consumed = bool(command is not None and len(command) > 0
                            and np.all(np.isfinite(command))
                            and np.all(np.abs(command - requested_speed_mps) <= 1e-6))
    basic = evaluate_basic_walk(forward_m=forward, height_m=height_m,
                                max_tilt_rad=float(tilt.max()),
                                alternating_support_transfers=support,
                                command_consumed=command_consumed,
                                requested_speed_mps=requested_speed_mps,
                                actual_speed_mps=speed)
    flat = {'mean_speed_fraction': speed / requested_speed_mps if requested_speed_mps else None,
            'relative_rmse': rmse / requested_speed_mps if requested_speed_mps and rmse is not None else None,
            'speed_rmse_mps': rmse,
            'max_tilt_rad': float(tilt.max()),
            'duration_ok': elapsed >= duration_s - 0.1,
            'passes_flat_task': bool(elapsed >= duration_s - 0.1 and
                                     speed >= 0.5 * requested_speed_mps and
                                     rmse is not None and rmse <= 0.35 * requested_speed_mps and
                                     float(tilt.max()) <= 0.8)}
    return {'schema': 'openmotion.trace_evaluator.v1', 'trace': str(trace_path),
            'elapsed_s': elapsed, 'forward_m': forward, 'mean_speed_mps': speed,
            'max_tilt_rad': float(tilt.max()), 'support_transfers': support,
            'command_consumed': command_consumed, 'basic': basic, 'flat_task': flat}
