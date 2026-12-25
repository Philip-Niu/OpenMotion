"""Production Figure-1 runner (evaluation contract v2).

Implements the executable episode path used for the final six-task benchmark:

* protocol identity is recomputed and must be frozen; deployment identity is checked
  (learned deployments require checkpoint/config/model hashes, classical ones require a
  declared controller implementation);
* one episode is executed through `terrain_matrix.trial` with the task schedule, and the
  full native row is retained instead of being reduced to a few summary fields;
* the S0 contract computes termination semantics, rejects NaN/Inf/missing metrics, and
  records the requested/applied/consumed command verification and physical clock state;
* validation selection refuses incomplete task x seed matrices.

The protocol used here must be a v2 document; the old v1.3 queue stays diagnostic evidence.
"""
from __future__ import annotations

import hashlib
import json
import time
import uuid
from pathlib import Path

import numpy as np

from openmotion.bench import champion_benchmark as cb
from openmotion.bench import champion_contract_v2 as c
from openmotion.bench import resource_binding as rb
from openmotion.bench import run_identity as ri
from openmotion.bench import terrain_matrix as tm
from openmotion.bench.trace_v2 import write_trace_v2


class ProtocolRefusal(ValueError):
    pass


class DeploymentRefusal(ValueError):
    pass


def _episode_identity(protocol: dict, deployment: dict, task_id: str, seed: int) -> str:
    payload = {'protocol_sha256': protocol['protocol_sha256'],
               'deployment_sha256': ri.deployment_sha256(deployment),
               'task_id': task_id, 'seed': int(seed)}
    return ri.canonical_sha256(payload)


def _write_v2_trace(trace_path: Path, row: dict, protocol: dict, deployment: dict,
                    task_id: str, seed: int, split: str) -> Path | None:
    """Convert the production terrain trace into trace-v2 when full state is present."""
    with np.load(trace_path) as z:
        if 'qvel' not in z.files:
            return None
        time_s = np.asarray(z['time_s'], dtype=float)
        qpos = np.asarray(z['qpos'], dtype=float)
        qvel = np.asarray(z['qvel'], dtype=float)
        contacts = np.asarray(z['foot_contacts'], dtype=bool)
        if time_s.ndim != 1 or len(time_s) < 2 or qpos.shape[0] != len(time_s) or qvel.shape[0] != len(time_s):
            return None
        if contacts.ndim != 2 or contacts.shape[0] != len(time_s) or contacts.shape[1] != 2:
            return None
        n = len(time_s)
        requested = np.asarray(z['command_requested'], dtype=float)
        applied = np.asarray(z['command_applied'], dtype=float)
        consumed = np.asarray(z['command_consumed'], dtype=float)
        initial_qpos = np.asarray(z['initial_qpos'], dtype=float)
        initial_qvel = np.asarray(z['initial_qvel'], dtype=float)
        action = np.asarray(z['action_offset'], dtype=float)
        root = np.asarray(z['base_pos'], dtype=float) if 'base_pos' in z.files else qpos[:, :3]
    termination = np.zeros((n, 1), dtype=bool)
    if row.get('fell'):
        termination[-1, 0] = True
    metadata = {
        'task_id': task_id,
        'deployment_id': deployment['deployment_id'],
        'episode_id': f"{deployment['deployment_id']}__{task_id}__s{int(seed)}",
        'control_dt_s': float(row.get('control_dt_s') or .02),
        'physics_dt_s': float(row.get('physics_dt_s') or .002),
        'horizon_s': float(protocol['tasks'][task_id].get('duration_s') or row.get('survived_s') or 20.0),
        'initial_qpos_sha256': hashlib.sha256(initial_qpos.tobytes()).hexdigest(),
        'initial_qvel_sha256': hashlib.sha256(initial_qvel.tobytes()).hexdigest(),
        'protocol_sha256': str(protocol['protocol_sha256']),
        'deployment_sha256': ri.deployment_sha256(deployment),
        'code_sha256': ri.code_tree_sha256(),
        'split': str(split),
        'reset_seed': int(seed),
    }
    physics_dt = float(metadata['physics_dt_s'])
    physics_step = np.rint(time_s / physics_dt).astype(int) if physics_dt > 0 else np.arange(n, dtype=int)
    arrays = {
        'time_s': time_s,
        'control_step': np.arange(n, dtype=int),
        'physics_step': physics_step,
        'root': root,
        'quat_wxyz': qpos[:, 3:7],
        'qpos': qpos,
        'qvel': qvel,
        'requested_command': requested,
        'applied_command': applied,
        'consumed_command': consumed,
        'action': action,
        'contacts': contacts,
        'termination_flags': termination,
        'initial_qpos': initial_qpos,
        'initial_qvel': initial_qvel,
    }
    out = trace_path.with_name(trace_path.stem + '.v2.npz')
    write_trace_v2(out, arrays, metadata)
    return out


def validate_protocol(protocol: dict) -> None:
    ok, problems = c.validate_protocol_identity(protocol)
    if not ok:
        raise ProtocolRefusal('protocol identity refused: ' + ','.join(problems))
    if not protocol.get('tasks'):
        raise ProtocolRefusal('protocol has no task definitions')


def validate_deployment(deployment: dict) -> None:
    ok, problems = c.validate_deployment_identity(deployment)
    if not ok:
        raise DeploymentRefusal('deployment identity refused: ' + ','.join(problems))
    for key in ('deployment_id', 'body_id', 'method', 'family'):
        if not deployment.get(key):
            raise DeploymentRefusal(f'deployment missing {key}')


def run_episode(protocol: dict, deployment: dict, task_id: str, seed: int, split: str,
                outdir: str | Path) -> dict:
    validate_protocol(protocol)
    validate_deployment(deployment)
    if task_id not in protocol['tasks']:
        raise ProtocolRefusal(f'task {task_id!r} is not defined by the protocol')
    meta = cb.TASKS[task_id]
    out = Path(outdir)
    for d in ('runs', 'traces', 'models'):
        (out / d).mkdir(parents=True, exist_ok=True)
    # The declared bytes are verified before any physics step. A hash mismatch refuses the
    # episode; it is never scored and cannot silently enter a result matrix.
    binding = rb.bind_deployment(deployment, require=bool(protocol.get('require_resource_binding')))
    task_spec = cb.task_spec(task_id)
    task_cfg = protocol['tasks'][task_id]
    for key in ('settle_time_s', 'auto_reset', 'command_max_lag_steps', 'heading_gain'):
        if key in task_cfg:
            task_spec[key] = task_cfg[key]
    job = (deployment['body_id'], deployment['method'], meta['terrain'], int(seed),
           float(meta['duration_s']), str(out), cb.COMMAND_SCALE,
           cb.method_profile(deployment['method']), 'diagnostic_unchecked',
           float(meta.get('difficulty', 1.0)))
    tic = time.perf_counter()
    row = tm.trial(job, task_spec=task_spec)
    wall = time.perf_counter() - tic
    # The loader's own resource record is checked against the declaration. A mismatch is a
    # refused episode, not a scored failure.
    loaded_binding = rb.verify_loaded_resources(binding, row)
    trace_path = out / str(row.get('trace', '')) if row.get('trace') else None
    gates = protocol['tasks'][task_id]['gates']
    if row.get('status') == 'completed' and trace_path is not None and trace_path.is_file():
        scored = cb.score_episode(row, cb._load_trace(trace_path), task_id, gates)
    else:
        scored = {'task_success': None, 'horizon_completed': None, 'metrics': {}, 'failure_gates': []}
    metrics = scored.get('metrics', {})
    termination = c.termination({
        'fell': bool(row.get('fell')), 'fall_reason': row.get('fall_reason'),
        'steps': row.get('physics_steps') or (row.get('control_decision_steps') or
                  int(round(float(row.get('survived_s') or 0.0) / max(float(row.get('control_dt_s') or .02), 1e-9)))),
        'numerical_error': bool(row.get('trace_nonfinite')),
    }, max_steps=max(1, int(round(float(meta['duration_s']) / max(float(row.get('control_dt_s') or .02), 1e-9)))))
    H = float(row.get('height_m') or 1.0)
    exposure = float(row.get('physical_elapsed_s') or 0.0)
    command = float(row.get('command_mps') or 0.0)
    contract_metrics = {
        'horizon_completed': row.get('status') == 'completed' and bool(row.get('full_horizon')),
        'forward_heights': row.get('forward_heights'),
        'max_tilt_rad': row.get('max_tilt_rad'),
        'max_lateral_H': row.get('max_lateral_heights'),
        'height_m': H,
        'mean_forward_speed_mps': (float(row.get('forward_m') or 0.0) / exposure) if exposure > 0 else None,
        'tracking_rmse_mps': row.get('tracking_rmse_mps'),
        'command_delivery_verified': bool(row.get('command_consumed_verified')),
    }
    if task_id == 'stop_go':
        contract_metrics.update({
            'stop_window_mean_speed_mps': metrics.get('stop_window_mean_speed_mps'),
            'restart_displacement_m': metrics.get('restart_displacement_m'),
            'final_speed_error_mps': metrics.get('final_speed_error_mps'),
        })
    if task_id == 'push_recovery':
        pushes = cb.task_spec('push_recovery')['pushes']
        tilts = [metrics.get(f'post_push_{t0:.0f}s_max_tilt_rad') for t0, *_ in pushes]
        lats = [metrics.get(f'post_push_{t0:.0f}s_lateral_m') for t0, *_ in pushes]
        contract_metrics.update({
            'push_window_max_tilt_rad': max((v for v in tilts if v is not None), default=None),
            'push_window_max_lateral_H': (max((v for v in lats if v is not None), default=None) / H
                                           if any(v is not None for v in lats) else None),
            'final_speed_error_mps': metrics.get('final_speed_error_mps'),
        })
    if row.get('status') == 'completed':
        contract_ok, contract_failures = c.task_success(task_id, contract_metrics, gates, command)
    else:
        contract_ok, contract_failures = False, [f'run_status:{row.get("status")}']
    trace_meta = {}
    if trace_path is not None and trace_path.is_file():
        with np.load(trace_path) as trace:
            if 'command_consumed' in trace:
                consumed = trace['command_consumed']
                trace_meta['command_consumed_verified'] = bool(
                    np.isfinite(consumed).all() and row.get('command_consumed_verified'))
            if 'initial_qvel' in trace:
                trace_meta['initial_qvel_sha256'] = hashlib.sha256(
                    np.asarray(trace['initial_qvel'], dtype=float).tobytes()).hexdigest()
            if 'terminal_qpos' in trace:
                trace_meta['terminal_qpos_sha256'] = hashlib.sha256(
                    np.asarray(trace['terminal_qpos'], dtype=float).tobytes()).hexdigest()
                trace_meta['terminal_qvel_sha256'] = hashlib.sha256(
                    np.asarray(trace['terminal_qvel'], dtype=float).tobytes()).hexdigest()
    trace_v2_path, trace_v2_error = None, None
    if trace_path is not None and trace_path.is_file():
        try:
            trace_v2_path = _write_v2_trace(trace_path, row, protocol, deployment, task_id, seed, split)
        except Exception as exc:
            trace_v2_error = f'{type(exc).__name__}: {exc}'
    identity = _episode_identity(protocol, deployment, task_id, seed)
    return {
        'schema': 'openmotion.figure1_episode.v2',
        'episode_id': str(uuid.uuid4()), 'identity_sha256': identity,
        'attempt_id': f'{time.time_ns()}',
        'protocol_id': protocol['protocol_id'], 'protocol_sha256': protocol['protocol_sha256'],
        'deployment_sha256': ri.deployment_sha256(deployment),
        'code_sha256': ri.code_tree_sha256(),
        'split': split, 'deployment': deployment,
        'deployment_id': deployment['deployment_id'], 'body_id': deployment['body_id'],
        'method_id': deployment['method'], 'family': deployment['family'],
        'algorithm_id': deployment.get('algorithm_id') or deployment['method'], 'task_id': task_id,
        'reset_seed': int(seed), 'scenario_id': meta['terrain'],
        'planned_horizon_s': meta['duration_s'],
        'control_dt_s': row.get('control_dt_s'), 'physics_dt_s': row.get('physics_dt_s'),
        'time_origin_s': row.get('time_origin_s'),
        'physical_elapsed_s': row.get('physical_elapsed_s'),
        'clock_contract': row.get('clock_contract'),
        'settle_time_s': row.get('settle_time_s'),
        'auto_reset': row.get('auto_reset'),
        'initial_state': {'qpos_sha256': row.get('reset_qpos_sha256'),
                          'qvel_sha256': row.get('initial_qvel_sha256'),
                          'act_sha256': row.get('initial_act_sha256'),
                          'observation_sha256': row.get('initial_observation_sha256')},
        'terminal_state': {'qpos_sha256': row.get('terminal_qpos_sha256'),
                           'qvel_sha256': row.get('terminal_qvel_sha256'),
                           'time_s': row.get('terminal_time_s')},
        'pre_reset_terminal_state': {'qpos_sha256': row.get('terminal_qpos_sha256'),
                                     'qvel_sha256': row.get('terminal_qvel_sha256')},
        'termination': termination,
        'command': {'consumed_verified': row.get('command_consumed_verified'),
                    'trace_sha256': row.get('command_trace_sha256')},
        'resource_binding': {'declared': binding['actual'], 'tree_sha256': binding['tree_sha256'],
                             'loaded': loaded_binding},
        'legacy_task_success': scored.get('task_success'),
        'legacy_failure_gates': metrics.get('failure_gates', []),
        'contract_task_success': contract_ok, 'contract_failure_gates': contract_failures,
        'nan_or_inf_trace': bool(row.get('trace_nonfinite')),
        'run_status': row.get('status'), 'run_identity': row.get('protocol_sha256'),
        'native_row': {k: row.get(k) for k in (
            'status', 'success', 'full_horizon', 'fell', 'fall_reason', 'survived_s',
            'forward_m', 'forward_heights', 'max_tilt_rad', 'max_lateral_heights',
            'tracking_rmse_mps', 'tracking_rmse_normalized', 'command_mps',
            'compiled_model_sha256', 'controller_recipe', 'controller_resources', 'resources',
            'command_consumed_verified', 'command_consumption_residual',
            'command_consumption_consistent', 'command_consumption_lag_steps',
            'command_max_lag_steps', 'settle_time_s', 'auto_reset',
            'trace_nonfinite', 'error')},
        'trace_uri': str(trace_path) if trace_path else None,
        'trace_sha256': row.get('trace_sha256'),
        'trace_v2_uri': str(trace_v2_path) if trace_v2_path else None,
        'trace_v2_error': trace_v2_error,
        'wall_s': wall,
        **trace_meta,
    }


def select_candidates(protocol: dict, validation_rows: list[dict], tasks=None,
                      required_seeds=None, common_bodies=None,
                      expected_split='validation') -> dict:
    """Select validation winners from complete production/legacy matrices.

    Production rows use ``contract_task_success``; legacy rows may use ``task_success``.
    When rows carry identity fields, protocol/split/duplicate checks are enforced. Body
    winners average six tasks equally and pick one deployment per body. Family winners
    average each algorithm over tasks within a body, then equally over the declared common
    bodies. Ties use canonical candidate-ID lexicographic order.
    """
    tasks = list(tasks or protocol['tasks'].keys())
    rows = list(validation_rows)
    identity_mode = any('protocol_sha256' in row or 'split' in row for row in rows)
    if identity_mode:
        protocol_hash = protocol.get('protocol_sha256')
        seen = set()
        for row in rows:
            if protocol_hash and row.get('protocol_sha256') != protocol_hash:
                raise ValueError('selection row protocol hash mismatch')
            if row.get('split', expected_split) != expected_split:
                raise ValueError(f'selection row split {row.get("split")!r} != {expected_split!r}')
            key = (row.get('deployment_id'), row.get('task_id'), row.get('reset_seed'))
            if key in seen:
                raise ValueError(f'duplicate validation key {key}')
            seen.add(key)
    seeds = set(int(s) for s in required_seeds) if required_seeds else set()
    if not seeds:
        seeds = set(int(row['reset_seed']) for row in rows if c.row_task_success(row) is not None)
    eligibility = c.eligible_candidates(rows, tasks=tasks, required_seeds=tuple(sorted(seeds)))
    rates = {}
    meta = {}
    for row in rows:
        dep = row['deployment_id']
        if dep not in eligibility['eligible']:
            continue
        success = c.row_task_success(row)
        if success is None:
            continue
        rates.setdefault(dep, []).append(1.0 if success else 0.0)
        meta.setdefault(dep, {'body_id': row.get('body_id'),
                              'family': row.get('family'),
                              'algorithm_id': row.get('algorithm_id') or row.get('method_id')})
    ranked = sorted(((dep, sum(vals) / len(vals), len(vals)) for dep, vals in rates.items()),
                    key=lambda item: (-item[1], item[0]))
    result = {
        'eligible': eligibility['eligible'], 'rejected': eligibility['rejected'],
        'ranked': [{'deployment_id': dep, 'mean_task_success': rate, 'episodes': n}
                   for dep, rate, n in ranked],
        'winner': ranked[0][0] if ranked else None,
        'required_seeds': sorted(seeds),
        'body_winners': {},
        'family_winners': {},
    }
    # Body winners: average six tasks equally, then canonical-ID tie break.
    by_body = {}
    for dep, rate, n in ranked:
        body = meta.get(dep, {}).get('body_id')
        if body:
            by_body.setdefault(body, []).append((dep, rate))
    for body, entries in sorted(by_body.items()):
        entries.sort(key=lambda item: (-item[1], item[0]))
        result['body_winners'][body] = {'deployment_id': entries[0][0],
                                        'mean_task_success': entries[0][1],
                                        'ranked': [{'deployment_id': d, 'mean_task_success': s}
                                                   for d, s in entries]}
    # Family winners: per-body task mean, then equal mean over common bodies.
    family_algorithms = {}
    for dep, rate, n in ranked:
        info = meta.get(dep, {})
        family = info.get('family')
        algorithm = info.get('algorithm_id')
        body = info.get('body_id')
        if family and algorithm and body:
            family_algorithms.setdefault(family, {}).setdefault(algorithm, {})[body] = rate
    bodies = list(common_bodies) if common_bodies is not None else None
    for family, algorithms in sorted(family_algorithms.items()):
        scored = []
        for algorithm, per_body in algorithms.items():
            use_bodies = bodies if bodies is not None else sorted(per_body)
            if not use_bodies or any(body not in per_body for body in use_bodies):
                continue
            score = sum(per_body[body] for body in use_bodies) / len(use_bodies)
            scored.append((algorithm, score, use_bodies))
        scored.sort(key=lambda item: (-item[1], item[0]))
        if scored:
            result['family_winners'][family] = {
                'algorithm_id': scored[0][0], 'mean_task_success': scored[0][1],
                'common_bodies': scored[0][2],
                'ranked': [{'algorithm_id': a, 'mean_task_success': s, 'common_bodies': b}
                           for a, s, b in scored],
            }
    return result
