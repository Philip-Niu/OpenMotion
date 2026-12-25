"""Champion benchmark v1: six-task, multi-family, matched-body comparison.

Every episode is executed by the frozen native runner
(openmotion.bench.terrain_matrix.trial) with an optional task_spec that only adds
a time-varying command schedule and/or push schedule; physics, reset, model and
controller identities stay inside the existing audit trail. Task success is then
computed from the returned trace with the gates frozen in protocols.json.

This module is the executable half of G4B. It does not invent results: episodes
are only written after a real simulation completes.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

G = 9.81

TASK_ORDER = ['flat_tracking', 'slope_traversal', 'step_traversal',
              'rough_traversal', 'stop_go', 'push_recovery']

FAMILY_OF = {
    'cpg': 'template_feedback',
    'raibert': 'template_feedback',
    'dcm': 'template_feedback',
    'shooting_mpc': 'model_optimization',
    'kinematic_qp': 'model_optimization',
    'playground': 'reward_driven_rl',
    'agile': 'reward_driven_rl',
    'velstand': 'reward_driven_rl',
    'alpha_walking': 'reward_driven_rl',
}

PLAYGROUND_BODIES = ['unitree_go1', 'unitree_g1', 'booster_t1', 'apptronik_apollo', 'berkeley_humanoid']
# Local policy availability in the frozen platform snapshot (2026-11-26): only
# g1_policy.onnx and t1_policy.onnx exist; go1 has no local checkpoint in this snapshot.
PLAYGROUND_POLICY_BODIES = ['unitree_g1', 'booster_t1']

BODY_POOL = ['unitree_g1', 'microduck', 'unitree_go1', 'booster_t1', 'apptronik_apollo',
             'berkeley_humanoid', 'unitree_h1', 'unitree_h1_2', 'agility_cassie', 'fourier_n1']

TEMPLATE_METHODS = ['cpg', 'raibert', 'dcm']
OPT_METHODS = ['shooting_mpc', 'kinematic_qp']

# development seeds freeze thresholds; validation selects; test scores.
DEV_SEEDS = list(range(34001, 34004))
VALIDATION_SEEDS = list(range(35001, 35006))
TEST_SEEDS = list(range(36001, 36021))

COMMAND_SCALE = 0.12


def task_spec(task_id: str) -> dict:
    if task_id == 'stop_go':
        return {'task_id': task_id,
                'command_schedule': [[0.0, 5.0, 1.0], [5.0, 9.0, 0.0], [9.0, 20.0, 1.0]]}
    if task_id == 'push_recovery':
        return {'task_id': task_id,
                'command_schedule': [[0.0, 20.0, 1.0]],
                'pushes': [[4.0, 0.12, 1, 0.15], [8.0, 0.12, 1, -0.15], [12.0, 0.12, 1, 0.15]]}
    return {'task_id': task_id, 'command_schedule': [[0.0, 20.0, 1.0]]}


TASKS = {
    'flat_tracking': {'terrain': 'flat', 'duration_s': 20.0, 'goal_H': 2.0},
    'slope_traversal': {'terrain': 'ramp', 'duration_s': 20.0, 'goal_H': 5.0},
    'step_traversal': {'terrain': 'steps', 'duration_s': 20.0, 'goal_H': 3.3},
    'rough_traversal': {'terrain': 'rough', 'duration_s': 20.0, 'goal_H': 4.7},
    'stop_go': {'terrain': 'flat', 'duration_s': 20.0, 'goal_H': 2.0},
    'push_recovery': {'terrain': 'flat', 'duration_s': 20.0, 'goal_H': 2.0},
}


def method_profile(method: str) -> str:
    if method == 'playground':
        return 'playground'
    if method == 'agile':
        return 'agile'
    return 'catalog'


def candidates_for_body(body_id: str) -> list[str]:
    methods = list(TEMPLATE_METHODS) + list(OPT_METHODS)
    if body_id in PLAYGROUND_POLICY_BODIES:
        methods.append('playground')
    if body_id == 'unitree_g1':
        methods.append('agile')
    if body_id == 'microduck':
        methods += ['velstand', 'alpha_walking']
    return methods


def deployment_id(body_id: str, method: str) -> str:
    return f'{body_id}__{method}'


def _load_trace(path: Path) -> dict:
    import numpy as np
    with np.load(path) as data:
        return {k: data[k] for k in data.files}


def _weighted_time(times, values):
    import numpy as np
    t = np.asarray(times, dtype=float)
    v = np.asarray(values, dtype=float)
    if len(t) == 0:
        return 0.0, 0.0
    dt = np.diff(t, prepend=t[0])
    dt[0] = dt[1] if len(dt) > 1 else 1.0
    return float(np.sum(dt * v)), float(np.sum(dt))


def score_episode(row: dict, trace: dict, task_id: str, gates: dict) -> dict:
    """Compute the frozen task gate and secondary metrics from raw trace."""
    import numpy as np
    H = float(row['height_m'])
    v = float(row['command_mps'])
    times = np.asarray(trace['time_s'], dtype=float)
    vel = np.asarray(trace['velocity_world'], dtype=float)
    pos = np.asarray(trace['base_pos'], dtype=float)
    tilt = np.asarray(trace['tilt'], dtype=float)
    scale = trace.get('command_scale', np.ones(len(times)))
    scale = np.asarray(scale, dtype=float)
    dt = np.diff(times, prepend=times[0])
    effective = float(dt.sum())
    cmd = v * scale
    ex = vel[:, 0] - cmd
    ey = vel[:, 1]
    err = np.sqrt(ex * ex + ey * ey)
    rmse = float(np.sqrt(np.sum(dt * err * err) / effective)) if effective > 0 else float('nan')
    err_mean = float(np.sum(dt * err) / effective) if effective > 0 else float('nan')
    metrics = {
        'exposure_s': effective,
        'tracking_rmse_mps': rmse,
        'planar_error_norm_mean_mps': err_mean,
        'tracking_rmse_normalized': rmse / math.sqrt(G * H),
        'net_displacement_m': float(pos[-1, 0] - pos[0, 0]),
        'forward_heights': float((pos[-1, 0] - pos[0, 0]) / H),
        'max_tilt_rad': float(np.max(tilt)) if len(tilt) else float('nan'),
    }
    failures = []
    full = bool(row.get('full_horizon')) and row.get('status') == 'completed'
    if not full:
        failures.append('horizon_incomplete')
    if row.get('fell') and row.get('fall_reason'):
        failures.append('fall:' + str(row['fall_reason']))
    if metrics['max_tilt_rad'] > gates['max_tilt_rad']:
        failures.append('tilt')
    lat = float(np.max(np.abs(pos[:, 1] - pos[0, 1]))) if len(pos) else 0.0
    metrics['max_lateral_m'] = lat
    if lat > gates['max_lateral_H'] * H:
        failures.append('lateral')
    if task_id in ('slope_traversal', 'step_traversal', 'rough_traversal'):
        if metrics['forward_heights'] < TASKS[task_id]['goal_H']:
            failures.append('forward_progress')
    elif task_id == 'flat_tracking':
        if metrics['tracking_rmse_normalized'] > gates['flat_rmse_normalized']:
            failures.append('speed_error')
    elif task_id == 'stop_go':
        stop = (times >= 5.0) & (times < 9.0)
        if not stop.any():
            failures.append('stop_window_missing')
        else:
            stop_speed = float(np.mean(np.abs(vel[stop, 0])))
            metrics['stop_window_mean_speed_mps'] = stop_speed
            if stop_speed > gates['stop_speed_fraction'] * v:
                failures.append('stop_speed')
        restart = times >= 9.0
        if restart.any():
            idx = np.where(restart)[0][0]
            restart_disp = float(pos[-1, 0] - pos[idx, 0])
            metrics['restart_displacement_m'] = restart_disp
            if restart_disp < gates['restart_forward_H'] * H:
                failures.append('restart_progress')
        else:
            failures.append('restart_window_missing')
        final = times >= times[-1] - 2.0
        if final.any():
            final_err = abs(float(np.mean(vel[final, 0])) - v)
            metrics['final_speed_error_mps'] = final_err
            if final_err > gates['stop_go_final_speed_fraction'] * v:
                failures.append('final_speed')
    elif task_id == 'push_recovery':
        for t0, dur, axis, delta in task_spec('push_recovery')['pushes']:
            window = (times >= t0) & (times <= t0 + 2.0)
            if window.any():
                post_tilt = float(np.max(tilt[window]))
                excursion = float(np.max(np.abs(pos[window, 1] - pos[window][0, 1])))
                metrics[f'post_push_{t0:.0f}s_max_tilt_rad'] = post_tilt
                metrics[f'post_push_{t0:.0f}s_lateral_m'] = excursion
                if post_tilt > gates['push_max_tilt_rad']:
                    failures.append(f'push_{t0:.0f}s_tilt')
                if excursion > gates['push_lateral_H'] * H:
                    failures.append(f'push_{t0:.0f}s_lateral')
        final = times >= times[-1] - 2.0
        if final.any():
            final_err = abs(float(np.mean(vel[final, 0])) - v)
            metrics['final_speed_error_mps'] = final_err
            if final_err > gates['push_final_speed_fraction'] * v:
                failures.append('final_speed')
    metrics['failure_gates'] = failures
    return {'task_success': not failures, 'horizon_completed': full, 'metrics': metrics}


def run_episode(protocol: dict, body_id: str, method: str, task_id: str, seed: int,
                split: str, outdir: str) -> dict:
    from openmotion.bench import terrain_matrix as tm
    out = Path(outdir)
    for d in ('runs', 'traces', 'models'):
        (out / d).mkdir(parents=True, exist_ok=True)
    meta = TASKS[task_id]
    profile = method_profile(method)
    job = (body_id, method, meta['terrain'], seed, meta['duration_s'], str(out),
           COMMAND_SCALE, profile, 'diagnostic_unchecked', float(meta.get('difficulty', 1.0)))
    tic = time.perf_counter()
    row = tm.trial(job, task_spec=task_spec(task_id))
    wall = time.perf_counter() - tic
    trace_path = out / str(row.get('trace', ''))
    gates = protocol['tasks'][task_id]['gates']
    scored = {'task_success': None, 'horizon_completed': None, 'metrics': {}, 'failure_gates': []}
    if row.get('status') == 'completed' and trace_path.is_file():
        scored = score_episode(row, _load_trace(trace_path), task_id, gates)
        scored['failure_gates'] = scored['metrics'].get('failure_gates', [])
    initial_sha = row.get('reset_qpos_sha256')
    episode = {
        'schema_version': 'openmotion.champion_episode.v1',
        'trial_id': f'{split}:{deployment_id(body_id, method)}:{task_id}:s{seed}',
        'attempt_id': f'{time.time_ns()}',
        'track_id': 'fixed_deployment',
        'protocol_id': protocol['protocol_id'],
        'protocol_sha256': protocol['protocol_sha256'],
        'split': split,
        'deployment_id': deployment_id(body_id, method),
        'method_id': method,
        'family': FAMILY_OF[method],
        'body_id': body_id,
        'task_id': task_id,
        'difficulty_id': 'd1.0',
        'scenario_id': meta['terrain'],
        'initial_state_id': f'{body_id}:{method}:{task_id}:s{seed}',
        'initial_state_sha256': initial_sha,
        'reset_seed': seed,
        'train_seed': None,
        'checkpoint_sha256': None,
        'config_sha256': None,
        'model_sha256': row.get('compiled_model_sha256'),
        'planned_horizon_s': meta['duration_s'],
        'body_height_m': row.get('height_m'),
        'exposure_s': scored['metrics'].get('exposure_s'),
        'physics_steps': None,
        'run_status': 'completed' if row.get('status') == 'completed' else row.get('status'),
        'terminated': bool(row.get('fell')),
        'truncated': bool(row.get('full_horizon')),
        'termination_reason': row.get('fall_reason') or ('timeout' if row.get('full_horizon') else None),
        'task_success': scored['task_success'],
        'horizon_completed': scored['horizon_completed'],
        'failure_gates': scored['failure_gates'],
        'metrics': scored['metrics'],
        'trace_uri': str(trace_path),
        'trace_sha256': row.get('trace_sha256'),
        'log_uri': None,
        'started_at': None,
        'ended_at': None,
        'wall_s': wall,
        'supersedes_attempt': None,
        'rerun_reason': None,
        'native_row': {k: row.get(k) for k in ('success', 'full_horizon', 'fell', 'fall_reason',
                                               'survived_s', 'forward_heights', 'command_mps',
                                               'controller_recipe', 'controller_resources', 'resources')},
    }
    return episode


def protocol_digest(protocol: dict) -> str:
    body = dict(protocol)
    body.pop('protocol_sha256', None)
    canonical = json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(',', ':'))
    return hashlib.sha256(canonical.encode('utf-8')).hexdigest()
