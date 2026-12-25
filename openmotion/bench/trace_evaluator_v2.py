"""Six-task-aware evaluator for trace-v2 arrays.

v1 `trace_evaluator.py` is retained as historical evidence. This evaluator never reads a
runner success boolean; it derives heading-projected progress, duration, termination and
command consumption from the recorded arrays.
"""
from __future__ import annotations
import math
from pathlib import Path
import numpy as np
from openmotion.bench.basic_qualification import evaluate_basic_walk
from openmotion.bench.trace_v2 import validate_trace_v2
from openmotion.bench.champion_contract_v2 import scoring_contract, common_task_success, COMMON_SCORER_ID, LEGACY_TRACE_TASK_FLAT_RELATIVE_RMSE


def _yaw(quat_wxyz) -> float:
    w, x, y, z = (float(v) for v in quat_wxyz)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _transfers(contacts) -> int:
    if contacts is None or contacts.ndim != 2 or contacts.shape[1] < 2:
        return 0
    db = np.zeros_like(contacts)
    db[1:] = contacts[1:] & contacts[:-1]
    prev = None
    n = 0
    for left, right in db:
        if left and not right:
            cur = 0
        elif right and not left:
            cur = 1
        else:
            continue
        if prev is not None and prev != cur:
            n += 1
        prev = cur
    return n


def evaluate_trace_v2(path, required_horizon_s=19.9):
    report = validate_trace_v2(path)
    if not report['ok']:
        return {'ok': False, 'problems': report['problems'], 'path': str(path)}
    with np.load(path, allow_pickle=False) as z:
        time_s = np.asarray(z['time_s'], dtype=float)
        root = np.asarray(z['root'], dtype=float)
        quat = np.asarray(z['quat_wxyz'], dtype=float)
        tilt = np.asarray(z['tilt'], dtype=float) if 'tilt' in z else None
        contacts = np.asarray(z['contacts'], dtype=bool)
        requested = np.asarray(z['requested_command'], dtype=float)
        applied = np.asarray(z['applied_command'], dtype=float)
        consumed = np.asarray(z['consumed_command'], dtype=float)
        term = np.asarray(z['termination_flags'], dtype=bool)
        initial_qpos = np.asarray(z['initial_qpos'], dtype=float)
        horizon = float(np.asarray(z['horizon_s']).item())
    elapsed = float(time_s[-1] - time_s[0])
    yaw0 = _yaw(quat[0])
    direction = np.array([math.cos(yaw0), math.sin(yaw0)])
    delta = root[-1, :2] - root[0, :2]
    forward = float(delta @ direction)
    lateral = float(-delta[0] * math.sin(yaw0) + delta[1] * math.cos(yaw0))
    if tilt is None:
        # recompute from quaternions; roll/pitch tilt response
        qw, qx, qy, qz = (quat[:, i] for i in range(4))
        tilt = np.arccos(np.clip(1.0 - 2.0 * (qx * qx + qy * qy), -1.0, 1.0))
    actual_speed = forward / elapsed if elapsed else 0.0
    speed = np.linalg.norm(np.diff(root[:, :2], axis=0) / np.maximum(np.diff(time_s)[:, None], 1e-9), axis=1)
    req = requested[:, 0] if requested.ndim == 2 else requested
    con = consumed[:, 0] if consumed.ndim == 2 else consumed
    app = applied[:, 0] if applied.ndim == 2 else applied
    command_consumed = bool(np.isfinite(consumed).all() and np.all(np.abs(con - req) <= 1e-6)
                            and np.all(np.abs(app - req) <= 1e-6))
    basic = evaluate_basic_walk(forward_m=forward, height_m=float(initial_qpos[2]),
                                max_tilt_rad=float(tilt.max()),
                                alternating_support_transfers=_transfers(contacts),
                                command_consumed=command_consumed,
                                requested_speed_mps=float(req[0]),
                                actual_speed_mps=actual_speed)
    command = float(req[0])
    rmse = float(np.sqrt(np.mean((speed - command) ** 2))) if len(speed) else math.inf
    rel_rmse = rmse / command if command else math.inf
    termination = bool(term.any())
    duration_ok = elapsed >= required_horizon_s and not termination
    flat = {
        'duration_ok': duration_ok,
        'elapsed_s': elapsed,
        'horizon_s': horizon,
        'mean_speed_mps': actual_speed,
        'relative_rmse': rel_rmse,
        'max_tilt_rad': float(tilt.max()),
        'lateral_H': lateral / float(initial_qpos[2]),
        'passes_flat_task': bool(duration_ok and actual_speed >= 0.5 * command
                                  and rel_rmse <= 0.35 and tilt.max() <= 0.8),
    }
    return {'ok': True, 'schema': 'openmotion.trace_evaluator.v2',
            'path': str(path), 'elapsed_s': elapsed, 'forward_m': forward,
            'lateral_m': lateral, 'max_tilt_rad': float(tilt.max()),
            'support_transfers': _transfers(contacts), 'command_consumed': command_consumed,
            'termination': termination, 'basic': basic, 'flat_task': flat}


def evaluate_task_v2(path, task_id, goal_H, command_mps, H, required_horizon_s=19.9):
    """Historical trace_task_eval.v1, retaining its original 0.45 flat gate.

    New common comparisons must explicitly call evaluate_common_task_v3. This
    legacy entry point is retained so historical scores are not silently changed.
    """
    report = evaluate_trace_v2(path, required_horizon_s=required_horizon_s)
    if not report['ok']:
        return {'ok': False, 'problems': report['problems'], 'path': str(path)}
    with np.load(path, allow_pickle=False) as z:
        time_s = np.asarray(z['time_s'], dtype=float)
        root = np.asarray(z['root'], dtype=float)
        quat = np.asarray(z['quat_wxyz'], dtype=float)
        tilt = np.asarray(z['tilt'], dtype=float) if 'tilt' in z else (
            np.arccos(np.clip(1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2), -1.0, 1.0)))
        term = np.asarray(z['termination_flags'], dtype=bool)
        requested = np.asarray(z['requested_command'], dtype=float)
        contacts = np.asarray(z['contacts'], dtype=bool)
    elapsed = float(time_s[-1] - time_s[0])
    yaw0 = _yaw(quat[0])
    d = root[:, :2] - root[0, :2]
    forward_t = d[:, 0] * math.cos(yaw0) + d[:, 1] * math.sin(yaw0)
    lateral_t = -d[:, 0] * math.sin(yaw0) + d[:, 1] * math.cos(yaw0)
    speeds = np.diff(forward_t) / np.maximum(np.diff(time_s), 1e-9)
    failures = []
    if term.any():
        failures.append('fall_or_done')
    if elapsed < required_horizon_s:
        failures.append('horizon_incomplete')
    if tilt.max() > 0.8:
        failures.append('tilt')
    if np.abs(lateral_t).max() > H:
        failures.append('lateral')
    if float(forward_t[-1]) / H < goal_H:
        failures.append('goal_progress')
    mean_speed = float(forward_t[-1] / elapsed) if elapsed else 0.0
    if task_id == 'flat_tracking':
        if mean_speed < 0.5 * command_mps:
            failures.append('mean_speed')
        rmse = float(np.sqrt(np.mean((speeds - command_mps) ** 2))) if len(speeds) else math.inf
        legacy_gate = LEGACY_TRACE_TASK_FLAT_RELATIVE_RMSE
        if rmse / command_mps > legacy_gate:
            failures.append('speed_rmse')
    elif task_id == 'stop_go':
        mask = (time_s[1:] >= 5.0) & (time_s[1:] < 9.0)
        stop_speed = float(np.mean(np.abs(speeds[mask]))) if mask.any() else math.inf
        if stop_speed > 0.15 * command_mps:
            failures.append('stop_speed')
        restart_idx = np.searchsorted(time_s, 9.0)
        restart = float(forward_t[-1] - forward_t[min(restart_idx, len(forward_t) - 1)])
        if restart < 1.5 * H:
            failures.append('restart_progress')
        if abs(speeds[-1] - command_mps) > 0.5 * command_mps:
            failures.append('final_speed')
    elif task_id == 'push_recovery':
        for start in (4.0, 8.0, 12.0):
            mask = (time_s >= start) & (time_s <= start + 2.0)
            if mask.any():
                if tilt[mask].max() > 0.8:
                    failures.append(f'push_{int(start)}s_tilt')
                if np.abs(lateral_t[mask]).max() > H:
                    failures.append(f'push_{int(start)}s_lateral')
        if abs(speeds[-1] - command_mps) > 0.5 * command_mps:
            failures.append('final_speed')
    return {'ok': True, 'schema': 'openmotion.trace_task_eval.v1', 'path': str(path),
            'task_id': task_id, 'goal_H': goal_H, 'command_mps': command_mps,
            'elapsed_s': elapsed, 'forward_H': float(forward_t[-1]) / H,
            'max_tilt_rad': float(tilt.max()), 'max_lateral_H': float(np.abs(lateral_t).max()) / H,
            'support_transfers': _transfers(contacts),
            'task_success': not failures, 'failure_gates': failures}



def _command_event_chain(z, time_s, contract):
    """Validate recorded physical command lineage, independently of tracking error.

    Asynchronous event timelines are not resampled controller outputs. In
    particular, causal filtered consumption is allowed to differ from requests.
    This checks logged provenance, not the internals of trusted controller code.
    """
    if 'command_event_schema' in z:
        from openmotion.bench.command_events import validate_ordered_command_events
        return validate_ordered_command_events(z, time_s, contract)[0]
    unit = contract['command_contract']['unit']
    frame = contract['command_contract']['frame']
    events = {}
    for stage in ('requested', 'applied', 'consumed'):
        for key, expected in (('unit', unit), ('frame', frame)):
            field = f'{stage}_command_{key}'
            if field not in z or np.asarray(z[field]).ndim != 0 or str(z[field].item()) != expected:
                raise ValueError(f'{field} must explicitly be {expected!r}')
        t = np.asarray(z[f'{stage}_event_time_s'], dtype=float)
        v = np.asarray(z[f'{stage}_event_command'], dtype=float)
        if (t.ndim != 1 or not len(t) or not np.isfinite(t).all()
                or not np.all(np.diff(t) > 0) or v.shape != (len(t), 3)
                or not np.isfinite(v).all()):
            raise ValueError(f'invalid {stage} command events')
        if t[0] > time_s[0] + 1e-9 or t[-1] > time_s[-1] + 1e-9:
            raise ValueError(f'{stage} events must initialize at/before trace start and not extend beyond its end')
        events[stage] = (t, v)
    # The requested values sampled in trace-v2 must agree with the authoritative
    # physical request events. Otherwise one can label the score with a different task.
    for stage, (event_t, event_v) in events.items():
        index = np.searchsorted(event_t, time_s, side='right') - 1
        sampled = np.asarray(z[f'{stage}_command'], dtype=float)
        if sampled.shape != (len(time_s), 3) or not np.allclose(sampled, event_v[index], rtol=0, atol=1e-9):
            raise ValueError(f'{stage}_command disagrees with its physical events')
    for stage, parent in (('applied', 'requested'), ('consumed', 'applied')):
        key = f'{stage}_{parent}_index'
        raw = np.asarray(z[key])
        t, v = events[stage]
        pt, pv = events[parent]
        if raw.shape != t.shape or raw.dtype.kind not in 'iu':
            raise ValueError(f'{key} must be an integer event-index vector')
        ix = raw.astype(np.int64)
        if np.any(ix < 0) or np.any(ix >= len(pt)) or np.any(np.diff(ix) < 0):
            raise ValueError(f'{key} has invalid or reversed event lineage')
        if np.any(pt[ix] > t + 1e-9):
            raise ValueError(f'{stage} command uses a future {parent} event')
        if stage == 'applied' and not np.allclose(v, pv[ix], rtol=0, atol=1e-9):
            raise ValueError('applied physical command differs from its referenced requested event')
    # Every physical request plateau active in the episode needs consumption
    # lineage. Repeated identical request events need not each trigger inference.
    rt, rv = events['requested']
    changes = np.r_[0, np.flatnonzero(np.any(np.diff(rv, axis=0) != 0, axis=1)) + 1]
    consumed_requests = np.asarray(z['applied_requested_index'])[np.asarray(z['consumed_applied_index'])]
    for lo, hi in zip(changes, np.r_[changes[1:], len(rt)]):
        segment_end = rt[hi] if hi < len(rt) else time_s[-1]
        if rt[lo] >= time_s[-1] or segment_end <= time_s[0]:
            continue
        if not np.any((consumed_requests >= lo) & (consumed_requests < hi)):
            raise ValueError('unconsumed physical task command transition')
    return events


def _interval_metrics(time_s, forward_t, request_times, request_values, start, end):
    """Exact dt-weighted integration for piecewise-linear motion and ZOH requests."""
    points = np.unique(np.concatenate(([start, end], time_s[(time_s > start) & (time_s < end)],
                                       request_times[(request_times > start) & (request_times < end)])))
    duration = np.diff(points)
    velocity = np.diff(np.interp(points, time_s, forward_t)) / duration
    ix = np.searchsorted(request_times, points[:-1], side='right') - 1
    desired = request_values[ix, 0]
    return duration, velocity, desired


def _native_task_evidence_status(task_id, contacts, z=None, H=None, trace_path=None):
    """Native replay integration point, with unchanged unqualified legacy traces.

    Native archives are independently replayed. Labels, hashes or claimed
    booleans cannot qualify a task; legacy contact bits remain insufficient.
    """
    if z is not None and 'native_schema' in z:
        from openmotion.bench.native_mujoco_evidence import validate_native_evidence
        return validate_native_evidence(z, task_id, H, trace_path=trace_path)
    missing = ['native_execution_record', 'compiled_scene_geometry_and_path',
               'native_contact_measurement_provenance']
    if contacts.dtype.kind != 'b':
        missing.append('boolean_contact_timeline')
    elif not contacts.any():
        missing.append('recorded_walking_support')
    if task_id == 'push_recovery':
        missing.append('actual_applied_wrench_events')
    return {'validator_id': None, 'verified': False,
            'status': 'native_task_validator_not_implemented'}, missing


def evaluate_common_task_v3(path, task_id, command_mps, H, *, scorer_id=COMMON_SCORER_ID):
    """Opt-in common six-task scoring, against physical requested commands.

    Requires explicit command event clocks/units/frames and causal parent indices
    in addition to trace-v2 arrays. Old snapshots cannot be promoted by changing
    a schema label. Output identity includes the threshold contract hash. Measurement gates are
    separate from task qualification; absent replayable native evidence,
    task_success is None even when measurement_gates_pass is True.
    Consumed/filter output is delivery evidence, never the tracking target.
    """
    contract = scoring_contract(scorer_id)
    identity = {'schema': scorer_id, 'scorer_id': scorer_id,
                'contract_sha256': contract['contract_sha256'],
                'source_protocol_id': contract['source_protocol_id'],
                'source_protocol_sha256': contract['source_protocol_sha256']}
    def refused(message):
        return {**identity, 'ok': False, 'task_success': None, 'path': str(path),
                'problems': [message], 'task_id': task_id, 'measurement_gates_pass': None}
    if task_id not in contract['tasks']:
        return refused('unknown_task')
    if not math.isfinite(float(H)) or H <= 0 or not math.isfinite(float(command_mps)) or command_mps <= 0:
        return refused('H and command_mps must be finite and positive')
    normalization = contract['normalization']
    expected_speed = normalization['speed_scale'] * math.sqrt(normalization['gravity_m_s2'] * H)
    if not math.isclose(command_mps, expected_speed, rel_tol=0, abs_tol=1e-9):
        return refused('command_mps differs from frozen 0.12*sqrt(g*H) normalization')
    try:
        valid = validate_trace_v2(path)
        if not valid['ok']:
            return refused('; '.join(valid['problems']))
        with np.load(path, allow_pickle=False) as z:
            if str(z['task_id'].item()) != task_id:
                return refused('trace task identity differs from requested scoring task')
            t = np.asarray(z['time_s'], dtype=float)
            root = np.asarray(z['root'], dtype=float)
            quat = np.asarray(z['quat_wxyz'], dtype=float)
            flags = np.asarray(z['termination_flags'])
            if (root.shape != (len(t), 3) or quat.shape != (len(t), 4)
                    or flags.ndim != 2 or flags.shape[0] != len(t)
                    or flags.dtype.kind != 'b' or not np.isfinite(quat).all()
                    or not np.allclose(np.linalg.norm(quat, axis=1), 1, rtol=0, atol=1e-6)):
                return refused('invalid root, quaternion, or termination timeline')
            from openmotion.bench.physical_preparation import task_window
            window=task_window(z,t)
            startup_yaw=_yaw(quat[0])
            physical_elapsed=float(t[-1]-t[0])
            if window is not None and 'command_event_schema' not in z:
                return refused('physical preparation requires ordered command events')
            if 'command_event_schema' in z:
                from openmotion.bench.command_events import validate_ordered_command_events
                events, command_journal = validate_ordered_command_events(z, t, contract)
            else:
                events = _command_event_chain(z, t, contract)
                command_journal = {'schema': 'legacy_strict_increasing'}
            declared_horizon = float(z['horizon_s'].item())
            if not math.isclose(declared_horizon, contract['horizon_s'], rel_tol=0, abs_tol=1e-9):
                return refused('trace horizon differs from frozen scoring contract')
            # A stored tilt array cannot override the measured orientation.
            tilt = np.arccos(np.clip(1 - 2 * (quat[:, 1]**2 + quat[:, 2]**2), -1, 1))
            contacts = np.asarray(z['contacts'])
            task_evidence, missing_evidence = _native_task_evidence_status(task_id, contacts, z, H, path)
            requested_task=(np.asarray(z['requested_event_phase'])=='task') if window is not None else None
        if window is not None:
            ix=window['trace_start_index']
            t,root,quat,tilt=t[ix:],root[ix:],quat[ix:],tilt[ix:]
        rt, rv = events['requested']
        task = contract['tasks'][task_id]
        # Verify the actual physical request implements the frozen task. Scoring
        # against a smaller filtered setpoint cannot make a harder request easier.
        boundaries = [t[0]]
        if task_id == 'stop_go':
            boundaries += [t[0] + float(row[0]) for row in task['schedule_s'][1:]]
        # Check every actual request, including events overwritten by a later
        # request at the same simulator timestamp. Last-event projection alone
        # could hide a zero-speed preparation request mislabeled as a task.
        active = (rt >= t[0]) & (rt <= t[-1])
        if window is not None:active &= requested_task
        boundary_t = np.asarray([x for x in boundaries if x <= t[-1]])
        check_t = np.concatenate((rt[active], boundary_t))
        boundary_lookup=boundary_t+(1e-9 if window is not None else 0.)
        observed = np.concatenate((rv[active], rv[np.searchsorted(rt, boundary_lookup, side='right') - 1]))
        expected = np.zeros_like(observed)
        expected[:, 0] = command_mps
        if task_id == 'stop_go':
            relative=check_t-t[0]
            if window is not None:
                # Actual native integration grids accumulate sub-nanosecond
                # floating error. Use the same 1ns grid-binding tolerance for
                # boundary classification, never shift measured event arrays.
                for boundary in (0.,5.,9.,20.):
                    relative=np.where(np.abs(relative-boundary)<=1e-9,boundary,relative)
            for lo, hi, multiplier in task['schedule_s']:
                mask = ((relative >= lo) & (relative < hi))
                expected[mask, 0] = multiplier * command_mps
        if not np.allclose(observed, expected, rtol=0, atol=1e-9):
            return refused('requested physical command does not implement the frozen task schedule')
        yaw = startup_yaw if window is not None else _yaw(quat[0]); d = root[:, :2] - root[0, :2]
        forward = d[:, 0] * math.cos(yaw) + d[:, 1] * math.sin(yaw)
        lateral = -d[:, 0] * math.sin(yaw) + d[:, 1] * math.cos(yaw)
        elapsed = float(t[-1] - t[0])
        dt, speed, desired = _interval_metrics(t, forward, rt, rv, t[0], t[-1])
        rmse = float(np.sqrt(np.sum(dt * (speed - desired)**2) / dt.sum()))
        metrics = {'height_m': float(H), 'forward_heights': float(forward[-1] / H),
                   'max_tilt_rad': float(tilt.max()), 'max_lateral_H': float(np.abs(lateral).max()/H),
                   'horizon_completed': bool(elapsed >= contract['horizon_s'] - 1e-9 and not flags.any()),
                   'mean_forward_speed_mps': float(forward[-1]/elapsed),
                   'tracking_rmse_mps': rmse, 'command_delivery_verified': True,
                   'final_speed_error_mps': float(abs(speed[-1] - desired[-1]))}
        if task_id == 'stop_go':
            stop_start, stop_end = task['schedule_s'][1][:2]
            lo, hi = t[0]+stop_start, t[0]+stop_end
            if t[-1] >= hi:
                w, v, _ = _interval_metrics(t, forward, rt, rv, lo, hi)
                metrics['stop_window_mean_speed_mps'] = float(np.sum(w*np.abs(v))/w.sum())
                metrics['restart_displacement_m'] = float(forward[-1] - np.interp(hi,t,forward))
        if task_id == 'push_recovery':
            masks = [(t >= t[0]+p[0]) & (t <= t[0]+p[0]+2) for p in task['pushes_s']]
            masks = [mask for mask in masks if mask.any()]
            if masks:
                metrics['push_window_max_tilt_rad'] = max(float(tilt[mask].max()) for mask in masks)
                metrics['push_window_max_lateral_H'] = max(float(np.abs(lateral[mask]).max()/H) for mask in masks)
        passed, failures = common_task_success(task_id, metrics, command_mps)
        result={**identity, 'ok': True, 'path': str(path), 'task_id': task_id,
                'task_parameters': {'H_m': H, 'command_mps': command_mps},
                'task_success': bool(passed) if task_evidence['verified'] else None, 'measurement_gates_pass': passed,
                'measurement_failure_gates': failures, 'failure_gates': failures, 'metrics': metrics,
                'task_evidence': task_evidence, 'missing_evidence': missing_evidence,
                'command_legality': {'verified': True, 'scope': 'recorded event lineage, units and frames',
                                     'consumed_equals_requested_required': False, 'journal': command_journal},
                'tracking_target': 'physical_requested_command_events', 'elapsed_s': elapsed}
        if window is not None:
            result['physical_preparation']={**window,'physical_elapsed_s':physical_elapsed,
                'complete_physical_timeline_required':True}
        return result
    except (KeyError, ValueError, TypeError, IndexError, OSError) as exc:
        return refused(f'{type(exc).__name__}: {exc}')
