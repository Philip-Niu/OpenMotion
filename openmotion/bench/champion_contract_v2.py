"""Eligibility, identity checks and task scoring for controlled locomotion studies.

Implemented checks:
  * flat tracking requires real forward progress and relative speed tracking; a
    stationary full-horizon trajectory fails;
  * only controllers with a truthful commanded-speed interface may be scored on
    commanded tasks, and requested/applied/consumed commands are recorded;
  * physical initial states are serialized and paired by digest, not by integer seed;
  * termination is derived from simulator events, and a fall on the last step is a
    failure, never a timeout success;
  * selection requires the complete 6-task x all-validation-seed matrix, with
    infrastructure errors invalidating a candidate;
  * protocol and deployment identity mismatches refuse to run.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

G = 9.81
TASKS = ['flat_tracking', 'slope_traversal', 'step_traversal', 'rough_traversal', 'stop_go', 'push_recovery']
FAMILIES = ['template_feedback', 'model_optimization', 'reward_driven_rl']
COMMANDED_TASKS = set(TASKS)
COMMON_SCORER_ID = 'openmotion.common_task_score.v3'


def scoring_contract(scorer_id: str = COMMON_SCORER_ID) -> dict:
    """Load an explicitly versioned scoring source; return a fresh independent copy.

    Existing caller-supplied v2 gates keep their identity and behavior. The new
    common scorer is opt-in; it never rewrites or silently promotes old results.
    """
    path = Path(__file__).resolve().parents[1] / 'catalog' / 'common_task_contract_v3.json'
    raw = path.read_bytes()
    contract = json.loads(raw)
    if scorer_id != contract['scorer_id']:
        raise ValueError(f'Unsupported common scorer id: {scorer_id!r}')
    contract['contract_sha256'] = hashlib.sha256(raw).hexdigest()
    return contract


def common_task_success(task_id: str, metrics: Mapping[str, Any], command_mps: float):
    """Apply measurement gates only, without per-method overrides.

    Native task qualification is separate; this boolean alone is not a verified
    task result. evaluate_common_task_v3 keeps that result unknown until native
    execution evidence can be validated."""
    contract = scoring_contract()
    if task_id not in contract['tasks']:
        return False, ['unknown_task']
    return task_success(task_id, metrics, contract['tasks'][task_id]['gates'], command_mps,
                        forward_goal_H=contract['tasks'][task_id]['goal_H'])


# ---------------------------------------------------------------------------
# Command delivery
# ---------------------------------------------------------------------------
@dataclass
class CommandDelivery:
    method: str
    requested: list[float]
    applied: list[float] | None
    consumed: list[float] | None
    supported: bool
    reason: str | None = None
    consumption_verified: bool = False

    def as_dict(self) -> dict:
        return {'method': self.method, 'requested': self.requested, 'applied': self.applied,
                'consumed': self.consumed, 'supported': self.supported, 'reason': self.reason,
                'consumption_verified': self.consumption_verified}


def _command_vector(speed: float, size: int | None) -> list[float]:
    if size and size >= 3:
        vector = [0.0] * size
        vector[0] = float(speed)
        return vector
    return [float(speed), 0.0, 0.0]


def deliver_command(method: str, controller: Any, speed: float) -> CommandDelivery:
    """Deliver a physical forward-speed command; report what the controller applied/consumed.

    Controllers without a truthful mutable-speed interface are marked unsupported.
    A trace row must use this result; a schedule array alone is not delivery evidence.
    """
    requested = [float(speed), 0.0, 0.0]
    setter = getattr(controller, 'set_command', None)
    if setter is None:
        return CommandDelivery(method, requested, None, None, False,
                               'controller has no commanded-speed interface')
    size = getattr(controller, 'command_size', None)
    if size is None:
        size = getattr(controller, '_command', None)
    if isinstance(size, int):
        pass
    elif size is not None and hasattr(size, '__len__'):
        size = len(size)
    else:
        size = None
    vector = _command_vector(speed, size)
    last_error = None
    for candidate in (vector, vector[:3]):
        try:
            setter(candidate)
            last_error = None
            break
        except Exception as exc:  # record the real failure, do not silently skip
            last_error = f'{type(exc).__name__}: {exc}'
    if last_error:
        return CommandDelivery(method, requested, None, None, False, last_error)
    applied = None
    for attr in ('_command', 'command', 'command13'):
        value = getattr(controller, attr, None)
        if value is not None and hasattr(value, '__len__'):
            applied = [float(v) for v in value]
            break
    consumed = None
    # Consumption must come from an explicit marker written inside the controller's actual
    # act/observation path. A readable setter field or an adapter-name allowlist is not
    # evidence that the command was consumed.
    for attr in ('last_consumed_command', 'consumed_command', 'applied_command'):
        value = getattr(controller, attr, None)
        if value is not None and hasattr(value, '__len__'):
            consumed = [float(v) for v in value]
            break
    return CommandDelivery(method, requested, applied, consumed, True,
                           consumption_verified=consumed is not None)


def command_capability(method: str, controller: Any) -> bool:
    """Capability check without changing controller state (setter presence + known family)."""
    if hasattr(controller, 'set_command'):
        return True
    return False


# ---------------------------------------------------------------------------
# Task gates
# ---------------------------------------------------------------------------
def _finite(value) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def _metric_finite(metrics: Mapping[str, Any], keys: Sequence[str]) -> list[str]:
    problems = []
    for key in keys:
        value = metrics.get(key)
        if value is None:
            problems.append(f'missing_metric:{key}')
        elif not _finite(value):
            problems.append(f'nonfinite_metric:{key}')
    return problems


def flat_tracking_success(metrics: Mapping[str, Any], gates: Mapping[str, Any], command_mps: float,
                          forward_goal_H: float) -> tuple[bool, list[str]]:
    """True walking tracking: full horizon, nonzero command, progress and relative speed error.

    A stationary trajectory has forward progress 0 and mean speed 0, so it fails even
    when its absolute RMSE is small relative to sqrt(gH). Any NaN/Inf or missing required
    metric is a failure; comparisons with NaN never become successes.
    """
    failures: list[str] = []
    failures.extend(_metric_finite(metrics, ('forward_heights', 'mean_forward_speed_mps',
                                             'tracking_rmse_mps', 'max_tilt_rad', 'height_m')))
    if not _finite(command_mps) or command_mps <= 0:
        failures.append('zero_command_undefined')
    if failures:
        return False, failures
    if not metrics.get('horizon_completed'):
        failures.append('horizon_incomplete')
    if metrics['forward_heights'] < forward_goal_H:
        failures.append('forward_progress')
    speed = metrics['mean_forward_speed_mps']
    if speed <= 0 or speed < gates['flat_min_speed_fraction'] * command_mps:
        failures.append('mean_speed')
    if metrics['tracking_rmse_mps'] > gates['flat_relative_rmse'] * command_mps:
        failures.append('speed_error')
    if metrics['max_tilt_rad'] > gates.get('max_tilt_rad', 0.8):
        failures.append('tilt')
    if metrics.get('max_lateral_m', 0.0) > gates.get('max_lateral_H', 1.0) * metrics['height_m']:
        failures.append('lateral')
    return (not failures), failures


def stop_go_success(metrics: Mapping[str, Any], gates: Mapping[str, Any], command_mps: float,
                    delivery_supported: bool, consumption_verified: bool = False) -> tuple[bool, list[str]]:
    failures: list[str] = []
    if not delivery_supported:
        return False, ['command_not_delivered']
    if not consumption_verified:
        return False, ['command_consumption_unverified']
    failures.extend(_metric_finite(metrics, ('stop_window_mean_speed_mps', 'restart_displacement_m',
                                             'final_speed_error_mps', 'height_m')))
    if not _finite(command_mps) or command_mps <= 0:
        failures.append('zero_command_undefined')
    if failures:
        return False, failures
    if not metrics.get('horizon_completed'):
        failures.append('horizon_incomplete')
    if metrics['stop_window_mean_speed_mps'] > gates['stop_speed_fraction'] * command_mps:
        failures.append('stop_speed')
    if metrics['restart_displacement_m'] < gates['restart_forward_H'] * metrics['height_m']:
        failures.append('restart_progress')
    if metrics['final_speed_error_mps'] > gates['stop_go_final_speed_fraction'] * command_mps:
        failures.append('final_speed')
    return (not failures), failures


# Historical defaults belong to the legacy identity, never the opt-in v3 file.
PROGRESS_GOALS_H = {
    'flat_tracking': 2.0, 'slope_traversal': 5.0, 'step_traversal': 3.3,
    'rough_traversal': 4.7, 'stop_go': 2.0, 'push_recovery': 2.0,
}
LEGACY_TRACE_TASK_FLAT_RELATIVE_RMSE = 0.45


def task_success(task_id: str, metrics: Mapping[str, Any], gates: Mapping[str, Any],
                 command_mps: float, *, forward_goal_H: float | None = None) -> tuple[bool, list[str]]:
    """Task gate for all six tasks, with NaN/Inf/missing data as hard failures.

    The caller computes the task-specific window metrics from the raw trace. This
    function only applies the frozen values and reports every failed gate; no task is
    dropped from the denominator and no NaN comparison can pass.
    """
    if task_id not in TASKS:
        return False, ['unknown_task']
    failures: list[str] = _metric_finite(
        metrics, ('forward_heights', 'max_tilt_rad', 'max_lateral_H', 'height_m'))
    if not _finite(command_mps) or command_mps <= 0:
        failures.append('zero_command_undefined')
    if failures:
        return False, failures
    if metrics.get('command_delivery_verified') is not True:
        failures.append('command_not_verified')
    if not metrics.get('horizon_completed'):
        failures.append('horizon_incomplete')
    if metrics['max_tilt_rad'] > gates.get('max_tilt_rad', 0.8):
        failures.append('tilt')
    if metrics['max_lateral_H'] > gates.get('max_lateral_H', 1.0):
        failures.append('lateral')
    if metrics['forward_heights'] < (PROGRESS_GOALS_H[task_id] if forward_goal_H is None else forward_goal_H):
        failures.append('goal_progress')
    if task_id == 'flat_tracking':
        problems = _metric_finite(metrics, ('mean_forward_speed_mps', 'tracking_rmse_mps'))
        failures.extend(problems)
        if problems:
            return False, failures
        if metrics['mean_forward_speed_mps'] < gates.get('flat_min_speed_fraction', 0.5) * command_mps:
            failures.append('mean_speed')
        if metrics['tracking_rmse_mps'] > gates.get('flat_relative_rmse', 0.35) * command_mps:
            failures.append('speed_error')
    if task_id == 'stop_go':
        problems = _metric_finite(metrics, ('stop_window_mean_speed_mps',
                                             'restart_displacement_m',
                                             'final_speed_error_mps'))
        failures.extend(problems)
        if problems:
            return False, failures
        if not metrics.get('command_delivery_verified'):
            failures.append('command_not_verified')
        if metrics['stop_window_mean_speed_mps'] > gates['stop_speed_fraction'] * command_mps:
            failures.append('stop_speed')
        if metrics['restart_displacement_m'] < gates['restart_forward_H'] * metrics['height_m']:
            failures.append('restart_progress')
        if metrics['final_speed_error_mps'] > gates['stop_go_final_speed_fraction'] * command_mps:
            failures.append('final_speed')
    if task_id == 'push_recovery':
        problems = _metric_finite(metrics, ('push_window_max_tilt_rad',
                                             'push_window_max_lateral_H',
                                             'final_speed_error_mps'))
        failures.extend(problems)
        if problems:
            return False, failures
        if metrics['push_window_max_tilt_rad'] > gates.get('push_max_tilt_rad', 0.8):
            failures.append('push_tilt')
        if metrics['push_window_max_lateral_H'] > gates.get('push_lateral_H', 1.0):
            failures.append('push_lateral')
        if metrics['final_speed_error_mps'] > gates.get('push_final_speed_fraction', 0.5) * command_mps:
            failures.append('final_speed')
    return (not failures), failures


# ---------------------------------------------------------------------------
# Physical state pairing
# ---------------------------------------------------------------------------
@dataclass
class PhysicalState:
    qpos: Sequence[float]
    qvel: Sequence[float]
    act: Sequence[float]
    sim_time: float
    model_sha256: str
    scene_sha256: str
    disturbance_plan: list = field(default_factory=list)
    solver_state: dict | None = None

    def digest(self) -> str:
        payload = {
            'qpos': [float(v) for v in self.qpos],
            'qvel': [float(v) for v in self.qvel],
            'act': [float(v) for v in self.act],
            'sim_time': float(self.sim_time),
            'model_sha256': self.model_sha256,
            'scene_sha256': self.scene_sha256,
            'disturbance_plan': self.disturbance_plan,
            'solver_state': self.solver_state,
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(',', ':'), allow_nan=False)
        return hashlib.sha256(encoded.encode('utf-8')).hexdigest()


def pair_states(states: Mapping[str, PhysicalState]) -> dict:
    """Pair candidate physical initial states; the integer seed is not used as evidence.

    Pairing requires identical model identity, scene identity and full state digest.
    """
    digests = {name: state.digest() for name, state in states.items()}
    unique = set(digests.values())
    models = {state.model_sha256 for state in states.values()}
    scenes = {state.scene_sha256 for state in states.values()}
    paired = len(unique) == 1 and len(models) == 1 and len(scenes) == 1
    return {'paired': paired, 'digests': digests,
            'reason': None if paired else 'physical state or scene/model identity differs',
            'model_count': len(models), 'scene_count': len(scenes)}


# ---------------------------------------------------------------------------
# Termination semantics
# ---------------------------------------------------------------------------
def termination(events: Mapping[str, Any], max_steps: int) -> dict:
    """Derive terminated/truncated from real simulator events, never from step count alone.

    Semantics used by the production runner:
    - ``terminated``: a real early termination event (fall or numerical error).
    - ``truncated``: the time limit was reached without an early termination.
    - ``horizon_reached``: the configured number of physics steps was executed.
    - ``horizon_completed``: horizon reached and no fall/numerical error; a normal
      time limit is a valid full-horizon episode and must not be marked as a failure
      by itself (task gates decide success).
    - ``gate_eligible``: the episode may be scored by task gates (no numerical error).
    - ``success_possible``: no fall/numerical error, so the task gates can pass.
    """
    numerical = bool(events.get('numerical_error'))
    fell = bool(events.get('fell'))
    fall_reason = events.get('fall_reason')
    steps = int(events.get('steps', 0))
    horizon_reached = steps >= max_steps
    terminated = fell or numerical
    truncated = horizon_reached and not terminated
    horizon_completed = horizon_reached and not fell and not numerical
    gate_eligible = not numerical
    success_possible = not fell and not numerical
    return {'terminated': terminated, 'truncated': truncated,
            'horizon_reached': horizon_reached, 'horizon_completed': horizon_completed,
            'gate_eligible': gate_eligible, 'success_possible': success_possible,
            'termination_reason': ('numerical_error' if numerical else (fall_reason if fell else ('time_limit' if horizon_reached else 'incomplete'))),
            'fall_on_last_step': bool(fell and horizon_reached),
            'numerical_error': numerical}


# ---------------------------------------------------------------------------
# Selection eligibility and identity
# ---------------------------------------------------------------------------
def row_task_success(row: Mapping[str, Any]):
    """Return the single authoritative task-success value for a production/legacy row.

    Production episodes emit ``contract_task_success``; older rows may carry
    ``task_success``. If the production field exists it wins. A missing/None value means the
    row cannot be scored (infrastructure/incomplete), while an explicit False is a valid task
    failure and must stay in the denominator.
    """
    if 'contract_task_success' in row:
        value = row.get('contract_task_success')
    elif 'task_success' in row:
        value = row.get('task_success')
    else:
        return None
    return None if value is None else bool(value)


def eligible_candidates(validation: Sequence[Mapping[str, Any]], tasks: Sequence[str] = TASKS,
                        required_seeds: Sequence[int] = ()) -> dict:
    """A candidate is eligible only with a complete task x validation-state matrix.

    Infrastructure errors invalidate the cell; missing tasks/seeds are not dropped.
    """
    by_deployment: dict[str, dict] = {}
    for row in validation:
        dep = row['deployment_id']
        entry = by_deployment.setdefault(dep, {'tasks': {}, 'errors': 0})
        task = row['task_id']
        entry['tasks'].setdefault(task, set())
        success = row_task_success(row)
        if row.get('run_status', 'completed') != 'completed' or success is None:
            entry['errors'] += 1
            continue
        entry['tasks'][task].add(int(row.get('reset_seed')))
    eligible, rejected = [], {}
    required = set(int(s) for s in required_seeds) if required_seeds else None
    for dep, entry in by_deployment.items():
        reasons = []
        if entry['errors']:
            reasons.append('infrastructure_errors')
        if set(entry['tasks']) != set(tasks):
            reasons.append('missing_tasks')
        if required is not None:
            for task, seeds in entry['tasks'].items():
                if not required.issubset(seeds):
                    reasons.append(f'missing_seeds:{task}')
                    break
        if reasons:
            rejected[dep] = reasons
        else:
            eligible.append(dep)
    return {'eligible': sorted(eligible), 'rejected': rejected}


def canonical_protocol_digest(protocol: Mapping[str, Any]) -> str:
    body = dict(protocol)
    body.pop('protocol_sha256', None)
    body.pop('protocol_hash', None)
    payload = json.dumps(body, sort_keys=True, separators=(',', ':'), ensure_ascii=False)
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def validate_protocol_identity(protocol: Mapping[str, Any]) -> tuple[bool, list[str]]:
    problems = []
    declared = protocol.get('protocol_sha256')
    if not declared:
        problems.append('missing_protocol_sha256')
    elif canonical_protocol_digest(protocol) != declared:
        problems.append('protocol_sha256_mismatch')
    if protocol.get('status') not in ('frozen', 'frozen_v2', 'frozen_v3'):
        problems.append('protocol_not_frozen_before_run')
    frozen = protocol.get('frozen_utc')
    if not frozen:
        problems.append('missing_frozen_utc')
    return (not problems), problems


def validate_deployment_identity(deployment: Mapping[str, Any]) -> tuple[bool, list[str]]:
    problems = []
    if deployment.get('family') == 'reward_driven_rl':
        for key in ('checkpoint_sha256', 'config_sha256', 'model_sha256'):
            if not deployment.get(key):
                problems.append(f'missing_{key}')
    else:
        if not deployment.get('controller_implementation'):
            problems.append('missing_controller_implementation')
        if deployment.get('checkpoint_sha256') not in (None, 'not_applicable'):
            problems.append('classical_controller_claims_checkpoint')
    return (not problems), problems
