"""S0 acceptance tests for the final Figure-1 evaluation contract."""
import math

import pytest

from openmotion.bench import champion_contract_v2 as c


GATES = {'flat_min_speed_fraction': 0.5, 'flat_relative_rmse': 0.35,
         'max_tilt_rad': 0.8, 'max_lateral_H': 1.0,
         'stop_speed_fraction': 0.15, 'restart_forward_H': 1.5,
         'stop_go_final_speed_fraction': 0.5}


def walking_metrics(**overrides):
    base = {'horizon_completed': True, 'forward_heights': 2.4, 'mean_forward_speed_mps': 0.30,
            'tracking_rmse_mps': 0.03, 'max_tilt_rad': 0.2, 'max_lateral_m': 0.2,
            'height_m': 0.8}
    base.update(overrides)
    return base


def test_stationary_full_horizon_fails_flat_tracking():
    stationary = walking_metrics(forward_heights=0.0, mean_forward_speed_mps=0.0,
                                 tracking_rmse_mps=0.30)
    ok, failures = c.flat_tracking_success(stationary, GATES, command_mps=0.30, forward_goal_H=2.0)
    assert ok is False
    assert 'forward_progress' in failures and 'mean_speed' in failures


def test_real_walking_passes_flat_tracking():
    ok, failures = c.flat_tracking_success(walking_metrics(), GATES, command_mps=0.30, forward_goal_H=2.0)
    assert ok is True and failures == []


def test_short_trajectory_cannot_pass_even_with_low_error():
    ok, failures = c.flat_tracking_success(walking_metrics(horizon_completed=False, tracking_rmse_mps=0.0),
                                           GATES, command_mps=0.30, forward_goal_H=2.0)
    assert ok is False and 'horizon_incomplete' in failures


class FakeController:
    def __init__(self, size=13):
        self.command_size = size
        self._command = [0.0] * size

    def set_command(self, value):
        if len(value) != self.command_size:
            raise ValueError('shape mismatch')
        self._command = list(value)


class UnsupportedController:
    pass


def test_command_delivery_records_applied_and_requires_support():
    controller = FakeController()
    delivery = c.deliver_command('onnx', controller, 0.4)
    assert delivery.supported is True
    assert delivery.applied[0] == pytest.approx(0.4)
    # A readable setter field is not consumption: only an explicit act-time marker counts.
    assert delivery.consumed is None
    assert delivery.consumption_verified is False
    controller.last_consumed_command = [0.4, 0.0, 0.0]
    delivery = c.deliver_command('onnx', controller, 0.4)
    assert delivery.consumed[0] == pytest.approx(0.4)
    assert delivery.consumption_verified is True
    unsupported = c.deliver_command('cpg', UnsupportedController(), 0.4)
    assert unsupported.supported is False
    assert unsupported.reason


def test_unsupported_controller_fails_stop_go():
    metrics = {'horizon_completed': True, 'stop_window_mean_speed_mps': 0.0,
               'restart_displacement_m': 2.0, 'final_speed_error_mps': 0.01, 'height_m': 0.8}
    ok, failures = c.stop_go_success(metrics, GATES, command_mps=0.3, delivery_supported=False)
    assert ok is False and failures == ['command_not_delivered']


def test_physical_state_pairing_rejects_same_seed_different_state():
    a = c.PhysicalState(qpos=[0.0, 0.0, 0.8], qvel=[0.0, 0.0, 0.0], act=[], sim_time=0.0,
                        model_sha256='m1', scene_sha256='s1')
    b = c.PhysicalState(qpos=[0.0, 0.0, 0.8], qvel=[0.0, 0.0, 0.0], act=[], sim_time=0.0,
                        model_sha256='m1', scene_sha256='s1')
    result = c.pair_states({'method_a': a, 'method_b': b})
    assert result['paired'] is True
    c_state = c.PhysicalState(qpos=[0.01, 0.0, 0.8], qvel=[0.0, 0.0, 0.0], act=[], sim_time=0.0,
                              model_sha256='m1', scene_sha256='s1')
    mismatch = c.pair_states({'method_a': a, 'method_b': c_state})
    assert mismatch['paired'] is False
    model_mismatch = c.pair_states({'method_a': a,
                                    'method_b': c.PhysicalState(qpos=[0.0, 0.0, 0.8], qvel=[0.0, 0.0, 0.0],
                                                                act=[], sim_time=0.0, model_sha256='m2', scene_sha256='s1')})
    assert model_mismatch['paired'] is False


def test_last_step_fall_is_not_timeout_success():
    fall = c.termination({'fell': True, 'fall_reason': 'tilt', 'steps': 4000}, max_steps=4000)
    assert fall['terminated'] is True
    assert fall['truncated'] is False
    assert fall['fall_on_last_step'] is True
    assert fall['success_possible'] is False


def test_normal_timeout_and_numerical_error():
    timeout = c.termination({'fell': False, 'steps': 4000}, max_steps=4000)
    assert timeout['truncated'] is True and timeout['terminated'] is False
    assert timeout['termination_reason'] == 'time_limit'
    broken = c.termination({'fell': False, 'steps': 120, 'numerical_error': True}, max_steps=4000)
    assert broken['terminated'] is True and broken['success_possible'] is False
    assert broken['termination_reason'] == 'numerical_error'


def test_selector_requires_complete_matrix():
    complete = [{'deployment_id': 'd1', 'task_id': t, 'reset_seed': s, 'run_status': 'completed',
                 'task_success': False} for t in c.TASKS for s in (1, 2)]
    missing = [row for row in complete if not (row['task_id'] == 'push_recovery' and row['reset_seed'] == 2)]
    incomplete = c.eligible_candidates(missing, required_seeds=(1, 2))
    assert 'd1' not in incomplete['eligible']
    assert 'missing_tasks' in incomplete['rejected']['d1'] or any(
        reason.startswith('missing_seeds') for reason in incomplete['rejected']['d1'])
    full = c.eligible_candidates(complete, required_seeds=(1, 2))
    assert 'd1' in full['eligible']


def test_infrastructure_error_blocks_selection():
    rows = [{'deployment_id': 'd1', 'task_id': t, 'reset_seed': 1, 'run_status': 'completed',
             'task_success': False} for t in c.TASKS]
    rows[0]['run_status'] = 'infrastructure_error'
    rows[0]['task_success'] = None
    result = c.eligible_candidates(rows, required_seeds=(1,))
    assert 'd1' not in result['eligible']


def test_protocol_hash_mismatch_refuses_run():
    protocol = {'protocol_id': 'x', 'status': 'frozen', 'frozen_utc': '2026-11-26T00:00:00Z',
                'tasks': {}}
    protocol['protocol_sha256'] = c.canonical_protocol_digest(protocol)
    ok, problems = c.validate_protocol_identity(protocol)
    assert ok is True and problems == []
    protocol['tasks'] = {'flat_tracking': {'changed': True}}
    ok, problems = c.validate_protocol_identity(protocol)
    assert ok is False and 'protocol_sha256_mismatch' in problems


def test_rl_deployment_requires_checkpoint_identity():
    ok, problems = c.validate_deployment_identity({'family': 'reward_driven_rl',
                                                   'checkpoint_sha256': None,
                                                   'config_sha256': None,
                                                   'model_sha256': 'm'})
    assert ok is False
    ok, problems = c.validate_deployment_identity({'family': 'template_feedback',
                                                   'controller_implementation': 'raibert',
                                                   'checkpoint_sha256': 'not_applicable'})
    assert ok is True


def test_nan_or_inf_metric_cannot_pass_flat_tracking():
    for value in (float('nan'), float('inf'), float('-inf')):
        ok, failures = c.flat_tracking_success(walking_metrics(tracking_rmse_mps=value), GATES,
                                               command_mps=0.30, forward_goal_H=2.0)
        assert ok is False
        assert 'nonfinite_metric:tracking_rmse_mps' in failures


def test_missing_metric_cannot_pass_flat_tracking():
    metrics = walking_metrics()
    del metrics['tracking_rmse_mps']
    ok, failures = c.flat_tracking_success(metrics, GATES, command_mps=0.30, forward_goal_H=2.0)
    assert ok is False
    assert 'missing_metric:tracking_rmse_mps' in failures


def test_stop_go_requires_verified_command_consumption():
    metrics = {'horizon_completed': True, 'stop_window_mean_speed_mps': 0.0,
               'restart_displacement_m': 2.0, 'final_speed_error_mps': 0.01, 'height_m': 0.8}
    ok, failures = c.stop_go_success(metrics, GATES, command_mps=0.3, delivery_supported=True,
                                     consumption_verified=False)
    assert ok is False and failures == ['command_consumption_unverified']
    ok, failures = c.stop_go_success(metrics, GATES, command_mps=0.3, delivery_supported=True,
                                     consumption_verified=True)
    assert ok is True


def test_normal_time_limit_is_gate_eligible():
    result = c.termination({'fell': False, 'steps': 4000}, max_steps=4000)
    assert result['truncated'] is True and result['terminated'] is False
    assert result['horizon_reached'] is True and result['horizon_completed'] is True
    assert result['gate_eligible'] is True and result['success_possible'] is True
    assert result['termination_reason'] == 'time_limit'


def test_delivery_marks_consumption_unverified_without_consumer_state():
    delivery = c.deliver_command('custom_controller', FakeController(), 0.4)
    assert delivery.supported is True
    assert delivery.consumption_verified is False


def test_task_success_covers_all_six_tasks_and_rejects_nan():
    gates = {'max_tilt_rad': 0.8, 'max_lateral_H': 1.0, 'flat_min_speed_fraction': 0.5,
             'flat_relative_rmse': 0.35, 'stop_speed_fraction': 0.15,
             'restart_forward_H': 1.5, 'stop_go_final_speed_fraction': 0.5,
             'push_max_tilt_rad': 0.8, 'push_lateral_H': 1.0, 'push_final_speed_fraction': 0.5}
    base = {'horizon_completed': True, 'forward_heights': 6.0, 'max_tilt_rad': 0.2,
            'max_lateral_H': 0.2, 'height_m': 0.8, 'mean_forward_speed_mps': 0.3,
            'tracking_rmse_mps': 0.02, 'command_delivery_verified': True,
            'stop_window_mean_speed_mps': 0.0, 'restart_displacement_m': 2.0,
            'final_speed_error_mps': 0.01, 'push_window_max_tilt_rad': 0.2,
            'push_window_max_lateral_H': 0.2}
    for task in c.TASKS:
        ok, failures = c.task_success(task, dict(base), gates, 0.3)
        assert ok is True, (task, failures)
    bad = dict(base)
    bad['tracking_rmse_mps'] = float('nan')
    ok, failures = c.task_success('flat_tracking', bad, gates, 0.3)
    assert ok is False and 'nonfinite_metric:tracking_rmse_mps' in failures
    bad = dict(base)
    bad['push_window_max_lateral_H'] = float('inf')
    ok, failures = c.task_success('push_recovery', bad, gates, 0.3)
    assert ok is False and 'nonfinite_metric:push_window_max_lateral_H' in failures
    no_delivery = dict(base)
    no_delivery['command_delivery_verified'] = False
    for task in c.TASKS:
        ok, failures = c.task_success(task, dict(no_delivery), gates, 0.3)
        assert ok is False and 'command_not_verified' in failures, (task, failures)


def test_slope_goal_requires_five_body_heights():
    gates = {'max_tilt_rad': 0.8, 'max_lateral_H': 1.0}
    metrics = {'horizon_completed': True, 'forward_heights': 4.0, 'max_tilt_rad': 0.2,
               'max_lateral_H': 0.2, 'height_m': 0.8}
    ok, failures = c.task_success('slope_traversal', metrics, gates, 0.3)
    assert ok is False and 'goal_progress' in failures
