"""Tests for the production Figure-1 runner (contract v2).

Pure-identity/selection tests run anywhere; the real episode test needs external model assets
and is skipped when the model cannot be resolved.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from openmotion.bench import champion_contract_v2 as c
from openmotion.bench import figure1_runner as runner


def protocol():
    gates = {'max_tilt_rad': 0.8, 'max_lateral_H': 1.0, 'flat_min_speed_fraction': 0.5,
             'flat_relative_rmse': 0.45, 'flat_rmse_normalized': 0.45,
             'stop_speed_fraction': 0.15, 'restart_forward_H': 1.5,
             'stop_go_final_speed_fraction': 0.5}
    tasks = {task: {'gates': dict(gates), 'duration_s': 20.0, 'goal_H': 2.0}
             for task in c.TASKS}
    doc = {'protocol_id': 'figure1-test', 'status': 'frozen',
           'frozen_utc': '2026-11-26T10:00:00Z', 'tasks': tasks}
    doc['protocol_sha256'] = c.canonical_protocol_digest(doc)
    return doc


def rl_deployment():
    return {'deployment_id': 'g1_playground', 'body_id': 'unitree_g1', 'method': 'playground',
            'family': 'reward_driven_rl', 'checkpoint_sha256': 'a' * 64,
            'config_sha256': 'b' * 64, 'model_sha256': 'c' * 64}


def classical_deployment():
    return {'deployment_id': 'g1_qp', 'body_id': 'unitree_g1', 'method': 'kinematic_qp',
            'family': 'model_optimization', 'controller_implementation': 'kinematic_qp',
            'checkpoint_sha256': 'not_applicable'}


def test_protocol_hash_mismatch_is_refused_before_running():
    p = protocol()
    p['tasks']['flat_tracking']['goal_H'] = 3.0
    with pytest.raises(runner.ProtocolRefusal):
        runner.validate_protocol(p)


def test_learned_deployment_without_identity_is_refused():
    dep = rl_deployment()
    dep['checkpoint_sha256'] = None
    with pytest.raises(runner.DeploymentRefusal):
        runner.validate_deployment(dep)
    runner.validate_deployment(rl_deployment())
    runner.validate_deployment(classical_deployment())


def test_selection_requires_complete_task_and_seed_matrix():
    complete = []
    for task in c.TASKS:
        for seed in (1, 2):
            complete.append({'deployment_id': 'g1_playground', 'task_id': task,
                             'reset_seed': seed, 'run_status': 'completed',
                             'task_success': False})
    result = runner.select_candidates(protocol(), complete, tasks=list(c.TASKS), required_seeds=(1, 2))
    assert 'g1_playground' in result['eligible']
    incomplete = [row for row in complete if not (row['task_id'] == 'push_recovery' and row['reset_seed'] == 2)]
    result = runner.select_candidates(protocol(), incomplete, tasks=list(c.TASKS), required_seeds=(1, 2))
    assert result['winner'] is None


def test_selection_excludes_infrastructure_errors():
    rows = []
    for task in c.TASKS:
        for seed in (1,):
            rows.append({'deployment_id': 'd1', 'task_id': task, 'reset_seed': seed,
                         'run_status': 'completed', 'task_success': False})
    rows[0]['run_status'] = 'infrastructure_error'
    result = runner.select_candidates(protocol(), rows, tasks=list(c.TASKS), required_seeds=(1,))
    assert result['winner'] is None


def test_real_g1_episode_records_clock_state_and_commands(tmp_path):
    from openmotion.runtime import resolve_model
    try:
        resolve_model('unitree_g1')
    except Exception as exc:
        pytest.skip(f'robot assets unavailable: {type(exc).__name__}: {exc}')
    p = protocol()
    out = tmp_path / 'figure1_runner_test_v1'
    episode = runner.run_episode(p, rl_deployment(), 'flat_tracking', 1, 'test', out)
    assert episode['run_status'] == 'completed'
    assert episode['termination']['horizon_completed'] is True
    assert episode['termination']['truncated'] is True
    assert episode['physical_elapsed_s'] == pytest.approx(20.0, abs=1e-6)
    assert episode['clock_contract']['steps'] >= 400
    assert episode['command']['consumed_verified'] is True
    assert episode['initial_state']['qvel_sha256']
    assert episode['terminal_state']['qpos_sha256']
    assert episode['nan_or_inf_trace'] is False


def _production_rows(dep, success, p):
    return [{'deployment_id': dep['deployment_id'], 'task_id': task, 'reset_seed': seed,
             'split': 'validation', 'protocol_sha256': p['protocol_sha256'],
             'body_id': dep['body_id'], 'family': dep['family'],
             'method_id': dep['method'], 'algorithm_id': dep.get('algorithm_id', dep['method']),
             'run_status': 'completed', 'contract_task_success': success}
            for task in c.TASKS for seed in (1, 2)]


def test_production_contract_field_flows_through_selection():
    p = protocol()
    rows = _production_rows(rl_deployment(), True, p)
    result = runner.select_candidates(p, rows, required_seeds=(1, 2))
    assert result['eligible'] == ['g1_playground']
    assert result['winner'] == 'g1_playground'
    assert result['ranked'][0]['mean_task_success'] == 1.0
    failed = _production_rows(rl_deployment(), False, p)
    result = runner.select_candidates(p, failed, required_seeds=(1, 2))
    assert result['winner'] == 'g1_playground'
    assert result['ranked'][0]['mean_task_success'] == 0.0


def test_selection_identity_duplicate_and_split_are_rejected():
    p = protocol()
    rows = _production_rows(rl_deployment(), True, p)
    bad = list(rows)
    bad[0] = dict(bad[0]); bad[0]['split'] = 'test'
    with pytest.raises(ValueError):
        runner.select_candidates(p, bad, required_seeds=(1, 2))
    dup = rows + [dict(rows[0])]
    with pytest.raises(ValueError):
        runner.select_candidates(p, dup, required_seeds=(1, 2))
    other = protocol(); other['protocol_sha256'] = 'f' * 64
    with pytest.raises(ValueError):
        runner.select_candidates(other, rows, required_seeds=(1, 2))


def test_body_and_family_selection_with_canonical_ties():
    p = protocol()
    rows = []
    for body in ('unitree_g1', 'booster_t1'):
        for alg, success in (('a', True), ('b', False)):
            dep = {'deployment_id': f'{body}_{alg}', 'body_id': body, 'method': alg,
                   'family': 'reward_driven_rl', 'algorithm_id': alg,
                   'checkpoint_sha256': 'a' * 64, 'config_sha256': 'b' * 64,
                   'model_sha256': 'c' * 64}
            rows.extend(_production_rows(dep, success, p))
    result = runner.select_candidates(p, list(reversed(rows)), required_seeds=(1, 2),
                                      common_bodies=('unitree_g1', 'booster_t1'))
    assert result['body_winners']['unitree_g1']['deployment_id'] == 'unitree_g1_a'
    assert result['body_winners']['booster_t1']['deployment_id'] == 'booster_t1_a'
    assert result['family_winners']['reward_driven_rl']['algorithm_id'] == 'a'
