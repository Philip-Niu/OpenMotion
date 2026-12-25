from __future__ import annotations

import hashlib
import pytest

from openmotion.bench import figure1_gate as gate
from openmotion.bench.algorithm_identity import identity


def test_mpc_and_cmaes_are_not_labeled_model_optimization():
    assert identity('mpc')['family'] == 'template_feedback'
    assert identity('cmaes')['family'] == 'template_feedback'
    assert identity('mpc')['algorithm_id'] == 'mpc_dcm_algebraic'
    assert identity('cmaes')['algorithm_id'] == 'cmaes_dcm_params'


def record(dep, body, family, algorithm, implementation, qualified=True, **overrides):
    def digest(text):
        return hashlib.sha256(text.encode()).hexdigest()
    data = {
        'deployment_id': dep, 'body_id': body, 'family': family,
        'algorithm_id': algorithm, 'implementation': implementation,
        'model_sha256': digest(dep + '|model'), 'weights_sha256': digest(dep + '|weights'),
        'config_sha256': digest(dep + '|config'), 'joint_interface_sha256': digest(dep + '|joints'),
        'code_sha256': digest(implementation + '|code'),
        'basic_protocol': 'basic-walk-v2',
        'protocol_adapter_id': 'test-common-v1',
        'development_horizon_s': 20.0,
        'development_initial_states': 3,
        'development_trace_manifest_sha256': digest(dep + '|trace-manifest'),
        'command_consumed': True, 'native_dynamics': True,
        'stable_forward': True, 'alternating_foot_contacts': True,
        'execution_scope': 'common_protocol',
        'common_protocol_equivalent': True,
        'qualified': qualified,
    }
    data.update(overrides)
    return data


def sufficient_records():
    records = []
    families = [
        ('template_feedback', 'dcm', 'dcm'),
        ('template_feedback', 'raibert', 'raibert'),
        ('model_optimization', 'convex_mpc', 'convex_mpc'),
        ('model_optimization', 'cmaes_search', 'cmaes_search'),
        ('reward_driven_rl', 'playground_ppo_onnx', 'playground_ppo_onnx'),
        ('reward_driven_rl', 'agile_wbc_onnx', 'agile_wbc_onnx'),
    ]
    # Two configurations per body for all ten bodies; common bodies also get all algorithms.
    bodies = list(gate.TEN_BODIES)
    for body in bodies:
        for index in range(2):
            family, algorithm, implementation = families[index % len(families)]
            records.append(record(f'{body}_cfg{index}', body, family, algorithm, implementation))
    for body in gate.COMMON_BODIES:
        for family, algorithm, implementation in families:
            records.append(record(f'{body}_{algorithm}', body, family, algorithm, implementation))
    return records


def episode(task, seed=1, split='test', protocol='p' * 64, deployment='g1_a'):
    return {'episode': {
        'deployment_id': deployment, 'task_id': task, 'reset_seed': seed,
        'split': split, 'run_status': 'completed', 'protocol_sha256': protocol,
        'protocol_adapter_id': 'test-common-v1',
        'protocol_equivalence': {'common_protocol_equivalent': True},
        'contract_task_success': True,
        'deployment': {'deployment_id': deployment, 'body_id': 'unitree_g1',
                       'method': 'playground', 'algorithm_id': 'playground_ppo_onnx',
                       'family': 'reward_driven_rl',
                       'model_sha256': 'a' * 64, 'config_sha256': 'b' * 64,
                       'code_sha256': 'f' * 64, 'weights_sha256': '3' * 64,
                       'joint_interface_sha256': '4' * 64},
        'initial_state': {'qpos_sha256': '1' * 64, 'qvel_sha256': '2' * 64},
        'trace_uri': '/tmp/trace.npz',
    }}


def release_rows(protocol='p' * 64):
    return [episode(task, protocol=protocol) for task in gate.REQUIRED_TASKS]


def validation_rows(protocol='p' * 64):
    return [episode(task, seed=seed, split='validation', protocol=protocol)
            for task in gate.REQUIRED_TASKS for seed in (1, 2)]


def deployment_identity(deployment='g1_a', protocol='p' * 64):
    return episode(gate.REQUIRED_TASKS[0], protocol=protocol,
                   deployment=deployment)['episode']['deployment']


def test_sufficient_ledger_passes():
    report = gate.validate_qualification({'records': sufficient_records()})
    assert report['ok'] is True, report['problems']


def test_weightless_controller_uses_not_applicable_with_reason():
    records = sufficient_records()
    weightless = record('analytic_cfg', 'unitree_g1', 'template_feedback', 'dcm', 'dcm',
                        weights_sha256='not_applicable',
                        weights_not_applicable_reason='deterministic analytic controller')
    records.append(weightless)
    report = gate.validate_qualification({'records': records})
    assert report['ok'] is True, report['problems']


def test_missing_code_hash_or_fake_weights_is_refused():
    records = sufficient_records()
    bad = record('bad_code', 'unitree_g1', 'template_feedback', 'dcm', 'dcm')
    bad.pop('code_sha256')
    records.append(bad)
    report = gate.validate_qualification({'records': records})
    assert report['ok'] is False
    bad2 = record('bad_weights', 'booster_t1', 'template_feedback', 'dcm', 'dcm',
                  weights_sha256='not_applicable')
    records = sufficient_records() + [bad2]
    report = gate.validate_qualification({'records': records})
    assert report['ok'] is False


def test_empty_qualification_even_if_execution_complete():
    with pytest.raises(gate.GateRefusal):
        gate.validate_qualification({'records': []})


def test_cmaes_mislabeled_as_model_optimization_is_refused():
    records = sufficient_records()
    records.append(record('bad_cmaes', 'unitree_g1', 'model_optimization', 'cmaes', 'cmaes'))
    report = gate.validate_qualification({'records': records})
    assert report['ok'] is False
    assert any('not a real model-optimization' in p or 'does not match implementation' in p
               for p in report['problems'])


def test_mpc_algebraic_mislabeled_as_model_optimization_is_refused():
    records = sufficient_records()
    records.append(record('bad_mpc', 'unitree_g1', 'model_optimization', 'mpc', 'mpc'))
    report = gate.validate_qualification({'records': records})
    assert report['ok'] is False


def test_rl_one_algorithm_on_two_common_bodies_is_refused():
    records = [r for r in sufficient_records()
               if not (r['family'] == 'reward_driven_rl' and r['algorithm_id'] == 'agile_wbc_onnx')]
    report = gate.validate_qualification({'records': records})
    assert report['ok'] is False
    assert any('reward_driven_rl' in p for p in report['problems'])


def test_single_configuration_body_is_refused():
    records = [r for r in sufficient_records()
               if r['body_id'] != 'unitree_g1' or r['deployment_id'] == 'unitree_g1_cfg0']
    report = gate.validate_qualification({'records': records})
    assert report['ok'] is False
    assert any('unitree_g1' in p and 'configurations' in p for p in report['problems'])


def test_release_gate_refuses_native_only_or_unevaluated_episodes():
    protocol_sha = 'p' * 64
    good = release_rows(protocol_sha)
    ledger = record('g1_a', 'unitree_g1', 'reward_driven_rl',
                    'playground_ppo_onnx', 'playground_ppo_onnx')
    ledger.update(model_sha256='a' * 64, config_sha256='b' * 64, code_sha256='f' * 64,
                  weights_sha256='3' * 64, joint_interface_sha256='4' * 64,
                  protocol_adapter_id='test-common-v1')
    qualified = {'records': [ledger]}
    assert gate.validate_release_episodes(
        good, protocol_sha, qualification_ledger=qualified)['ok'] is True
    native = [episode(task, protocol='n' * 64) for task in gate.REQUIRED_TASKS]
    native[0]['episode']['protocol_equivalence'] = {'common_protocol_equivalent': False}
    native[0]['episode']['contract_task_success'] = None
    report = gate.validate_release_episodes(native, protocol_sha,
                                            qualification_ledger=qualified)
    assert report['ok'] is False
    assert len(report['problems']) >= 2


def test_duplicate_candidate_identity_is_refused():
    records = sufficient_records()
    duplicate = record('microduck_cfg0', 'microduck', 'reward_driven_rl',
                       'playground_ppo_onnx', 'playground_ppo_onnx')
    records.append(duplicate)
    report = gate.validate_qualification({'records': records})
    assert report['ok'] is False
    assert any('duplicate qualification deployment id' in p for p in report['problems'])


def test_round19_counterexamples_are_now_refused():
    assert gate.validate_release_episodes([], 'protocol')['ok'] is False
    assert gate.validate_release_episodes([{}], 'protocol')['ok'] is False
    bad = [{'episode': {'deployment_id': 'probe', 'task_id': 'flat_tracking',
                        'reset_seed': 999, 'split': 'test', 'run_status': 'completed',
                        'protocol_sha256': 'protocol', 'contract_task_success': True}}]
    assert gate.validate_validation_matrix(bad, [{'deployment_id': 'probe'}],
                                           'protocol', [1])['ok'] is False
    assert gate.validate_validation_matrix([], [{'deployment_id': 'probe'}],
                                           'protocol', [1])['ok'] is False
    assert gate.validate_frozen_selection({'frozen_utc': '2026-11-28T00:00:00Z'},
                                          [], [], [1], [2])['ok'] is False


def test_validation_positive_flow_and_exact_seed_set():
    report = gate.validate_validation_matrix(validation_rows(), [deployment_identity()],
                                             'p' * 64, [1, 2])
    assert report['ok'] is True, report['problems']
    rows = validation_rows()
    rows[0]['episode']['reset_seed'] = 3
    report = gate.validate_validation_matrix(rows, [deployment_identity()], 'p' * 64, [1, 2])
    assert report['ok'] is False
    assert any('missing planned' in p or 'unplanned' in p for p in report['problems'])


def test_old_mpc_spelling_is_not_accepted_as_identity():
    records = sufficient_records()
    records.append(record('old_mpc', 'unitree_g1', 'template_feedback',
                          'dcm_mpc_algebraic', 'dcm_mpc_algebraic'))
    report = gate.validate_qualification({'records': records})
    assert report['ok'] is False
    assert any('unknown implementation' in p for p in report['problems'])


def test_native_only_configurations_do_not_fill_common_body_coverage():
    records = [r for r in sufficient_records() if r['body_id'] != 'unitree_h1']
    native = record('native_h1', 'unitree_h1', 'reward_driven_rl', 'native_legacy',
                    'native_legacy', execution_scope='native_only',
                    common_protocol_equivalent=False)
    records.append(native)
    report = gate.validate_qualification({'records': records})
    assert report['native_only_qualified_count'] == 1
    assert report['bodies']['unitree_h1']['count'] == 0
    assert report['ok'] is False


def test_frozen_selection_positive_flow_and_empty_refusal():
    protocol_sha = 'p' * 64
    selection = {'frozen_utc': '2026-11-28T00:00:00Z',
                 'body_winners': {'unitree_g1': 'g1_a'},
                 'family_representatives': {'reward_driven_rl': {'deployments': {'unitree_g1': 'g1_a'}}}}
    plan = [{'deployment_id': 'g1_a', 'task_id': task, 'reset_seed': 75001}
            for task in gate.REQUIRED_TASKS]
    rows = [episode(task, seed=75001) for task in gate.REQUIRED_TASKS]
    report = gate.validate_frozen_selection(selection, plan, rows, [74001], [75001],
                                            protocol_sha)
    assert report['ok'] is True, report['problems']
    assert gate.validate_frozen_selection({'frozen_utc': 'x'}, [], [], [1], [2])['ok'] is False


def test_frozen_plan_seed_pool_duplicates_and_task_coverage_are_strict():
    selection = {'frozen_utc': '2026-11-28T00:00:00Z',
                 'body_winners': {'unitree_g1': 'g1_a'},
                 'family_representatives': {'reward_driven_rl': {'deployments': {'unitree_g1': 'g1_a'}}}}
    plan = [{'deployment_id': 'g1_a', 'task_id': task, 'reset_seed': 75001}
            for task in gate.REQUIRED_TASKS]
    rows = [episode(task, seed=75001) for task in gate.REQUIRED_TASKS]
    assert gate.validate_frozen_selection(selection, plan, rows, [74001], [75001],
                                          'p' * 64)['ok'] is True
    bad_seed = [dict(row) for row in plan] + [{'deployment_id': 'g1_a',
                                              'task_id': 'flat_tracking', 'reset_seed': 2}]
    bad_rows = rows + [episode('flat_tracking', seed=2)]
    assert gate.validate_frozen_selection(selection, bad_seed, bad_rows, [74001], [75001],
                                          'p' * 64)['ok'] is False
    duplicate = [dict(row) for row in plan] + [dict(plan[0])]
    dup_rows = rows + [dict(rows[0])]
    assert gate.validate_frozen_selection(selection, duplicate, dup_rows, [74001], [75001],
                                          'p' * 64)['ok'] is False
    missing_task = plan[1:]
    assert gate.validate_frozen_selection(selection, missing_task, rows[1:], [74001], [75001],
                                          'p' * 64)['ok'] is False


def test_validation_identity_mismatch_and_release_equivalence_absence():
    good = validation_rows()
    identity = deployment_identity()
    assert gate.validate_validation_matrix(good, [identity], 'p' * 64, [1, 2])['ok'] is True
    wrong = dict(identity)
    wrong['model_sha256'] = '9' * 64
    report = gate.validate_validation_matrix(good, [wrong], 'p' * 64, [1, 2])
    assert report['ok'] is False
    assert any('model_sha256' in p for p in report['problems'])
    rows = release_rows()
    for row in rows:
        row['episode'].pop('protocol_equivalence', None)
    ledger = record('g1_a', 'unitree_g1', 'reward_driven_rl',
                    'playground_ppo_onnx', 'playground_ppo_onnx')
    ledger.update(model_sha256='a' * 64, config_sha256='b' * 64, code_sha256='f' * 64,
                  weights_sha256='3' * 64, joint_interface_sha256='4' * 64,
                  protocol_adapter_id='test-common-v1')
    assert gate.validate_release_episodes(rows, 'p' * 64,
                                          qualification_ledger={'records': [ledger]})['ok'] is False


def test_release_identity_must_match_qualification():
    rows = release_rows()
    ledger = record('g1_a', 'unitree_g1', 'reward_driven_rl',
                    'playground_ppo_onnx', 'playground_ppo_onnx')
    ledger.update(model_sha256='a' * 64, config_sha256='b' * 64, code_sha256='f' * 64,
                  weights_sha256='3' * 64, joint_interface_sha256='4' * 64,
                  protocol_adapter_id='test-common-v1')
    assert gate.validate_release_episodes(rows, 'p' * 64,
                                          qualification_ledger={'records': [ledger]})['ok'] is True
    rows[0]['episode']['deployment']['code_sha256'] = '9' * 64
    assert gate.validate_release_episodes(rows, 'p' * 64,
                                          qualification_ledger={'records': [ledger]})['ok'] is False


def test_qualification_requires_protocol_evidence_and_adapter():
    for field in ('protocol_adapter_id', 'development_trace_manifest_sha256'):
        records = sufficient_records()
        records[0].pop(field)
        assert gate.validate_qualification({'records': records})['ok'] is False
    records = sufficient_records()
    records[0]['development_initial_states'] = 1
    assert gate.validate_qualification({'records': records})['ok'] is False
    records = sufficient_records()
    records[0]['development_horizon_s'] = 5.0
    assert gate.validate_qualification({'records': records})['ok'] is False

    selection = {
        'frozen_utc': '2026-01-01T00:00:00Z',
        'body_winners': {'unitree_g1': 'g1_a'},
        'family_representatives': {'reward_driven_rl': {'deployments': {'unitree_g1': 'g1_a'}}},
    }
    plan = [{'deployment_id': 'g1_a', 'task_id': 'flat_tracking', 'reset_seed': 75001}]
    rows = [{'episode': {'deployment_id': 'g1_b', 'task_id': 'flat_tracking', 'reset_seed': 75001}}]
    report = gate.validate_frozen_selection(selection, plan, rows, [74001], [75001])
    assert report['ok'] is False
    assert any('not frozen' in p or 'unplanned' in p for p in report['problems'])


def test_validation_matrix_requires_complete_seed_block():
    deployments = [{'deployment_id': 'd1', 'body_id': 'unitree_g1'}]
    rows = [{'episode': {'deployment_id': 'd1', 'task_id': 'flat_tracking', 'reset_seed': 1,
                         'protocol_sha256': 'p' * 64, 'run_status': 'completed'}}]
    report = gate.validate_validation_matrix(rows, deployments, 'p' * 64, [1, 2])
    assert report['ok'] is False
    assert any('missing planned' in p or 'unplanned' in p for p in report['problems'])
