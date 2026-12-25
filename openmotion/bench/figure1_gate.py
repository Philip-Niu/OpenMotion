"""Acceptance gates for Figure-1 candidate qualification and final comparison.

The gates are intentionally strict and fail closed. Missing fields, empty inputs, duplicate
trials, wrong splits, unknown identities and native-only successes are refusals, never
implicitly accepted.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any, Mapping, Sequence

REQUIRED_FAMILIES = ('template_feedback', 'model_optimization', 'reward_driven_rl')
REQUIRED_TASKS = ('flat_tracking', 'slope_traversal', 'step_traversal',
                  'rough_traversal', 'stop_go', 'push_recovery')
COMMON_BODIES = ('unitree_g1', 'booster_t1')
TEN_BODIES = ('microduck', 'toddlerbot_2xc', 'berkeley_humanoid', 'unitree_g1',
              'booster_t1', 'unitree_h1', 'fourier_n1', 'pnd_adam_lite',
              'apptronik_apollo', 'agility_cassie')

# Canonical implementation identity. Runtime mpc/cmaes are DCM-derived and are not
# model-optimization algorithms. The canonical classic-MPC name is mpc_dcm_algebraic;
# the old misspelling dcm_mpc_algebraic is accepted only for historical diagnostics.
IMPLEMENTATION_FAMILY = {
    'dcm': 'template_feedback',
    'raibert': 'template_feedback',
    'cpg': 'template_feedback',
    'cmaes': 'template_feedback',
    'cmaes_dcm_params': 'template_feedback',
    'mpc': 'template_feedback',
    'mpc_dcm_algebraic': 'template_feedback',
    'playground_ppo_onnx': 'reward_driven_rl',
    'agile_wbc_onnx': 'reward_driven_rl',
    'native_xhn_osu_ppo': 'reward_driven_rl',
    'native_legacy': 'reward_driven_rl',
    'native_microduck': 'reward_driven_rl',
    'toddler_onnx_ppo': 'reward_driven_rl',
    'n1_torchscript_ppo': 'reward_driven_rl',
    'pnd_torchscript_ppo': 'reward_driven_rl',
    'convex_mpc': 'model_optimization',
    'cmaes_search': 'model_optimization',
}
REAL_OPTIMIZATION_IMPLEMENTATIONS = {'convex_mpc', 'cmaes_search'}
# Fields required for a qualified record. weights may be the literal not_applicable only
# when a reason and an actual implementation/config identity are supplied.
QUALIFICATION_REQUIRED_STRINGS = (
    'deployment_id', 'body_id', 'family', 'algorithm_id', 'implementation',
    'model_sha256', 'config_sha256', 'joint_interface_sha256', 'code_sha256',
    'basic_protocol', 'protocol_adapter_id', 'development_trace_manifest_sha256',
)
QUALIFICATION_REQUIRED_TRUE = (
    'qualified', 'command_consumed', 'native_dynamics', 'stable_forward',
    'alternating_foot_contacts',
)
QUALIFICATION_REQUIRED_EVIDENCE = {
    # Physical 20 s probes can end one control period early; allow 0.1 s tolerance.
    'development_horizon_s': 19.9,
    'development_initial_states': 3,
}
BASIC_PROTOCOL_VERSION = 'basic-walk-v2'
QUALIFICATION_REQUIRED_TRUE = (
    'qualified', 'command_consumed', 'native_dynamics', 'stable_forward',
    'alternating_foot_contacts',
)
HEX64 = re.compile(r'^[0-9a-fA-F]{64}$')


class GateRefusal(ValueError):
    pass


def _is_hash(value: Any) -> bool:
    return isinstance(value, str) and bool(HEX64.match(value))


def _valid_weights(record: Mapping[str, Any]) -> bool:
    value = record.get('weights_sha256')
    if value == 'not_applicable':
        return (isinstance(record.get('weights_not_applicable_reason'), str)
                and bool(record['weights_not_applicable_reason'].strip()))
    return _is_hash(value)


def _record_is_qualified(record: Mapping[str, Any]) -> bool:
    if not all(record.get(name) is True for name in QUALIFICATION_REQUIRED_TRUE):
        return False
    if not all(isinstance(record.get(name), str) and record[name].strip()
               for name in QUALIFICATION_REQUIRED_STRINGS):
        return False
    if record.get('basic_protocol') != BASIC_PROTOCOL_VERSION:
        return False
    if not _is_hash(record.get('development_trace_manifest_sha256')):
        return False
    try:
        horizon = float(record.get('development_horizon_s'))
        states = int(record.get('development_initial_states'))
    except (TypeError, ValueError):
        return False
    if horizon < QUALIFICATION_REQUIRED_EVIDENCE['development_horizon_s']:
        return False
    if states < QUALIFICATION_REQUIRED_EVIDENCE['development_initial_states']:
        return False
    for name in ('model_sha256', 'config_sha256', 'joint_interface_sha256', 'code_sha256'):
        if not _is_hash(record.get(name)):
            return False
    return _valid_weights(record)


def _record_is_common_qualified(record: Mapping[str, Any]) -> bool:
    return (_record_is_qualified(record)
            and record.get('execution_scope') == 'common_protocol'
            and record.get('common_protocol_equivalent') is True)


def validate_qualification(ledger: Mapping[str, Any]) -> dict:
    problems = []
    records = ledger.get('records')
    if not isinstance(records, list) or not records:
        raise GateRefusal('qualification ledger is empty')
    qualified = []
    seen_deployments = set()
    seen_configs = set()
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            problems.append(f'record[{index}] is not an object')
            continue
        deployment = record.get('deployment_id')
        if deployment in seen_deployments:
            problems.append(f'{deployment}: duplicate qualification deployment id')
        seen_deployments.add(deployment)
        fingerprint = (record.get('body_id'), record.get('weights_sha256'),
                       record.get('config_sha256'))
        if (fingerprint[1] not in (None, 'not_applicable') and fingerprint[2]
                and fingerprint in seen_configs):
            problems.append(f'{deployment}: duplicate weights/config identity for body')
        seen_configs.add(fingerprint)
        implementation = record.get('implementation')
        expected_family = IMPLEMENTATION_FAMILY.get(implementation)
        if expected_family is None:
            problems.append(f'{deployment}: unknown implementation {implementation!r}')
            continue
        if record.get('family') != expected_family:
            problems.append(f'{deployment}: family {record.get("family")!r} does not match '
                            f'implementation {implementation!r} ({expected_family})')
        if expected_family == 'model_optimization' and implementation not in REAL_OPTIMIZATION_IMPLEMENTATIONS:
            problems.append(f'{deployment}: {implementation!r} is not a real '
                            'model-optimization implementation')
        if record.get('qualified') is True:
            missing = [name for name in QUALIFICATION_REQUIRED_STRINGS
                       if not isinstance(record.get(name), str) or not record[name].strip()]
            missing += [name for name in ('model_sha256', 'config_sha256',
                                          'joint_interface_sha256', 'code_sha256',
                                          'development_trace_manifest_sha256')
                        if not _is_hash(record.get(name))]
            try:
                if float(record.get('development_horizon_s')) < QUALIFICATION_REQUIRED_EVIDENCE['development_horizon_s']:
                    missing.append('development_horizon_s>=19.9')
            except (TypeError, ValueError):
                missing.append('development_horizon_s>=19.9')
            try:
                if int(record.get('development_initial_states')) < 3:
                    missing.append('development_initial_states>=3')
            except (TypeError, ValueError):
                missing.append('development_initial_states>=3')
            if not _valid_weights(record):
                missing.append('weights_sha256 (hash or not_applicable+reason)')
            if missing:
                problems.append(f'{deployment}: qualified but missing/invalid {missing}')
        if _record_is_qualified(record):
            qualified.append(record)
    common_qualified = [r for r in qualified if _record_is_common_qualified(r)]
    native_qualified = [r for r in qualified if not _record_is_common_qualified(r)]
    deployments = {r['deployment_id'] for r in common_qualified}
    family_algorithms = defaultdict(lambda: defaultdict(set))
    for record in common_qualified:
        family_algorithms[record['family']][record['algorithm_id']].add(record['body_id'])
    family_report = {}
    for family in REQUIRED_FAMILIES:
        algorithms = family_algorithms.get(family, {})
        complete = [alg for alg, bodies in algorithms.items()
                    if all(body in bodies for body in COMMON_BODIES)]
        family_report[family] = {'algorithms': sorted(complete),
                                 'count': len(complete), 'ok': len(complete) >= 2}
        if len(complete) < 2:
            problems.append(f'family {family}: need >=2 algorithms on {list(COMMON_BODIES)}, '
                            f'got {sorted(complete)}')
    per_body = defaultdict(set)
    for record in common_qualified:
        per_body[record['body_id']].add(record['deployment_id'])
    body_report = {}
    for body in TEN_BODIES:
        configs = sorted(per_body.get(body, ()))
        body_report[body] = {'configs': configs, 'count': len(configs), 'ok': len(configs) >= 2}
        if len(configs) < 2:
            problems.append(f'body {body}: need >=2 qualified configurations, got {configs}')
    return {'ok': not problems, 'problems': problems,
            'qualified_deployments': sorted(deployments),
            'common_qualified_count': len(common_qualified),
            'native_only_qualified_count': len(native_qualified),
            'native_only_deployments': [r['deployment_id'] for r in native_qualified],
            'families': family_report, 'bodies': body_report}


def _episode(row: Mapping[str, Any]) -> Mapping[str, Any]:
    return row.get('episode') if isinstance(row.get('episode'), Mapping) else row


def _required_episode_fields(e: Mapping[str, Any]) -> list[str]:
    return [name for name in ('deployment_id', 'task_id', 'reset_seed', 'split',
                              'run_status', 'protocol_sha256')
            if name not in e or e.get(name) is None]


def _identity_deployment(e: Mapping[str, Any]) -> Mapping[str, Any]:
    value = e.get('deployment')
    return value if isinstance(value, Mapping) else {}


def validate_release_episodes(rows: Sequence[Mapping[str, Any]],
                              protocol_sha256: str,
                              required_tasks: Sequence[str] = REQUIRED_TASKS,
                              expected_split: str = 'test',
                              qualification_ledger: Mapping[str, Any] | None = None) -> dict:
    """Final figures may contain only complete common-protocol test episodes."""
    problems = []
    qmap = {}
    if qualification_ledger is None:
        problems.append('release is not bound to a qualification ledger')
    else:
        for record in qualification_ledger.get('records', []):
            if _record_is_common_qualified(record):
                qmap[record['deployment_id']] = record
        if not qmap:
            problems.append('qualification ledger has no common-qualified deployments')
    if not rows:
        problems.append('release episode list is empty')
    if not isinstance(protocol_sha256, str) or not protocol_sha256.strip():
        problems.append('release protocol hash is empty')
    expected_tasks = set(required_tasks)
    seen_tasks = set()
    keys = Counter()
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            problems.append(f'row[{index}] is not an object')
            continue
        e = _episode(row)
        key = (e.get('deployment_id'), e.get('task_id'), e.get('reset_seed'))
        keys[key] += 1
        missing = _required_episode_fields(e)
        if missing:
            problems.append(f'{key}: missing required fields {missing}')
        if e.get('protocol_sha256') != protocol_sha256:
            problems.append(f'{key}: protocol hash is not the frozen common protocol')
        if e.get('split') != expected_split:
            problems.append(f'{key}: split is {e.get("split")!r}, expected {expected_split!r}')
        if e.get('run_status') != 'completed':
            problems.append(f'{key}: run_status is not completed')
        if not e.get('protocol_adapter_id'):
            problems.append(f'{key}: protocol_adapter_id is missing')
        equivalence = e.get('protocol_equivalence')
        if not isinstance(equivalence, Mapping) or equivalence.get('common_protocol_equivalent') is not True:
            problems.append(f'{key}: protocol equivalence is absent or not common-equivalent')
        if not isinstance(e.get('contract_task_success'), bool):
            problems.append(f'{key}: contract_task_success must be a boolean')
        dep = _identity_deployment(e)
        for field in ('model_sha256', 'config_sha256', 'code_sha256',
                      'method', 'algorithm_id', 'family'):
            if not dep.get(field):
                problems.append(f'{key}: deployment missing {field}')
        for field in ('model_sha256', 'config_sha256', 'code_sha256'):
            if dep.get(field) and not _is_hash(dep[field]):
                problems.append(f'{key}: deployment {field} is not a hash')
        qrec = qmap.get(e.get('deployment_id'))
        if qrec is None:
            problems.append(f'{key}: deployment is not common-qualified')
        else:
            for field in ('model_sha256', 'config_sha256', 'code_sha256',
                          'weights_sha256', 'joint_interface_sha256'):
                if dep.get(field) != qrec.get(field):
                    problems.append(f'{key}: deployment {field} does not match qualification')
            if e.get('protocol_adapter_id') != qrec.get('protocol_adapter_id'):
                problems.append(f'{key}: protocol adapter does not match qualification')
        initial = e.get('initial_state')
        if not isinstance(initial, Mapping) or not _is_hash(initial.get('qpos_sha256')):
            problems.append(f'{key}: initial state qpos hash is missing')
        if not isinstance(initial, Mapping) or not _is_hash(initial.get('qvel_sha256')):
            problems.append(f'{key}: initial state qvel hash is missing')
        if not e.get('trace_uri') and not _is_hash(e.get('trace_sha256')):
            problems.append(f'{key}: raw trace uri/hash is missing')
        if isinstance(e.get('task_id'), str):
            seen_tasks.add(e['task_id'])
    duplicates = [list(k) for k, n in keys.items() if n > 1]
    if duplicates:
        problems.append(f'duplicate release keys: {duplicates[:5]}')
    missing_tasks = sorted(expected_tasks - seen_tasks)
    if missing_tasks:
        problems.append(f'release is missing required tasks: {missing_tasks}')
    extra_tasks = sorted(seen_tasks - expected_tasks)
    if extra_tasks:
        problems.append(f'release contains unplanned tasks: {extra_tasks}')
    return {'ok': not problems, 'problems': problems, 'episodes': len(rows),
            'unique_keys': len(keys)}


def validate_frozen_selection(selection: Mapping[str, Any], test_plan: Sequence[Mapping[str, Any]],
                              test_rows: Sequence[Mapping[str, Any]],
                              validation_seeds: Sequence[int], test_seeds: Sequence[int],
                              protocol_sha256: str | None = None,
                              required_tasks: Sequence[str] = REQUIRED_TASKS) -> dict:
    problems = []
    declared_test_seeds = set(int(s) for s in test_seeds)
    if not isinstance(selection, Mapping) or not selection:
        problems.append('selection is empty')
        selection = {}
    if not test_plan:
        problems.append('frozen test plan is empty')
    if not test_rows:
        problems.append('test rows are empty')
    if not validation_seeds:
        problems.append('validation seed pool is empty')
    if not test_seeds:
        problems.append('test seed pool is empty')
    if set(validation_seeds) & set(test_seeds):
        problems.append('validation and test seed pools overlap')
    if not selection.get('frozen_utc'):
        problems.append('selection has no frozen_utc')
    frozen_deployments = set(selection.get('body_winners', {}).values())
    for family in selection.get('family_representatives', {}).values():
        frozen_deployments.update(family.get('deployments', {}).values())
    allowed = set(frozen_deployments)
    if not allowed:
        problems.append('selection has no frozen representatives')
    planned = Counter()
    for row in test_plan:
        if not isinstance(row, Mapping):
            problems.append('test plan row is not an object')
            continue
        dep = row.get('deployment_id')
        task = row.get('task_id')
        seed = row.get('reset_seed')
        if dep is None or task is None or not isinstance(seed, int):
            problems.append(f'test plan row is incomplete: {row!r}')
            continue
        if seed not in declared_test_seeds:
            problems.append(f'test plan seed {seed} is not in the declared test pool')
        planned[(dep, task, seed)] += 1
    duplicate_plan = [list(k) for k, n in planned.items() if n > 1]
    if duplicate_plan:
        problems.append(f'test plan contains duplicate trials: {duplicate_plan[:5]}')
    planned_tasks = {task for _, task, _ in planned}
    missing_tasks = sorted(set(required_tasks) - planned_tasks)
    if missing_tasks:
        problems.append(f'test plan is missing required tasks: {missing_tasks}')
    planned_deps = {dep for dep, _, _ in planned}
    missing_reps = sorted(allowed - planned_deps)
    if missing_reps:
        problems.append(f'test plan is missing frozen representatives: {missing_reps}')
    actual = Counter()
    for row in test_rows:
        e = _episode(row)
        dep = e.get('deployment_id')
        task = e.get('task_id')
        seed = e.get('reset_seed')
        if dep is None or task is None or not isinstance(seed, int):
            problems.append(f'test row is incomplete: {row!r}')
            continue
        if seed not in declared_test_seeds:
            problems.append(f'test row seed {seed} is not in the declared test pool')
        actual[(dep, task, seed)] += 1
        if e.get('split') != 'test':
            problems.append(f'test row {(dep, task, seed)} has split {e.get("split")!r}')
        if e.get('run_status') != 'completed':
            problems.append(f'test row {(dep, task, seed)} is not completed')
        if protocol_sha256 is not None and e.get('protocol_sha256') != protocol_sha256:
            problems.append(f'test row {(dep, task, seed)} has wrong protocol hash')
    if planned != actual:
        missing = list((planned - actual).elements())
        extras = list((actual - planned).elements())
        if missing:
            problems.append(f'test is missing planned trials, e.g. {missing[:3]}')
        if extras:
            problems.append(f'test contains unplanned/duplicate trials, e.g. {extras[:3]}')
    not_frozen = {dep for dep, _, _ in actual if dep not in allowed}
    if not_frozen:
        problems.append(f'test contains deployments not frozen as representatives: {sorted(not_frozen)}')
    return {'ok': not problems, 'problems': problems,
            'planned_trials': sum(planned.values()), 'actual_trials': sum(actual.values()),
            'unique_actual_keys': len(actual), 'allowed_deployments': sorted(allowed)}


def validate_validation_matrix(rows: Sequence[Mapping[str, Any]],
                               deployments: Sequence[Mapping[str, Any]],
                               protocol_sha256: str,
                               required_seeds: Sequence[int],
                               required_tasks: Sequence[str] = REQUIRED_TASKS) -> dict:
    problems = []
    if not rows:
        problems.append('validation matrix is empty')
    if not deployments:
        problems.append('validation deployment list is empty')
    seeds = [int(s) for s in required_seeds]
    if not seeds:
        problems.append('validation seed list is empty')
    if len(set(seeds)) != len(seeds):
        problems.append('validation seed list contains duplicates')
    dep_ids = [d.get('deployment_id') for d in deployments if isinstance(d, Mapping)]
    if any(not isinstance(d, str) or not d.strip() for d in dep_ids):
        problems.append('validation deployment id is missing')
    if len(set(dep_ids)) != len(dep_ids):
        problems.append('validation deployment list contains duplicates')
    dep_map = {d.get('deployment_id'): d for d in deployments if isinstance(d, Mapping)}
    for deployment in dep_map.values():
        for field in ('model_sha256', 'config_sha256', 'code_sha256',
                      'weights_sha256', 'joint_interface_sha256', 'method',
                      'algorithm_id', 'family'):
            if not deployment.get(field):
                problems.append(f'validation deployment {deployment.get("deployment_id")} '
                                f'missing {field}')
        for field in ('model_sha256', 'config_sha256', 'code_sha256',
                      'joint_interface_sha256'):
            if deployment.get(field) and not _is_hash(deployment[field]):
                problems.append(f'validation deployment {deployment.get("deployment_id")} '
                                f'{field} is not a hash')
    tasks = list(required_tasks)
    actual = Counter()
    for row in rows:
        e = _episode(row)
        dep = e.get('deployment_id')
        task = e.get('task_id')
        seed = e.get('reset_seed')
        key = (dep, task, seed)
        actual[key] += 1
        missing = _required_episode_fields(e)
        if missing:
            problems.append(f'{key}: missing required fields {missing}')
        if e.get('split') != 'validation':
            problems.append(f'{key}: split is {e.get("split")!r}, expected validation')
        if e.get('protocol_sha256') != protocol_sha256:
            problems.append(f'{key}: protocol mismatch')
        if e.get('run_status') != 'completed':
            problems.append(f'{key}: non-completed validation trial')
        dep_obj = _identity_deployment(e)
        requested = dep_map.get(dep)
        if requested is None:
            problems.append(f'{key}: validation deployment is not in the frozen set')
        else:
            for field in ('model_sha256', 'config_sha256', 'code_sha256',
                          'weights_sha256', 'joint_interface_sha256', 'method',
                          'algorithm_id', 'family'):
                if dep_obj.get(field) != requested.get(field):
                    problems.append(f'{key}: validation deployment {field} does not match frozen deployment')
        if e.get('contract_task_success') is not None and not isinstance(
                e.get('contract_task_success'), bool):
            problems.append(f'{key}: contract_task_success is not boolean')
    expected = Counter((dep, task, seed) for dep in dep_ids for task in tasks for seed in seeds)
    duplicates = [list(k) for k, n in actual.items() if n > 1]
    if duplicates:
        problems.append(f'duplicate validation trials: {duplicates[:5]}')
    missing = list((expected - actual).elements())
    extra = list((actual - expected).elements())
    if missing:
        problems.append(f'validation is missing planned trials, e.g. {missing[:3]}')
    if extra:
        problems.append(f'validation contains unplanned trials, e.g. {extra[:3]}')
    return {'ok': not problems, 'problems': problems, 'rows': len(rows),
            'deployments': len(dep_ids), 'tasks': tasks,
            'planned_trials': sum(expected.values()), 'actual_trials': sum(actual.values())}
