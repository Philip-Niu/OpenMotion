"""Synthetic unit fixtures only; never publication results or plotted cohorts."""
import hashlib
import json
import numpy as np
from openmotion.bench.native_analysis import (BINDINGS, PAIR_FIELDS, analyze,
    canonical, paired_comparisons, summarize, validate_trial, failed_success_gates)


def array_record(a):
    a = np.asarray(a, dtype=np.float64)
    return dict(values=a.tolist(), dtype=str(a.dtype), shape=list(a.shape),
                sha256=hashlib.sha256(a.tobytes()).hexdigest())


def completed(tmp_path, dep='duck_a', terrain='flat', seed=100, numerical=False):
    initial = {k: array_record([seed*.0001, 0.]) for k in ('qpos', 'qvel', 'ctrl', 'integration')}
    final = {k: array_record([np.nan if numerical and k == 'qpos' else .2, 0.]) for k in ('qpos', 'qvel', 'ctrl', 'integration')}
    trace = tmp_path/f'{dep}__{terrain}__{seed}.npz'
    np.savez(trace, time=[0., 1.], **{k: np.array([initial[k]['values'], final[k]['values']]) for k in ('qpos', 'qvel', 'ctrl')})
    row = dict(deployment=dep, terrain=terrain, seed=seed, status='completed', success=False,
        full_horizon=False, elapsed_s=1., duration_s=2., survival_fraction=.5,
        forward_H=None if numerical else .2, termination='nonfinite' if numerical else 'tilt',
        initial=initial, final=final, scene={}, scene_sha256=canonical({}),
        trace_sha256=hashlib.sha256(trace.read_bytes()).hexdigest(),
        execution_bindings={k:'a'*64 for k in BINDINGS})
    return row, trace


def test_missing_rejected_exception_denominators_and_seed_integrity(tmp_path):
    row, _ = completed(tmp_path)
    bindings = {k:'a'*64 for k in BINDINGS}
    schedule = [dict(deployment='duck_a', terrain='flat', seed=s) for s in range(100, 104)]
    manifest = dict(schedule=schedule, planned_trials=4, **bindings)
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    (tmp_path/'duck_a__flat__100.json').write_text(json.dumps(row))
    for seed, status in [(101, 'rejected'), (102, 'infrastructure_error')]:
        (tmp_path/f'duck_a__flat__{seed}.json').write_text(json.dumps(dict(deployment='duck_a', terrain='flat', seed=seed, status=status, reason='injected', **bindings)))
    report, checks, rows = analyze(tmp_path, bootstrap=100)
    cell = report['cells'][0]
    assert (cell['planned'], cell['valid'], cell['rejected'], cell['error'], cell['unrun']) == (4, 1, 1, 1, 1)
    assert cell['successes'] == 0 and cell['completion_valid'] == 0 and cell['completion_planned'] == 0
    assert checks['passed'] and rows[-1]['analysis_status'] == 'unrun'
    # Repeated seed labels do not establish a randomized cohort.
    duplicated = dict(row, seed=104)
    (tmp_path/'duck_a__flat__104.json').write_text(json.dumps(duplicated))
    manifest['schedule'].append(dict(deployment='duck_a', terrain='flat', seed=104))
    manifest['planned_trials'] = 5
    source = tmp_path/'duck_a__flat__100.npz'
    (tmp_path/'duck_a__flat__104.npz').write_bytes(source.read_bytes())
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    _, checks, _ = analyze(tmp_path, bootstrap=100)
    assert not checks['passed']
    assert any('identical initial' in issue['issue'] for issue in checks['issues'])


def test_explicit_pair_contracts_and_complete_seed_blocks():
    terrains = ['flat', 'ramp', 'steps', 'rough']
    rows = []
    for dep in ('duck_a', 'duck_b'):
        for seed in (100, 101):
            for terrain in terrains:
                rows.append(dict(deployment=dep, terrain=terrain, seed=seed, analysis_status='valid', success=dep=='duck_a',
                    contract={f: 'matched' for f in PAIR_FIELDS}, initial={'qpos':dict(sha256=str(seed)), 'qvel':dict(sha256=str(seed))}))
    registry = dict(deployments=[dict(id=x, robot='microduck') for x in ('duck_a', 'duck_b')],
        comparisons=[dict(id='duck_pair', left='duck_a', right='duck_b', body='microduck', terrains=terrains)])
    assert paired_comparisons(rows, {'deployments':registry['deployments']}) == []
    pair = paired_comparisons(rows, registry, bootstrap=100)[0]
    assert pair['paired_seed_count'] == 2 and pair['completion_difference']['mean'] == 1
    rows[-1]['analysis_status'] = 'unrun'
    pair = paired_comparisons(rows, registry, bootstrap=100)[0]
    assert pair['paired_seed_count'] == 1 and pair['incomplete_seed_blocks'] == [101]
    rows[0]['contract'] = dict(rows[0]['contract'], actuator_contract_sha256='different')
    assert paired_comparisons(rows, registry, bootstrap=100)[0]['status'] == 'unsupported'


def test_nonfinite_terminal_failure_is_valid_but_corruption_fails(tmp_path):
    row, trace = completed(tmp_path, numerical=True)
    manifest = {k:'a'*64 for k in BINDINGS}
    assert validate_trial(row, row, manifest, trace) == []
    row['analysis_status'] = 'valid'
    cell = summarize([row], bootstrap=100)[0]
    assert cell['valid'] == 1 and cell['successes'] == 0
    assert cell['metrics']['forward_H']['missing_among_valid'] == 1
    row['elapsed_s'] = .9
    assert any('endpoint time' in error for error in validate_trial(row, row, manifest, trace))
    horizon_failure = dict(row, full_horizon=True, terrain='flat', forward_H=8.22,
                           max_lateral_H=2.01, max_tilt=.2)
    assert failed_success_gates(horizon_failure) == ['lateral_corridor']
