"""Scheduled native-cohort analysis. Resets, not ticks or trained agents, are units.

No simulation imports, controller ranking, outcome-based exclusions or imputation.
Physical/numerical failures stay in the valid-rollout completion denominator.
Integrity failures are explicit errors; missing scheduled records remain unrun.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np

BINDINGS = ('protocol_sha256', 'registry_sha256', 'source_sha256',
            'geometry_source_sha256', 'factory_source_sha256')
PAIR_FIELDS = ('robot', 'controlled_joint_names', 'command_units', 'privileges',
               'physics_dt', 'control_dt')
UNIT = 'Fixed checkpoint; independently sampled initial state and terrain seed; not training seed or simulation tick.'
GOALS = dict(flat=2., ramp=5., steps=3.3, rough=4.7)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def wilson(k, n):
    if not n:
        return [None, None]
    z = 1.959963984540054
    p = k/n
    den = 1+z*z/n
    center = (p+z*z/(2*n))/den
    half = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [max(0., center-half), min(1., center+half)]


def mean_ci(values, bootstrap=10000, seed=7264):
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    if not len(a):
        return dict(n=0, mean=None, ci95=[None, None])
    rng = np.random.default_rng(seed)
    means = np.mean(a[rng.integers(0, len(a), (bootstrap, len(a)))], axis=1)
    return dict(n=len(a), mean=float(a.mean()), ci95=np.quantile(means, [.025, .975]).tolist())


def key(row):
    return row['deployment'], row['terrain'], int(row['seed'])


def _array(record):
    a = np.asarray(record['values'], dtype=record['dtype'])
    if list(a.shape) != record['shape'] or hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest() != record['sha256']:
        raise ValueError('array shape/bytes fingerprint mismatch')
    return a


def _initial_signature(row):
    return canonical({k: row['initial'][k]['sha256'] for k in ('qpos', 'qvel')})


def validate_trial(row, expected, manifest, trace_path):
    """Return errors; retain expected nonfinite terminal states as physical failures."""
    errors = []
    if key(row) != key(expected):
        errors.append('trial identity differs from schedule')
    for name in BINDINGS:
        if not manifest.get(name) or row.get(name, row.get('execution_bindings', {}).get(name)) != manifest.get(name):
            errors.append('missing/mismatched '+name)
    if row.get('status') != 'completed':
        return errors
    try:
        for name in ('qpos', 'qvel', 'ctrl', 'integration'):
            if not np.isfinite(_array(row['initial'][name])).all():
                errors.append('nonfinite initial '+name)
        if row.get('scene_sha256') != canonical(row['scene']):
            errors.append('scene fingerprint mismatch')
        numerical = row.get('termination') == 'nonfinite'
        if not numerical and not _number(row.get('forward_H')):
            errors.append('non-numerical rollout requires finite forward_H')
        if numerical and row.get('success'):
            errors.append('nonfinite termination cannot succeed')
        if row.get('success') and not row.get('full_horizon'):
            errors.append('success requires full horizon')
        for field in ('elapsed_s', 'duration_s', 'survival_fraction'):
            if not isinstance(row.get(field), (int, float)) or not math.isfinite(row[field]):
                errors.append('missing/nonfinite '+field)
        if not 0 <= row['survival_fraction'] <= 1 or row['duration_s'] <= 0:
            errors.append('invalid duration/survival fraction')
        elif not math.isclose(row['survival_fraction'], min(row['elapsed_s']/row['duration_s'], 1.), abs_tol=1e-7):
            errors.append('survival fraction differs from elapsed/duration')
        if row.get('trace_sha256') != digest(trace_path):
            errors.append('missing/mismatched trace fingerprint')
        with np.load(trace_path, allow_pickle=False) as trace:
            times = trace['time']
            if times.ndim != 1 or not len(times) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
                errors.append('trace time must be finite and strictly increasing')
            elif not math.isclose(float(times[-1]), row['elapsed_s'], rel_tol=1e-8, abs_tol=1e-8):
                errors.append('trace endpoint time differs from JSON')
            for name in ('qpos', 'qvel', 'ctrl'):
                a = trace[name]
                if len(a) != len(times):
                    errors.append('trace length mismatch '+name)
                elif not np.isfinite(a).all():
                    # The first nonfinite physical state is a failure, not an exclusion.
                    if not numerical or not np.isfinite(a[:-1]).all():
                        errors.append('unexplained nonfinite trace '+name)
                if not np.array_equal(a[0], _array(row['initial'][name]), equal_nan=True):
                    errors.append('trace initial differs from fingerprint '+name)
                final = row['final'][name]
                # JSON represents nonfinite terminal values as null; compare the
                # recorded original bytes to NPZ rather than reconstructing nulls.
                last = np.ascontiguousarray(a[-1])
                if list(last.shape) != final['shape'] or str(last.dtype) != final['dtype'] or hashlib.sha256(last.tobytes()).hexdigest() != final['sha256']:
                    errors.append('trace final differs from fingerprint '+name)
    except (KeyError, ValueError, TypeError, OSError) as exc:
        errors.append(type(exc).__name__+': '+str(exc))
    return errors


def _number(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def failed_success_gates(row):
    """Multiple failed frozen gates, separating horizon survival from completion."""
    gates = []
    if not row.get('full_horizon'):
        gates.append('incomplete_horizon')
    for label, field, passes in [
        ('forward_threshold', 'forward_H', lambda x: x >= GOALS[row['terrain']]),
        ('lateral_corridor', 'max_lateral_H', lambda x: x <= 1.),
        ('success_tilt', 'max_tilt', lambda x: x < .8)]:
        value = row.get(field)
        if not _number(value):
            gates.append('unavailable_'+field)
        elif not passes(value):
            gates.append(label)
    return gates


def body_tracking(row, trace_path):
    """Compute only explicitly identified native-command-frame velocity evidence."""
    result = dict(body_tracking_status='unavailable_explicit_frame_or_trace', body_vx_rmse_mps=None,
                  body_tracking_exposure_s=None)
    contract = row.get('contract', {})
    if contract.get('tracking_velocity_frame') != 'native_command' or contract.get('tracking_velocity_units') != 'm/s':
        return result
    with np.load(trace_path, allow_pickle=False) as trace:
        if not {'time', 'velocity_body', 'command_body'} <= set(trace.files):
            return result
        t, v, c = trace['time'], trace['velocity_body'], trace['command_body']
        if len(t) < 2 or v.ndim != 2 or c.ndim != 2 or v.shape[0] != len(t) or c.shape[0] != len(t) or min(v.shape[1], c.shape[1]) < 2:
            return dict(result, body_tracking_status='invalid_tracking_shapes')
        if not all(np.isfinite(x).all() for x in (t, v, c)) or np.any(np.diff(t) <= 0):
            return dict(result, body_tracking_status='invalid_or_nonfinite_tracking_exposure')
        squared = (v[:, 0]-c[:, 0])**2
        duration = float(t[-1]-t[0])
        mse = float(np.sum((squared[1:]+squared[:-1])*.5*np.diff(t))/duration)
        return dict(body_tracking_status='measured_native_command_frame', body_vx_rmse_mps=math.sqrt(mse), body_tracking_exposure_s=duration)


def summarize(rows, bootstrap=10000):
    groups = defaultdict(list)
    for r in rows:
        groups[(r['deployment'], r['terrain'])].append(r)
    cells = []
    for (deployment, terrain), group in groups.items():
        counts = Counter(r['analysis_status'] for r in group)
        valid = [r for r in group if r['analysis_status'] == 'valid']
        k = sum(bool(r['success']) for r in valid)
        n = len(valid)
        metrics = {}
        for metric in ('survival_fraction', 'forward_H', 'body_vx_rmse_mps'):
            values = [r[metric] for r in valid if _number(r.get(metric))]
            metrics[metric] = mean_ci(values, bootstrap)
            metrics[metric]['missing_among_valid'] = n-len(values)
        cells.append(dict(deployment=deployment, terrain=terrain, planned=len(group),
            valid=n, rejected=counts['rejected'], error=counts['error'], unrun=counts['unrun'],
            successes=k, completion_valid=k/n if n else None, completion_wilson95=wilson(k, n),
            completion_planned=k/len(group), completion_planned_wilson95=wilson(k, len(group)),
            full_horizon=sum(bool(r.get('full_horizon')) for r in valid), metrics=metrics,
            terminal_reasons=dict(Counter(r.get('termination', 'unknown') for r in valid)),
            failed_success_gates=dict(Counter(g for r in valid if not r.get('success') for g in r.get('failed_success_gates', []))),
            full_horizon_failed_gates=dict(Counter(g for r in valid if r.get('full_horizon') and not r.get('success') for g in r.get('failed_success_gates', []))),
            error_reasons=dict(Counter(r.get('reason', 'integrity_check') for r in group if r['analysis_status'] == 'error'))))
    return cells


def paired_comparisons(rows, registry, bootstrap=10000):
    """Only explicitly registered same-body pairs, complete seed blocks, no rankings."""
    by_key = {key(r): r for r in rows}
    results = []
    specs = {x['id']: x for x in registry.get('deployments', [])}
    for comparison in registry.get('comparisons', []):
        out = dict(id=comparison.get('id', comparison['left']+'_vs_'+comparison['right']),
                   left=comparison['left'], right=comparison['right'],
                   status='unsupported', unit=UNIT, direction='left minus right')
        left, right = out['left'], out['right']
        terrains = comparison.get('terrains', ['flat', 'ramp', 'steps', 'rough'])
        reasons = []
        body = comparison.get('body')
        if not body or any(specs.get(x, {}).get('robot', specs.get(x, {}).get('robot_key')) != body for x in (left, right)):
            reasons.append('explicit body does not match both registered deployments')
        if len(terrains) != 4 or set(terrains) != {'flat', 'ramp', 'steps', 'rough'}:
            reasons.append('primary comparison requires four declared terrain tasks')
        involved = [r for r in rows if r['deployment'] in (left, right) and r['terrain'] in terrains and r['analysis_status'] == 'valid']
        fields = list(dict.fromkeys(PAIR_FIELDS+tuple(comparison.get('required_contract_fields', []))))
        if any('actuator_contract_sha256' in r.get('contract', {}) for r in involved) and 'actuator_contract_sha256' not in fields:
            fields.append('actuator_contract_sha256')
        for field in fields:
            values = [r.get('contract', {}).get(field) for r in involved]
            if not values or any(x is None for x in values) or any(x != values[0] for x in values):
                reasons.append('missing/nonidentical contract '+field)
        # Same body and same scene for each paired seed. A compiled model binds
        # geometry, inertias and actuators, so it is compared per seed rather
        # than across seeds: randomised terrain differs legitimately by seed.
        for seed in sorted({r['seed'] for r in involved}):
            for terrain in terrains:
                left_row = by_key.get((left, terrain, seed))
                right_row = by_key.get((right, terrain, seed))
                if not left_row or not right_row:
                    continue
                if left_row.get('compiled_model_sha256') != right_row.get('compiled_model_sha256'):
                    reasons.append(f'compiled model mismatch seed {seed} {terrain}')
        seeds = sorted({r['seed'] for r in rows if r['deployment'] == left and r['terrain'] in terrains})
        blocks, omitted = [], []
        for seed in seeds:
            block = [by_key.get((dep, t, seed)) for t in terrains for dep in (left, right)]
            if any(r is None or r['analysis_status'] != 'valid' for r in block):
                omitted.append(seed)
                continue
            if any(_initial_signature(by_key[(left, t, seed)]) != _initial_signature(by_key[(right, t, seed)]) for t in terrains):
                reasons.append('paired initial state mismatch seed '+str(seed))
                continue
            blocks.append((seed, float(np.mean([int(by_key[(left, t, seed)]['success'])-int(by_key[(right, t, seed)]['success']) for t in terrains]))))
        out.update(reasons=sorted(set(reasons)), incomplete_seed_blocks=omitted, paired_seed_count=len(blocks),
                   planned_seed_count=len(seeds), terrains=terrains)
        if not reasons and blocks:
            out.update(status='estimated' if len(blocks) == len(seeds) and len(blocks) >= 20 else 'incomplete_exploratory',
                       completion_difference=mean_ci([x[1] for x in blocks], bootstrap), seed_effects=[dict(seed=s, difference=v) for s, v in blocks])
        results.append(out)
    return results


def analyze(cohort, registry=None, protocol=None, bootstrap=10000):
    cohort = Path(cohort)
    manifest = json.loads((cohort/'manifest.json').read_text(encoding='utf-8'))
    registry = registry or {}
    issues, warnings, rows = [], [], []
    schedule = manifest['schedule']
    for binding in BINDINGS:
        value = manifest.get(binding)
        if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
            issues.append(dict(scope='manifest', issue='missing/invalid SHA256 '+binding))
    if len({key(r) for r in schedule}) != len(schedule):
        raise ValueError('duplicate schedule keys')
    if manifest.get('planned_trials') != len(schedule):
        issues.append(dict(scope='manifest', issue='planned_trials differs from schedule'))
    if registry and canonical(registry) != manifest.get('registry_sha256'):
        issues.append(dict(scope='manifest', issue='registry fingerprint mismatch'))
    if protocol is not None and canonical(protocol) != manifest.get('protocol_sha256'):
        issues.append(dict(scope='manifest', issue='protocol fingerprint mismatch'))
    scheduled_names = set()
    for planned in schedule:
        ident = f"{planned['deployment']}__{planned['terrain']}__{planned['seed']}"
        scheduled_names.add(ident+'.json')
        path = cohort/(ident+'.json')
        row = dict(planned, analysis_status='unrun', success=False)
        if path.exists():
            try:
                actual = json.loads(path.read_text(encoding='utf-8'))
                errors = validate_trial(actual, planned, manifest, cohort/(ident+'.npz'))
                row.update(actual)
                # Identity remains scheduled even for corrupt/unexpected records.
                row.update(planned)
                status = actual.get('status')
                row['analysis_status'] = ('error' if errors else 'valid' if status == 'completed' else 'rejected' if status == 'rejected' else 'error')
                row['integrity_errors'] = errors
                if row['analysis_status'] == 'valid':
                    row['failed_success_gates'] = failed_success_gates(row)
                    row.update(body_tracking(row, cohort/(ident+'.npz')))
                issues.extend(dict(scope=ident, issue=e) for e in errors)
            except (ValueError, KeyError, OSError, TypeError) as exc:
                row.update(analysis_status='error', reason=type(exc).__name__+': '+str(exc))
                issues.append(dict(scope=ident, issue=row['reason']))
        rows.append(row)
    # Compare only available valid initial states; never compare terrain hashes.
    initial_groups = defaultdict(list)
    seed_groups = defaultdict(dict)
    for row in rows:
        if row['analysis_status'] == 'valid':
            initial_groups[(row['deployment'], row['seed'])].append(row)
            seed_groups[row['deployment']][row['seed']] = _initial_signature(row)
    for (deployment, seed), group in initial_groups.items():
        if len({_initial_signature(r) for r in group}) != 1:
            issues.append(dict(scope=f'{deployment}/{seed}', issue='initial qpos/qvel differs across terrains'))
            for row in group:
                row.update(analysis_status='error', reason='initial_state_differs_across_terrains')
    for deployment, seeds in seed_groups.items():
        if len(seeds) > 1 and len(set(seeds.values())) != len(seeds):
            issues.append(dict(scope=deployment, issue='different seed labels have identical initial qpos/qvel'))
            repeated = {sig for sig, count in Counter(seeds.values()).items() if count > 1}
            for row in rows:
                if row['deployment'] == deployment and row['analysis_status'] == 'valid' and _initial_signature(row) in repeated:
                    row.update(analysis_status='error', reason='identical_initial_state_across_seeds')
        elif len(seeds) < 2:
            warnings.append(dict(scope=deployment, issue='fewer than two observed seeds; seed variation not established'))
    extra = sorted(p.name for p in cohort.glob('*__*__*.json') if p.name not in scheduled_names)
    if extra:
        issues.append(dict(scope='cohort', issue='unscheduled trial records', files=extra))
    checks = dict(schema='openmotion.native_checks.v1', passed=not issues, issues=issues, warnings=warnings,
                  scheduled=len(schedule), existing_records=sum(r['analysis_status'] != 'unrun' for r in rows),
                  seed_check='qpos+qvel byte fingerprints compared within deployment across terrains and across seed labels',
                  limitations=['Fingerprints detect corruption, not independent physical fidelity.', 'Source fingerprints bind frozen provenance; native fidelity needs separate qualified evidence.'])
    report = dict(schema='openmotion.native_analysis.v1', unit=UNIT, bootstrap_repetitions=bootstrap,
        bootstrap_seed=7264, cohort_manifest_sha256=digest(cohort/'manifest.json'),
        analysis_source_sha256=digest(__file__), numpy_version=np.__version__,
        manifest_bindings={k: manifest.get(k) for k in BINDINGS}, planned=len(schedule),
        cells=summarize(rows, bootstrap), comparisons=paired_comparisons(rows, registry, bootstrap),
        interpretation='Per-deployment descriptive coverage; no cross-body ranking. Missing metrics remain missing; physical failures remain valid completion failures.')
    return report, checks, rows


def export_analysis(report, checks, rows, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for name, value in [('analysis.json', report), ('checks.json', checks)]:
        (output/name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    fields = ['deployment', 'terrain', 'planned', 'valid', 'rejected', 'error', 'unrun', 'successes', 'completion_valid', 'completion_planned', 'full_horizon']
    with (output/'cells.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields+['wilson95_low', 'wilson95_high', 'forward_H_mean', 'forward_H_ci95_low', 'forward_H_ci95_high', 'survival_fraction_mean'])
        writer.writeheader()
        for cell in report['cells']:
            r = {f: cell[f] for f in fields}
            r.update(wilson95_low=cell['completion_wilson95'][0], wilson95_high=cell['completion_wilson95'][1],
                     forward_H_mean=cell['metrics']['forward_H']['mean'], forward_H_ci95_low=cell['metrics']['forward_H']['ci95'][0],
                     forward_H_ci95_high=cell['metrics']['forward_H']['ci95'][1], survival_fraction_mean=cell['metrics']['survival_fraction']['mean'])
            writer.writerow(r)
    fields = ['deployment', 'terrain', 'seed', 'analysis_status', 'status', 'success', 'full_horizon', 'forward_H', 'survival_fraction', 'elapsed_s', 'duration_s', 'termination', 'failed_success_gates', 'body_tracking_status', 'body_vx_rmse_mps', 'body_tracking_exposure_s', 'reason']
    with (output/'trials.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({f: row.get(f) for f in fields})
    with (output/'success_gates.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=['deployment', 'terrain', 'gate', 'all_valid_failures', 'full_horizon_failures'])
        writer.writeheader()
        for cell in report['cells']:
            for gate, count in cell['failed_success_gates'].items():
                writer.writerow(dict(deployment=cell['deployment'], terrain=cell['terrain'], gate=gate,
                    all_valid_failures=count, full_horizon_failures=cell['full_horizon_failed_gates'].get(gate, 0)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cohort', type=Path)
    parser.add_argument('--registry', type=Path)
    parser.add_argument('--protocol', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--bootstrap', type=int, default=10000)
    args = parser.parse_args(argv)
    if args.bootstrap < 100:
        parser.error('--bootstrap must be >=100')
    read = lambda path: json.loads(path.read_text(encoding='utf-8')) if path else None
    report, checks, rows = analyze(args.cohort, read(args.registry), read(args.protocol), args.bootstrap)
    export_analysis(report, checks, rows, args.output or args.cohort/'analysis')
    print(json.dumps(dict(planned=report['planned'], checks_passed=checks['passed'], issues=len(checks['issues']), unit=UNIT)))
    return 0 if checks['passed'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
