"""Execute the champion benchmark phases: dev, validation, select, test, aggregate.

The benchmark is fixed-deployment: no retraining. Candidate selection uses only
validation episodes; test seeds are untouched until selection.json exists.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import hashlib
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

from openmotion.bench import champion_benchmark as cb

ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load_protocol(path: Path) -> dict:
    protocol = json.loads(Path(path).read_text(encoding='utf-8'))
    protocol.setdefault('protocol_id', 'champion_benchmark_v1')
    if 'protocol_sha256' not in protocol:
        protocol['protocol_sha256'] = cb.protocol_digest(protocol)
    return protocol


def run_matrix(protocol: dict, jobs: list[tuple], workers: int, out_root: Path) -> list[dict]:
    episodes = []
    tic = time.perf_counter()
    with cf.ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {}
        for idx, (body, method, task, seed, split) in enumerate(jobs):
            outdir = out_root / 'trials' / split / f'{body}__{method}'
            outdir.mkdir(parents=True, exist_ok=True)
            futures[pool.submit(cb.run_episode, protocol, body, method, task, seed,
                                split, str(outdir))] = (body, method, task, seed, split)
        for done, future in enumerate(cf.as_completed(futures), 1):
            body, method, task, seed, split = futures[future]
            try:
                episode = future.result()
            except Exception as exc:  # infrastructure error must stay visible
                episode = {'schema_version': 'openmotion.champion_episode.v1',
                           'trial_id': f'{split}:{cb.deployment_id(body, method)}:{task}:s{seed}',
                           'attempt_id': f'{time.time_ns()}', 'track_id': 'fixed_deployment',
                           'protocol_id': protocol['protocol_id'],
                           'protocol_sha256': protocol['protocol_sha256'], 'split': split,
                           'deployment_id': cb.deployment_id(body, method), 'method_id': method,
                           'family': cb.FAMILY_OF.get(method), 'body_id': body, 'task_id': task,
                           'difficulty_id': 'd1.0', 'scenario_id': cb.TASKS[task]['terrain'],
                           'initial_state_id': None, 'initial_state_sha256': None,
                           'reset_seed': seed, 'train_seed': None, 'checkpoint_sha256': None,
                           'config_sha256': None, 'model_sha256': None,
                           'planned_horizon_s': cb.TASKS[task]['duration_s'], 'exposure_s': None,
                           'physics_steps': None, 'run_status': 'infrastructure_error',
                           'terminated': None, 'truncated': None, 'termination_reason': None,
                           'task_success': None, 'horizon_completed': None,
                           'failure_gates': [], 'metrics': {},
                           'trace_uri': None, 'trace_sha256': None, 'log_uri': None,
                           'started_at': None, 'ended_at': None, 'wall_s': 0.0,
                           'supersedes_attempt': None, 'rerun_reason': None,
                           'error': f'{type(exc).__name__}: {exc}'}
            episodes.append(episode)
            if done % 25 == 0 or done == len(jobs):
                print(f'{done}/{len(jobs)} episodes wall={time.perf_counter()-tic:.0f}s', flush=True)
    episodes.sort(key=lambda e: e['trial_id'])
    return episodes


def summarize(episodes: list[dict], key_fields=('deployment_id', 'task_id')) -> list[dict]:
    groups = defaultdict(list)
    for ep in episodes:
        groups[tuple(ep.get(k) for k in key_fields)].append(ep)
    rows = []
    for key, eps in sorted(groups.items()):
        valid = [e for e in eps if e.get('run_status') == 'completed' and e.get('task_success') is not None]
        success = sum(1 for e in valid if e['task_success'])
        exposures = [e['exposure_s'] for e in valid if e.get('exposure_s') is not None]
        rmse = [e['metrics'].get('tracking_rmse_mps') for e in valid
                if e.get('metrics', {}).get('tracking_rmse_mps') is not None]
        row = dict(zip(key_fields, key))
        row.update(n_planned=len(eps), n_valid=len(valid), n_success=success,
                   success_rate=success / len(valid) if valid else None,
                   infrastructure_errors=sum(1 for e in eps if e.get('run_status') == 'infrastructure_error'),
                   mean_exposure_s=statistics.mean(exposures) if exposures else None,
                   mean_tracking_rmse_mps=statistics.mean(rmse) if rmse else None)
        rows.append(row)
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text('', encoding='utf-8')
        return
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def jobs_for(protocol: dict, bodies, methods_by_body, tasks, seeds, split):
    jobs = []
    for body in bodies:
        for method in methods_by_body[body]:
            for task in tasks:
                for seed in seeds:
                    jobs.append((body, method, task, seed, split))
    return jobs


def dev_matrix(protocol):
    bodies = ['unitree_g1', 'microduck']
    return bodies


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--protocol', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--phase', required=True, choices=['dev', 'validation', 'select', 'test', 'aggregate'])
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--limit', type=int, default=0)
    args = parser.parse_args(argv)
    protocol = load_protocol(Path(args.protocol))
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)

    if args.phase == 'dev':
        bodies = dev_matrix(protocol)
        methods = {b: cb.candidates_for_body(b) for b in bodies}
        jobs = jobs_for(protocol, bodies, methods, cb.TASK_ORDER, cb.DEV_SEEDS, 'development')
        if args.limit:
            jobs = jobs[:args.limit]
        episodes = run_matrix(protocol, jobs, args.workers, out)
        write_jsonl(out / 'episodes_dev.jsonl', episodes)
        rows = summarize(episodes)
        write_csv(out / 'dev_summary.csv', rows)
        print(json.dumps({'phase': 'dev', 'episodes': len(episodes),
                          'completed': sum(1 for e in episodes if e.get('run_status') == 'completed'),
                          'valid': sum(1 for e in episodes if e.get('task_success') is not None),
                          'success': sum(1 for e in episodes if e.get('task_success') is True)}, indent=2))
        return 0

    if args.phase == 'validation':
        bodies = protocol['bodies']
        methods = {b: cb.candidates_for_body(b) for b in bodies}
        jobs = jobs_for(protocol, bodies, methods, cb.TASK_ORDER, cb.VALIDATION_SEEDS, 'validation')
        if args.limit:
            jobs = jobs[:args.limit]
        episodes = run_matrix(protocol, jobs, args.workers, out)
        write_jsonl(out / 'episodes_validation.jsonl', episodes)
        rows = summarize(episodes)
        write_csv(out / 'validation_summary.csv', rows)
        print(json.dumps({'phase': 'validation', 'episodes': len(episodes),
                          'completed': sum(1 for e in episodes if e.get('run_status') == 'completed'),
                          'valid': sum(1 for e in episodes if e.get('task_success') is not None),
                          'success': sum(1 for e in episodes if e.get('task_success') is True)}, indent=2))
        return 0

    if args.phase == 'select':
        rows = list(csv.DictReader((out / 'validation_summary.csv').open(encoding='utf-8')))
        scores = defaultdict(dict)
        for row in rows:
            deployment = row['deployment_id']
            task = row['task_id']
            rate = float(row['success_rate']) if row['success_rate'] not in ('', 'None') else None
            if rate is not None:
                scores[deployment].setdefault('by_task', {})[task] = rate
        deployments = {}
        for dep, data in scores.items():
            body, method = dep.split('__', 1)
            by_task = data.get('by_task', {})
            deployments[dep] = {'body_id': body, 'method_id': method,
                                'family': cb.FAMILY_OF[method],
                                'n_tasks_with_data': len(by_task),
                                'macro_task_success': sum(by_task.values()) / len(by_task) if by_task else None,
                                'by_task': by_task}
        common_bodies = protocol['family_common_bodies']
        families = {}
        for family in protocol['families']:
            slots = protocol.get('family_slots', {}).get(family)
            if slots:
                per_slot = {}
                for slot in slots:
                    body_macros = {}
                    total = []
                    ok = True
                    for body in common_bodies:
                        dep = slot['deployments'].get(body)
                        if dep is None or dep not in deployments or deployments[dep]['macro_task_success'] is None:
                            ok = False
                            body_macros[body] = None
                            continue
                        macro = deployments[dep]['macro_task_success']
                        body_macros[body] = macro
                        total.append(macro)
                    per_slot[slot['slot']] = {'slot': slot['slot'], 'deployments': slot['deployments'],
                                              'body_macros': body_macros,
                                              'macro': sum(total) / len(total) if ok and total else None,
                                              'eligible': ok}
                ranked = sorted(per_slot, key=lambda s: (-(per_slot[s]['macro'] if per_slot[s]['macro'] is not None else -1), s))
                eligible = [s for s in ranked if per_slot[s]['eligible']]
                chosen_slot = eligible[0] if eligible else None
                chosen_deployments = per_slot[chosen_slot]['deployments'] if chosen_slot is not None else {}
                families[family] = {'slots': per_slot, 'chosen_slot': chosen_slot,
                                    'chosen': chosen_deployments.get(common_bodies[0]),
                                    'deployments': chosen_deployments,
                                    'candidate_count': len(slots),
                                    'eligible_candidate_count': len(eligible),
                                    'best_requires_two': len(eligible) >= 2}
                continue
            cands = [d for d, info in deployments.items()
                     if info['family'] == family and info['body_id'] in common_bodies]
            per_candidate = {}
            for dep in cands:
                info = deployments[dep]
                by_task = info['by_task']
                macro = sum(by_task.values()) / len(by_task) if by_task else None
                bodies_present = {info['body_id']}
                per_candidate[dep] = {'macro_task_success': macro,
                                      'bodies_present': sorted(bodies_present),
                                      'n_tasks_with_data': len(by_task)}
            ranked = sorted(cands, key=lambda d: (-(per_candidate[d]['macro_task_success'] if per_candidate[d]['macro_task_success'] is not None else -1), d))
            eligible = [d for d in ranked
                        if per_candidate[d]['macro_task_success'] is not None
                        and set(per_candidate[d]['bodies_present']) >= set(common_bodies)]
            chosen = eligible[0] if eligible else None
            families[family] = {'candidates': per_candidate, 'chosen': chosen,
                                'deployments': {body: chosen for body in common_bodies} if chosen else {},
                                'candidate_count': len(cands),
                                'eligible_candidate_count': len(eligible),
                                'best_requires_two': len(eligible) >= 2}
        body_reps = {}
        for body in protocol['bodies']:
            cands = [d for d, info in deployments.items() if info['body_id'] == body]
            eligible = [(d, deployments[d]['macro_task_success']) for d in cands
                        if deployments[d]['macro_task_success'] is not None]
            eligible.sort(key=lambda x: (-x[1], x[0]))
            body_reps[body] = {'chosen': eligible[0][0] if eligible else None,
                               'candidate_count': len(cands),
                               'best_requires_two': len(eligible) >= 2,
                               'candidates': {d: deployments[d]['macro_task_success'] for d, _ in eligible}}
        selection = {
            'schema': 'openmotion.champion_selection.v1',
            'protocol_id': protocol['protocol_id'],
            'protocol_sha256': protocol['protocol_sha256'],
            'selection_split': 'validation',
            'validation_seeds': cb.VALIDATION_SEEDS,
            'test_seeds_reserved': cb.TEST_SEEDS,
            'selection_time_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'family_selection': families,
            'body_selection': body_reps,
            'deployments': deployments,
        }
        (out / 'selection.json').write_text(json.dumps(selection, indent=2, ensure_ascii=False), encoding='utf-8')
        print(json.dumps({'families': {f: v['chosen'] for f, v in families.items()},
                          'bodies': {b: v['chosen'] for b, v in body_reps.items()}}, indent=2))
        return 0

    if args.phase == 'test':
        selection = json.loads((out / 'selection.json').read_text(encoding='utf-8'))
        chosen = set()
        for family in selection['family_selection'].values():
            for dep in (family.get('deployments') or {}).values():
                if dep:
                    chosen.add(dep)
            if family.get('chosen'):
                chosen.add(family['chosen'])
        for body in selection['body_selection'].values():
            if body['chosen']:
                chosen.add(body['chosen'])
        methods_by_body = defaultdict(list)
        for dep in sorted(chosen):
            body, method = dep.split('__', 1)
            methods_by_body[body].append(method)
        jobs = []
        for body, methods in sorted(methods_by_body.items()):
            for method in methods:
                for task in cb.TASK_ORDER:
                    for seed in cb.TEST_SEEDS:
                        jobs.append((body, method, task, seed, 'test'))
        if args.limit:
            jobs = jobs[:args.limit]
        episodes = run_matrix(protocol, jobs, args.workers, out)
        write_jsonl(out / 'episodes_test.jsonl', episodes)
        rows = summarize(episodes)
        write_csv(out / 'test_summary.csv', rows)
        print(json.dumps({'phase': 'test', 'configs': len(chosen), 'episodes': len(episodes),
                          'completed': sum(1 for e in episodes if e.get('run_status') == 'completed'),
                          'success': sum(1 for e in episodes if e.get('task_success') is True)}, indent=2))
        return 0

    if args.phase == 'aggregate':
        episodes = [json.loads(line) for line in (out / 'episodes_test.jsonl').read_text(encoding='utf-8').splitlines() if line]
        rows = summarize(episodes)
        write_csv(out / 'test_summary.csv', rows)
        selection = json.loads((out / 'selection.json').read_text(encoding='utf-8'))
        coverage = {
            'schema': 'openmotion.champion_coverage.v1',
            'protocol_id': protocol['protocol_id'],
            'bodies_target': protocol.get('body_target', 10),
            'bodies_with_test': sorted({r['deployment_id'].split('__')[0] for r in rows}),
            'families_evaluated': {f: info['chosen'] for f, info in selection['family_selection'].items()},
            'tasks': cb.TASK_ORDER,
            'total_test_episodes': len(episodes),
            'planned_test_episodes': len(rows),
            'counts': {'completed': sum(1 for e in episodes if e.get('run_status') == 'completed'),
                       'infrastructure_errors': sum(1 for e in episodes if e.get('run_status') == 'infrastructure_error'),
                       'success': sum(1 for e in episodes if e.get('task_success') is True)},
        }
        (out / 'coverage.json').write_text(json.dumps(coverage, indent=2), encoding='utf-8')
        provenance = {
            'schema': 'openmotion.champion_provenance.v1',
            'protocol_sha256': protocol['protocol_sha256'],
            'inputs': {},
            'commands': {
                'dev': 'python -m tools.run_champion_benchmark --phase dev ...',
                'validation': 'python -m tools.run_champion_benchmark --phase validation ...',
                'select': 'python -m tools.run_champion_benchmark --phase select ...',
                'test': 'python -m tools.run_champion_benchmark --phase test ...',
            },
            'analysis_outputs': {'episodes_test.jsonl': sha256_file(out / 'episodes_test.jsonl'),
                                 'selection.json': sha256_file(out / 'selection.json'),
                                 'test_summary.csv': sha256_file(out / 'test_summary.csv')},
            'generated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        }
        (out / 'provenance.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
        print(json.dumps(coverage['counts'], indent=2))
        return 0
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
