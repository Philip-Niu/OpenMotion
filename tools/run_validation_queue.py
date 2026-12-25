"""Resumable Figure-1 validation queue with immutable run identity.

A row is resumable only when its queue identity, protocol, split, deployment
content and implementation code match the current frozen run. A non-empty trace
URI is not enough: the trace must still exist, pass schema-v2 validation, carry
the same identity metadata, and expose a scoreable task result. Failed attempts
remain audit records but never enter the completed set.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))

from openmotion.bench import champion_contract_v2 as cc
from openmotion.bench import run_identity as ri
from openmotion.bench import trace_v2


class QueueRefusal(ValueError):
    """The requested queue cannot be resumed without changing its identity."""


def key_for(identity, deployment_id, task_id, seed):
    return ri.episode_key(identity, deployment_id, task_id, seed)


def _read_json(path: Path):
    return json.loads(path.read_text(encoding='utf-8'))


def _write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    tmp.replace(path)


def _deployment_for(body, method):
    from run_figure1_batch import agile_deployment, classical_deployment, playground_deployment
    if method == 'playground':
        return playground_deployment(body)
    if method == 'agile':
        return agile_deployment(body)
    return classical_deployment(body, method)


def _deployments(spec):
    cache = {}
    for body in spec['bodies']:
        cache[body] = _deployment_for(body, spec.get('method', 'playground'))
    return cache


def _enforce_freeze_gate(spec: dict, split: str) -> None:
    """Formal splits must carry an explicit frozen candidate/selection gate."""
    if split in ('development', 'smoke'):
        return
    freeze = spec.get('freeze') or {}
    problems = []
    if freeze.get('protocol_frozen') is not True:
        problems.append('protocol_frozen')
    if freeze.get('candidates_frozen') is not True:
        problems.append('candidates_frozen')
    if freeze.get('family_coverage_open') is not True:
        problems.append('family_coverage_open')
    if split == 'test':
        if freeze.get('selection_frozen') is not True:
            problems.append('selection_frozen')
        if freeze.get('test_pool_sealed') is not True:
            problems.append('test_pool_sealed')
    if problems:
        raise QueueRefusal(
            'formal split refused before any episode; missing freeze gates: '
            + ', '.join(problems))


def _snapshot(out: Path, spec_path: Path, protocol_path: Path,
              deployments: dict, spec: dict, protocol: dict, split: str) -> dict:
    """Freeze or verify the exact queue input bytes and identity."""
    snap = out / 'snapshot'
    identity_path = out / 'run_identity.json'
    new_identity = ri.queue_identity(protocol, split, deployments, spec)
    if identity_path.is_file():
        old = _read_json(identity_path)
        if old.get('identity_sha256') != new_identity['identity_sha256']:
            raise QueueRefusal(
                'queue identity changed; refusing to resume. '
                f"expected={old.get('identity_sha256')} actual={new_identity['identity_sha256']}")
        snap_protocol = snap / 'protocol.json'
        if not snap_protocol.is_file():
            raise QueueRefusal('snapshot protocol.json is missing for an existing queue')
        frozen_protocol = _read_json(snap_protocol)
        if frozen_protocol.get('protocol_sha256') != old.get('protocol_sha256'):
            raise QueueRefusal('snapshot protocol bytes do not match queue identity')
        if (out / 'episodes.jsonl').is_file() and (out / 'episodes.jsonl').stat().st_size:
            # The identity is verified; the frozen protocol is returned to the caller.
            return {'identity': old, 'protocol': frozen_protocol, 'snap': snap}
        return {'identity': old, 'protocol': frozen_protocol, 'snap': snap}
    if (out / 'episodes.jsonl').is_file() and (out / 'episodes.jsonl').stat().st_size:
        raise QueueRefusal('episodes.jsonl exists without run_identity.json; refusing orphan resume')
    snap.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(spec_path, snap / 'spec.json')
    shutil.copyfile(protocol_path, snap / 'protocol.json')
    _write_json(snap / 'deployments.json',
                {body: ri.deployment_content(dep) for body, dep in sorted(deployments.items())})
    _write_json(identity_path, new_identity)
    return {'identity': new_identity, 'protocol': protocol, 'snap': snap}


def _row_identity_matches(row: dict, identity: dict, split: str, dep_sha: str) -> list[str]:
    problems = []
    if row.get('protocol_sha256') != identity.get('protocol_sha256'):
        problems.append('protocol_sha256')
    if row.get('split') != split:
        problems.append('split')
    if row.get('code_sha256') != identity.get('code_sha256'):
        problems.append('code_sha256')
    if row.get('deployment_sha256') != dep_sha:
        problems.append('deployment_sha256')
    return problems


def _trace_matches(row: dict, trace_path: Path, identity: dict, split: str,
                   dep_sha: str) -> list[str]:
    check = trace_v2.validate_trace_v2(trace_path)
    if not check['ok']:
        return ['trace_v2:' + ','.join(check['problems'])]
    problems = []
    with __import__('numpy').load(trace_path, allow_pickle=False) as z:
        expected = {
            'protocol_sha256': identity.get('protocol_sha256'),
            'deployment_sha256': dep_sha,
            'code_sha256': identity.get('code_sha256'),
            'split': split,
            'reset_seed': int(row['reset_seed']),
        }
        for key, want in expected.items():
            if key not in z.files:
                problems.append(f'trace_metadata:{key}')
                continue
            got = z[key].item() if hasattr(z[key], 'item') else z[key]
            if isinstance(want, int):
                try:
                    got = int(got)
                except (TypeError, ValueError):
                    problems.append(f'trace_metadata:{key}')
                    continue
            if got != want:
                problems.append(f'trace_metadata:{key}')
        initial = row.get('initial_state') or {}
        for trace_key, row_key in (('initial_qpos_sha256', 'qpos_sha256'),
                                   ('initial_qvel_sha256', 'qvel_sha256')):
            if trace_key not in z.files:
                problems.append(f'trace_metadata:{trace_key}')
            elif initial.get(row_key) and str(z[trace_key].item()) != str(initial[row_key]):
                problems.append(f'trace_initial:{trace_key}')
    return problems


def completed_keys(rows_path: Path, identity: dict, split: str,
                   planned_keys: set[str], deployments_by_id: dict[str, str]) -> dict:
    """Return the validated completed set and explicit audit counters."""
    valid, invalid, duplicates = set(), 0, 0
    reasons = Counter()
    seen = set()
    if not rows_path.is_file():
        return {'completed': valid, 'invalid_rows': 0, 'duplicate_rows': 0, 'reasons': {}}
    for line in rows_path.read_text(encoding='utf-8').splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            invalid += 1
            reasons['invalid_json'] += 1
            continue
        key = row.get('key')
        if key in seen:
            duplicates += 1
            reasons['duplicate_row'] += 1
            continue
        seen.add(key)
        if key not in planned_keys:
            invalid += 1
            reasons['not_in_plan'] += 1
            continue
        if row.get('execution_status') != 'completed' or row.get('run_status') != 'completed':
            invalid += 1
            reasons['not_completed'] += 1
            continue
        if row.get('contract_task_success') is None:
            invalid += 1
            reasons['unscoreable'] += 1
            continue
        dep_sha = deployments_by_id.get(row.get('deployment_id'))
        if dep_sha is None:
            invalid += 1
            reasons['unknown_deployment'] += 1
            continue
        problems = _row_identity_matches(row, identity, split, dep_sha)
        if problems:
            invalid += 1
            reasons['identity:' + ','.join(problems)] += 1
            continue
        uri = row.get('trace_v2_uri')
        trace_path = Path(uri) if uri else None
        if trace_path is None or not trace_path.is_file():
            invalid += 1
            reasons['trace_missing'] += 1
            continue
        problems = _trace_matches(row, trace_path, identity, split, dep_sha)
        if problems:
            invalid += 1
            reasons['trace:' + ','.join(problems)] += 1
            continue
        valid.add(key)
    return {'completed': valid, 'invalid_rows': invalid, 'duplicate_rows': duplicates,
            'reasons': dict(reasons)}


def _planned_keys(identity, spec, deployments):
    planned = set()
    urls = {}
    for body in spec['bodies']:
        dep = deployments[body]
        for task in spec['tasks']:
            for seed in spec['seeds']:
                key = key_for(identity, dep['deployment_id'], task, seed)
                planned.add(key)
                urls[key] = (body, task, int(seed))
    return planned, urls


def run_queue(spec_path: str | Path, out_path: str | Path, limit: int = 0,
              runner_module=None) -> dict:
    spec_path = Path(spec_path)
    spec = _read_json(spec_path)
    split = spec.get('split', 'validation')
    protocol_path = Path(spec['protocol']).expanduser()
    protocol = _read_json(protocol_path)
    out = Path(out_path)
    out.mkdir(parents=True, exist_ok=True)
    # Refuse a formal split before freezing any identity: a rejected first attempt
    # must not make a later, properly gated spec look like a changed queue.
    _enforce_freeze_gate(spec, split)
    deployments = _deployments(spec)
    frozen = _snapshot(out, spec_path, protocol_path, deployments, spec, protocol, split)
    identity, protocol, snap = frozen['identity'], frozen['protocol'], frozen['snap']
    planned, urls = _planned_keys(identity, spec, deployments)
    deployments_by_id = {dep['deployment_id']: ri.deployment_sha256(dep)
                         for dep in deployments.values()}
    rows_path = out / 'episodes.jsonl'
    audit = completed_keys(rows_path, identity, split, planned, deployments_by_id)
    completed = set(audit['completed'])
    if runner_module is None:
        from openmotion.bench import figure1_runner as runner_module
    new = errors = 0
    for key in sorted(planned, key=lambda k: (urls[k][0], urls[k][1], urls[k][2])):
        if key in completed:
            continue
        body, task, seed = urls[key]
        dep = deployments[body]
        if runner_module is None:
            raise QueueRefusal('runner module missing')
        row = {
            'schema': 'openmotion.figure1_validation_queue.v2',
            'key': key, 'split': split, 'protocol_id': protocol['protocol_id'],
            'protocol_sha256': protocol['protocol_sha256'],
            'code_sha256': identity['code_sha256'],
            'deployment_sha256': deployments_by_id[dep['deployment_id']],
            'deployment_id': dep['deployment_id'], 'body_id': body,
            'algorithm_id': dep.get('algorithm_id'), 'family': dep.get('family'),
            'task_id': task, 'reset_seed': int(seed),
            'started_local': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        }
        try:
            episode = runner_module.run_episode(protocol, dep, task, seed, split,
                                                out / 'episodes' / key)
            row.update(episode)
            status = 'completed'
            if episode.get('run_status') != 'completed':
                status = 'infrastructure_error'
                row['error'] = f"run_status={episode.get('run_status')!r}"
            elif row.get('contract_task_success') is None:
                status = 'infrastructure_error'
                row['error'] = 'episode has no scoreable contract_task_success'
            elif not episode.get('trace_v2_uri'):
                status = 'infrastructure_error'
                row['error'] = 'no trace_v2_uri'
            else:
                dep_sha = deployments_by_id[dep['deployment_id']]
                problems = _row_identity_matches(row, identity, split, dep_sha)
                problems += _trace_matches(row, Path(episode['trace_v2_uri']), identity, split, dep_sha)
                if problems:
                    status = 'infrastructure_error'
                    row['error'] = 'trace/identity verification failed: ' + ','.join(problems)
            row['execution_status'] = status
            if status == 'completed':
                completed.add(key)
            else:
                errors += 1
        except Exception as exc:
            row.update({'execution_status': 'infrastructure_error',
                        'error': f'{type(exc).__name__}: {exc}',
                        'traceback': traceback.format_exc()[-2000:]})
            errors += 1
        with rows_path.open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')
        new += 1
        print(key, row['execution_status'], flush=True)
        if limit and new >= limit:
            break
    audit = completed_keys(rows_path, identity, split, planned, deployments_by_id)
    completed = set(audit['completed'])
    summary = {
        'schema': 'openmotion.validation_queue.status.v2',
        'spec': str(spec_path), 'snapshot': str(snap), 'out': str(out),
        'split': split, 'run_identity_sha256': identity['identity_sha256'],
        'code_sha256': identity['code_sha256'],
        'planned_episodes': len(planned), 'new_episodes': new, 'errors': errors,
        'completed_total': len(completed),
        'pending_total': len(planned - completed),
        'invalid_rows': audit['invalid_rows'], 'duplicate_rows': audit['duplicate_rows'],
        'invalid_reasons': audit['reasons'],
        'updated_local': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
    }
    _write_json(out / 'queue_status.json', summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--spec', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--limit', type=int, default=0,
                    help='stop after N new attempts; 0 means no limit')
    ap.add_argument('--dry-run', action='store_true',
                    help='verify snapshot/identity and print the plan without running')
    args = ap.parse_args()
    if args.dry_run:
        spec_path = Path(args.spec)
        spec = _read_json(spec_path)
        protocol = _read_json(Path(spec['protocol']).expanduser())
        deployments = _deployments(spec)
        frozen = _snapshot(Path(args.out), spec_path, Path(spec['protocol']).expanduser(),
                           deployments, spec, protocol, spec.get('split', 'validation'))
        _enforce_freeze_gate(spec, spec.get('split', 'validation'))
        planned, _ = _planned_keys(frozen['identity'], spec, deployments)
        print(json.dumps({'identity': frozen['identity'], 'planned_episodes': len(planned)},
                         indent=2, sort_keys=True))
        return
    run_queue(args.spec, args.out, args.limit)


if __name__ == '__main__':
    try:
        main()
    except QueueRefusal as exc:
        print(f'QUEUE_REFUSED: {exc}', file=sys.stderr)
        raise SystemExit(2)
