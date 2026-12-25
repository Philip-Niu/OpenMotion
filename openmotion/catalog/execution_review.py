"""Portable, scoped execution summaries with optional local evidence checks.

Loading this view does not import a simulator, discover private directories, or
infer local runtime availability. Evidence integrity means matching recorded
bytes; native validation remains the result of the named replay procedure.
"""
from __future__ import annotations

import hashlib
import json
from importlib.resources import files
from pathlib import Path, PurePosixPath


def _relative_path(value):
    if not isinstance(value, str) or not value or '\\' in value or ':' in value:
        raise ValueError('Evidence paths must be portable relative paths')
    p = PurePosixPath(value)
    if p.is_absolute() or '..' in p.parts or '.' in p.parts:
        raise ValueError('Evidence paths must remain within the explicit root')
    return p


def _digest(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def execution_review(*, evidence_root=None, manifest=None):
    source = (Path(manifest) if manifest is not None else
              files('openmotion.catalog').joinpath('execution_records_v1.json'))
    data = json.loads(source.read_text(encoding='utf-8'))
    if data.get('schema') != 'openmotion.execution_records.v1':
        raise ValueError('Unexpected execution-record schema')
    if manifest is None:
        descriptor_resource = files('openmotion.catalog').joinpath('verified_experiments_20261202.json')
        descriptor_bytes = descriptor_resource.read_bytes()
        descriptor = json.loads(descriptor_bytes)
        if descriptor.get('schema') != 'openmotion.execution_descriptor.v1':
            raise ValueError('Unexpected execution descriptor schema')
        existing = {row['id']: row for row in data['methods']}
        for row in descriptor['methods']:
            for cohort in row['cohorts']:
                cohort['evidence'] = [{'scope': 'package', 'path': 'verified_experiments_20261202.json',
                                       'sha256': hashlib.sha256(descriptor_bytes).hexdigest()}] + [dict(anchor) for anchor in descriptor['source_anchors']]
            if row['id'] in existing:
                entries = existing[row['id']].setdefault('entry_points', [])
                entries.extend(entry for entry in row.get('entry_points', []) if entry not in entries)
                existing[row['id']]['cohorts'].extend(row['cohorts'])
            else:
                data['methods'].append(row)
        data['descriptors'] = [{'id': descriptor['id'], 'sha256': hashlib.sha256(descriptor_bytes).hexdigest(),
                                'record_count': descriptor['record_count'], 'source_anchors': descriptor['source_anchors']}]
        data['datasets'] = descriptor['datasets']
    rows = data.get('methods')
    if not isinstance(rows, list) or not rows:
        raise ValueError('Execution records need a nonempty method list')
    ids = [row.get('id') for row in rows]
    if any(not isinstance(key, str) or not key for key in ids) or len(set(ids)) != len(ids):
        raise ValueError('Missing or duplicate execution method id')
    root = Path(evidence_root).expanduser().resolve() if evidence_root is not None else None
    for row in rows:
        row['local_runtime_availability'] = 'not_probed'
        row['evidence_stage'] = 'recorded_execution'
        cohorts = row.get('cohorts')
        if not isinstance(cohorts, list) or not cohorts:
            raise ValueError('Execution method has no scoped cohort')
        cohort_ids = [cohort.get('id') for cohort in cohorts]
        if any(not x for x in cohort_ids) or len(set(cohort_ids)) != len(cohort_ids):
            raise ValueError('Missing or duplicate cohort id')
        for cohort in cohorts:
            evidence = cohort.get('evidence')
            if not isinstance(evidence, list) or not evidence:
                raise ValueError('Execution cohort has no evidence anchors')
            for anchor in evidence:
                relative = _relative_path(anchor.get('path'))
                expected = anchor.get('sha256', '')
                if not isinstance(expected, str) or len(expected) != 64 or any(c not in '0123456789abcdef' for c in expected):
                    raise ValueError('Invalid evidence SHA-256')
                anchor['integrity'] = 'not_checked'
                if anchor.get('scope') == 'package':
                    package_resource = files('openmotion.catalog').joinpath(str(relative))
                    actual = hashlib.sha256(package_resource.read_bytes()).hexdigest()
                    anchor['actual_sha256'] = actual
                    anchor['integrity'] = 'matched' if actual == expected else 'mismatch'
                    continue
                if root is None:
                    continue
                candidate = root.joinpath(*relative.parts).resolve()
                if not candidate.is_relative_to(root):
                    raise ValueError('Evidence resolves outside the explicit root')
                if not candidate.is_file():
                    anchor['integrity'] = 'missing'
                    continue
                actual = _digest(candidate)
                anchor['integrity'] = 'matched' if actual == expected else 'mismatch'
                anchor['actual_sha256'] = actual
            statuses = {anchor['integrity'] for anchor in evidence}
            cohort['evidence_integrity'] = (
                'not_checked' if root is None and 'not_checked' in statuses else
                'matched' if statuses == {'matched'} else 'incomplete_or_changed')
    return data


def execution_records(*, method=None, body=None, task=None, cohort=None, evidence_root=None):
    """Query individual accepted records; absence is not a failed experiment."""
    view = execution_review(evidence_root=evidence_root)
    records = []
    for row in view['methods']:
        if method is not None and row['id'] != method:
            continue
        for group in row['cohorts']:
            if body is not None and group.get('body') != body:
                continue
            if cohort is not None and group['id'] != cohort:
                continue
            for outcome in group.get('outcomes', []):
                if task is not None and outcome.get('task') != task:
                    continue
                records.append({'method': row['id'], 'body': group.get('body'), 'cohort': group['id'],
                                'development_only': group.get('development_only', True),
                                'environment': {k: group.get(k) for k in ('engine', 'qualification_core_version', 'qualification_wheel_sha256', 'profile')},
                                'cohort_identity': {k: v for k, v in group.items() if k not in ('outcomes', 'evidence')},
                                **outcome})
    return records


def resolve_resource(resource, dataset_roots, *, verify=True):
    """Resolve an explicitly supplied external dataset root, never private discovery."""
    relative = _relative_path(resource.get('path'))
    expected = resource.get('sha256', '')
    if len(expected) != 64 or any(c not in '0123456789abcdef' for c in expected):
        raise ValueError('Invalid resource SHA-256')
    dataset = resource.get('dataset')
    if dataset not in dataset_roots:
        return {'status': 'root_not_supplied', 'dataset': dataset, 'relative_path': str(relative)}
    root = Path(dataset_roots[dataset]).expanduser().resolve()
    candidate = root.joinpath(*relative.parts).resolve()
    if not candidate.is_relative_to(root):
        raise ValueError('Resource resolves outside its explicit dataset root')
    result = {'dataset': dataset, 'path': str(candidate), 'status': 'missing'}
    if candidate.is_file():
        result['status'] = 'not_checked'
        if verify:
            actual = _digest(candidate)
            result.update(actual_sha256=actual, status='matched' if actual == expected else 'mismatch')
    return result


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description='Query recorded executions without loading controllers or simulators.')
    for name in ('method', 'body', 'task', 'cohort'):
        parser.add_argument('--' + name)
    parser.add_argument('--json', action='store_true')
    args = parser.parse_args(argv)
    rows = execution_records(method=args.method, body=args.body, task=args.task, cohort=args.cohort)
    if args.json:
        print(json.dumps({'records': rows, 'count': len(rows)}, ensure_ascii=False, indent=2))
    else:
        for row in rows:
            print(row['method'], row['body'], row['task'], row.get('success'), row['cohort'])
        print('records:', len(rows))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
