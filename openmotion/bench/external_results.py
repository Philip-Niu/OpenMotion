"""Data-only validation for external benchmark attempts.

Preserves upstream outcomes instead of coercing them to native terrain success.
Trace checks establish file integrity, not simulator parity or policy quality.
No optional simulator, model or training dependency is imported.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
from statistics import mean

SCHEMA = 'openmotion.external_result.v1'
STAGES = {'api_smoke', 'action_replay', 'trained_policy_rollout'}
STATUSES = {'executed', 'error', 'unsupported', 'unrun'}
CONTEXT_TEXT = ('benchmark', 'task', 'controller_id')
CONTEXT_HASHES = ('source_sha256', 'configuration_sha256', 'model_sha256', 'protocol_sha256')
SHA = re.compile(r'^[0-9a-f]{64}$')


def _finite(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _string_keys(value):
    if isinstance(value, dict):
        return all(isinstance(k, str) and _string_keys(v) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return all(_string_keys(v) for v in value)
    return True


def _sha(value):
    return isinstance(value, str) and SHA.fullmatch(value) is not None


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def validate_external_result(record, trace_root):
    """Return all detected structural/semantic issues without executing code.

    The complete configuration digest binds observation/action/reward definitions,
    data references, control rate, reset policy and privileged information. Native
    equivalence remains a separate adapter qualification, never implied here.
    """
    issues = []
    if not isinstance(record, dict):
        return {'passed': False, 'issues': ['record must be an object'], 'trace_integrity': 'not_checked'}
    try:
        json.dumps(record, allow_nan=False)
        if not _string_keys(record):
            raise ValueError('non-string object key')
    except (TypeError, ValueError):
        return {'passed': False, 'issues': ['record must contain finite JSON values with string object keys'], 'trace_integrity': 'not_checked'}
    if record.get('schema') != SCHEMA:
        issues.append('unsupported schema')
    if not _text(record.get('run_id')):
        issues.append('run_id must be nonempty')
    context = record.get('context')
    attempt = record.get('execution')
    upstream = record.get('upstream')
    if not all(isinstance(x, dict) for x in (context, attempt, upstream)):
        return {'passed': False, 'issues': issues+['context, execution and upstream must be objects'], 'trace_integrity': 'not_checked'}
    for name, obj, required in (
        ('context', context, (*CONTEXT_TEXT, *CONTEXT_HASHES, 'checkpoint_sha256', 'horizon_steps', 'step_dt_s')),
        ('execution', attempt, ('stage', 'status', 'seed', 'steps', 'elapsed_s', 'stop_reason', 'error')),
        ('upstream', upstream, ('terminated', 'truncated', 'episode_return', 'success', 'success_source')),
    ):
        missing = sorted(set(required)-set(obj))
        if missing:
            issues.append(f'{name} missing required fields: {", ".join(missing)}')
    for key in CONTEXT_TEXT:
        if not _text(context.get(key)):
            issues.append(f'context.{key} must be nonempty')
    status, stage = attempt.get('status'), attempt.get('stage')
    if not isinstance(status, str) or status not in STATUSES:
        issues.append('execution.status is unsupported')
        status = None
    if not isinstance(stage, str) or stage not in STAGES:
        issues.append('execution.stage is unsupported')
        stage = None
    for key in CONTEXT_HASHES:
        value = context.get(key)
        if not _sha(value) and not (status != 'executed' and value is None):
            issues.append(f'context.{key} must be SHA256 (or null for an unexecuted/error attempt)')
    checkpoint = context.get('checkpoint_sha256')
    if checkpoint is not None and not _sha(checkpoint):
        issues.append('checkpoint_sha256 must be a digest or null')
    if stage == 'trained_policy_rollout' and status == 'executed' and not _sha(checkpoint):
        issues.append('trained policy execution requires checkpoint_sha256')
    seed, steps = attempt.get('seed'), attempt.get('steps')
    horizon, dt = context.get('horizon_steps'), context.get('step_dt_s')
    elapsed = attempt.get('elapsed_s')
    for key, value, minimum in [('seed', seed, 0), ('steps', steps, 0), ('horizon_steps', horizon, 1)]:
        if type(value) is not int or value < minimum:
            issues.append(f'{key} must be an integer >= {minimum}')
    if not _finite(dt) or dt <= 0:
        issues.append('step_dt_s must be finite and positive')
    if not _finite(elapsed) or elapsed < 0:
        issues.append('elapsed_s must be finite and nonnegative')
    if type(steps) is int and type(horizon) is int and steps > horizon:
        issues.append('steps exceed collector horizon_steps')
    if status == 'executed' and type(steps) is int and steps >= 0 and _finite(dt) and _finite(elapsed):
        try:
            expected = steps*dt
            if not _finite(expected) or not math.isclose(elapsed, expected, rel_tol=1e-7, abs_tol=1e-9):
                issues.append('elapsed_s disagrees with steps * step_dt_s')
        except OverflowError:
            issues.append('steps * step_dt_s exceeds finite numeric range')
    term, trunc = upstream.get('terminated'), upstream.get('truncated')
    value, source = upstream.get('success'), upstream.get('success_source')
    reward = upstream.get('episode_return')
    stop = attempt.get('stop_reason')
    error = attempt.get('error')
    if status == 'executed':
        if type(steps) is int and steps < 1:
            issues.append('an executed attempt requires at least one step')
        if type(term) is not bool or type(trunc) is not bool:
            issues.append('executed terminated and truncated must both be Boolean')
        if not _finite(reward):
            issues.append('executed episode_return must be finite')
        if error is not None:
            issues.append('executed attempt cannot carry an infrastructure error')
        if stop == 'environment':
            if term is not True and trunc is not True:
                issues.append('environment stop requires terminated or truncated')
        elif stop == 'budget':
            if steps != horizon or term is not False or trunc is not False:
                issues.append('budget stop requires full collector budget and no environment end flag')
        else:
            issues.append('executed stop_reason must be environment or budget')
    else:
        if stop != status:
            issues.append('nonexecuted stop_reason must match status')
        if not _text(error):
            issues.append('error/unsupported/unrun attempts require an explanatory error field')
        if status in {'unsupported', 'unrun'} and (steps != 0 or elapsed != 0):
            issues.append('unsupported/unrun attempts cannot contain executed steps')
        if any(x is not None for x in (term, trunc, value, reward)):
            issues.append('nonexecuted/error attempts cannot report completed upstream outcomes')
    if value is not None and type(value) is not bool:
        issues.append('upstream.success must be Boolean or null')
    if value is None:
        if source is not None:
            issues.append('unknown upstream.success requires success_source=null')
    elif not isinstance(source, dict) or source.get('kind') != 'environment_signal' or not _text(source.get('definition')) or not _text(source.get('code_location')):
        issues.append('official success requires an environment_signal definition and code_location; derived thresholds belong in derived_metrics')
    derived = record.get('derived_metrics', {})
    if not isinstance(derived, dict):
        issues.append('derived_metrics must be an object')
    else:
        for name, metric in derived.items():
            if (not _text(name) or not isinstance(metric, dict)
                    or not (_finite(metric.get('value')) or type(metric.get('value')) is bool)
                    or not _text(metric.get('unit')) or not _sha(metric.get('definition_sha256'))):
                issues.append(f'derived metric {name!r} requires a finite value, unit and definition_sha256')
    trace = record.get('trace')
    integrity = 'not_present'
    if status == 'executed' and trace is None:
        issues.append('executed attempt requires a trace binding')
    if trace is not None:
        integrity = 'invalid'
        if not isinstance(trace, dict) or not _text(trace.get('path')) or not _sha(trace.get('sha256')) or not _text(trace.get('format')):
            issues.append('trace requires path, sha256 and format')
        else:
            relative = trace['path']
            if PurePosixPath(relative).is_absolute() or ':' in relative or '\\' in relative or '..' in PurePosixPath(relative).parts:
                issues.append('trace.path must be portable and relative to trace_root')
            else:
                try:
                    root = Path(trace_root).resolve()
                    path = (root/relative).resolve()
                    path.relative_to(root)
                    with path.open('rb') as stream:
                        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
                    if digest != trace['sha256']:
                        issues.append('trace SHA256 mismatch')
                    else:
                        integrity = 'hash_verified'
                except (OSError, ValueError, TypeError, RuntimeError) as exc:
                    issues.append(f'trace cannot be verified: {type(exc).__name__}')
    return {'passed': not issues, 'issues': issues, 'trace_integrity': integrity}


def summarize_external_results(records, trace_root):
    """Summarize provided attempts, never infer missing scheduled trials.

    Different contexts and stages remain separate. Known failures, unknown success
    and infrastructure errors keep independent denominators. No cross-task score.
    """
    audits = [validate_external_result(row, trace_root) for row in records]
    ids = Counter(r.get('run_id') for r in records if isinstance(r, dict) and _text(r.get('run_id')))
    grouped = defaultdict(list)
    for i, (row, audit) in enumerate(zip(records, audits)):
        if isinstance(row, dict) and _text(row.get('run_id')) and ids.get(row['run_id'], 0) > 1:
            audit['passed'] = False
            audit['issues'].append('duplicate run_id')
        if not audit['passed']:
            continue
        # Extra context keys are included: a caller cannot silently add a new
        # dataset/body/reward/privilege dimension and still pool old results.
        key = json.dumps({'context': row['context'], 'stage': row['execution']['stage']}, sort_keys=True, allow_nan=False)
        grouped[key].append((i, row))
    groups = []
    for key, indexed_rows in sorted(grouped.items()):
        rows = [row for _, row in indexed_rows]
        definitions = {json.dumps(row['upstream']['success_source'], sort_keys=True)
                       for row in rows if row['upstream']['success_source'] is not None}
        if len(definitions) > 1:
            for index, _ in indexed_rows:
                audits[index]['passed'] = False
                audits[index]['issues'].append('conflicting official success definitions within one context')
            continue
        statuses = Counter(r['execution']['status'] for r in rows)
        executed = [r for r in rows if r['execution']['status'] == 'executed']
        success = sum(r['upstream']['success'] is True for r in executed)
        failure = sum(r['upstream']['success'] is False for r in executed)
        unknown = sum(r['upstream']['success'] is None for r in executed)
        returns = [r['upstream']['episode_return'] for r in executed]
        exposure = [r['execution']['elapsed_s'] for r in executed]
        seeds = {r['execution']['seed'] for r in executed}
        groups.append(dict(**json.loads(key), provided_attempts=len(rows),
            status_counts={s:statuses[s] for s in sorted(STATUSES)},
            known_success=success, known_failure=failure, unknown_success=unknown,
            success_denominator=success+failure,
            success_rate=success/(success+failure) if success+failure else None,
            episode_return_mean=mean(returns) if returns else None,
            episode_return_n=len(returns),
            distinct_executed_seeds=len(seeds), repeated_seed_attempts=len(executed)-len(seeds),
            elapsed_s={'min': min(exposure), 'max': max(exposure), 'mean': mean(exposure)} if exposure else None))
    return {'schema': 'openmotion.external_result_summary.v1', 'provided_records': len(records),
            'valid_records': sum(a['passed'] for a in audits),
            'invalid_records': sum(not a['passed'] for a in audits),
            'evidence_scope': 'record semantics and artifact hashes; adapter parity remains separate',
            'audits': audits, 'groups': groups}
