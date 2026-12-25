"""Export OpenMotion external-benchmark records to openmotion.external_result.v1.

The exporter is deliberately data-only and optional; it imports no simulator. It
refuses to invent a checkpoint, protocol or source identity that the run did not
record.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

SCHEMA = 'openmotion.external_result.v1'


def _relative(path: Path, root: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def to_external_result(record: dict[str, Any], trace_path: str | None) -> dict[str, Any]:
    executed = record.get('status', 'executed') == 'executed'
    success = record.get('success')
    result: dict[str, Any] = dict(
        schema=SCHEMA,
        run_id=f"{record['benchmark']}.{record['task_id']}.{record['policy']}.s{record['seed']}",
        context=dict(
            benchmark=record['benchmark'],
            task=record['task_id'],
            controller_id=f"{record['policy']}_action",
            source_sha256=record.get('source_digest'),
            configuration_sha256=record.get('configuration_sha256'),
            model_sha256=record.get('model_digest'),
            protocol_sha256=record.get('protocol_sha256'),
            checkpoint_sha256=None,
            horizon_steps=int(record.get('horizon_steps') or record.get('requested_steps') or 0),
            step_dt_s=record.get('control_dt'),
        ),
        execution=dict(
            stage='api_smoke',
            status='executed' if executed else 'error',
            seed=int(record.get('seed', 0)),
            steps=int(record.get('steps_executed', 0)) if executed else 0,
            elapsed_s=float(record.get('sim_time_s') or 0.0) if executed else 0.0,
            stop_reason=record.get('stop_reason') if executed else 'error',
            error=None if executed else str(record.get('error') or 'worker error'),
        ),
        upstream=dict(
            terminated=record.get('terminated') if executed else None,
            truncated=record.get('truncated') if executed else None,
            episode_return=record.get('episode_return') if executed else None,
            success=success if executed else None,
            success_source=None,
        ),
        derived_metrics={},
        trace=None,
    )
    if executed and trace_path is not None:
        result['trace'] = dict(path=trace_path, sha256=record['trace_sha256'], format='npz')
    return result


def export_runs(runs: list[Path], output: Path, trace_root: Path) -> list[dict[str, Any]]:
    output.mkdir(parents=True, exist_ok=True)
    exported = []
    records = []
    for run in runs:
        record_path = Path(run) / 'record.json'
        if not record_path.is_file():
            continue
        record = json.loads(record_path.read_text(encoding='utf-8'))
        records.append((Path(run), record))
    bases = [f"{r['benchmark']}.{r['task_id']}.{r['policy']}.s{r['seed']}" for _, r in records]
    for (run, record), base in zip(records, bases):
        trace_path = None
        if (run / 'trace.npz').is_file():
            trace_path = _relative(run / 'trace.npz', trace_root)
        result = to_external_result(record, trace_path)
        if bases.count(base) > 1:
            result['run_id'] = base + '.' + run.name
        name = result['run_id'].replace('/', '_') + '.json'
        (output / name).write_text(json.dumps(result, indent=2, sort_keys=True) + '\n', encoding='utf-8')
        exported.append(dict(run=str(run), result=str(output / name), run_id=result['run_id']))
    return exported
