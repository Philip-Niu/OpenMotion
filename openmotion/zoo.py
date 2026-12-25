"""The OpenMotion capability zoo: what the framework can currently run.

Two questions decide whether a body or method is usable, and they are separate:

* **coverage** - is there a source-backed record for it (catalog), and
* **execution** - is there an adapter, a model file, a task and recorded evidence.

The zoo answers both without conflating them, so a catalog entry is never
presented as a working controller. Output is JSON for tooling and Markdown for
the offline catalog site and the technical report.

Sections mirror the framework's layers: bodies, controllers, training terrain
tasks, released policies and recorded cohorts.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from openmotion.discovery import (
    project_root,
    list_bodies,
    list_cohorts,
    list_controllers,
    list_policies,
    list_tasks,
    list_training_tasks,
)

__all__ = ['build_zoo', 'render_markdown', 'ZOO_SCHEMA']

ZOO_SCHEMA = 1


def _counts(entries, key='status'):
    counts: dict[str, int] = {}
    for entry in entries:
        value = str(entry.get(key, 'unknown'))
        counts[value] = counts.get(value, 0) + 1
    return dict(sorted(counts.items()))


def build_zoo(root: str | Path | None = None, *, check_files: bool = False) -> dict:
    """Collect every layer's inventory into one serializable report."""
    root = project_root(root)
    bodies = list_bodies(root, check_files=check_files)
    controllers = list_controllers(root)
    tasks = list_tasks(root)
    training = list_training_tasks(root)
    policies = list_policies(root)
    cohorts = list_cohorts(root)
    notes = [f'bodies: {note}' for note in bodies.notes]
    notes += [f'training: {note}' for note in training.notes]
    notes += [f'cohorts: {note}' for note in cohorts.notes]
    executed = sum(entry['completed'] for entry in cohorts)
    success = sum(entry['success'] for entry in cohorts)
    with_runs = [entry for entry in cohorts if entry['completed']]
    # ``requested`` is only known when a cohort's manifest declares it, so the
    # declared total and the observed record count are reported side by side
    # instead of being summed into one misleading number.
    declared = [entry['requested'] for entry in with_runs if entry['requested'] is not None]
    return {
        'schema': ZOO_SCHEMA,
        'generated_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'root': str(root),
        'summary': {
            'bodies_catalogued': len(bodies),
            'controllers_executable': len(controllers),
            'tasks_defined': len(tasks),
            'bodies_trainable': sum(1 for entry in training if entry['status'] == 'trainable'),
            'bodies_blocked': sum(1 for entry in training if entry['status'] == 'blocked'),
            'policies_on_disk': len(policies),
            'cohorts_recorded': len(cohorts),
            'cohorts_with_completed_runs': len(with_runs),
            'cohorts_declaring_requested': len(declared),
            'trials_declared': sum(declared) if declared else None,
            'trials_completed': executed,
            'trials_successful': success,
        },
        'bodies': list(bodies),
        'controllers': list(controllers),
        'tasks': list(tasks),
        'training': list(training),
        'policies': list(policies),
        'cohorts': list(cohorts),
        'status_counts': {'bodies': _counts(bodies), 'tasks': _counts(tasks),
                          'training': _counts(training)},
        'notes': notes,
    }


def render_markdown(zoo: dict) -> str:
    """Human-readable zoo for the docs tree and the offline site."""
    summary = zoo['summary']
    lines = [
        '# OpenMotion capability zoo',
        '',
        f'Generated {zoo["generated_at"]} from `{zoo["root"]}`.',
        '',
        'Coverage and execution are reported separately: a catalogued body or method is not',
        'presented as a working controller until an adapter, a model file, a task and a',
        'recorded trial exist.',
        '',
        '| Layer | Count |',
        '| --- | --- |',
        f'| Bodies catalogued | {summary["bodies_catalogued"]} |',
        f'| Controllers executable | {summary["controllers_executable"]} |',
        f'| Tasks defined | {summary["tasks_defined"]} |',
        f'| Bodies trainable for terrain policies | {summary["bodies_trainable"]} |',
        f'| Bodies blocked with a recorded reason | {summary["bodies_blocked"]} |',
        f'| Policy exports on disk | {summary["policies_on_disk"]} |',
        f'| Cohorts recorded (with completed runs) | {summary["cohorts_recorded"]} '
        f'({summary["cohorts_with_completed_runs"]}) |',
        f'| Trials declared / completed / successful | '
        f'{summary["trials_declared"] if summary["trials_declared"] is not None else "n/a"} / '
        f'{summary["trials_completed"]} / {summary["trials_successful"]} |',
        '',
        'Trial totals count recorded trials; the declared column only covers cohorts whose',
        'manifest states a requested count, so the two are not the same denominator.',
        '',
        '## Executable controllers',
        '',
        '| Key | Description | Implementation |',
        '| --- | --- | --- |',
    ]
    for entry in zoo['controllers']:
        lines.append(f'| `{entry["id"]}` | {entry["name"]} | {entry.get("implementation", "")} |')
    lines += ['', '## Tasks', '', '| Task | Status | Difficulty | Description |', '| --- | --- | --- | --- |']
    for entry in zoo['tasks']:
        lines.append(f'| `{entry["id"]}` | {entry["status"]} | {entry.get("difficulty", "")} | '
                     f'{entry["name"]} |')
    lines += ['', '## Terrain-policy training', '',
              '| Body | Status | Gain source | Trunk | Blocker |', '| --- | --- | --- | --- | --- |']
    for entry in zoo['training']:
        lines.append(f'| `{entry["id"]}` | {entry["status"]} | {entry.get("gain_source", "")} | '
                     f'{entry.get("trunk_body", "")} | {entry.get("blocker", "")} |')
    lines += ['', '## Recorded cohorts', '',
              '| Cohort | Arena | Requested | Completed | Successful |', '| --- | --- | --- | --- | --- |']
    for entry in zoo['cohorts']:
        lines.append(f'| `{entry["id"]}` | {entry.get("arena_profile", "")} | '
                     f'{entry.get("requested", "")} | {entry["completed"]} | {entry["success"]} |')
    lines += ['', '## Policy exports', '', '| Path | Format | Size (bytes) |', '| --- | --- | --- |']
    for entry in zoo['policies'][:80]:
        lines.append(f'| `{entry["id"]}` | {entry["format"]} | {entry["size_bytes"]} |')
    if len(zoo['policies']) > 80:
        lines.append(f'| _and {len(zoo["policies"]) - 80} more_ | | |')
    if zoo['notes']:
        lines += ['', '## Read warnings', '']
        lines += [f'- {note}' for note in zoo['notes']]
    return '\n'.join(lines) + '\n'


def write_zoo(zoo: dict, json_path: Path | None = None, markdown_path: Path | None = None) -> dict:
    written = {}
    if json_path is not None:
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(zoo, indent=2), encoding='utf8')
        written['json'] = str(json_path)
    if markdown_path is not None:
        markdown_path.parent.mkdir(parents=True, exist_ok=True)
        markdown_path.write_text(render_markdown(zoo), encoding='utf8')
        written['markdown'] = str(markdown_path)
    return written
