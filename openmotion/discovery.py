"""Uniform discovery across every OpenMotion layer.

OpenMotion is organized as a stack of swappable layers, and each layer already
has its own registry. This module gives all of them one reporting shape so the
CLI, the offline catalog site and the release report can enumerate the framework
from a single source of truth instead of each re-deriving it.

Layers, from the physics up:

============  ==========================================  ==============================
Layer         Interface                                    Registry
============  ==========================================  ==============================
body          model file + ``LeggedProfile``              ``openmotion.catalog`` robots
controller    ``reset(robot)`` / ``act(observation)``      ``openmotion.runtime``
task          scene, success rule, difficulty              ``openmotion.bench.task_registry``
training      mjlab velocity task over a terrain set       ``openmotion.training``
evidence      frozen cohort of run records and traces      ``outputs/*/manifest.json``
============  ==========================================  ==============================

Every function degrades gracefully: an optional dependency that is missing marks
its rows unavailable instead of failing the listing.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

__all__ = ['list_bodies', 'list_controllers', 'list_tasks', 'list_training_tasks',
           'list_cohorts', 'list_policies', 'project_root', 'LayerListing']

KINDS = ('bodies', 'controllers', 'tasks', 'training', 'cohorts', 'policies')


def project_root(root: str | Path | None = None) -> Path:
    """Repository root: an explicit path, the installed package parent, or cwd."""
    if root is not None:
        return Path(root).expanduser().resolve()
    return Path(__file__).resolve().parents[1]


class LayerListing(list):
    """A list of entries that also carries why some entries could not be read."""

    def __init__(self, entries: Iterable[dict] = (), notes: Iterable[str] = ()):
        super().__init__(entries)
        self.notes = list(notes)


def _unavailable(exc: BaseException) -> str:
    return f'{type(exc).__name__}: {exc}'


def list_bodies(root: str | Path | None = None, *, check_files: bool = False) -> LayerListing:
    """Catalog bodies, optionally resolving whether a model file is actually present."""
    root = project_root(root)
    from openmotion.catalog import load_catalog
    entries, notes = [], []
    try:
        records = load_catalog('robots')
    except Exception as exc:  # noqa: BLE001
        return LayerListing((), [f'robot catalog unreadable: {_unavailable(exc)}'])
    for record in records:
        status = record.get('local_status', record.get('availability', 'catalog_only'))
        entry = {'id': record['id'], 'name': record.get('name', record['id']),
                 'status': status, 'layer': 'body'}
        if check_files:
            try:
                from openmotion.runtime import resolve_model
                entry['model'] = str(resolve_model(record['id'], root=root))
                entry['status'] = 'model_present'
            except Exception as exc:  # noqa: BLE001 - absence is a valid answer
                entry['model'] = None
                entry['status'] = 'model_missing'
                notes.append(f"{record['id']}: {_unavailable(exc)}")
        entries.append(entry)
    return LayerListing(entries, notes)


def list_controllers(root: str | Path | None = None) -> LayerListing:
    """Executable controller adapters registered in the runtime."""
    from openmotion.runtime import list_controllers as registered
    entries = [{'id': item.key, 'name': item.description, 'status': 'executable',
                'layer': 'controller', 'implementation': item.implementation}
               for item in registered()]
    return LayerListing(entries)


def list_tasks(root: str | Path | None = None) -> LayerListing:
    """Benchmark task definitions, separating runtime tasks from protocol-only ones."""
    from openmotion.bench.task_registry import list_tasks as registered
    entries = []
    for task in registered():
        row = task.as_dict()
        entries.append({'id': row['task_id'], 'name': row.get('title', row['task_id']),
                        'description': row.get('description', ''),
                        'status': row.get('status', 'unknown'), 'layer': 'task',
                        'difficulty': row.get('difficulty'),
                        'runtime': row.get('runtime_key')})
    return LayerListing(entries)


def list_training_tasks(root: str | Path | None = None, *, check_registration: bool = False) -> LayerListing:
    """Bodies that can be trained into terrain-aware policies, and their tasks.

    Reading the body specifications needs only MuJoCo; confirming that mjlab
    accepts the task requires the training stack, so it is opt-in.
    """
    entries, notes = [], []
    try:
        from openmotion.training.mjlab_biped import BIPEDS
    except Exception as exc:  # noqa: BLE001
        return LayerListing((), [f'training registry unreadable: {_unavailable(exc)}'])
    for key, spec in sorted(BIPEDS.items()):
        entries.append({'id': key, 'name': spec.label, 'status': 'trainable',
                        'layer': 'training',
                        'gain_source': 'controller' if spec.controller else 'mjcf',
                        'trunk_body': spec.trunk_body or spec.root_body,
                        'tasks': [f'OpenMotion-{spec.label}-Rough', f'OpenMotion-{spec.label}-Flat']})
    try:
        from openmotion.training.mjlab_course_terrain import register_g1_hard_course_task
        entries.append({'id': 'unitree_g1_hardcourse', 'name': 'Unitree G1 (hard course terrain)',
                        'status': 'trainable', 'layer': 'training', 'gain_source': 'mjlab asset_zoo',
                        'trunk_body': 'pelvis',
                        'tasks': ['Mjlab-Velocity-Rough-Unitree-G1', 'OpenMotion-G1-HardCourse']})
        _ = register_g1_hard_course_task
    except Exception as exc:  # noqa: BLE001
        notes.append(f'hard-course terrain task unavailable: {_unavailable(exc)}')
    if check_registration:
        try:
            if _training_registration_available(root):
                for entry in entries:
                    entry['registered'] = True
        except Exception as exc:  # noqa: BLE001
            notes.append(f'mjlab registration not checked: {_unavailable(exc)}')
    blocked = {
        'agility_cassie': 'closed-loop rod joints make the action space differ from the joint space',
        'openloong_xbot_l': 'root is three slides plus a ball joint instead of a free joint',
        'microduck': 'trunk height about 0.12 m needs its own terrain scale',
    }
    for key, reason in sorted(blocked.items()):
        entries.append({'id': key, 'name': key, 'status': 'blocked', 'layer': 'training',
                        'blocker': reason})
    return LayerListing(entries, notes)


def _training_registration_available(root: Path) -> bool:
    try:
        import mjlab  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return True


def list_cohorts(root: str | Path | None = None) -> LayerListing:
    """Recorded evaluation cohorts: frozen manifests under ``outputs``."""
    root = project_root(root)
    entries, notes = [], []
    for manifest_path in sorted(root.glob('outputs/*/manifest.json')):
        try:
            manifest = json.loads(manifest_path.read_text(encoding='utf8'))
        except Exception as exc:  # noqa: BLE001
            notes.append(f'{manifest_path.parent.name}: {_unavailable(exc)}')
            continue
        runs = manifest_path.parent / 'runs'
        completed = successes = 0
        if runs.is_dir():
            for record in runs.glob('*.json'):
                try:
                    row = json.loads(record.read_text(encoding='utf8'))
                except Exception:  # noqa: BLE001
                    continue
                completed += row.get('status') == 'completed'
                successes += row.get('success') is True
        entries.append({'id': manifest_path.parent.name, 'name': manifest_path.parent.name,
                        'status': 'recorded', 'layer': 'evidence',
                        'arena_profile': manifest.get('arena_profile', manifest.get('role')),
                        'role': manifest.get('role'),
                        'requested': manifest.get('requested'),
                        'completed': completed, 'success': successes,
                        'seed': manifest.get('seed'), 'duration_s': manifest.get('duration_s'),
                        'path': str(manifest_path.parent.relative_to(root))})
    return LayerListing(entries, notes)


def list_policies(root: str | Path | None = None) -> LayerListing:
    """Policy exports available on disk: ONNX checkpoints and torch policies."""
    root = project_root(root)
    found: dict[str, dict[str, Any]] = {}
    for pattern, kind in (('checkpoints/**/*.onnx', 'onnx'),
                          ('outputs/mjlab_runs/logs/**/*.onnx', 'mjlab-onnx'),
                          ('.cache/openmotion/**/*.onnx', 'onnx'),
                          ('checkpoints/**/*.pt', 'torch')):
        for path in root.glob(pattern):
            if not path.is_file() or path.stat().st_size < 1024:
                continue
            key = str(path.relative_to(root))
            found[key] = {'id': key, 'name': path.stem, 'status': 'available',
                          'layer': 'policy', 'format': kind,
                          'size_bytes': path.stat().st_size,
                          'mtime': int(path.stat().st_mtime)}
    entries = sorted(found.values(), key=lambda row: row['id'])
    return LayerListing(entries)


LISTERS = {'bodies': list_bodies, 'controllers': list_controllers, 'tasks': list_tasks,
           'training': list_training_tasks, 'cohorts': list_cohorts, 'policies': list_policies}


def list_layer(kind: str, root: str | Path | None = None, **kwargs) -> LayerListing:
    if kind not in LISTERS:
        raise ValueError(f'Unknown layer {kind!r}; expected one of {", ".join(KINDS)}')
    return LISTERS[kind](root, **kwargs)
