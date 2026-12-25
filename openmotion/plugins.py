"""Load explicitly declared external controller/task modules transactionally.

The loader executes the bytes it hashes. An imported plugin is ordinary Python
code with the privileges of this process; this explicit-loading boundary is not
a sandbox. Controller and task registries are snapshotted together so a failed
plugin cannot leave one half of its registration behind.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from openmotion.tasks import (
    TaskRecord,
    restore_tasks,
    snapshot_tasks,
    task_records_since,
)


@dataclass(frozen=True)
class PluginRecord:
    path: str
    module: str
    sha256: str
    registered_controllers: tuple[str, ...]
    registered_tasks: tuple[str, ...] = ()
    task_records: tuple[TaskRecord, ...] = field(default=(), repr=False, compare=False)
    source_bytes: bytes = field(default=b"", repr=False, compare=False)


_PLUGIN_CACHE: dict[str, PluginRecord] = {}


def _controller_state() -> dict[str, Any]:
    from openmotion import runtime
    return dict(runtime._CONTROLLERS)


def _restore_controller_state(state: dict[str, Any]) -> None:
    from openmotion import runtime
    runtime._CONTROLLERS.clear()
    runtime._CONTROLLERS.update(state)


def _controller_keys() -> set[str]:
    return set(_controller_state())


def _snapshot() -> dict[str, Any]:
    return {
        "controllers": _controller_state(),
        "tasks": snapshot_tasks(),
        "cache": dict(_PLUGIN_CACHE),
        "modules": set(sys.modules),
    }


def _restore(snapshot: dict[str, Any]) -> None:
    _restore_controller_state(snapshot["controllers"])
    restore_tasks(snapshot["tasks"])
    _PLUGIN_CACHE.clear()
    _PLUGIN_CACHE.update(snapshot["cache"])
    for name in set(sys.modules) - snapshot["modules"]:
        if name.startswith("openmotion_external_"):
            sys.modules.pop(name, None)


def _check_preserved(before: dict[str, Any]) -> None:
    """Reject a plugin that replaced or removed an existing registration."""
    current_controllers = _controller_state()
    for key, entry in before["controllers"].items():
        if key not in current_controllers or current_controllers[key] is not entry:
            raise RuntimeError(
                f"plugin replaced or removed existing controller {key!r}; "
                "existing ids cannot be overwritten")
    current_tasks = {
        task_id: (spec, record)
        for task_id, spec, record in snapshot_tasks()._entries
    }
    for task_id, spec, record in before["tasks"]._entries:
        pair = current_tasks.get(task_id)
        if pair is None or pair[0] is not spec or pair[1] is not record:
            raise RuntimeError(
                f"plugin replaced or removed existing task {task_id!r}; "
                "existing ids cannot be overwritten")


def _resolve(path: str | Path, root: str | Path | None = None) -> Path:
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        base = Path(root).expanduser().resolve() if root is not None else Path.cwd().resolve()
        candidate = base / candidate
    candidate = candidate.resolve()
    if not candidate.is_file():
        raise FileNotFoundError(f"plugin file does not exist: {candidate}")
    if candidate.suffix != ".py":
        raise ValueError(f"plugin must be a Python file: {candidate}")
    return candidate


def _module_name(resolved: Path, source: bytes) -> str:
    identity = hashlib.sha256()
    identity.update(str(resolved).encode("utf-8"))
    identity.update(b"\0")
    identity.update(source)
    return f"openmotion_external_{identity.hexdigest()}"


def _load_resolved(resolved: Path) -> PluginRecord:
    key = str(resolved)
    source = resolved.read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    cached = _PLUGIN_CACHE.get(key)
    if cached is not None:
        if cached.sha256 != digest:
            raise RuntimeError(
                f"plugin source changed after it was loaded: {resolved}; "
                "start a fresh process before loading the new version")
        return cached

    module_name = _module_name(resolved, source)
    before = _snapshot()
    module = types.ModuleType(module_name)
    module.__file__ = str(resolved)
    module.__package__ = ""
    module.__cached__ = None
    module.__spec__ = importlib.util.spec_from_file_location(module_name, resolved)
    module.__loader__ = module.__spec__.loader if module.__spec__ is not None else None
    sys.modules[module_name] = module
    try:
        # Compile the bytes that were hashed. Do not delegate to a path loader, which may
        # select a timestamp-based .pyc that no longer matches the source file.
        code = compile(source, str(resolved), "exec", dont_inherit=True)
        exec(code, module.__dict__)
        _check_preserved(before)
    except BaseException:
        sys.modules.pop(module_name, None)
        _restore(before)
        raise

    controllers = tuple(sorted(_controller_keys() - set(before["controllers"])))
    task_records = task_records_since(before["tasks"])
    tasks = tuple(record.task_id for record in task_records)
    record = PluginRecord(key, module_name, digest, controllers, tasks,
                          task_records, source)
    _PLUGIN_CACHE[key] = record
    return record


def load_plugin(path: str | Path, *, root: str | Path | None = None) -> PluginRecord:
    """Import one explicit plugin file and report what it registered.

    Repeated same-process loads return the original provenance for unchanged bytes.
    A changed source is rejected because already-registered factories cannot be replaced
    safely in place; use a fresh process for hot changes.
    """
    return _load_resolved(_resolve(path, root))


def canonical_task_identity(record: TaskRecord) -> dict[str, Any]:
    """Task identity independent of the path-derived module and load order."""
    if not isinstance(record, TaskRecord):
        raise TypeError("canonical_task_identity expects a TaskRecord")
    return {
        "task_id": record.task_id,
        "protocol": record.protocol,
        "contract_version": record.contract_version,
        "description": record.description,
        "command_fields": [field.as_dict() for field in record.command_fields],
        "required_capabilities": list(record.required_capabilities),
        "declared_parameters": list(record.declared_parameters),
        "factory_name": record.factory_name,
    }


def canonical_task_sha256(record: TaskRecord) -> str:
    payload = json.dumps(canonical_task_identity(record), sort_keys=True,
                         separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def task_registration_payload(record: TaskRecord) -> dict[str, Any]:
    """Canonical identity plus diagnostics that are not part of that identity."""
    return {
        "identity": canonical_task_identity(record),
        "canonical_sha256": canonical_task_sha256(record),
        "factory_module": record.factory_module,
        "registration_index": record.registration_index,
    }


def _serialise(record: PluginRecord, record_schema: int) -> dict[str, Any]:
    legacy = {
        "path": record.path,
        "module": record.module,
        "sha256": record.sha256,
        "registered_controllers": list(record.registered_controllers),
    }
    if record_schema == 1:
        return legacy
    payload = dict(legacy)
    payload["registered_tasks"] = list(record.registered_tasks)
    payload["task_registrations"] = [
        task_registration_payload(task_record) for task_record in record.task_records]
    return payload


def load_plugins(paths: list[str | Path] | tuple[str | Path, ...], *,
                 root: str | Path | None = None,
                 record_schema: int = 1) -> list[dict[str, Any]]:
    """Load a declared plugin list and return serialisable provenance records.

    Every declaration is resolved and duplicate declarations are rejected before any
    module executes. The whole list is atomic: if any import fails, every registry,
    cache entry, and module installed by earlier files in the list is restored.

    ``record_schema=1`` (default) keeps the legacy four-key v1 record shape.
    ``record_schema=2`` opts into contributed-run provenance with registered task
    identities and diagnostics.
    """
    if record_schema not in (1, 2):
        raise ValueError("record_schema must be 1 or 2")
    if isinstance(paths, (str, bytes)):
        raise TypeError("plugin paths must be a list or tuple, not a single string")
    resolved: list[Path] = []
    declared: set[str] = set()
    for path in paths:
        if not isinstance(path, (str, Path)) or not str(path).strip():
            raise ValueError("plugin paths must be non-empty paths")
        candidate = _resolve(path, root)
        key = str(candidate)
        if key in declared:
            raise ValueError(f"duplicate plugin declaration: {key}")
        declared.add(key)
        resolved.append(candidate)
    before = _snapshot()
    records: list[PluginRecord] = []
    try:
        for candidate in resolved:
            records.append(_load_resolved(candidate))
    except BaseException:
        _restore(before)
        raise
    return [_serialise(record, record_schema) for record in records]


def plugin_source_bytes(path: str | Path, *,
                        root: str | Path | None = None) -> bytes:
    """Return the exact bytes hashed and executed for an already-loaded plugin."""
    resolved = _resolve(path, root)
    record = _PLUGIN_CACHE.get(str(resolved))
    if record is None:
        raise KeyError(f"plugin has not been loaded in this process: {resolved}")
    return record.source_bytes
