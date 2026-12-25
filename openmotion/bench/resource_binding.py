"""Bind declared deployment resources to the bytes actually loaded for an episode.

The evaluation contracts can only be as trustworthy as the identity of the loaded model,
policy/checkpoint and configuration. This module verifies each declared resource's bytes
before the simulator steps, and after the episode checks the loader's own resource record
against the declaration. A node byte difference refuses the episode; no success is scored.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

__all__ = ['ResourceRefusal', 'sha256_file', 'bind_deployment', 'verify_loaded_resources']


class ResourceRefusal(ValueError):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _canonical_digest(entries: list[dict[str, Any]]) -> str:
    payload = json.dumps(entries, sort_keys=True, separators=(',', ':'), ensure_ascii=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def _role_is(role: str, tokens: tuple[str, ...]) -> bool:
    value = str(role).lower()
    return any(token in value for token in tokens)


def _check_required_roles(deployment: Mapping[str, Any], actual: list[dict[str, Any]]) -> None:
    """Enforce mandatory model/policy roles for formal bindings.

    Explicit ``required_roles`` wins. Otherwise a model role is mandatory and a policy role
    is mandatory unless the deployment declares ``policy_not_applicable`` or a classical
    family. Configuration is required only when explicitly listed; adapters that expose no
    config must say so by omitting it from required_roles (the call record still includes
    every declared resource).
    """
    roles = [str(entry.get('role') or entry.get('key') or '') for entry in actual]
    explicit = deployment.get('required_roles')
    if explicit:
        missing = [role for role in explicit if role not in roles]
        if missing:
            raise ResourceRefusal('missing required roles: ' + ', '.join(missing))
        return
    model_tokens = ('model', 'xml')
    policy_tokens = ('policy', 'weight', 'checkpoint')
    if not any(_role_is(role, model_tokens) for role in roles):
        raise ResourceRefusal('formal deployment declares no model resource role')
    policy_applicable = not (deployment.get('policy_not_applicable') is True or
                             deployment.get('family') == 'template_feedback')
    if policy_applicable and not any(_role_is(role, policy_tokens) for role in roles):
        raise ResourceRefusal('formal deployment declares no policy/checkpoint role; '
                              'set policy_not_applicable=true only when no policy exists')


def bind_deployment(deployment: Mapping[str, Any], *, require: bool = False) -> dict[str, Any]:
    """Verify declared resource bytes and return the binding record.

    ``resources`` is a list of objects with ``role``, ``path`` and ``sha256`` (plus optional
    ``size``). If ``require`` is true and no resources are declared, the deployment is
    refused; this is used by formal protocols. Paths are resolved as given (absolute or
    relative to the process working directory) and the file's actual bytes are hashed.
    """
    raw = deployment.get('resources')
    if not raw:
        if require:
            raise ResourceRefusal('deployment declares no resources')
        return {'required': False, 'declared': [], 'actual': [], 'tree_sha256': None,
                'matched': None}
    actual: list[dict[str, Any]] = []
    problems: list[str] = []
    if not isinstance(raw, list):
        raise ResourceRefusal('deployment resources must be a list')
    for index, spec in enumerate(raw):
        if not isinstance(spec, Mapping) or not spec.get('role') or not spec.get('path'):
            problems.append(f'resource[{index}] missing role/path')
            continue
        path = Path(str(spec['path'])).expanduser()
        if not path.is_file():
            problems.append(f'{spec["role"]}: file not found {path}')
            continue
        actual_sha = sha256_file(path)
        declared_sha = str(spec.get('sha256') or '').lower()
        if declared_sha != actual_sha:
            problems.append(f'{spec["role"]}: declared {declared_sha[:12]} != actual {actual_sha[:12]}')
        size = path.stat().st_size
        if spec.get('size') is not None and int(spec['size']) != size:
            problems.append(f'{spec["role"]}: declared size != actual')
        actual.append({'role': str(spec['role']), 'key': str(spec.get('key') or spec['role']),
                       'path': str(path), 'sha256': actual_sha, 'size': size})
    if problems:
        raise ResourceRefusal('resource binding refused: ' + '; '.join(problems))
    if require:
        _check_required_roles(deployment, actual)
    return {'required': bool(require), 'declared': [dict(spec) for spec in raw], 'actual': actual,
            'tree_sha256': _canonical_digest(actual), 'matched': True}


def _normalise_loaded(entries) -> dict[str, str]:
    """Read a loader resource record into role -> content hash.

    terrain_matrix records ``row['resources']`` / ``row['controller_resources']`` with role,
    path and sha256. Only content hashes are compared; paths may legitimately move.
    """
    result: dict[str, str] = {}
    if isinstance(entries, Mapping):
        entries = [
            {'role': role, **(value if isinstance(value, Mapping) else {'sha256': value})}
            for role, value in entries.items()
        ]
    if not isinstance(entries, (list, tuple)):
        return result
    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        digest = entry.get('sha256') or entry.get('sha256_file') or entry.get('digest')
        if not digest:
            continue
        for alias in (entry.get('role'), entry.get('key'), entry.get('name')):
            if alias:
                result[str(alias)] = str(digest).lower()
    return result


def verify_loaded_resources(binding: Mapping[str, Any], row: Mapping[str, Any]) -> dict[str, Any]:
    """Compare the declaration with the loader's actual resource record.

    The loader fields are optional; when present they must agree for every declared role
    that the loader reports. A declared role the loader does not report is recorded as
    unobserved, not silently accepted as verified.
    """
    loaded: dict[str, str] = {}
    loaded.update(_normalise_loaded(row.get('resources')))
    loaded.update(_normalise_loaded(row.get('controller_resources')))
    model_xml = row.get('model_xml')
    if isinstance(model_xml, Mapping):
        loaded.update(_normalise_loaded(model_xml.get('resources')))
    differences: list[str] = []
    observed: dict[str, str] = {}
    for entry in binding.get('actual') or []:
        candidates = [str(entry.get('key') or ''), str(entry.get('role') or '')]
        matched = next((candidate for candidate in candidates if candidate and candidate in loaded), None)
        if matched is None:
            continue
        observed[matched] = loaded[matched]
        if loaded[matched] != entry['sha256']:
            differences.append(f'{matched}: declared {entry["sha256"][:12]} != loaded {loaded[matched][:12]}')
    if differences:
        raise ResourceRefusal('loaded resource mismatch: ' + '; '.join(differences))
    unobserved = sorted(
        set((entry.get('key') or entry['role']) for entry in binding.get('actual') or []) - set(observed))
    if binding.get('required') and unobserved:
        raise ResourceRefusal('loaded resource coverage incomplete: unobserved ' + ', '.join(unobserved))
    return {'observed_roles': observed, 'unobserved_roles': unobserved,
            'matched': True, 'differences': []}
