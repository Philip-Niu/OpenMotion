"""LocoMuJoCo readiness probe with separate import, version and dataset states.

No environment is constructed, no dataset is downloaded and no checkpoint is
assumed. The probe distinguishes: package import, corrected version, specific
dataset files, and therefore executable readiness.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

BENCHMARK = 'locomujoco'
PINNED_COMMIT = '6d7f77c875320c5fa0fa00e859e1f28b2d3e1c70'
SOURCE_URL = 'https://github.com/robfiras/loco-mujoco'
LICENSE_NOTE = 'Code MIT; motion datasets and robot assets retain separate source terms.'


def _version_tuple(version: str | None) -> list[int]:
    parts = []
    for token in str(version or '').split('.')[:3]:
        digits = ''.join(ch for ch in token if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    while len(parts) < 3:
        parts.append(0)
    return parts


def _dataset_files(cache: Path, body: str, dataset: str) -> list[dict[str, Any]]:
    if not cache.is_dir():
        return []
    hits = []
    for path in cache.rglob('*'):
        if not path.is_file() or path.stat().st_size == 0:
            continue
        name = path.name.lower()
        if dataset.lower() in name or body.lower() in name:
            hits.append(dict(path=str(path), size=path.stat().st_size))
    return hits[:20]


def evaluate(import_info: dict[str, Any], cache: Path, body: str, dataset: str) -> dict[str, Any]:
    version = import_info.get('version')
    parts = _version_tuple(version)
    files = _dataset_files(Path(cache), body, dataset)
    out = dict(
        benchmark=BENCHMARK,
        pinned_commit=PINNED_COMMIT,
        source=SOURCE_URL,
        license=LICENSE_NOTE,
        import_ok=bool(import_info.get('import_ok')),
        import_error=import_info.get('error'),
        version=version,
        version_tuple=parts,
        version_ok=parts >= [1, 2, 1],
        version_note=('>=1.2.1 required; <=1.2.0 had body/site axis-selection bugs'
                      if parts < [1, 2, 1] else 'corrected release line'),
        dataset_cache=str(cache),
        dataset=dataset,
        body=body,
        dataset_files=files,
        dataset_available=bool(files),
        dataset_note=('specific files matching the requested dataset/body are present'
                      if files else 'no file matching the requested dataset/body'),
        executable_ready=False,
        policy_evidence='none: no compatible checkpoint or native parity run in this probe',
        missing=[],
    )
    if not out['import_ok']:
        out['missing'].append('loco_mujoco package (import failed)')
    if not out['version_ok']:
        out['missing'].append(f'corrected version >=1.2.1 (found {version or "unknown"})')
    if not out['dataset_available']:
        out['missing'].append(f'dataset files for body={body} dataset={dataset}')
    out['executable_ready'] = out['import_ok'] and out['version_ok'] and out['dataset_available']
    out['ok'] = out['executable_ready']
    return out


def probe(python: str, repo: Path | None = None, body: str = 'UnitreeG1',
          dataset: str = 'walk') -> dict[str, Any]:
    code = (
        'import json\n'
        'out={"import_ok":False}\n'
        'try:\n'
        ' import loco_mujoco\n'
        ' out.update(import_ok=True, version=getattr(loco_mujoco,"__version__",None),\n'
        '            module_file=getattr(loco_mujoco,"__file__",None))\n'
        'except Exception as exc:\n'
        ' out["error"]=type(exc).__name__+": "+str(exc)\n'
        'print(json.dumps(out))\n'
    )
    try:
        proc = subprocess.run([python, '-c', code], capture_output=True, text=True, timeout=120)
        info = json.loads(proc.stdout.strip().splitlines()[-1]) if proc.stdout.strip() else {}
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError, IndexError) as exc:
        info = dict(import_ok=False, error=f'{type(exc).__name__}: {exc}')
    cache = Path.home() / '.cache' / 'loco_mujoco'
    result = evaluate(info, cache, body, dataset)
    result['python'] = python
    if repo is not None:
        repo = Path(repo)
        result.update(repo=str(repo), repo_present=repo.is_dir())
        if not repo.is_dir():
            result['missing'].append('pinned source checkout')
    return result
