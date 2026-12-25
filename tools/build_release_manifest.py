#!/usr/bin/env python3
"""Inventory the lightweight source candidate; this grants no redistribution rights.

Only declared distribution trees and text/code metadata are eligible. Local test,
packaging and asset artifacts are excluded even when present in the checkout.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

DISTRIBUTION_TREES = frozenset({'openmotion', 'docs', 'tools', 'examples', 'tests'})
ROOT_FILES = frozenset({'README.md', 'pyproject.toml', 'pytest.ini', 'LICENSE', 'LICENSE.md',
                        'LICENSE.txt', 'NOTICE', 'NOTICE.md', 'NOTICE.txt', 'CITATION.cff'})
TEXT_EXTENSIONS = frozenset({'.py', '.json', '.yaml', '.yml', '.toml', '.md', '.rst', '.txt',
                             '.html', '.css', '.js', '.csv', '.tsv', '.cff', '.ini', '.sh', '.ps1', '.bat'})
EXCLUDED_TOP = frozenset({'.git', '.quality', '.pytest_cache', 'build', 'dist', 'outputs',
                          'videos', 'figures', 'source', 'handoff'})
EXCLUDED_COMPONENTS = frozenset({'__pycache__', '.pytest_cache', '.mypy_cache', '.ruff_cache',
                                 '.cache', '.quality', '.git', '.venv', 'venv', 'node_modules',
                                 '.private', 'secrets', 'credentials'})
EXCLUDED_NAMES = frozenset({'.env', '.env.local', 'credentials.json', 'credentials.yaml',
                            'id_rsa', 'id_ed25519', 'PACKAGE_MANIFEST_v04_preview.json',
                            'PACKAGE_MANIFEST_v04.json'})
# No raw models, weights, trajectories, binaries or media enter this source inventory.
EXCLUDED_EXT = frozenset({'.zip', '.tar', '.gz', '.mp4', '.mjb', '.onnx', '.pt', '.pth', '.npz',
                          '.npy', '.png', '.jpg', '.jpeg', '.gif', '.pyc', '.whl', '.obj', '.stl',
                          '.ply', '.xml', '.urdf', '.pem', '.key', '.p12', '.pfx'})
# Two authored, self-contained primitive examples are required by contributor workflows.
# Their inventory inclusion is not a license grant; external robot XML is excluded.
SOURCE_EXAMPLE_FILES = frozenset({
    'examples/general/body_contribution/assets/motor_hinge_body.xml',
    'examples/general/contributor_roundtrip/body.xml',
})
MAX_TEXT_BYTES = 2 * 1024 * 1024


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def include(path: Path, root: Path) -> bool:
    """Select paths structurally, never by substring matches in legitimate names."""
    relative = path.relative_to(root)
    parts = relative.parts
    if not parts or not path.is_file():
        return False
    if path.is_symlink() or any(parent.is_symlink() for parent in path.parents if parent != root):
        return False
    if not path.resolve().is_relative_to(root.resolve()):
        return False
    if len(parts) == 1:
        return path.name in ROOT_FILES and path.stat().st_size <= MAX_TEXT_BYTES
    if parts[0] not in DISTRIBUTION_TREES:
        return False
    if any(part.casefold() in EXCLUDED_COMPONENTS or part.casefold().endswith(('.egg-info', '.dist-info'))
           or part.startswith('.') for part in parts[:-1]):
        return False
    if path.name.casefold() in {name.casefold() for name in EXCLUDED_NAMES} or path.name.startswith('.'):
        return False
    if relative.as_posix() in SOURCE_EXAMPLE_FILES:
        return path.stat().st_size <= MAX_TEXT_BYTES
    if path.suffix.lower() in EXCLUDED_EXT:
        return False
    if path.name != 'py.typed' and path.suffix.lower() not in TEXT_EXTENSIONS:
        return False
    return path.stat().st_size <= MAX_TEXT_BYTES


def local_artifact_sizes(root: Path) -> dict:
    """Aggregate excluded local artifacts without reading or publishing their contents."""
    summaries = {}
    candidates = [root / name for name in ['.quality', '.pytest_cache', 'build', 'dist']]
    candidates += list(root.glob('*.egg-info')) + list(root.glob('*.dist-info'))
    for directory in sorted(candidates):
        if directory.is_dir() and not directory.is_symlink():
            files = [p for p in directory.rglob('*') if p.is_file() and not p.is_symlink()]
            summaries[directory.name] = {'files': len(files), 'bytes': sum(p.stat().st_size for p in files)}
    return summaries


def build(root: Path, output: Path | None = None) -> dict:
    root = root.resolve()
    output = output.resolve() if output is not None else None
    files = []
    candidates = [root / name for name in ROOT_FILES]
    for name in sorted(DISTRIBUTION_TREES):
        tree = root / name
        if tree.is_dir() and not tree.is_symlink():
            candidates.extend(tree.rglob('*'))
    for path in sorted(candidates):
        if not include(path, root) or (output is not None and path.resolve() == output):
            continue
        files.append({'path': path.relative_to(root).as_posix(), 'bytes': path.stat().st_size,
                      'sha256': sha256(path)})
    return {
        'schema': 'openmotion.release_manifest.v0.4',
        'generated_at_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'root': '.',
        'purpose': 'allowlisted lightweight source candidate inventory, not a public release or license grant',
        'source_entry': 'openmotion/',
        'migration_reference': 'historical snapshot only; see docs/package_transition_v04.md',
        'media_policy': 'raw models, weights, traces, binaries and media excluded; separate rights review required',
        'release_status': 'preview_pending', 'public_release': False,
        'redistribution_authorized': False,
        'licensing_status': 'Inventory inclusion does not establish ownership or redistribution permission; consult release readiness.',
        'allowed_distribution_trees': sorted(DISTRIBUTION_TREES),
        'allowed_root_files': sorted(ROOT_FILES), 'allowed_self_contained_examples': sorted(SOURCE_EXAMPLE_FILES), 'allowed_text_extensions': sorted(TEXT_EXTENSIONS),
        'maximum_text_file_bytes': MAX_TEXT_BYTES,
        'excluded_top_level': sorted(EXCLUDED_TOP), 'excluded_extensions': sorted(EXCLUDED_EXT),
        'excluded_local_artifact_sizes': local_artifact_sizes(root),
        'file_count': len(files), 'total_bytes': sum(row['bytes'] for row in files), 'files': files,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--output', type=Path, default=Path('PACKAGE_MANIFEST_v04_preview.json'))
    args = parser.parse_args()
    output = (args.output if args.output.is_absolute() else args.root / args.output).resolve()
    payload = build(args.root, output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({key: payload[key] for key in ('file_count', 'total_bytes', 'release_status', 'public_release')}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
