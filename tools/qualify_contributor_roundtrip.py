#!/usr/bin/env python3
"""Qualify installed-package contributor APIs with unavailable original paths.

Run outside a checkout with --fixture pointing to a copy of the four-file
examples/general/contributor_roundtrip directory. No robot downloads required.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixture', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    target = args.output.resolve()
    target.mkdir(parents=True, exist_ok=False)
    original = target / 'original_inputs'
    shutil.copytree(args.fixture.resolve(), original)
    commands = []

    def cli(*arguments):
        command = [sys.executable, '-m', 'openmotion', *map(str, arguments)]
        result = subprocess.run(command, cwd=target, text=True,
                                capture_output=True, encoding='utf-8')
        commands.append({'argv': command, 'returncode': result.returncode,
                         'stdout': result.stdout, 'stderr': result.stderr})
        if result.returncode:
            (target / 'qualification_failed.json').write_text(
                json.dumps(commands, indent=2), encoding='utf-8')
            raise RuntimeError(result.stderr or result.stdout)

    source = target / 'source'
    cli('--root', original, 'run', original / 'experiment.yaml', '--output', source)
    bundle = target / 'bundle'
    cli('bundle-export', source, '--output', bundle)
    relocated = target / 'independent_tree' / 'relocated_bundle'
    relocated.parent.mkdir()
    shutil.copytree(bundle, relocated)
    original.rename(target / 'unavailable_original_inputs')
    bundle.rename(target / 'unavailable_original_bundle')
    assert not original.exists() and not bundle.exists()
    cli('bundle-check', relocated, '--json')
    replay = target / 'replay'
    cli('bundle-run', relocated, '--output', replay)
    cli('compare', source, replay, '--output', target / 'comparison', '--json')
    left = [json.loads(line) for line in (source / 'runs.jsonl').read_text().splitlines()]
    right = [json.loads(line) for line in (replay / 'runs.jsonl').read_text().splitlines()]
    assert len(left) == len(right) == 2
    fields = 0
    for a, b in zip(left, right):
        assert a['status'] == b['status'] == 'completed'
        assert a['success'] == b['success'] is True
        assert a['terminal_reason'] == b['terminal_reason'] == 'horizon'
        with np.load(source / a['trace']) as x, np.load(replay / b['trace']) as y:
            assert set(x.files) == set(y.files)
            for key in x.files:
                assert np.array_equal(x[key], y[key]), key
                fields += 1
    import openmotion
    files = [p for p in relocated.rglob('*') if p.is_file()]
    report = {'status': 'passed', 'package_file': openmotion.__file__,
              'trials': 2, 'control_steps_per_trial': left[0]['steps'],
              'control_timestep_s': left[0]['body']['control_timestep'],
              'physics_timestep_s': left[0]['body']['physics_timestep'],
              'physics_substeps': left[0]['body']['physics_substeps'],
              'trace_arrays_identical': fields,
              'original_paths_unavailable': True,
              'bundle_files': len(files), 'bundle_bytes': sum(p.stat().st_size for p in files),
              'fixture_hashes': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in args.fixture.resolve().iterdir() if p.is_file()},
              'commands': commands}
    (target / 'qualification.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k != 'commands'}, indent=2))


if __name__ == '__main__':
    main()
