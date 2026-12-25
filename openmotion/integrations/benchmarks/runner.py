"""Worker executed by the external benchmark interpreter.

Usage: python -m openmotion.integrations.benchmarks.runner JOB.json

The job file contains a BenchmarkSpec-compatible dict plus ``output`` and ``repo``.
Only numpy and gymnasium/MuJoCo (imported lazily by the backend) are required.
Failures are written as structured error records, never silently dropped.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from .base import BenchmarkSpec, rollout, write_error_record


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 1:
        print('usage: runner JOB.json', file=sys.stderr)
        return 2
    job = json.loads(Path(argv[0]).read_text(encoding='utf-8'))
    output = Path(job['output'])
    spec = BenchmarkSpec(**{k: job[k] for k in ('benchmark', 'version', 'repo_dir', 'task_id',
                                                'body', 'seed', 'steps', 'policy', 'python')})
    backend = None
    try:
        from .humanoidbench import make_backend
        backend = make_backend(Path(job['repo']), job['task_id'])
        record = rollout(backend, spec, output)
    except Exception as exc:
        write_error_record(output, spec, f'{type(exc).__name__}: {exc}')
        print(json.dumps({'ok': False, 'status': 'error',
                          'error': f'{type(exc).__name__}: {exc}'}, sort_keys=True))
        return 1
    finally:
        if backend is not None:
            backend.close()
    print(json.dumps({'ok': True, 'status': record.get('status'), 'record': record}, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
