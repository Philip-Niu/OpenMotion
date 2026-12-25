"""Optional external-benchmark integration tool.

Commands (all read-only outside the requested output directory):

    doctor        --bench humanoidbench --repo DIR [--python PY] [--task ID]
    smoke         --bench humanoidbench --repo DIR --python PY --task ID --seed N
                  --steps M [--policy zero|random] --output DIR
    export-result --runs RUN_DIR [RUN_DIR ...] --output RESULTS_DIR --trace-root ROOT
    probe-loco    --python PY [--repo DIR]

``doctor`` and ``probe-loco`` may run without the external environment installed;
they report the exact missing items instead of importing unavailable packages.
``smoke`` executes a short CPU rollout in the external interpreter and writes
record.json, trace.npz, manifest.json and SHA256SUMS.json. ``export-result`` maps
those records to the public openmotion.external_result.v1 schema.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SOURCE))

from openmotion.integrations.benchmarks import humanoidbench, locomujoco  # noqa: E402
from openmotion.integrations.benchmarks.base import (BenchmarkSpec, verify_output,  # noqa: E402
                                                     write_error_record)
from openmotion.integrations.benchmarks.exporter import export_runs  # noqa: E402


def _print(payload: dict, code: int = 0) -> int:
    print(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False))
    return code


def cmd_doctor(args) -> int:
    if args.bench == 'humanoidbench':
        info = humanoidbench.doctor(Path(args.repo), args.python, args.task,
                                    pythonpath=args.external_pythonpath)
        ok = bool(info.get('probe', {}).get('ok'))
        return _print(info, 0 if ok else 2)
    info = locomujoco.probe(args.python, Path(args.repo) if args.repo else None)
    return _print(info, 0 if info.get('ok') else 2)


def cmd_smoke(args) -> int:
    repo = Path(args.repo).resolve()
    output = Path(args.output).resolve()
    if output.exists() and any(output.iterdir()):
        return _print(dict(ok=False, error=f'output directory not empty: {output}'), 2)
    output.mkdir(parents=True, exist_ok=True)
    try:
        spec = humanoidbench.spec_for(repo, args.task, args.seed, args.steps, args.policy,
                                      python=args.python, body=args.body)
    except ValueError as exc:
        return _print(dict(ok=False, error=str(exc)), 2)
    job = dict(spec.to_dict(), repo=str(repo), output=str(output))
    job_path = output / 'job.json'
    job_path.write_text(json.dumps(job, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    env = dict(os.environ)
    env['PYTHONPATH'] = os.pathsep.join([*args.external_pythonpath, str(SOURCE),
                                         env.get('PYTHONPATH', '')]).rstrip(os.pathsep)
    env['PYTHONIOENCODING'] = 'utf-8'
    cmd = [args.python, '-m', 'openmotion.integrations.benchmarks.runner', str(job_path)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout, env=env)
        returncode, stderr, stdout = proc.returncode, proc.stderr, proc.stdout
    except subprocess.TimeoutExpired as exc:
        write_error_record(output, spec, f'TimeoutExpired after {args.timeout}s')
        returncode, stderr, stdout = 124, f'TimeoutExpired after {args.timeout}s', ''
    except OSError as exc:
        write_error_record(output, spec, f'{type(exc).__name__}: {exc}')
        returncode, stderr, stdout = 127, str(exc), ''
    (output / 'stderr.txt').write_text((stderr or '')[-8000:], encoding='utf-8')
    line = stdout.strip().splitlines()[-1] if stdout.strip() else ''
    try:
        worker = json.loads(line)
    except json.JSONDecodeError:
        worker = dict(ok=False, error='worker did not return JSON')
    record_path = output / 'record.json'
    record = json.loads(record_path.read_text(encoding='utf-8')) if record_path.is_file() else {}
    if not record:
        write_error_record(output, spec, worker.get('error') or 'no record produced')
        record = json.loads(record_path.read_text(encoding='utf-8'))
    problems = verify_output(output) if record.get('status') == 'executed' else []
    summary = dict(
        ok=bool(worker.get('ok')) and returncode == 0 and record.get('status') == 'executed' and not problems,
        returncode=returncode,
        output=str(output),
        status=record.get('status'),
        task_id=args.task,
        seed=args.seed,
        steps_requested=args.steps,
        steps_executed=record.get('steps_executed'),
        episode_return=record.get('episode_return'),
        terminated=record.get('terminated'),
        truncated=record.get('truncated'),
        success=record.get('success'),
        success_defined=record.get('success_defined'),
        error=record.get('error'),
        integrity_problems=problems,
        worker_error=worker.get('error'),
    )
    return _print(summary, 0 if summary['ok'] else 2)


def cmd_export(args) -> int:
    runs = [Path(p) for p in args.runs]
    root = Path(args.trace_root).resolve()
    exported = export_runs(runs, Path(args.output), root)
    return _print(dict(ok=bool(exported), exported=exported, trace_root=str(root)),
                  0 if exported else 2)


def cmd_probe_loco(args) -> int:
    info = locomujoco.probe(args.python, Path(args.repo) if args.repo else None)
    return _print(info, 0 if info.get('ok') else 2)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)

    doctor = sub.add_parser('doctor')
    doctor.add_argument('--bench', choices=['humanoidbench', 'locomujoco'], required=True)
    doctor.add_argument('--repo')
    doctor.add_argument('--python', default=sys.executable)
    doctor.add_argument('--task', default='h1hand-walk-v0')
    doctor.add_argument('--external-pythonpath', action='append', default=[],
                        metavar='DIR', help='extra PYTHONPATH for the external interpreter')
    doctor.set_defaults(func=cmd_doctor)

    smoke = sub.add_parser('smoke')
    smoke.add_argument('--bench', choices=['humanoidbench'], default='humanoidbench')
    smoke.add_argument('--repo', required=True)
    smoke.add_argument('--python', required=True)
    smoke.add_argument('--task', default='h1hand-walk-v0')
    smoke.add_argument('--body', default=None,
                       help='optional body assertion; must agree with the task id')
    smoke.add_argument('--seed', type=int, default=0)
    smoke.add_argument('--steps', type=int, default=50)
    smoke.add_argument('--policy', choices=['zero', 'random'], default='zero')
    smoke.add_argument('--output', required=True)
    smoke.add_argument('--timeout', type=int, default=600)
    smoke.add_argument('--external-pythonpath', action='append', default=[],
                       metavar='DIR', help='extra PYTHONPATH for the external interpreter')
    smoke.set_defaults(func=cmd_smoke)

    export = sub.add_parser('export-result')
    export.add_argument('--runs', nargs='+', required=True)
    export.add_argument('--output', required=True)
    export.add_argument('--trace-root', required=True)
    export.set_defaults(func=cmd_export)

    loco = sub.add_parser('probe-loco')
    loco.add_argument('--python', required=True)
    loco.add_argument('--repo')
    loco.set_defaults(func=cmd_probe_loco)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == '__main__':
    raise SystemExit(main())
