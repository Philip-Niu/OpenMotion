"""HumanoidBench native locomotion adapter (optional, lazy imports).

The wrapper preserves the upstream Gymnasium environment: reset, observation,
normalized action range, reward, terminated, truncated and time limit. It never
replaces the task, rescales rewards or invents a success flag.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

from .base import BenchmarkSpec, metric_key

BENCHMARK = 'humanoidbench'
PINNED_COMMIT = 'cb1189039151c8aadaaa987b442da54383c87fab'
SOURCE_URL = 'https://github.com/carlosferrazza/humanoid-bench'
LICENSE_NOTE = ('Repository top-level MIT; component terms include Unitree BSD-3-Clause '
                'and Shadow Apache-2.0. Assets and robot models retain their source terms.')
REGISTER = re.compile(r"register\(\s*id\s*=\s*['\"]([^'\"]+)['\"]")
MESH = re.compile(r'<mesh[^>]*\bfile\s*=\s*["\']([^"\']+)["\']')


def _mapping_keys(text: str, name: str) -> list[str]:
    start = text.find(name + ' = {')
    if start < 0:
        return []
    i = text.find('{', start)
    depth = 0
    for j in range(i, len(text)):
        if text[j] == '{':
            depth += 1
        elif text[j] == '}':
            depth -= 1
            if depth == 0:
                block = text[i:j + 1]
                return re.findall(r"['\"]([A-Za-z0-9_]+)['\"]\s*:", block)
    return []


def task_body(task_id: str) -> str:
    return task_id.split('-', 1)[0]


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _source_manifest(repo: Path, task_id: str) -> dict[str, Any]:
    files = {}
    for rel in ('humanoid_bench/__init__.py', 'humanoid_bench/env.py',
                'humanoid_bench/tasks.py', 'humanoid_bench/envs/basic_locomotion_envs.py'):
        path = repo / rel
        if path.is_file():
            files[rel] = _sha(path)
    return dict(files=files, digest=_digest(files))


def _model_manifest(repo: Path, task_id: str) -> dict[str, Any]:
    robot = task_body(task_id)
    parts = task_id.split('-')
    task = parts[1] if len(parts) > 1 else 'walk'
    control = 'torque' if robot in ('g1', 'digit') else 'pos'
    xml = repo / 'humanoid_bench' / 'assets' / 'envs' / f'{robot}_{control}_{task}.xml'
    files = {}
    if not xml.is_file():
        return dict(files={}, digest=None, xml=None, error='model XML not found')
    files[str(xml.relative_to(repo))] = _sha(xml)
    for ref in sorted(set(MESH.findall(xml.read_text(encoding='utf-8')))):
        mesh = (xml.parent / ref).resolve()
        if mesh.is_file():
            try:
                files[str(mesh.relative_to(repo))] = _sha(mesh)
            except ValueError:
                files[str(mesh)] = _sha(mesh)
    return dict(files=files, digest=_digest(files), xml=str(xml.relative_to(repo)))


def discover(repo: Path) -> dict[str, Any]:
    repo = Path(repo)
    out: dict[str, Any] = dict(benchmark=BENCHMARK, repo=str(repo), present=repo.is_dir(),
                               pinned_commit=PINNED_COMMIT, source=SOURCE_URL,
                               license=LICENSE_NOTE)
    if not repo.is_dir():
        out['problems'] = ['repository directory not found']
        return out
    init = repo / 'humanoid_bench' / '__init__.py'
    env = repo / 'humanoid_bench' / 'env.py'
    text = init.read_text(encoding='utf-8') if init.is_file() else ''
    env_text = env.read_text(encoding='utf-8') if env.is_file() else ''
    robots = _mapping_keys(env_text, 'ROBOTS')
    tasks = _mapping_keys(env_text, 'TASKS')
    generated = [f'{r}-{t}-v0' for r in robots for t in tasks]
    explicit = sorted(set(REGISTER.findall(text)))
    task_ids = sorted(set(generated) | set(explicit))
    out.update(has_init=init.is_file(), has_env=env.is_file(), robots=robots, tasks=tasks,
               registered_tasks=task_ids,
               walk_tasks=[t for t in task_ids if t.endswith('-walk-v0')],
               asset_files=sum(1 for p in (repo / 'humanoid_bench' / 'assets').rglob('*')
                               if p.is_file()) if (repo / 'humanoid_bench' / 'assets').is_dir() else 0)
    problems = []
    if not init.is_file():
        problems.append('humanoid_bench/__init__.py missing')
    if not env.is_file():
        problems.append('humanoid_bench/env.py missing')
    if 'h1hand-walk-v0' not in task_ids:
        problems.append('h1hand-walk-v0 not found in ROBOTS x TASKS')
    if out['asset_files'] == 0:
        problems.append('humanoid_bench/assets missing or empty')
    out['problems'] = problems
    return out


def _probe(python: str, repo: Path, task_id: str, pythonpath: list[str] | None = None) -> dict[str, Any]:
    code = (
        'import json,sys\n'
        'sys.path.insert(0, sys.argv[1])\n'
        'out={"ok":False}\n'
        'try:\n'
        ' import gymnasium, mujoco, numpy\n'
        ' import humanoid_bench\n'
        ' env=gymnasium.make(sys.argv[2])\n'
        ' out.update(ok=True, gymnasium=gymnasium.__version__, mujoco=mujoco.__version__,\n'
        '            numpy=numpy.__version__, action_shape=list(env.action_space.shape),\n'
        '            action_low=[float(x) for x in env.action_space.low.ravel()[:4]],\n'
        '            action_high=[float(x) for x in env.action_space.high.ravel()[:4]],\n'
        '            observation_shape=list(env.observation_space.shape))\n'
        ' dt=getattr(getattr(env,"unwrapped",env),"dt",None)\n'
        ' out["control_dt"]=float(dt) if dt is not None else None\n'
        ' out["module_file"]=getattr(__import__("humanoid_bench"),"__file__",None)\n'
        ' env.close()\n'
        'except Exception as exc:\n'
        ' out["error"]=type(exc).__name__+": "+str(exc)\n'
        'print(json.dumps(out))\n'
    )
    env = dict(os.environ)
    if pythonpath:
        env['PYTHONPATH'] = os.pathsep.join([*pythonpath, env.get('PYTHONPATH', '')]).rstrip(os.pathsep)
    try:
        proc = subprocess.run([python, '-c', code, str(repo), task_id], capture_output=True,
                              text=True, timeout=180, env=env)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return dict(ok=False, error=f'{type(exc).__name__}: {exc}')
    line = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ''
    try:
        result = json.loads(line)
    except json.JSONDecodeError:
        result = dict(ok=False, error='probe did not return JSON', stderr=proc.stderr[-800:])
    result['returncode'] = proc.returncode
    return result


def doctor(repo: Path, python: str | None = None, task_id: str = 'h1hand-walk-v0',
           pythonpath: list[str] | None = None) -> dict[str, Any]:
    info = discover(repo)
    python = python or sys.executable
    info['python'] = python
    info['task_id'] = task_id
    if not info.get('present'):
        return info
    info['probe'] = _probe(python, Path(repo), task_id, pythonpath)
    info['source_manifest'] = _source_manifest(Path(repo), task_id)
    info['model_manifest'] = _model_manifest(Path(repo), task_id)
    if not info['probe'].get('ok'):
        info.setdefault('problems', []).append('environment probe failed: ' + str(info['probe'].get('error')))
    return info


class GymnasiumBackend:
    """Gymnasium backend that imports gymnasium/MuJoCo only when constructed."""

    def __init__(self, repo: Path, task_id: str):
        import gymnasium
        sys.path.insert(0, str(Path(repo)))
        import humanoid_bench  # noqa: F401
        self._repo = Path(repo)
        self._task_id = task_id
        self._env = gymnasium.make(task_id)
        self.action_low = np.asarray(self._env.action_space.low, dtype=np.float64).ravel()
        self.action_high = np.asarray(self._env.action_space.high, dtype=np.float64).ravel()
        self._source = _source_manifest(self._repo, task_id)
        self._model = _model_manifest(self._repo, task_id)

    def reset(self, seed: int):
        obs, info = self._env.reset(seed=int(seed))
        return obs, dict(info)

    def step(self, action):
        obs, reward, terminated, truncated, info = self._env.step(action)
        return obs, float(reward), bool(terminated), bool(truncated), dict(info)

    def close(self):
        self._env.close()

    def final_state(self) -> dict[str, Any]:
        env = self._env
        unwrapped = getattr(env, 'unwrapped', env)
        data = getattr(unwrapped, 'data', None)
        out: dict[str, Any] = {}
        if data is not None:
            if hasattr(data, 'qpos'):
                out['qpos'] = np.array(data.qpos, copy=True).tolist()
            if hasattr(data, 'qvel'):
                out['qvel'] = np.array(data.qvel, copy=True).tolist()
            if hasattr(data, 'time'):
                out['sim_time_s'] = float(data.time)
        return out

    def metadata(self) -> dict[str, Any]:
        env = self._env
        unwrapped = getattr(env, 'unwrapped', env)
        dt = getattr(unwrapped, 'dt', None)
        model = getattr(unwrapped, 'model', None)
        dirname = self._repo.name
        archive_path = self._repo / 'SOURCE_ARCHIVE.json'
        archive = json.loads(archive_path.read_text(encoding='utf-8')) if archive_path.is_file() else {}
        if archive.get('commit') == PINNED_COMMIT and archive.get('archive_sha256'):
            evidence = f"archive sha256 {archive['archive_sha256']} for commit {PINNED_COMMIT}"
        elif PINNED_COMMIT in dirname:
            evidence = 'tarball directory name carries the pinned commit'
        else:
            evidence = 'not verified: no archive manifest and directory name lacks the pinned commit'
        return dict(
            task_id=self._task_id,
            action_space='Box normalized to [-1, 1]; upstream maps to actuator ranges',
            observation_space=str(env.observation_space),
            control_dt=float(dt) if dt is not None else None,
            physics_dt=float(getattr(getattr(model, 'opt', None), 'timestep', 0.0)) or None,
            max_episode_steps=getattr(getattr(env, 'spec', None), 'max_episode_steps', None),
            success_defined=False,
            success_note='upstream walk step returns no success flag; success_bar=700 is metadata',
            module_file=str(getattr(sys.modules.get('humanoid_bench'), '__file__', '')),
            repo_dir=str(self._repo),
            repo_dirname=dirname,
            declared_commit=PINNED_COMMIT,
            commit_evidence=evidence,
            archive=archive,
            source_files=self._source['files'],
            source_digest=self._source['digest'],
            model_files=self._model['files'],
            model_digest=self._model['digest'],
        )


def make_backend(repo: Path, task_id: str) -> GymnasiumBackend:
    return GymnasiumBackend(repo, task_id)


def spec_for(repo: Path, task_id: str, seed: int, steps: int, policy: str = 'zero',
             python: str | None = None, body: str | None = None) -> BenchmarkSpec:
    derived = task_body(task_id)
    if body is not None and body != derived:
        raise ValueError(f'body {body!r} contradicts task id {task_id!r} (task body is {derived!r})')
    return BenchmarkSpec(benchmark=BENCHMARK, version=PINNED_COMMIT, repo_dir=str(repo),
                         task_id=task_id, body=derived, seed=seed, steps=steps,
                         policy=policy, python=python)


def metric(task_id: str, name: str) -> str:
    return metric_key(BENCHMARK, task_id, name)
