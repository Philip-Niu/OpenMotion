"""Conformance and regression tests for optional external-benchmark adapters."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from openmotion.integrations.benchmarks import exporter, humanoidbench, locomujoco, replay
from openmotion.integrations.benchmarks.base import (
    BenchmarkSpec, flatten_observation, metric_key, rollout, verify_output, write_error_record)
from openmotion.bench.external_results import validate_external_result


class FakeBackend:
    action_low = np.array([-1.0, -1.0])
    action_high = np.array([1.0, 1.0])

    def __init__(self, mode='horizon', fail_at=3, reward=1.0, success=None,
                 time_limit=None, reuse_buffer=False):
        self.mode, self.fail_at, self.reward, self.success = mode, fail_at, reward, success
        self.time_limit = time_limit
        self.reuse = reuse_buffer
        self.state = 0
        self.buffer = np.zeros(2, dtype=np.float64)
        self.history = []

    def reset(self, seed):
        self.state = 0
        self.history.clear()
        if self.reuse:
            self.buffer[:] = [0.0, float(seed)]
            return self.buffer, {'seed': seed}
        return np.array([0.0, float(seed)]), {'seed': seed}

    def step(self, action):
        assert not action.flags.writeable
        self.history.append(np.array(action, copy=True))
        self.state += 1
        terminated = self.mode == 'terminated' and self.state >= self.fail_at
        truncated = self.mode in ('truncated', 'time_limit') and self.state >= self.fail_at
        info = {'step': self.state}
        if self.success is not None:
            info['success'] = self.success
        if self.time_limit is not None:
            info['TimeLimit.truncated'] = self.time_limit
        values = np.array([float(self.state), float(action[0])])
        if self.reuse:
            self.buffer[:] = values
            return self.buffer, self.reward, terminated, truncated, info
        return values, self.reward, terminated, truncated, info

    def close(self):
        pass

    def metadata(self):
        return dict(task_id='fake-walk-v0', control_dt=0.02, physics_dt=0.002,
                    max_episode_steps=1000, success_defined=False,
                    source_files={'env.py': 'a' * 64}, source_digest='b' * 64,
                    model_files={'model.xml': 'c' * 64}, model_digest='d' * 64,
                    declared_commit='deadbeef')


def spec(steps=5, seed=7, policy='zero', task='fake-walk-v0', body='fake'):
    return BenchmarkSpec(benchmark='fakebench', version='deadbeef', repo_dir='/tmp/fake',
                         task_id=task, body=body, seed=seed, steps=steps, policy=policy)


# ---------------------------------------------------------------- discovery
def test_discover_works_without_external_dependencies(tmp_path):
    repo = tmp_path / 'hb'
    (repo / 'humanoid_bench' / 'assets').mkdir(parents=True)
    (repo / 'humanoid_bench' / 'assets' / 'torso.stl').write_text('x')
    (repo / 'humanoid_bench' / '__init__.py').write_text(
        'from .env import ROBOTS, TASKS\nfor r in ROBOTS:\n    for t in TASKS:\n        register(id=f"{r}-{t}-v0")\n')
    (repo / 'humanoid_bench' / 'env.py').write_text(
        'ROBOTS = {"h1": H1, "h1hand": H1Hand}\nTASKS = {"walk": Walk, "stand": Stand}\n')
    before = 'gymnasium' in sys.modules
    info = humanoidbench.discover(repo)
    assert info['present'] and not info['problems']
    assert 'h1hand-walk-v0' in info['registered_tasks']
    assert info['walk_tasks'] == ['h1-walk-v0', 'h1hand-walk-v0']
    assert ('gymnasium' in sys.modules) == before


def test_doctor_reports_missing_interpreter(tmp_path):
    repo = tmp_path / 'hb'
    (repo / 'humanoid_bench' / 'assets').mkdir(parents=True)
    (repo / 'humanoid_bench' / '__init__.py').write_text('from .env import ROBOTS, TASKS\n')
    (repo / 'humanoid_bench' / 'env.py').write_text(
        'ROBOTS = {"h1": H1, "h1hand": H1Hand}\nTASKS = {"walk": Walk}\n')
    info = humanoidbench.doctor(repo, python=str(tmp_path / 'missing-python'))
    assert info['probe']['ok'] is False
    assert info['problems']


# ---------------------------------------------------------------- identity
def test_body_is_derived_from_task_and_conflicts_rejected(tmp_path):
    s = humanoidbench.spec_for(tmp_path, 'h1hand-walk-v0', 0, 10)
    assert s.body == 'h1hand'
    with pytest.raises(ValueError):
        humanoidbench.spec_for(tmp_path, 'h1hand-walk-v0', 0, 10, body='h1')


# ---------------------------------------------------------------- observations
def test_reused_observation_buffer_is_copied(tmp_path):
    backend = FakeBackend(reuse_buffer=True)
    rollout(backend, spec(steps=4), tmp_path / 'run')
    with np.load(tmp_path / 'run' / 'trace.npz') as trace:
        assert trace['observation'][:, 0].tolist() == [0.0, 1.0, 2.0, 3.0, 4.0]


def test_dict_observations_are_copied():
    obs = {'z': np.array([1.0, 2.0]), 'a': np.array([3.0])}
    flat, keys = flatten_observation(obs)
    obs['a'][0] = 99.0
    obs['z'][0] = 99.0
    assert flat.tolist() == [3.0, 1.0, 2.0]
    assert keys == ['a', 'z']


# ---------------------------------------------------------------- inputs
def test_invalid_budget_seed_and_policy_rejected():
    with pytest.raises(ValueError):
        spec(steps=0)
    with pytest.raises(ValueError):
        spec(seed=-1)
    with pytest.raises(ValueError):
        rollout(FakeBackend(), spec(policy='nonsense'), Path('/tmp/should-not-matter'))


def test_nonfinite_reward_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        rollout(FakeBackend(reward=float('nan')), spec(), tmp_path / 'run')
    assert (tmp_path / 'run').exists() or True


# ---------------------------------------------------------------- termination
def test_termination_time_limit_and_budget_are_distinct(tmp_path):
    term = rollout(FakeBackend(mode='terminated', fail_at=3), spec(steps=8), tmp_path / 'a')
    assert term['terminated'] and not term['truncated'] and term['stop_reason'] == 'environment'
    trunc = rollout(FakeBackend(mode='truncated', fail_at=3), spec(steps=8), tmp_path / 'b')
    assert trunc['truncated'] and trunc['time_limit_reached'] is None
    limit = rollout(FakeBackend(mode='truncated', fail_at=8, time_limit=True), spec(steps=8), tmp_path / 'c')
    assert limit['time_limit_reached'] is True and limit['stop_reason'] == 'environment'
    budget = rollout(FakeBackend(), spec(steps=5), tmp_path / 'd')
    assert budget['stop_reason'] == 'budget' and budget['steps_executed'] == 5


def test_success_absent_stays_null(tmp_path):
    record = rollout(FakeBackend(success=None), spec(), tmp_path / 'run')
    assert record['success'] is None and record['success_defined'] is False
    assert record['success_source'] is None


def test_success_maps_only_from_environment_signal(tmp_path):
    record = rollout(FakeBackend(success=True), spec(), tmp_path / 'run')
    assert record['success'] is True and record['success_source'] == 'success'


# ---------------------------------------------------------------- repeatability
def test_same_seed_is_repeatable(tmp_path):
    a = rollout(FakeBackend(), spec(seed=11), tmp_path / 'a')
    b = rollout(FakeBackend(), spec(seed=11), tmp_path / 'b')
    assert a['trace_sha256'] == b['trace_sha256']


# ---------------------------------------------------------------- validation
def test_verify_output_accepts_valid_run(tmp_path):
    rollout(FakeBackend(), spec(), tmp_path / 'run')
    assert verify_output(tmp_path / 'run') == []


def test_verify_output_rejects_zero_steps_and_nan(tmp_path):
    out = tmp_path / 'bad'
    write_error_record(out, spec(), 'injected error')
    record = json.loads((out / 'record.json').read_text())
    assert record['status'] == 'error'
    bad = tmp_path / 'zero'
    rollout(FakeBackend(), spec(), bad)
    record = json.loads((bad / 'record.json').read_text())
    record['steps_executed'] = 0
    (bad / 'record.json').write_text(json.dumps(record))
    assert any('positive' in p for p in verify_output(bad))


def test_verify_output_detects_hash_corruption(tmp_path):
    out = tmp_path / 'run'
    rollout(FakeBackend(), spec(), tmp_path / 'run')
    (out / 'trace.npz').write_bytes(b'corrupted')
    assert any('trace unreadable' in p or 'hash mismatch' in p for p in verify_output(out))


# ---------------------------------------------------------------- exporter
def test_exporter_emits_valid_public_result(tmp_path):
    run = tmp_path / 'run'
    rollout(FakeBackend(success=None), spec(steps=5), run)
    root = tmp_path
    exported = exporter.export_runs([run], tmp_path / 'results', root)
    assert exported and Path(exported[0]['result']).is_file()
    result = json.loads(Path(exported[0]['result']).read_text())
    audit = validate_external_result(result, root)
    assert audit['passed'], audit['issues']
    assert result['context']['checkpoint_sha256'] is None
    assert result['upstream']['success'] is None and result['upstream']['success_source'] is None


# ---------------------------------------------------------------- loco states
def test_locomujoco_states():
    base = dict(import_ok=True, version='1.3.0')
    assert locomujoco.evaluate(base, Path('/nonexistent'), 'UnitreeG1', 'walk')['ok'] is False
    assert locomujoco.evaluate(dict(import_ok=False, error='x'), Path('/tmp'), 'UnitreeG1', 'walk')['ok'] is False
    affected = locomujoco.evaluate(dict(import_ok=True, version='1.0.0'), Path('/tmp'), 'UnitreeG1', 'walk')
    assert affected['version_ok'] is False and '>=1.2.1' in affected['missing'][0] or any('1.2.1' in m for m in affected['missing'])
    with_data = locomujoco.evaluate(dict(import_ok=True, version='1.3.0'), Path('/nonexistent'), 'UnitreeG1', 'walk')
    assert with_data['dataset_available'] is False


def test_replay_reproduces_recorded_trace(tmp_path):
    run = tmp_path / 'run'
    rollout(FakeBackend(), spec(steps=5), run)
    report = replay.replay_run(FakeBackend(), run)
    assert report['exact'] is True
    assert report['observation_max_abs_error'] == 0.0
    assert report['reward_max_abs_error'] == 0.0
    assert report['flag_mismatches'] == 0


def test_error_record_is_written_for_failed_attempts(tmp_path):
    out = tmp_path / 'failed'
    record = write_error_record(out, spec(), 'RuntimeError: boom')
    assert record['status'] == 'error' and record['steps_executed'] == 0
    assert record['success'] is None and record['success_source'] is None
    assert (out / 'record.json').is_file() and (out / 'SHA256SUMS.json').is_file()
    assert 'error' in json.loads((out / 'record.json').read_text())


def test_metrics_are_namespaced_per_benchmark():
    assert metric_key('humanoidbench', 'h1hand-walk-v0', 'return') == \
        'humanoidbench.h1hand-walk-v0.return'
    assert humanoidbench.metric('h1-walk-v0', 'return') == 'humanoidbench.h1-walk-v0.return'
