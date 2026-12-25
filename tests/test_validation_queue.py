from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from openmotion.bench import run_identity as ri
from openmotion.bench import trace_v2
from tools import run_validation_queue as queue


def _sha(array) -> str:
    return hashlib.sha256(np.asarray(array, dtype=float).tobytes()).hexdigest()


def _deployment():
    return {
        'deployment_id': 'unitree_g1_playground',
        'body_id': 'unitree_g1',
        'method': 'playground',
        'family': 'reward_driven_rl',
        'algorithm_id': 'playground_ppo_onnx',
        'checkpoint_sha256': 'a' * 64,
        'config_sha256': 'b' * 64,
        'model_sha256': 'c' * 64,
        'resources': [
            {'key': 'model', 'role': 'model', 'path': '/m/scene.xml',
             'sha256': 'd' * 64, 'size': 1},
        ],
    }


def _protocol():
    return {
        'protocol_id': 'queue-test',
        'protocol_sha256': 'f' * 64,
        'status': 'frozen',
        'frozen_utc': '2026-11-30T00:00:00Z',
        'tasks': {'flat_tracking': {'gates': {}, 'duration_s': 20.0, 'goal_H': 2.0}},
    }


def _identity(protocol, split='validation', dep=None, spec=None):
    return ri.queue_identity(protocol, split, {'unitree_g1': dep or _deployment()},
                             spec or {'split': split, 'bodies': ['unitree_g1']})


def _trace(path: Path, protocol, dep, identity, split, seed, success=True):
    n = 4
    qpos = np.zeros((n, 7), dtype=float)
    qvel = np.zeros((n, 6), dtype=float)
    initial_qpos = np.zeros(7, dtype=float)
    initial_qvel = np.zeros(6, dtype=float)
    arrays = {
        'time_s': np.arange(n) * 0.02,
        'control_step': np.arange(n),
        'physics_step': np.arange(n) * 10,
        'root': np.zeros((n, 3)),
        'quat_wxyz': np.tile([1.0, 0.0, 0.0, 0.0], (n, 1)),
        'qpos': qpos,
        'qvel': qvel,
        'requested_command': np.tile([1.0, 0.0, 0.0], (n, 1)),
        'applied_command': np.tile([1.0, 0.0, 0.0], (n, 1)),
        'consumed_command': np.tile([1.0, 0.0, 0.0], (n, 1)),
        'action': np.zeros((n, 2)),
        'contacts': np.zeros((n, 2), dtype=bool),
        'termination_flags': np.zeros((n, 1), dtype=bool),
        'initial_qpos': initial_qpos,
        'initial_qvel': initial_qvel,
    }
    metadata = {
        'task_id': 'flat_tracking',
        'deployment_id': dep['deployment_id'],
        'episode_id': 'e',
        'control_dt_s': 0.02,
        'physics_dt_s': 0.002,
        'horizon_s': 20.0,
        'initial_qpos_sha256': _sha(initial_qpos),
        'initial_qvel_sha256': _sha(initial_qvel),
        'protocol_sha256': protocol['protocol_sha256'],
        'deployment_sha256': ri.deployment_sha256(dep),
        'code_sha256': identity['code_sha256'],
        'split': split,
        'reset_seed': seed,
    }
    trace_v2.write_trace_v2(path, arrays, metadata)
    return {
        'deployment_id': dep['deployment_id'],
        'body_id': dep['body_id'],
        'task_id': 'flat_tracking',
        'reset_seed': seed,
        'execution_status': 'completed',
        'run_status': 'completed',
        'contract_task_success': bool(success),
        'trace_v2_uri': str(path),
        'initial_state': {'qpos_sha256': _sha(initial_qpos),
                          'qvel_sha256': _sha(initial_qvel)},
    }


def _row(identity, protocol, split, seed, dep, trace_row):
    key = ri.episode_key(identity, dep['deployment_id'], 'flat_tracking', seed)
    return {
        'key': key,
        'protocol_sha256': protocol['protocol_sha256'],
        'split': split,
        'code_sha256': identity['code_sha256'],
        'deployment_sha256': ri.deployment_sha256(dep),
        'deployment_id': dep['deployment_id'],
        'task_id': 'flat_tracking',
        'reset_seed': seed,
        **trace_row,
    }


def test_completed_keys_requires_identity_and_valid_trace(tmp_path):
    protocol, dep = _protocol(), _deployment()
    identity = _identity(protocol, dep=dep)
    trace_path = tmp_path / 'trace.v2.npz'
    trace_row = _trace(trace_path, protocol, dep, identity, 'validation', 1)
    row = _row(identity, protocol, 'validation', 1, dep, trace_row)
    planned = {row['key']}
    deps = {dep['deployment_id']: ri.deployment_sha256(dep)}
    rows = tmp_path / 'episodes.jsonl'
    rows.write_text(json.dumps(row) + '\n', encoding='utf-8')
    audit = queue.completed_keys(rows, identity, 'validation', planned, deps)
    assert audit['completed'] == {row['key']}
    assert audit['invalid_rows'] == 0

    # A non-empty URI is not enough: corrupting trace identity invalidates the row.
    with np.load(trace_path, allow_pickle=False) as old:
        arrays = {k: old[k] for k in old.files if k in trace_v2.REQUIRED_ARRAYS}
        metadata = {k: old[k] for k in old.files if k in trace_v2.REQUIRED_METADATA}
    metadata['protocol_sha256'] = np.asarray('0' * 64)
    trace_v2.write_trace_v2(trace_path, arrays, metadata)
    audit = queue.completed_keys(rows, identity, 'validation', planned, deps)
    assert not audit['completed']
    assert audit['invalid_rows'] == 1


def test_failed_attempt_and_duplicate_are_not_completed(tmp_path):
    protocol, dep = _protocol(), _deployment()
    identity = _identity(protocol, dep=dep)
    trace_path = tmp_path / 'trace.v2.npz'
    trace_row = _trace(trace_path, protocol, dep, identity, 'validation', 1)
    row = _row(identity, protocol, 'validation', 1, dep, trace_row)
    planned = {row['key']}
    deps = {dep['deployment_id']: ri.deployment_sha256(dep)}
    failed = dict(row)
    failed['execution_status'] = 'infrastructure_error'
    rows = tmp_path / 'episodes.jsonl'
    rows.write_text(json.dumps(failed) + '\n', encoding='utf-8')
    audit = queue.completed_keys(rows, identity, 'validation', planned, deps)
    assert not audit['completed']
    assert audit['invalid_rows'] == 1

    rows.write_text(json.dumps(row) + '\n' + json.dumps(row) + '\n', encoding='utf-8')
    audit = queue.completed_keys(rows, identity, 'validation', planned, deps)
    assert audit['completed'] == {row['key']}
    assert audit['invalid_rows'] == 0
    assert audit['duplicate_rows'] == 1


def test_formal_split_requires_freeze_gate():
    with pytest.raises(queue.QueueRefusal):
        queue._enforce_freeze_gate({'status': 'ready_not_started'}, 'validation')
    queue._enforce_freeze_gate({'status': 'frozen', 'freeze': {
        'protocol_frozen': True, 'candidates_frozen': True,
        'family_coverage_open': True}}, 'validation')
    with pytest.raises(queue.QueueRefusal):
        queue._enforce_freeze_gate({'status': 'frozen', 'freeze': {
            'protocol_frozen': True, 'candidates_frozen': True,
            'family_coverage_open': True}}, 'test')


def test_snapshot_refuses_identity_drift(tmp_path):
    protocol, dep = _protocol(), _deployment()
    spec = {'split': 'validation', 'bodies': ['unitree_g1'], 'protocol': str(tmp_path / 'p.json')}
    spec_path = tmp_path / 'spec.json'
    protocol_path = tmp_path / 'p.json'
    spec_path.write_text(json.dumps(spec), encoding='utf-8')
    protocol_path.write_text(json.dumps(protocol), encoding='utf-8')
    out = tmp_path / 'queue'
    queue._snapshot(out, spec_path, protocol_path, {'unitree_g1': dep}, spec, protocol, 'validation')
    changed = dict(protocol)
    changed['protocol_sha256'] = '1' * 64
    protocol_path.write_text(json.dumps(changed), encoding='utf-8')
    with pytest.raises(queue.QueueRefusal):
        queue._snapshot(out, spec_path, protocol_path, {'unitree_g1': dep}, spec, changed, 'validation')


class _FakeRunner:
    def __init__(self):
        self.calls = 0

    def run_episode(self, protocol, dep, task, seed, split, outdir):
        self.calls += 1
        outdir = Path(outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        trace_path = outdir / 'trace.v2.npz'
        identity = _identity(protocol, split, dep=dep, spec={'split': split, 'bodies': ['unitree_g1']})
        trace_row = _trace(trace_path, protocol, dep, identity, split, seed)
        return {
            'run_status': 'completed',
            'contract_task_success': True,
            'deployment_sha256': ri.deployment_sha256(dep),
            'trace_v2_uri': str(trace_path),
            **{k: trace_row[k] for k in ('initial_state',)},
        }


def test_queue_resumes_only_valid_completed_rows(tmp_path, monkeypatch):
    protocol, dep = _protocol(), _deployment()
    spec = {'split': 'validation', 'bodies': ['unitree_g1'],
            'tasks': ['flat_tracking'], 'seeds': [1],
            'protocol': str(tmp_path / 'p.json'), 'method': 'playground'}
    (tmp_path / 'spec.json').write_text(json.dumps(spec), encoding='utf-8')
    (tmp_path / 'p.json').write_text(json.dumps(protocol), encoding='utf-8')
    monkeypatch.setattr(queue, '_deployments', lambda _spec: {'unitree_g1': dep})
    # The formal split gate must be supplied explicitly.
    with pytest.raises(queue.QueueRefusal):
        queue.run_queue(tmp_path / 'spec.json', tmp_path / 'out', runner_module=_FakeRunner())
    spec['status'] = 'frozen'
    spec['freeze'] = {'protocol_frozen': True, 'candidates_frozen': True,
                      'family_coverage_open': True}
    (tmp_path / 'spec.json').write_text(json.dumps(spec), encoding='utf-8')
    fake = _FakeRunner()
    summary = queue.run_queue(tmp_path / 'spec.json', tmp_path / 'out', runner_module=fake)
    assert summary['completed_total'] == 1
    assert summary['new_episodes'] == 1
    assert fake.calls == 1
    summary = queue.run_queue(tmp_path / 'spec.json', tmp_path / 'out', runner_module=fake)
    assert summary['new_episodes'] == 0
    assert summary['completed_total'] == 1
    assert fake.calls == 1
