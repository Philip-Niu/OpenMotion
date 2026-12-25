from __future__ import annotations

import pytest
import yaml

from tools import run_native_h1_queue as queue
from tools import run_unitree_h1_six_tasks as native


TASKS = ['flat_tracking', 'slope_traversal', 'step_traversal', 'rough_traversal',
         'stop_go', 'push_recovery']


def _fixture(tmp_path, monkeypatch):
    gym = tmp_path / 'gym'
    (gym / 'resources' / 'robots' / 'h1').mkdir(parents=True)
    for task in TASKS:
        (gym / 'resources' / 'robots' / 'h1' / f'scene_bench_{task}.xml').write_text(
            f'<mujoco model="{task}"/>', encoding='utf-8')
    policy = gym / 'policy.pt'
    policy.write_bytes(b'policy-bytes')
    config = {
        'policy_path': '{LEGGED_GYM_ROOT_DIR}/policy.pt',
        'simulation_dt': 0.002,
        'control_decimation': 10,
        'num_obs': 41,
        'num_actions': 10,
        'action_scale': 0.25,
        'cmd_scale': [2.0, 2.0, 0.25],
        'default_angles': [0.0] * 10,
        'kps': [100.0] * 10,
        'kds': [2.0] * 10,
    }
    config_path = gym / 'h1.yaml'
    config_path.write_text(yaml.safe_dump(config), encoding='utf-8')
    monkeypatch.setattr(native, 'GYM', gym)
    monkeypatch.setattr(native, 'CONFIG', config_path)
    monkeypatch.setattr(native, 'TASKS', {
        task: {'terrain': task, 'goal_H': 2.0} for task in TASKS
    })
    monkeypatch.setattr(native, 'COMMAND', 0.37)
    return policy


def test_h1_protocol_and_deployment_identity(tmp_path, monkeypatch):
    _fixture(tmp_path, monkeypatch)
    protocol = queue._protocol(TASKS, 20.0)
    assert protocol['protocol_id'] == 'native-h1-six-task-v1'
    assert len(protocol['protocol_sha256']) == 64
    assert queue._protocol(TASKS, 20.0) == protocol
    deployment = queue._deployment(TASKS)
    assert deployment['body_id'] == 'unitree_h1'
    assert deployment['backend'] == 'native_h1'
    assert deployment['policy_not_applicable'] is False
    assert len(deployment['checkpoint_sha256']) == 64
    assert len(deployment['config_sha256']) == 64
    assert len(deployment['model_sha256']) == 64
    assert len(deployment['resources']) == 7


def test_h1_queue_identity_resume_guard(tmp_path, monkeypatch):
    _fixture(tmp_path, monkeypatch)
    out = tmp_path / 'queue'
    out.mkdir()
    protocol = queue._protocol(TASKS, 20.0)
    deployment = queue._deployment(TASKS)
    spec = {'split': 'development', 'bodies': ['unitree_h1'], 'tasks': TASKS,
            'seeds': [8001], 'protocol': 'snapshot/protocol.json'}
    identity = queue.ri.queue_identity(protocol, 'development',
                                      {'unitree_h1': deployment}, spec)
    queue._write_snapshot(out, spec, protocol, deployment, identity)
    assert queue._existing_completed(out, identity) == set()
    changed = dict(identity)
    changed['identity_sha256'] = '0' * 64
    with pytest.raises(RuntimeError, match='identity changed'):
        queue._existing_completed(out, changed)
