from __future__ import annotations

from pathlib import Path

import pytest

from tools import run_native_six_queue as native_queue
from tools import run_cassie_native_six_tasks as native


TASKS = ['flat_tracking', 'slope_traversal', 'step_traversal', 'rough_traversal',
         'stop_go', 'push_recovery']


def test_native_protocol_and_deployment_identity(tmp_path, monkeypatch):
    source = tmp_path / 'cassie_source'
    (source / 'cassie' / 'cassiemujoco').mkdir(parents=True)
    for task in TASKS:
        (source / 'cassie' / 'cassiemujoco' / f'cassie_bench_{task}.xml').write_text(
            f'<mujoco model="{task}"/>', encoding='utf-8')
    actor = tmp_path / 'actor.pt'
    actor.write_bytes(b'actor-bytes')
    monkeypatch.setattr(native, 'SOURCE', source)
    monkeypatch.setattr(native, 'TASKS', {
        task: {'terrain': task, 'goal_H': 2.0} for task in TASKS
    })
    protocol = native_queue._protocol(TASKS, 20.0)
    assert protocol['protocol_id'] == 'native-cassie-six-task-v1'
    assert len(protocol['protocol_sha256']) == 64
    assert native_queue._protocol(TASKS, 20.0) == protocol
    deployment = native_queue._deployment(actor, TASKS)
    assert deployment['body_id'] == 'agility_cassie'
    assert deployment['backend'] == 'native_cassie'
    assert len(deployment['checkpoint_sha256']) == 64
    assert len(deployment['config_sha256']) == 64
    assert len(deployment['model_sha256']) == 64
    assert len(deployment['resources']) == 7
    assert deployment['config_sha256'] != 'b' * 64


def test_native_queue_identity_refuses_drift(tmp_path, monkeypatch):
    source = tmp_path / 'cassie_source'
    (source / 'cassie' / 'cassiemujoco').mkdir(parents=True)
    for task in TASKS:
        (source / 'cassie' / 'cassiemujoco' / f'cassie_bench_{task}.xml').write_text(
            f'<mujoco model="{task}"/>', encoding='utf-8')
    actor = tmp_path / 'actor.pt'
    actor.write_bytes(b'actor-bytes')
    monkeypatch.setattr(native, 'SOURCE', source)
    monkeypatch.setattr(native, 'TASKS', {
        task: {'terrain': task, 'goal_H': 2.0} for task in TASKS
    })
    out = tmp_path / 'queue'
    out.mkdir()
    protocol = native_queue._protocol(TASKS, 20.0)
    deployment = native_queue._deployment(actor, TASKS)
    spec = {'split': 'development', 'bodies': ['agility_cassie'],
            'tasks': TASKS, 'seeds': [8001], 'protocol': 'snapshot/protocol.json'}
    identity = native_queue.ri.queue_identity(protocol, 'development',
                                             {'agility_cassie': deployment}, spec)
    native_queue._write_snapshot(out, spec, protocol, deployment, identity)
    # No completed rows yet; the same identity is accepted.
    assert native_queue._existing_completed(out, identity) == set()
    changed = dict(identity)
    changed['identity_sha256'] = '0' * 64
    with pytest.raises(RuntimeError, match='identity changed'):
        native_queue._existing_completed(out, changed)
