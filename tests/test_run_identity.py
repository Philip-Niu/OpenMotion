from __future__ import annotations

from types import SimpleNamespace

from openmotion.bench import run_identity as ri
from tools import run_figure1_batch as batch


def deployment(**overrides):
    value = {
        'deployment_id': 'unitree_g1_playground',
        'body_id': 'unitree_g1',
        'method': 'playground',
        'family': 'reward_driven_rl',
        'algorithm_id': 'playground_ppo_onnx',
        'checkpoint_sha256': 'a' * 64,
        'config_sha256': 'b' * 64,
        'model_sha256': 'c' * 64,
        'resources': [
            {'key': 'model', 'role': 'model', 'path': '/old/scene.xml',
             'sha256': 'd' * 64, 'size': 10},
            {'key': 'weights', 'role': 'policy_weights', 'path': '/old/g1.onnx',
             'sha256': 'e' * 64, 'size': 20},
        ],
    }
    value.update(overrides)
    return value


def protocol():
    return {'protocol_id': 'p', 'protocol_sha256': 'f' * 64, 'status': 'frozen'}


def test_deployment_identity_ignores_paths_but_not_bytes():
    first = ri.deployment_sha256(deployment())
    moved = deployment()
    moved['resources'][0]['path'] = '/new/scene.xml'
    moved['resources'][1]['path'] = '/new/g1.onnx'
    assert ri.deployment_sha256(moved) == first
    changed = deployment()
    changed['resources'][1]['sha256'] = '0' * 64
    assert ri.deployment_sha256(changed) != first


def test_key_is_bound_to_protocol_split_deployment_and_code():
    spec = {'split': 'validation', 'bodies': ['unitree_g1']}
    dep = deployment()
    a = ri.queue_identity(protocol(), 'validation', {'unitree_g1': dep}, spec)
    b = ri.queue_identity(dict(protocol(), protocol_sha256='1' * 64), 'validation',
                          {'unitree_g1': dep}, spec)
    c = ri.queue_identity(protocol(), 'test', {'unitree_g1': dep}, spec)
    d = ri.queue_identity(protocol(), 'validation',
                          {'unitree_g1': deployment(config_sha256='2' * 64)}, spec)
    keys = {
        ri.episode_key(a, dep['deployment_id'], 'flat_tracking', 1),
        ri.episode_key(b, dep['deployment_id'], 'flat_tracking', 1),
        ri.episode_key(c, dep['deployment_id'], 'flat_tracking', 1),
        ri.episode_key(d, dep['deployment_id'], 'flat_tracking', 1),
    }
    assert len(keys) == 4
    assert a['code_sha256'] and len(a['code_sha256']) == 64
    assert a['identity_sha256'] and len(a['identity_sha256']) == 64


def test_identity_is_stable_for_identical_inputs():
    spec = {'split': 'validation', 'bodies': ['unitree_g1']}
    dep = deployment()
    a = ri.queue_identity(protocol(), 'validation', {'unitree_g1': dep}, spec)
    b = ri.queue_identity(protocol(), 'validation', {'unitree_g1': dep}, spec)
    assert a == b


def test_formal_deployment_config_hash_is_not_a_placeholder():
    spec = SimpleNamespace(
        keyframe='knees_bent', reset_keyframe=None, action_scale=.5,
        obs_width=103, actions=29, phase='fixed', zero_first_two=False,
        native_sim_dt=.002,
    )
    ctrl = SimpleNamespace(robot_key='unitree_g1', spec=spec, control_hz=50.0,
                           provenance={'action_scale_override': None})
    digest = batch._playground_config_sha256(ctrl)
    assert len(digest) == 64 and digest != 'b' * 64
    assert batch._playground_config_sha256(ctrl) == digest
    ctrl.spec = SimpleNamespace(**{**vars(spec), 'action_scale': .6})
    assert batch._playground_config_sha256(ctrl) != digest
    classical = batch._classical_config_sha256('dcm', {'implementation': 'dcm'})
    assert len(classical) == 64 and classical != 'b' * 64
