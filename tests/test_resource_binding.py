"""Resource identity binding tests: declared bytes vs loaded resources."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from openmotion.bench import figure1_runner as runner
from openmotion.bench import resource_binding as rb


def _write(path: Path, payload: bytes) -> str:
    path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def test_bind_matching_file_and_reject_mutation(tmp_path):
    model = tmp_path / 'model.xml'
    digest = _write(model, b'<mujoco model="a"/>')
    dep = {'resources': [{'role': 'model', 'path': str(model), 'sha256': digest}],
           'policy_not_applicable': True}
    binding = rb.bind_deployment(dep, require=True)
    assert binding['matched'] is True
    assert binding['tree_sha256']
    _write(model, b'<mujoco model="b"/>')
    with pytest.raises(rb.ResourceRefusal):
        rb.bind_deployment(dep, require=True)


def test_formal_protocol_requires_resources():
    with pytest.raises(rb.ResourceRefusal):
        rb.bind_deployment({'resources': []}, require=True)


def test_loaded_resource_mismatch_is_refused_and_full_coverage_is_required():
    binding = {'required': True,
               'actual': [{'role': 'model', 'path': '/x/model.xml', 'sha256': 'a' * 64,
                           'size': 10},
                          {'role': 'policy', 'path': '/x/policy.onnx', 'sha256': 'b' * 64,
                           'size': 20}]}
    ok = rb.verify_loaded_resources(binding, {'resources': [
        {'role': 'model', 'sha256': 'a' * 64},
        {'role': 'policy', 'sha256': 'b' * 64}]})
    assert ok['matched'] is True
    assert ok['observed_roles'] == {'model': 'a' * 64, 'policy': 'b' * 64}
    assert ok['unobserved_roles'] == []
    # Partial coverage must be refused for a formal binding; it is not a success.
    with pytest.raises(rb.ResourceRefusal):
        rb.verify_loaded_resources(binding, {'resources': [
            {'role': 'model', 'sha256': 'a' * 64}]})
    with pytest.raises(rb.ResourceRefusal):
        rb.verify_loaded_resources(binding, {'resources': [
            {'role': 'model', 'sha256': 'c' * 64}]})
    # No loader record at all also cannot match.
    with pytest.raises(rb.ResourceRefusal):
        rb.verify_loaded_resources(binding, {})


def test_unrelated_correct_hash_is_not_a_valid_deployment(tmp_path):
    readme = tmp_path / 'readme'
    digest = _write(readme, b'not a model')
    dep = {'resources': [{'role': 'readme', 'path': str(readme), 'sha256': digest}],
           'family': 'reward_driven_rl'}
    with pytest.raises(rb.ResourceRefusal, match='model'):
        rb.bind_deployment(dep, require=True)


def test_policy_can_be_explicitly_not_applicable(tmp_path):
    model = tmp_path / 'model.xml'
    digest = _write(model, b'<mujoco/>')
    dep = {'resources': [{'role': 'model', 'path': str(model), 'sha256': digest}],
           'family': 'template_feedback', 'policy_not_applicable': True}
    binding = rb.bind_deployment(dep, require=True)
    assert binding['matched'] is True


def test_required_roles_are_checked_explicitly(tmp_path):
    model = tmp_path / 'model.xml'
    digest = _write(model, b'<mujoco/>')
    dep = {'resources': [{'role': 'model', 'path': str(model), 'sha256': digest}],
           'required_roles': ['model', 'policy']}
    with pytest.raises(rb.ResourceRefusal, match='required roles'):
        rb.bind_deployment(dep, require=True)


def test_protocol_requires_binding_before_any_physics(tmp_path):
    gates = {'max_tilt_rad': 0.8, 'max_lateral_H': 1.0, 'flat_min_speed_fraction': 0.5,
             'flat_relative_rmse': 0.45, 'flat_rmse_normalized': 0.45}
    tasks = {task: {'gates': dict(gates), 'duration_s': 20.0, 'goal_H': 2.0}
             for task in runner.c.TASKS}
    protocol = {'protocol_id': 'binding-test', 'status': 'frozen',
                'frozen_utc': '2026-11-26T10:00:00Z', 'tasks': tasks,
                'require_resource_binding': True}
    protocol['protocol_sha256'] = runner.c.canonical_protocol_digest(protocol)
    dep = {'deployment_id': 'd', 'body_id': 'unitree_g1', 'method': 'playground',
           'family': 'reward_driven_rl', 'checkpoint_sha256': 'a' * 64,
           'config_sha256': 'b' * 64, 'model_sha256': 'c' * 64}
    with pytest.raises(rb.ResourceRefusal):
        runner.run_episode(protocol, dep, 'flat_tracking', 1, 'test', tmp_path)
