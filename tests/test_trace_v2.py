import hashlib
import numpy as np
import pytest
from openmotion.bench.trace_v2 import REQUIRED_ARRAYS, REQUIRED_METADATA, write_trace_v2, validate_trace_v2
from openmotion.bench.trace_evaluator_v2 import evaluate_trace_v2


def _fixture(tmp_path):
    n = 4
    arrays = {
        'time_s': np.arange(n) * 0.02,
        'control_step': np.arange(n),
        'physics_step': np.arange(n) * 4,
        'root': np.zeros((n, 3)),
        'quat_wxyz': np.tile([1.0, 0.0, 0.0, 0.0], (n, 1)),
        'qpos': np.zeros((n, 7)),
        'qvel': np.zeros((n, 6)),
        'requested_command': np.full((n, 3), 0.2),
        'applied_command': np.full((n, 3), 0.2),
        'consumed_command': np.full((n, 3), 0.2),
        'action': np.zeros((n, 6)),
        'contacts': np.zeros((n, 2), dtype=bool),
        'termination_flags': np.zeros((n, 1), dtype=bool),
        'initial_qpos': np.array([0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]),
        'initial_qvel': np.zeros(6),
    }
    metadata = {'task_id': 'flat_tracking', 'deployment_id': 'synthetic',
                'episode_id': 'e0', 'control_dt_s': 0.02, 'physics_dt_s': 0.002,
                'horizon_s': 20.0}
    metadata.update({'initial_qpos_sha256': hashlib.sha256(
        np.array([0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]).tobytes()).hexdigest(),
                     'initial_qvel_sha256': hashlib.sha256(np.zeros(6).tobytes()).hexdigest()})
    return arrays, metadata


def test_trace_v2_positive_and_nonmonotonic_negative(tmp_path):
    arrays, metadata = _fixture(tmp_path)
    path = write_trace_v2(tmp_path / 'trace.npz', arrays, metadata)
    assert validate_trace_v2(path)['ok'] is True
    bad = dict(arrays)
    bad['time_s'] = np.array([0.0, 0.02, 0.01, 0.06])
    path = write_trace_v2(tmp_path / 'bad.npz', bad, metadata)
    report = validate_trace_v2(path)
    assert report['ok'] is False
    assert any('increasing' in p for p in report['problems'])


def test_trace_v2_missing_field_is_rejected(tmp_path):
    arrays, metadata = _fixture(tmp_path)
    arrays.pop('consumed_command')
    with pytest.raises(ValueError):
        write_trace_v2(tmp_path / 'missing.npz', arrays, metadata)


def test_trace_v2_evaluator_uses_measured_arrays(tmp_path):
    arrays, metadata = _fixture(tmp_path)
    path = write_trace_v2(tmp_path / 'trace.npz', arrays, metadata)
    report = evaluate_trace_v2(path)
    assert report['ok'] is True
    assert report['command_consumed'] is True
    assert report['flat_task']['duration_ok'] is False  # 4 samples at 0.02 s

