from pathlib import Path
import numpy as np
from openmotion.bench.trace_evaluator import evaluate_trace


def test_trace_evaluator_uses_measured_arrays(tmp_path):
    time_s = np.arange(0.0, 20.01, 0.02)
    root = np.zeros((len(time_s), 3))
    root[:, 0] = 0.25 * time_s
    root[:, 2] = 1.0
    tilt = np.full(len(time_s), 0.05)
    contacts = np.zeros((len(time_s), 2), dtype=bool)
    for start in range(20, len(time_s) - 40, 80):
        contacts[start:start + 20, 0] = True
        contacts[start + 40:start + 60, 1] = True
    command = np.full(len(time_s), 0.25)
    path = tmp_path / 'trace.npz'
    np.savez_compressed(path, time_s=time_s, root=root, tilt=tilt,
                        contacts=contacts, applied_command=command)
    report = evaluate_trace(path, 1.0, 0.25)
    assert report['basic']['qualified_basic_walking'] is True
    assert report['flat_task']['passes_flat_task'] is True
    assert report['command_consumed'] is True
