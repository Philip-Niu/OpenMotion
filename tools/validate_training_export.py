"""Validate the training pilot export: ONNX loads, inference is finite, configs captured."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

RUN = Path(__file__).resolve().parents[1] / 'logs/rsl_rl/fourier_n1_velocity/2026-11-26_18-59-59_fourier_n1_flat_pilot120'


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    import onnxruntime as ort
    onnx_path = RUN / '2026-11-26_18-59-59_fourier_n1_flat_pilot120.onnx'
    session = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
    inputs = session.get_inputs()
    outputs = session.get_outputs()
    shape = [d if isinstance(d, int) else 1 for d in inputs[0].shape]
    x = np.zeros(shape, dtype=np.float32)
    y = session.run([outputs[0].name], {inputs[0].name: x})[0]
    result = {
        'schema': 'openmotion.training_pilot.v1',
        'run_dir': str(RUN),
        'onnx_path': str(onnx_path),
        'onnx_sha256': sha(onnx_path),
        'onnx_input_shape': list(inputs[0].shape),
        'onnx_output_shape': list(y.shape),
        'onnx_inference_finite': bool(np.isfinite(y).all()),
        'onnx_inference_mean_abs': float(np.abs(y).mean()),
        'checkpoints': {p.name: sha(p) for p in sorted(RUN.glob('model_*.pt'))},
        'params': {p.name: sha(p) for p in sorted((RUN / 'params').glob('*.yaml'))},
        'tensorboard_events_sha256': sha(next(RUN.glob('events.out.tfevents.*'))),
        'training': {
            'envs': 64, 'iterations': 120, 'save_interval': 50,
            'wall_s_from_log': 42.0,
            'iteration_time_s': 0.34,
            'env_steps_per_second_estimate': 64 * 24 / 0.34,
            'mean_reward_final': -1.37, 'mean_episode_length_final': 10.08,
        },
        'config_files': {'agent': 'params/agent.yaml', 'env': 'params/env.yaml'},
        'note': 'pilot only (120 iterations, 64 envs); not a trained policy claim',
    }
    path = RUN.parent / 'pilot_validation.json'
    path.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
