"""CPU checks for information masking and factorial isolation; no environment stepping."""
from pathlib import Path
import json
import math
import pytest
torch = pytest.importorskip("torch")
from openmotion.training.recipe_study import build_configs, canonical, diff_paths, masked_height_scan

SPEC = json.loads((Path(__file__).parents[1] / 'examples/training/recipe_study_g1_v1.json').read_text())


def test_blind_scan_is_zero_with_equal_shape(monkeypatch):
    from mjlab.envs import mdp
    measured = torch.arange(374, dtype=torch.float32).reshape(2, 187)
    monkeypatch.setattr(mdp, 'height_scan', lambda *a, **k: measured)
    blind = masked_height_scan(None, sensor_name='terrain_scan')
    assert blind.shape == measured.shape
    assert torch.count_nonzero(blind) == 0


def test_factorial_keeps_critic_dynamics_objective_and_capacity():
    base, agent = build_configs('flat', 'blind', 3101, SPEC)
    for terrain in ('flat', 'mixed'):
        for perception in ('blind', 'height_aware'):
            env, other = build_configs(terrain, perception, 3101, SPEC)
            for field in ('rewards', 'terminations', 'commands', 'sim', 'decimation', 'actions', 'events', 'curriculum'):
                assert canonical(getattr(base, field)) == canonical(getattr(env, field))
            assert canonical(base.observations['critic']) == canonical(env.observations['critic'])
            assert canonical(agent.actor) == canonical(other.actor)
            assert canonical(agent.critic) == canonical(other.critic)
            assert canonical(agent.algorithm) == canonical(other.algorithm)
            assert env.observations['actor'].terms['height_scan'].noise is None
            assert canonical(base.scene.sensors) == canonical(env.scene.sensors)
            assert canonical(base.scene.entities) == canonical(env.scene.entities)
            expected_iterations = math.ceil(
                SPEC['proposed_env_steps'] /
                (base.scene.num_envs * agent.num_steps_per_env))
            assert other.max_iterations == expected_iterations
