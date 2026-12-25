import json
import numpy as np

from openmotion.bench.seed_policy import (
    get_seed_policy,
    seed_policy_digest,
    seed_policy_manifest,
    validate_seed_policy_binding,
)
from openmotion.cli import main
from openmotion.bench.reset import apply_stochastic_reset, reset_state_hash


class _FakeModel:
    njnt = 3
    # free, hinge, slide
    jnt_type = [0, 3, 2]
    jnt_qposadr = [0, 7, 8]


class _FakeData:
    def __init__(self):
        self.qpos = np.zeros(9)
        self.qvel = np.ones(8)
        self.mocap_pos = np.zeros((1, 3))
        self.mocap_quat = np.zeros((1, 4))


def test_stochastic_reset_is_seeded_and_hashable():
    first = _FakeData()
    second = _FakeData()
    metadata = apply_stochastic_reset(_FakeModel(), first, seed=1001, joint_noise_std_rad=.02)
    apply_stochastic_reset(_FakeModel(), second, seed=1001, joint_noise_std_rad=.02)
    assert metadata["mode"] == "stochastic_reset"
    assert metadata["disturbance"] == "none"
    assert reset_state_hash(first) == reset_state_hash(second)
    assert (first.qvel == 0).all()
    assert first.qpos[7] != 0 and first.qpos[8] != 0


def test_stochastic_reset_rejects_zero_noise_and_ball_joints():
    import pytest
    with pytest.raises(ValueError, match="joint_noise_std_rad"):
        apply_stochastic_reset(_FakeModel(), _FakeData(), seed=1, joint_noise_std_rad=0.)
    model = _FakeModel()
    model.jnt_type = [0, 1, 3]
    with pytest.raises(ValueError, match="ball joints"):
        apply_stochastic_reset(model, _FakeData(), seed=1, joint_noise_std_rad=.01)


def test_seed_policy_registry_is_stable():
    policy = get_seed_policy("deterministic_reset_v1")
    assert policy["status"] == "frozen"
    assert len(seed_policy_digest(policy)) == 64
    manifest = seed_policy_manifest()
    assert manifest["schema"] == "openmotion.seed_policy.v1"
    assert len(manifest["registry_sha256"]) == 64


def test_deterministic_binding_requires_trace_seed():
    report = validate_seed_policy_binding(
        "deterministic_reset_v1", seeds=[1001, 1002], trace_fields=["seed"],
        claim_class="replay_consistency",
    )
    assert report["status"] == "passed"
    failed = validate_seed_policy_binding("deterministic_reset_v1", seeds=[1001], trace_fields=[])
    assert failed["status"] == "failed"
    assert any("trace fields" in error for error in failed["errors"])


def test_planned_stochastic_policy_is_explicitly_incomplete():
    report = validate_seed_policy_binding(
        "stochastic_reset_v1", seeds=[1, 2, 3, 4, 5],
        trace_fields=["seed", "reset_state_hash"], claim_class="stochastic_multi_seed",
    )
    assert report["status"] == "passed"
    assert any("not frozen" in warning for warning in report["warnings"])


def test_seed_policy_cli_json_and_single_policy(capsys):
    assert main(["seed-policies", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema"] == "openmotion.seed_policy.v1"
    assert len(payload["policies"]) == 2
    assert main(["seed-policies", "--policy", "deterministic_reset_v1"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["policy_id"] == "deterministic_reset_v1"
