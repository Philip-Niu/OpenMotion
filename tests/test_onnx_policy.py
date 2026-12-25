import numpy as np
import pytest

from openmotion.policies.onnx import ObservationBlock, OnnxPolicyController, OnnxPolicySpec


class Meta:
    def __init__(self, name, shape, type="tensor(float)"): self.name, self.shape, self.type = name, shape, type


class Session:
    def __init__(self, *a, **k): self.calls = 0
    def get_inputs(self): return [Meta("obs", [1, 5])]
    def get_outputs(self): return [Meta("actions", [1, 2])]
    def run(self, names, feeds): self.calls += 1; return [np.array([[.2, -.1]], np.float32)]


def test_joint_mapping_raw_recurrence_and_rate_hold(monkeypatch):
    import onnxruntime
    monkeypatch.setattr(onnxruntime, "InferenceSession", Session)
    spec = OnnxPolicySpec("fake.onnx", ("j2", "j0"),
        (ObservationBlock("joint_pos_rel_home", 2), ObservationBlock("last_action", 2),
         ObservationBlock("command", 1)), 50, action_scale=.5, command_size=1)
    c = OnnxPolicyController(spec)
    robot = type("R", (), {"joint_names": ("j0", "j1", "j2"), "home": np.array([1., 2., 3.]), "dt": .005})()
    c.reset(robot); c.set_command([.7])
    obs = {"t": 0., "joint_pos_rel_home": np.array([10., 20., 30.])}
    assert np.allclose(c.assemble_observation(obs), [[30., 10., 0., 0., .7]])
    out = c.act(obs); assert np.allclose(out.offsets, [-.05, 0., .1])
    assert np.allclose(c.assemble_observation(obs), [[30., 10., .2, -.1, .7]])
    c.act({**obs, "t": .005}); assert c.session.calls == 1
    c.act({**obs, "t": .02}); assert c.session.calls == 2


def test_missing_declared_observation_fails(monkeypatch):
    import onnxruntime
    monkeypatch.setattr(onnxruntime, "InferenceSession", Session)
    spec = OnnxPolicySpec("x", ("j0", "j1"), (ObservationBlock("angular_velocity", 3),
        ObservationBlock("command", 2)), 50, command_size=2)
    c = OnnxPolicyController(spec)
    c.reset(type("R", (), {"joint_names": ("j0", "j1"), "home": np.zeros(2), "dt": .005})())
    with pytest.raises(KeyError, match="angular_velocity"): c.act({"t": 0.})


def test_absolute_output_converts_to_offsets(monkeypatch):
    import onnxruntime
    monkeypatch.setattr(onnxruntime, "InferenceSession", Session)
    spec = OnnxPolicySpec("fake.onnx", ("j2", "j0"), (ObservationBlock("x", 5),),
                          50, output_mode="absolute")
    c = OnnxPolicyController(spec)
    robot = type("R", (), {"joint_names": ("j0", "j1", "j2"),
                            "home": np.array([1., 2., 3.]), "dt": .005})()
    c.reset(robot)
    assert np.allclose(c.act({"t": 0., "x": np.zeros(5)}).offsets, [-1.1, 0., -2.8])


def test_reset_rejects_non_integral_rate_and_duplicate_joints(monkeypatch):
    import onnxruntime
    monkeypatch.setattr(onnxruntime, "InferenceSession", Session)
    spec = OnnxPolicySpec("fake.onnx", ("j0", "j1"), (ObservationBlock("x", 5),), 50)
    c = OnnxPolicyController(spec)
    bad_rate = type("R", (), {"joint_names": ("j0", "j1"), "home": np.zeros(2), "dt": .003})()
    with pytest.raises(ValueError, match="integer multiple"): c.reset(bad_rate)
    duplicate = type("R", (), {"joint_names": ("j0", "j0"), "home": np.zeros(2), "dt": .005})()
    with pytest.raises(ValueError, match="duplicate"): c.reset(duplicate)


def test_nonfinite_observation_rejected(monkeypatch):
    import onnxruntime
    monkeypatch.setattr(onnxruntime, "InferenceSession", Session)
    c = OnnxPolicyController(OnnxPolicySpec("fake.onnx", ("j0", "j1"),
        (ObservationBlock("x", 5),), 50))
    c.reset(type("R", (), {"joint_names": ("j0", "j1"), "home": np.zeros(2), "dt": .005})())
    with pytest.raises(ValueError, match="non-finite"): c.act({"t": 0., "x": [0, 0, np.nan, 0, 0]})


def test_absolute_joint_pos_is_reordered_by_default(monkeypatch):
    import onnxruntime
    monkeypatch.setattr(onnxruntime, "InferenceSession", Session)
    c = OnnxPolicyController(OnnxPolicySpec("fake.onnx", ("j2", "j0"),
        (ObservationBlock("joint_pos", 2), ObservationBlock("x", 3)), 50))
    robot = type("R", (), {"joint_names": ("j0", "j1", "j2"),
                            "home": np.zeros(3), "dt": .005})()
    c.reset(robot)
    actual = c.assemble_observation({"joint_pos": [10., 20., 30.], "x": [1., 2., 3.]})
    assert np.allclose(actual, [[30., 10., 1., 2., 3.]])


def test_custom_joint_field_can_opt_in_and_explicit_false_preserves_vector(monkeypatch):
    import onnxruntime
    monkeypatch.setattr(onnxruntime, "InferenceSession", Session)
    spec = OnnxPolicySpec("fake.onnx", ("j2", "j0"), (
        ObservationBlock("joint_torque", 2, joint_ordered=True),
        ObservationBlock("joint_vel", 3, joint_ordered=False)), 50)
    c = OnnxPolicyController(spec)
    robot = type("R", (), {"joint_names": ("j0", "j1", "j2"),
                            "home": np.zeros(3), "dt": .005})()
    c.reset(robot)
    actual = c.assemble_observation({"joint_torque": [1., 2., 3.], "joint_vel": [4., 5., 6.]})
    assert np.allclose(actual, [[3., 1., 4., 5., 6.]])
