"""General API contracts, plugin boundaries, and complete experiment accounting."""
from types import SimpleNamespace

import numpy as np
import pytest

from openmotion.runtime import (JointCommand, RobotSession, UnsupportedController,
                                make_controller, register_controller, resolve_model)


@pytest.fixture
def model(tmp_path):
    path = tmp_path / "robot.xml"
    path.write_text('''<mujoco><option timestep="0.002" gravity="0 0 0"/>
    <worldbody><geom type="plane" size="2 2 .1"/>
    <body name="base" pos="0 0 .5"><freejoint/>
      <geom type="sphere" size=".04" mass="1"/>
      <body name="left_foot" pos="0 .05 -.3"><joint name="left_knee" range="-1 1"/>
        <geom type="box" size=".04 .02 .01" mass=".1"/></body>
      <body name="right_foot" pos="0 -.05 -.3"><joint name="right_knee" range="-1 1"/>
        <geom type="box" size=".04 .02 .01" mass=".1"/></body>
    </body></worldbody>
    <actuator><position joint="left_knee" kp="10"/><position joint="right_knee" kp="10"/></actuator>
    </mujoco>''', encoding="utf8")
    return path


def test_unavailable_method_never_uses_a_placeholder():
    with pytest.raises(UnsupportedController, match="no runtime adapter"):
        make_controller("ppo")


def test_explicit_model_accepts_new_robot_without_catalog_edit(model):
    assert resolve_model("my_new_robot", model_path=model) == model
    robot = RobotSession(model, name="my_new_robot", settle_time=0)
    obs = robot.reset()
    assert obs["joint_pos_rel_home"].shape == (2,)
    assert robot.joint_names == ("left_knee", "right_knee")
    following = robot.step(JointCommand(np.zeros(2), robot.joint_names))
    assert following["t"] == pytest.approx(robot.dt)


def test_command_order_shape_and_finiteness_are_enforced(model):
    robot = RobotSession(model, settle_time=0)
    robot.reset()
    with pytest.raises(ValueError, match="order"):
        robot.step(JointCommand(np.zeros(2), robot.joint_names[::-1]))
    with pytest.raises(ValueError, match="shape"):
        robot.step(JointCommand(np.zeros(3), robot.joint_names))
    with pytest.raises(ValueError, match="finite"):
        robot.step(JointCommand(np.array([np.nan, 0]), robot.joint_names))


def test_seeded_joint_noise_is_reproducible(model):
    robot = RobotSession(model, settle_time=0)
    a = robot.reset(seed=1, joint_noise_std=.05)["joint_pos"].copy()
    b = robot.reset(seed=1, joint_noise_std=.05)["joint_pos"].copy()
    c = robot.reset(seed=2, joint_noise_std=.05)["joint_pos"].copy()
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_relative_home_command_is_converted_once():
    robot = object.__new__(RobotSession)
    robot.home = np.array([.4, -.3])
    robot.joint_names = ("a", "b")
    captured = []
    robot.env = SimpleNamespace(
        model=SimpleNamespace(actuator_trnid=np.array([[0, 0], [1, 0]]),
                              jnt_limited=np.zeros(2, dtype=bool)),
        set_joint_target=lambda q: captured.append(q.copy()), step=lambda: None)
    robot.observe = lambda: {}
    robot.step(JointCommand(np.array([.1, .2]), robot.joint_names))
    assert np.allclose(captured[0], [.5, -.1])


def test_external_controller_plugin_runs_without_core_changes(model):
    class Hold:
        def reset(self, robot):
            self.robot = robot
        def act(self, observation):
            return JointCommand(np.zeros_like(self.robot.home), self.robot.joint_names)
    register_controller("test_plugin_hold", Hold, description="Test extension")
    with pytest.raises(ValueError, match="already"):
        register_controller("test_plugin_hold", Hold, description="Duplicate")
    robot = RobotSession(model, settle_time=0)
    obs = robot.reset()
    controller = make_controller("test_plugin_hold")
    controller.reset(robot)
    robot.step(controller.act(obs))


def test_experiment_keeps_failed_rows_and_does_not_overwrite(model, tmp_path):
    from openmotion.experiments import run_experiment
    config = {"schema_version": 1, "robots": [{"id": "custom", "model_path": str(model)}],
              "controllers": [{"id": "stand"}, {"id": "not_implemented"}],
              "simulation": {"dt": .005, "settle_time": 0},
              "evaluation": {"duration_s": .02, "seeds": [1, 2], "task": "stand"}}
    destination = tmp_path / "results"
    result = run_experiment(config, destination)
    assert result["runs"] == 4
    failed = result["groups"][1]
    assert failed["requested"] == 2 and failed["errors"] == 2
    assert failed["success_rate_requested"] == 0
    assert (destination / "runs.jsonl").read_text().count("\n") == 4
    with pytest.raises(FileExistsError):
        run_experiment(config, destination)


def test_unknown_config_keys_and_fractional_intervals_fail(tmp_path):
    from openmotion.experiments import load_config
    path = tmp_path / "config.yaml"
    path.write_text("schema_version: 1\nrobots: [{id: a}]\ncontrollers: [{id: b}]\nunexpected: true\n")
    with pytest.raises(ValueError, match="Unknown config"):
        load_config(path)
    path.write_text("schema_version: 1\nrobots: [{id: a}]\ncontrollers: [{id: b}]\nevaluation: {duration_s: 0.012}\n")
    with pytest.raises(ValueError, match="integer multiple"):
        load_config(path)


def test_experiment_api_rejects_duplicate_ids_before_writing(tmp_path):
    from openmotion.experiments import run_experiment
    config = {"schema_version": 1, "robots": [{"id": "a"}, {"id": "a"}],
              "controllers": [{"id": "stand"}]}
    with pytest.raises(ValueError, match="Duplicate"):
        run_experiment(config, tmp_path / "invalid")
    assert not (tmp_path / "invalid").exists()


def test_angular_velocity_uses_local_body_frame(model):
    robot = RobotSession(model, settle_time=0)
    robot.reset()
    robot.env.data.qvel[3:6] = [0.1, -0.2, 0.3]
    robot.env.mujoco.mj_forward(robot.env.model, robot.env.data)
    assert np.allclose(robot.observe()["angular_velocity"], [.1, -.2, .3])


def test_nested_config_typos_are_rejected():
    from openmotion.experiments import validate_config
    config = {"schema_version": 1, "robots": [{"id": "a"}], "controllers": [{"id": "stand"}],
              "evaluation": {"duration": 10}}
    with pytest.raises(ValueError, match="evaluation"):
        validate_config(config)


def test_compiled_model_hash_captures_included_physics(model):
    from openmotion.experiments import compiled_model_sha256
    robot = RobotSession(model, settle_time=0)
    before = compiled_model_sha256(robot)
    assert before == compiled_model_sha256(robot)
    robot.env.model.body_mass[1] *= 1.1
    assert before != compiled_model_sha256(robot)
