"""Schema-2 contribution experiment integration tests."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from openmotion.experiments import load_config, run_experiment, validate_config
from openmotion.runtime import list_controllers
from openmotion.tasks import task_ids

ROOT = Path(__file__).resolve().parents[1]
BODY = ROOT / "examples/general/body_contribution/motor_pd_example.yaml"


@pytest.fixture(autouse=True)
def restore_contribution_state():
    import sys
    from openmotion import plugins, runtime, tasks
    controllers = dict(runtime._CONTROLLERS)
    task_snapshot = tasks.snapshot_tasks()
    cache = dict(plugins._PLUGIN_CACHE)
    modules = set(sys.modules)
    yield
    runtime._CONTROLLERS.clear()
    runtime._CONTROLLERS.update(controllers)
    tasks.restore_tasks(task_snapshot)
    plugins._PLUGIN_CACHE.clear()
    plugins._PLUGIN_CACHE.update(cache)
    for name in set(sys.modules) - modules:
        if name.startswith("openmotion_external_"):
            sys.modules.pop(name, None)

CONTRIBUTION_PLUGIN = r'''
import math

import numpy as np

from openmotion.runtime import JointCommand, register_controller
from openmotion.tasks import (
    CommandField,
    StepMonitor,
    TaskEvaluation,
    TaskSpec,
    register_task,
)


class CommandSineController:
    capabilities = frozenset({"task_command"})
    task_command_fields = {"amplitude_rad": "rad"}

    def reset(self, robot):
        self.robot = robot
        self.targets = []

    def act(self, observation):
        amplitude = float(observation["task_command"]["amplitude_rad"])
        self.targets.append(amplitude)
        offsets = np.zeros_like(self.robot.home)
        offsets[0] = amplitude
        return JointCommand(offsets, self.robot.joint_names)


class WrongUnitController(CommandSineController):
    task_command_fields = {"amplitude_rad": "m"}


class MissingFieldController(CommandSineController):
    task_command_fields = {"unrelated_field": "rad"}


class BadActionController(CommandSineController):
    def act(self, observation):
        offsets = np.zeros_like(self.robot.home)
        offsets[0] = float("nan")
        return JointCommand(offsets, self.robot.joint_names)


class SweepTask:
    def __init__(self, *, success_steps=3, bad_command_step=None, bad_metrics=False):
        self.success_steps = int(success_steps)
        self.bad_command_step = bad_command_step
        self.bad_metrics = bool(bad_metrics)
        self.initial = None
        self.max_delta = 0.0
        self.command_calls = 0

    def reset(self, robot, observation):
        self.initial = np.asarray(observation["joint_pos"], dtype=float).copy()
        self.max_delta = 0.0
        self.command_calls = 0

    def commands(self, observation, step):
        self.command_calls += 1
        if self.bad_command_step is not None and step >= int(self.bad_command_step):
            return {"amplitude_rad": float("nan")}
        return {"amplitude_rad": 0.05 + 0.01 * step}

    def monitor(self, observation, step):
        delta = np.abs(np.asarray(observation["joint_pos"], dtype=float) - self.initial)
        self.max_delta = max(self.max_delta, float(delta.max()))
        if step >= self.success_steps:
            return StepMonitor(True, True, "swept")
        return None

    def finalize(self, robot, observation, *, terminal_reason, steps, horizon_steps):
        metrics = {
            "max_abs_joint_delta_rad": self.max_delta,
            "command_count": self.command_calls,
            "steps": steps,
            "horizon_steps": horizon_steps,
            "terminal_reason": terminal_reason,
        }
        if self.bad_metrics:
            metrics["bad_metric"] = float("nan")
        success = terminal_reason == "task_success"
        return TaskEvaluation(success=success, metrics=metrics,
                              reason="swept" if success else "")


def sweep_factory(**parameters):
    return SweepTask(**parameters)


register_controller("cmd_sine", CommandSineController,
                    description="test command consumer")
register_controller("cmd_wrong_unit", WrongUnitController,
                    description="test incompatible unit")
register_controller("cmd_missing_field", MissingFieldController,
                    description="test incompatible field set")
register_controller("cmd_bad_action", BadActionController,
                    description="test rejected first action")
register_task(TaskSpec(
    task_id="sweep_task",
    factory=sweep_factory,
    description="Vary a command over time and terminate after a few steps.",
    command_fields=(CommandField("amplitude_rad", "rad", "test amplitude"),),
    required_capabilities=("task_command",),
    declared_parameters=("success_steps", "bad_command_step", "bad_metrics"),
))
'''

MINIMAL_MODEL = """<mujoco><option timestep="0.002" gravity="0 0 0"/>
    <worldbody><geom type="plane" size="2 2 .1"/>
    <body name="base" pos="0 0 .5"><freejoint/>
      <geom type="sphere" size=".04" mass="1"/>
      <body name="left_foot" pos="0 .05 -.3"><joint name="left_knee" range="-1 1"/>
        <geom type="box" size=".04 .02 .01" mass=".1"/></body>
      <body name="right_foot" pos="0 -.05 -.3"><joint name="right_knee" range="-1 1"/>
        <geom type="box" size=".04 .02 .01" mass=".1"/></body>
    </body></worldbody>
    <actuator><position joint="left_knee" kp="10"/><position joint="right_knee" kp="10"/></actuator>
    </mujoco>"""

def _plugin(tmp_path):
    path = tmp_path / "contribution_plugin.py"
    path.write_text(CONTRIBUTION_PLUGIN, encoding="utf8")
    return path


def _config(plugin, controller="cmd_sine", task_parameters=None):
    return {
        "schema_version": 2,
        "name": "schema2_focused",
        "plugins": [str(plugin)],
        "robots": [{"id": "motor_hinge", "body": str(BODY)}],
        "controllers": [{"id": controller}],
        "tasks": [{"id": "sweep_task",
                   "parameters": dict(task_parameters or {"success_steps": 3})}],
        "simulation": {"dt": 0.005, "settle_time": 0.0},
        "evaluation": {"duration_s": 0.025, "seeds": [0, 1],
                       "joint_noise_std": 0.0, "stop_on_fall": True},
    }


def _rows(output):
    return [json.loads(line) for line in
            (output / "runs.jsonl").read_text(encoding="utf8").splitlines()]


def test_schema2_real_body_task_command_and_full_trace(tmp_path):
    plugin = _plugin(tmp_path)
    config = _config(plugin)
    validate_config(config)
    output = tmp_path / "run"
    summary = run_experiment(config, output)

    assert summary["schema_version"] == 2
    assert summary["runs"] == 2
    rows = _rows(output)
    assert len(rows) == 2
    for row in rows:
        assert row["status"] == "completed"
        assert row["terminal_reason"] == "task_success"
        assert row["success"] is True
        assert row["steps"] == 4
        assert row["metrics_version"].startswith("task-v1:sweep_task:")
        assert len(row["reset_state_sha256"]) == 64
        assert row["deployed_after_setup"]["matches_adapter_contract"] is True
        assert row["deployed_after_setup"]["kp"] == [12.0, 20.0]
        assert len(row["deployed_after_setup"]["compiled_model_sha256"]) == 64
        assert row["body"]["deployed_semantic_sha256"]
        assert row["body"]["joint_names"] == ["left_knee", "right_knee"]
        assert row["task_source"]["kind"] == "plugin"
        assert row["controller_source"]["kind"] == "plugin"
        trace = np.load(output / row["trace"])
        assert int(trace["completed_steps"][0]) == 4
        assert len(trace["time_s"]) == 5
        assert trace["time_s"][0] == pytest.approx(0.0)
        assert len(trace["action_offset_rad"]) == 4
        assert len(trace["task_command_json"]) == 4
        targets = [json.loads(value)["amplitude_rad"]
                   for value in trace["task_command_json"]]
        assert targets == pytest.approx([0.05, 0.06, 0.07, 0.08])
        assert len(set(targets)) == 4

    manifest = json.loads((output / "manifest.json").read_text(encoding="utf8"))
    assert manifest["schema_version"] == 2
    assert manifest["metrics_version"] == "task-v1"
    assert manifest["config_sha256"] == hashlib.sha256(json.dumps(
        config, sort_keys=True, ensure_ascii=False).encode("utf8")).hexdigest()
    body = manifest["bodies"][0]
    assert body["capture"]["resource_count"] >= 1
    assert body["capture"]["assets_copied"] is False
    assert body["contract"]["action_type"] == "joint-position-offset"
    assert body["contract"]["actuation"] == "motor-pd"
    assert body["contract"]["kp"] == [12.0, 20.0]
    assert body["contract"]["reset_keyframe"] == "home"
    assert body["contract"]["physics_substeps"] == 3
    task = manifest["tasks"][0]
    assert task["canonical_sha256"] == rows[0]["task_canonical_sha256"]
    assert task["implementation"]["kind"] == "plugin"
    assert task["plugin_sha256"] == hashlib.sha256(plugin.read_bytes()).hexdigest()

    evidence = json.loads((output / "evidence/evidence.json").read_text(encoding="utf8"))
    descriptor = output / evidence["bodies"]["motor_hinge"]["descriptor"]["evidence_path"]
    assert descriptor.read_bytes() == BODY.read_bytes()
    plugin_evidence = output / evidence["plugins"][0]["evidence_path"]
    assert plugin_evidence.read_bytes() == plugin.read_bytes()
    assert evidence["plugins"][0]["sha256"] == hashlib.sha256(plugin.read_bytes()).hexdigest()

def test_incompatible_unit_fails_before_stepping_with_empty_trace(tmp_path):
    plugin = _plugin(tmp_path)
    config = _config(plugin, controller="cmd_wrong_unit")
    output = tmp_path / "bad_unit"
    summary = run_experiment(config, output)
    assert summary["groups"][0]["errors"] == 2
    rows = _rows(output)
    assert all(row["status"] == "error" for row in rows)
    assert all(row["error_stage"] == "setup" for row in rows)
    assert all(row["steps"] == 0 for row in rows)
    assert all("unit" in row["error"].lower() or "compatible" in row["error"].lower()
               for row in rows)
    for row in rows:
        trace = np.load(output / row["trace"])
        assert int(trace["completed_steps"][0]) == 0
        assert len(trace["time_s"]) == 0


def test_missing_task_command_field_is_rejected_before_stepping(tmp_path):
    plugin = _plugin(tmp_path)
    config = _config(plugin, controller="cmd_missing_field")
    output = tmp_path / "bad_field"
    run_experiment(config, output)
    rows = _rows(output)
    assert all(row["status"] == "error" and row["steps"] == 0 for row in rows)
    assert all(row["error_stage"] == "setup" for row in rows)


def test_first_rejected_action_keeps_initial_state_only(tmp_path):
    plugin = _plugin(tmp_path)
    config = _config(plugin, controller="cmd_bad_action")
    output = tmp_path / "bad_action"
    run_experiment(config, output)
    rows = _rows(output)
    assert all(row["status"] == "error" for row in rows)
    assert all(row["error_stage"] == "runtime" for row in rows)
    assert all(row["steps"] == 0 for row in rows)
    assert all(len(row["reset_state_sha256"]) == 64 for row in rows)
    assert all(row["deployed_after_setup"]["matches_adapter_contract"] is True
               for row in rows)
    for row in rows:
        trace = np.load(output / row["trace"])
        assert int(trace["completed_steps"][0]) == 0
        assert len(trace["time_s"]) == 1
        assert len(trace["action_offset_rad"]) == 0
        assert len(trace["task_command_json"]) == 0


def test_invalid_task_command_retains_partial_trace(tmp_path):
    plugin = _plugin(tmp_path)
    config = _config(plugin, task_parameters={"success_steps": 10,
                                              "bad_command_step": 2})
    output = tmp_path / "bad_command"
    run_experiment(config, output)
    rows = _rows(output)
    assert all(row["status"] == "error" for row in rows)
    assert all(row["terminal_reason"] == "error" for row in rows)
    assert all(row["error_stage"] == "runtime" for row in rows)
    assert all(row["steps"] == 2 for row in rows)
    for row in rows:
        trace = np.load(output / row["trace"])
        assert int(trace["completed_steps"][0]) == 2
        assert len(trace["time_s"]) == 3
        assert len(trace["action_offset_rad"]) == 2
        assert len(trace["task_command_json"]) == 2


def test_invalid_task_metrics_retain_completed_steps(tmp_path):
    plugin = _plugin(tmp_path)
    config = _config(plugin, task_parameters={"success_steps": 10,
                                              "bad_metrics": True})
    output = tmp_path / "bad_metrics"
    run_experiment(config, output)
    rows = _rows(output)
    assert all(row["status"] == "error" for row in rows)
    assert all(row["terminal_reason"] == "error" for row in rows)
    assert all(row["steps"] == 5 for row in rows)
    for row in rows:
        trace = np.load(output / row["trace"])
        assert int(trace["completed_steps"][0]) == 5
        assert len(trace["time_s"]) == 6
        assert len(trace["action_offset_rad"]) == 5
        assert len(trace["task_command_json"]) == 5


def test_schema2_rejects_bool_string_numeric_and_unknown_v1_keys(tmp_path):
    plugin = _plugin(tmp_path)
    good = _config(plugin)
    for key, value in (("dt", True), ("dt", "0.005"), ("settle_time", False)):
        config = json.loads(json.dumps(good))
        config["simulation"][key] = value
        with pytest.raises(ValueError):
            validate_config(config)
    config = json.loads(json.dumps(good))
    config["evaluation"]["seeds"] = [0, True]
    with pytest.raises(ValueError):
        validate_config(config)
    config = json.loads(json.dumps(good))
    config["robots"][0]["model_path"] = "robot.xml"
    with pytest.raises(ValueError, match="Unknown robots keys"):
        validate_config(config)
    config = json.loads(json.dumps(good))
    config["evaluation"]["task"] = "stand"
    with pytest.raises(ValueError, match="evaluation"):
        validate_config(config)
    config = json.loads(json.dumps(good))
    config["tasks"][0]["parameters"] = {"success_steps": float("nan")}
    with pytest.raises(ValueError, match="non-finite"):
        validate_config(config)


def test_schema2_requires_nonempty_distinct_ids(tmp_path):
    plugin = _plugin(tmp_path)
    config = _config(plugin)
    broken = json.loads(json.dumps(config))
    broken["controllers"].append({"id": "cmd_sine"})
    with pytest.raises(ValueError, match="duplicate controllers id"):
        validate_config(broken)
    broken = json.loads(json.dumps(config))
    broken["tasks"] = []
    with pytest.raises(ValueError, match="tasks must be a non-empty list"):
        validate_config(broken)


def test_builtin_task_implementation_source_hash_is_recorded():
    from openmotion.experiments_v2 import _task_definition
    definition = _task_definition({"id": "stand", "parameters": {}}, [])
    assert definition["implementation"]["kind"] == "builtin"
    assert definition["implementation"]["source_path"] == "openmotion/tasks.py"
    assert len(definition["implementation"]["source_sha256"]) == 64
    assert definition["metrics_version"].startswith("task-v1:stand:")


def test_v1_config_and_manifest_remain_unchanged(tmp_path):
    model = tmp_path / "robot.xml"
    model.write_text(MINIMAL_MODEL, encoding="utf8")
    config = {
        "schema_version": 1,
        "plugins": [],
        "robots": [{"id": "custom", "model_path": str(model)}],
        "controllers": [{"id": "stand"}],
        "simulation": {"dt": 0.005, "settle_time": 0.0},
        "evaluation": {"task": "stand", "duration_s": 0.005, "seeds": [0],
                       "stop_on_fall": True},
    }
    validate_config(config)
    output = tmp_path / "v1"
    summary = run_experiment(config, output)
    assert summary["schema_version"] == 1
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf8"))
    assert manifest["schema_version"] == 1
    assert manifest["metrics_version"] == "locomotion-v1"
    assert manifest["plugins"] == []
    row = _rows(output)[0]
    assert row["task"] == "stand"
    assert row["status"] == "completed"


def test_hold_controller_example_never_claims_success(tmp_path):
    config = load_config(ROOT / "examples/general/contribution_experiment.yaml")
    assert config["schema_version"] == 2
    output = tmp_path / "corridor"
    summary = run_experiment(config, output, root=ROOT)
    rows = _rows(output)
    assert summary["runs"] == 1
    assert rows[0]["status"] == "completed"
    assert rows[0]["terminal_reason"] != "task_success"
    assert rows[0]["success"] is False
    assert summary["groups"][0]["successes"] == 0
