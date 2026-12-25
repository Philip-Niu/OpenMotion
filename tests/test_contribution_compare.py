"""Schema-2 contribution records through the common offline compare entry point."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from openmotion.bench.compare import (CompareError, _v2_state_hash,
                                      compare_experiments, load_experiment,
                                      write_comparison)
from openmotion.experiments import run_experiment

ROOT = Path(__file__).resolve().parents[1]
BODY = ROOT / "examples/general/body_contribution/motor_pd_example.yaml"

PLUGIN = r"""
import numpy as np

from openmotion.runtime import JointCommand, register_controller
from openmotion.tasks import (
    CommandField, StepMonitor, TaskEvaluation, TaskSpec, register_task,
)


class SweepController:
    capabilities = frozenset({"task_command"})
    task_command_fields = {"amplitude_rad": "rad"}

    def reset(self, robot):
        self.robot = robot

    def act(self, observation):
        amplitude = float(observation["task_command"]["amplitude_rad"])
        offsets = np.zeros_like(self.robot.home)
        offsets[0] = amplitude
        return JointCommand(offsets, self.robot.joint_names)


class WrongUnitController(SweepController):
    task_command_fields = {"amplitude_rad": "m"}


class SweepTask:
    def __init__(self, *, success_steps=2, bad_command_step=None):
        self.success_steps = int(success_steps)
        self.bad_command_step = bad_command_step
        self.initial = None
        self.command_calls = 0

    def reset(self, robot, observation):
        self.initial = np.asarray(observation["joint_pos"], dtype=float).copy()
        self.command_calls = 0

    def commands(self, observation, step):
        self.command_calls += 1
        if self.bad_command_step is not None and step >= int(self.bad_command_step):
            return {"amplitude_rad": float("nan")}
        return {"amplitude_rad": 0.05 + 0.01 * step}

    def monitor(self, observation, step):
        if step >= self.success_steps:
            return StepMonitor(True, True, "swept")
        return None

    def finalize(self, robot, observation, *, terminal_reason, steps, horizon_steps):
        return TaskEvaluation(
            success=terminal_reason == "task_success",
            metrics={
                "command_count": self.command_calls,
                "steps": steps,
                "horizon_steps": horizon_steps,
                "custom_note": "native",
            },
            reason="swept" if terminal_reason == "task_success" else "",
        )


def sweep_factory(**parameters):
    return SweepTask(**parameters)


register_controller("sweep", SweepController, description="compare test controller")
register_controller("sweep_b", SweepController, description="compare test controller B")
register_controller("bad_unit", WrongUnitController, description="wrong command unit")
register_task(TaskSpec(
    task_id="sweep_task",
    factory=sweep_factory,
    description="Sweep a command and terminate after configured steps.",
    command_fields=(CommandField("amplitude_rad", "rad", "test amplitude"),),
    required_capabilities=("task_command",),
    declared_parameters=("success_steps", "bad_command_step"),
))
"""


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


@pytest.fixture(scope="session")
def plugin_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("v2_plugin") / "compare_plugin.py"
    path.write_text(PLUGIN, encoding="utf-8")
    return path


def _run(tmp_path, name, plugin, *, controller="sweep", parameters=None,
         body=BODY) -> Path:
    output = tmp_path / name
    config = {
        "schema_version": 2,
        "name": name,
        "plugins": [str(plugin)],
        "robots": [{"id": "motor", "body": str(body)}],
        "controllers": [{"id": controller}],
        "tasks": [{"id": "sweep_task", "parameters": dict(
            parameters or {"success_steps": 2})}],
        "simulation": {"dt": 0.005, "settle_time": 0.0},
        "evaluation": {"duration_s": 0.025, "seeds": [0, 1],
                       "joint_noise_std": 0.0, "stop_on_fall": True},
    }
    run_experiment(config, output)
    return output


def _copy(run: Path, destination: Path) -> Path:
    shutil.copytree(run, destination)
    return destination


def _manifest(run: Path) -> dict:
    return json.loads((run / "manifest.json").read_text(encoding="utf-8"))


def _rows(run: Path) -> list[dict]:
    return [json.loads(line) for line in
            (run / "runs.jsonl").read_text(encoding="utf-8").splitlines()]


def _write_manifest(run: Path, manifest: dict) -> None:
    (run / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _write_rows(run: Path, rows: list[dict]) -> None:
    (run / "runs.jsonl").write_text(
        "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows),
        encoding="utf-8")


def _canonical_sha(value) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _mutate_body(run: Path, mutation) -> None:
    manifest = _manifest(run)
    entry = manifest["bodies"][0]
    mutation(entry["contract"])
    entry["contract_sha256"] = _canonical_sha(entry["contract"])
    _write_manifest(run, manifest)
    rows = _rows(run)
    contract = entry["contract"]
    for row in rows:
        body = row["body"]
        body.update({
            "joint_names": list(contract["joint_names"]),
            "kp": contract["kp"],
            "kd": contract["kd"],
            "home": list(contract["home"]),
            "reset_qpos": list(contract["reset_qpos"]),
            "control_timestep": contract["control_timestep"],
            "physics_timestep": contract["physics_timestep"],
            "physics_substeps": contract["physics_substeps"],
            "contract_sha256": entry["contract_sha256"],
        })
        if row.get("deployed_after_setup"):
            deployed = row["deployed_after_setup"]
            deployed.update({
                "joint_names": list(contract["joint_names"]),
                "kp": contract["kp"],
                "kd": contract["kd"],
                "home": list(contract["home"]),
                "control_timestep": contract["control_timestep"],
                "physics_timestep": contract["physics_timestep"],
                "physics_substeps": contract["physics_substeps"],
            })
    _write_rows(run, rows)


def _mutate_reset(run: Path) -> None:
    rows = _rows(run)
    for row in rows:
        deployed = row.get("deployed_after_setup")
        if not deployed:
            continue
        deployed["actual_qpos"][0] += 0.01
        row["reset_state_sha256"] = _v2_state_hash(
            deployed["actual_qpos"], deployed["actual_qvel"],
            deployed["actual_time"])
    _write_rows(run, rows)


def _mutate_task_source(run: Path) -> None:
    manifest = _manifest(run)
    evidence_path = run / "evidence/evidence.json"
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    old = manifest["tasks"][0]["implementation"]["plugin_sha256"]
    old_entry = next(item for item in evidence["plugins"] if item["sha256"] == old)
    source = (run / old_entry["evidence_path"]).read_bytes() + b"\n# semantic variant\n"
    digest = hashlib.sha256(source).hexdigest()
    relative = f"evidence/plugins/{digest}.py"
    (run / relative).write_bytes(source)
    new_entry = dict(old_entry)
    new_entry["sha256"] = digest
    new_entry["evidence_path"] = relative
    evidence["plugins"].append(new_entry)
    evidence_path.write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    manifest["evidence"]["plugins"] = evidence["plugins"]
    for record in manifest["plugins"]:
        if record.get("sha256") == old:
            record["sha256"] = digest
            record["evidence_path"] = relative
    task = manifest["tasks"][0]
    task["implementation"]["plugin_sha256"] = digest
    task["plugin_sha256"] = digest
    _write_manifest(run, manifest)
    rows = _rows(run)
    for row in rows:
        for field in ("task_source", "controller_source"):
            row[field]["plugin_sha256"] = digest
        row["provenance"]["task"]["plugin_sha256"] = digest
        row["provenance"]["controller"]["plugin_sha256"] = digest
        row["provenance"]["plugins"] = [digest]
    _write_rows(run, rows)


def _changed(report, name):
    return next(item for item in report["comparisons"]
                if item["candidate_experiment"] == name)


def test_native_v2_matrix_compares_with_task_groups_and_optional_metrics(
        tmp_path, plugin_path):
    baseline = _run(tmp_path, "baseline", plugin_path)
    candidate = _run(tmp_path, "candidate", plugin_path, controller="sweep_b")
    report = compare_experiments([baseline, candidate], baseline=baseline)
    assert report["compatible"] is True
    item = _changed(report, "candidate")
    assert item["task"] == "sweep_task"
    assert item["terrain"] is None
    assert item["paired"]["outcomes"] == {
        "both_success": 2, "gained": 0, "lost": 0, "both_failure": 0,
        "baseline_error": 0, "candidate_error": 0, "unknown_pairs": 0}
    assert item["paired"]["mean_forward_delta_m"] is None
    assert item["paired"]["mean_upright_delta_s"] is None
    loaded = load_experiment(baseline)
    rows = loaded["rows"]
    assert [row["task"] for row in rows] == ["sweep_task", "sweep_task"]
    assert rows[0]["metrics"]["command_count"] == 3
    assert all("forward_m" not in row["metrics"] for row in rows)
    written = write_comparison(report, tmp_path / "report")
    html = Path(written["html"]).read_text(encoding="utf-8")
    table = Path(written["csv"]).read_text(encoding="utf-8")
    assert "sweep_task" in html and "command_count" in html
    assert "<th>Task</th>" in html
    assert "@import" not in html and "fetch(" not in html
    assert "task" in table.splitlines()[0]
    assert "sweep_task" in table


def test_relocated_identical_body_bytes_remain_compatible(tmp_path, plugin_path):
    baseline = _run(tmp_path, "baseline", plugin_path)
    body_copy = tmp_path / "relocated" / BODY.parent.name
    shutil.copytree(BODY.parent, body_copy)
    candidate = _run(tmp_path, "candidate", plugin_path,
                     body=body_copy / BODY.name)
    report = compare_experiments([baseline, candidate], baseline=baseline)
    assert report["compatible"] is True
    assert _changed(report, "candidate")["reasons"] == []


def test_task_parameter_change_is_incompatible_without_delta(tmp_path, plugin_path):
    baseline = _run(tmp_path, "baseline", plugin_path)
    candidate = _run(tmp_path, "candidate", plugin_path,
                     parameters={"success_steps": 3})
    report = compare_experiments([baseline, candidate], baseline=baseline)
    item = _changed(report, "candidate")
    assert item["compatible"] is False
    assert item["paired"] is None
    assert any("task parameters" in reason for reason in item["reasons"])


def test_changed_task_source_bytes_are_incompatible(tmp_path, plugin_path):
    baseline = _run(tmp_path, "baseline", plugin_path)
    candidate = _copy(baseline, tmp_path / "candidate")
    _mutate_task_source(candidate)
    report = compare_experiments([baseline, candidate], baseline=baseline)
    item = _changed(report, "candidate")
    assert item["compatible"] is False
    assert item["paired"] is None
    assert any("task source bytes" in reason for reason in item["reasons"])


@pytest.mark.parametrize("mutation,match", [
    (lambda contract: contract["kp"].__setitem__(0, 99.0),
     "action order/home/gains/limits"),
    (lambda contract: contract.__setitem__(
        "joint_names", list(reversed(contract["joint_names"]))),
     "action order/home/gains/limits"),
])
def test_changed_body_action_identity_is_incompatible(tmp_path, plugin_path,
                                                      mutation, match):
    baseline = _run(tmp_path, "baseline", plugin_path)
    candidate = _copy(baseline, tmp_path / "candidate")
    _mutate_body(candidate, mutation)
    report = compare_experiments([baseline, candidate], baseline=baseline)
    item = _changed(report, "candidate")
    assert item["compatible"] is False
    assert item["paired"] is None
    assert any(match in reason for reason in item["reasons"])


def test_changed_post_setup_reset_state_is_incompatible(tmp_path, plugin_path):
    baseline = _run(tmp_path, "baseline", plugin_path)
    candidate = _copy(baseline, tmp_path / "candidate")
    _mutate_reset(candidate)
    report = compare_experiments([baseline, candidate], baseline=baseline)
    item = _changed(report, "candidate")
    assert item["compatible"] is False
    assert item["paired"] is None
    assert any("reset state hash differs" in reason for reason in item["reasons"])


def test_both_completed_failures_are_retained_not_treated_as_errors(
        tmp_path, plugin_path):
    baseline = _run(tmp_path, "baseline", plugin_path,
                    parameters={"success_steps": 99})
    candidate = _run(tmp_path, "candidate", plugin_path,
                     parameters={"success_steps": 99})
    report = compare_experiments([baseline, candidate], baseline=baseline)
    item = _changed(report, "candidate")
    assert item["compatible"] is True
    assert item["paired"]["outcomes"]["both_failure"] == 2
    assert item["paired"]["outcomes"]["unknown_pairs"] == 0
    assert item["candidate"]["errors"] == 0
    assert item["candidate"]["completed"] == 2
    assert item["candidate"]["successes"] == 0


def test_error_rows_remain_unknown_and_keep_empty_trace(tmp_path, plugin_path):
    baseline = _run(tmp_path, "baseline", plugin_path, controller="bad_unit")
    candidate = _run(tmp_path, "candidate", plugin_path, controller="bad_unit")
    loaded = load_experiment(baseline)
    assert all(row["status"] == "error" for row in loaded["rows"])
    assert all(row["terminal_reason"] == "error" for row in loaded["rows"])
    assert loaded["groups"][0]["errors"] == 2
    report = compare_experiments([baseline, candidate], baseline=baseline)
    item = _changed(report, "candidate")
    assert item["compatible"] is False
    assert item["paired"] is None
    assert any("unavailable" in reason for reason in item["reasons"])


def test_partial_runtime_error_trace_is_accepted_and_preserved(tmp_path, plugin_path):
    run = _run(tmp_path, "run", plugin_path,
               parameters={"success_steps": 99, "bad_command_step": 1})
    loaded = load_experiment(run)
    assert [row["status"] for row in loaded["rows"]] == ["error", "error"]
    assert all(row["error_stage"] == "runtime" for row in loaded["rows"])
    assert all(row["steps"] == 1 for row in loaded["rows"])
    assert all(row["reset_state_sha256"] for row in loaded["rows"])
    import numpy as np
    for row in loaded["rows"]:
        trace = np.load(run / row["trace"])
        assert int(trace["completed_steps"][0]) == 1
        assert len(trace["time_s"]) == 2
        assert len(trace["action_offset_rad"]) == 1


def test_missing_and_duplicate_rows_are_rejected(tmp_path, plugin_path):
    run = _run(tmp_path, "run", plugin_path)
    rows = _rows(run)
    _write_rows(run, rows[:-1])
    with pytest.raises(CompareError, match="missing"):
        load_experiment(run)

    _write_rows(run, [rows[0], rows[0], rows[1]])
    with pytest.raises(CompareError, match="duplicate trial key"):
        load_experiment(run)


def test_missing_provenance_and_tampered_hashes_are_rejected(tmp_path, plugin_path):
    run = _run(tmp_path, "run", plugin_path)
    rows = _rows(run)
    rows[0].pop("provenance")
    _write_rows(run, rows)
    with pytest.raises(CompareError, match="provenance"):
        load_experiment(run)

    run2 = _run(tmp_path, "run2", plugin_path)
    manifest = _manifest(run2)
    manifest["config"]["name"] = "tampered"
    _write_manifest(run2, manifest)
    with pytest.raises(CompareError, match="config_sha256"):
        load_experiment(run2)

    run3 = _run(tmp_path, "run3", plugin_path)
    evidence = json.loads((run3 / "evidence/evidence.json").read_text(encoding="utf-8"))
    descriptor = run3 / evidence["bodies"]["motor"]["descriptor"]["evidence_path"]
    descriptor.write_bytes(descriptor.read_bytes() + b"tamper")
    with pytest.raises(CompareError, match="sha256 does not match"):
        load_experiment(run3)


def test_missing_or_tampered_trace_is_rejected(tmp_path, plugin_path):
    run = _run(tmp_path, "run", plugin_path, controller="bad_unit")
    rows = _rows(run)
    (run / rows[0]["trace"]).unlink()
    with pytest.raises(CompareError, match="trace does not exist"):
        load_experiment(run)

    run2 = _run(tmp_path, "run2", plugin_path, controller="bad_unit")
    rows2 = _rows(run2)
    trace = run2 / rows2[0]["trace"]
    trace.write_bytes(b"not an npz")
    with pytest.raises(CompareError, match="numpy archive"):
        load_experiment(run2)


def test_nonfinite_custom_metric_is_rejected(tmp_path, plugin_path):
    run = _run(tmp_path, "run", plugin_path)
    lines = (run / "runs.jsonl").read_text(encoding="utf-8").splitlines()
    lines[0] = lines[0].replace('"metrics": {', '"metrics": {"bad": 1e999, ', 1)
    (run / "runs.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(CompareError, match="non-finite"):
        load_experiment(run)
