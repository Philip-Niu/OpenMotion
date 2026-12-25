"""Schema-3 contribution bundle integrity, binding and replay tests."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from openmotion.bench.compare import CompareError, compare_experiments, load_experiment
from openmotion.bodies import BodyDescriptorError, validate_body_descriptor
from openmotion.bundles import BundleError, check_bundle, export_bundle, run_bundle
from openmotion.contribution_bundle import (
    _descriptor_from_evidence, _verify_replay_rows, read_contribution_bundle,
)
from openmotion.experiments_v2 import run_experiment_v2

ROOT = Path(__file__).resolve().parents[1]
BODY = ROOT / "examples/general/body_contribution/motor_pd_example.yaml"
TASK_PLUGIN = ROOT / "examples/general/task_contribution/corridor_task.py"
CONTROLLER_PLUGIN = ROOT / "examples/general/task_contribution/corridor_hold_controller.py"
BERKELEY = ROOT / "examples/general/body_contribution/berkeley_humanoid_external.yaml"


@pytest.fixture(autouse=True)
def restore_contribution_state():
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


def _config(tmp_path: Path, *, seeds=(0,), duration=0.02, controller="corridor_hold",
            plugins=None, body=BODY, robot_id="motor_hinge_body") -> dict:
    return {
        "schema_version": 2,
        "name": "bundle_test",
        "plugins": [str(path) for path in (plugins or [TASK_PLUGIN, CONTROLLER_PLUGIN])],
        "robots": [{"id": robot_id, "body": str(body)}],
        "controllers": [{"id": controller}],
        "tasks": [{
            "id": "corridor_traversal",
            "parameters": {
                "target_height_ratio": 2.0,
                "corridor_half_width_ratio": 0.1,
                "success_radius_ratio": 0.1,
            },
        }],
        "simulation": {"dt": 0.005, "settle_time": 0.0},
        "evaluation": {
            "duration_s": duration,
            "seeds": list(seeds),
            "joint_noise_std": 0.0,
            "stop_on_fall": True,
        },
    }


def _run(tmp_path: Path, name="source", **kwargs) -> Path:
    output = tmp_path / name
    run_experiment_v2(_config(tmp_path, **kwargs), output, root=ROOT)
    return output


def _refresh_inventory(bundle_dir: Path) -> None:
    bundle_path = bundle_dir / "bundle.json"
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    records = []
    for path in sorted(bundle_dir.rglob("*")):
        if path.is_dir() or path == bundle_path:
            continue
        relative = path.relative_to(bundle_dir).as_posix()
        records.append({
            "path": relative,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "size": path.stat().st_size,
            "role": "evidence" if relative.startswith("evidence/") else "other",
        })
    bundle["inventory"] = records
    bundle_path.write_text(json.dumps(bundle, indent=2, ensure_ascii=False) + "\n",
                           encoding="utf-8")


def _export(tmp_path: Path, name="bundle", **kwargs) -> tuple[Path, Path]:
    from openmotion import plugins, runtime, tasks
    controllers = dict(runtime._CONTROLLERS)
    task_snapshot = tasks.snapshot_tasks()
    cache = dict(plugins._PLUGIN_CACHE)
    modules = set(sys.modules)
    try:
        source = _run(tmp_path, name=f"{name}_source", **kwargs)
        bundle = tmp_path / name
        export_bundle(source, bundle)
    finally:
        runtime._CONTROLLERS.clear()
        runtime._CONTROLLERS.update(controllers)
        tasks.restore_tasks(task_snapshot)
        plugins._PLUGIN_CACHE.clear()
        plugins._PLUGIN_CACHE.update(cache)
        for module in set(sys.modules) - modules:
            if module.startswith("openmotion_external_"):
                sys.modules.pop(module, None)
    return source, bundle


def test_schema3_roundtrip_relocated_and_compare_compatible(tmp_path):
    source, bundle = _export(tmp_path, seeds=(0, 1))
    relocated = tmp_path / "relocated"
    shutil.copytree(bundle, relocated)
    shutil.rmtree(bundle)
    report = check_bundle(relocated)
    assert report["ready_for_preflight"] is True
    assert report["plugins_executed"] is False
    assert report["bundle"]["bundle_schema_version"] == 3
    replay = tmp_path / "replay"
    summary = run_bundle(relocated, output=replay)
    assert summary["replay_comparison"]["all_outcomes_equal"] is True
    assert summary["replay_comparison"]["outcome_changes"] == []
    original = load_experiment(source)
    replayed = load_experiment(replay)
    comparison = compare_experiments([source, replay], baseline=source)
    assert comparison["compatible"] is True
    assert [(r["robot"], r["controller"], r["task"], r["seed"]) for r in original["rows"]] == [
        (r["robot"], r["controller"], r["task"], r["seed"]) for r in replayed["rows"]]
    for left, right in zip(original["rows"], replayed["rows"]):
        assert left["success"] is False and right["success"] is False
        assert left["task_canonical_sha256"] == right["task_canonical_sha256"]
        assert left["task_parameters"] == right["task_parameters"]
        assert left["controller_source"]["plugin_sha256"] == right["controller_source"]["plugin_sha256"]
        assert left["task_source"]["plugin_sha256"] == right["task_source"]["plugin_sha256"]
        a = np.load(source / left["trace"])
        b = np.load(replay / right["trace"])
        assert set(a.files) == set(b.files)
        for name in a.files:
            assert np.array_equal(a[name], b[name])


def test_source_inventory_contract_and_task_identity_are_preserved(tmp_path):
    source, bundle_dir = _export(tmp_path)
    bundle = read_contribution_bundle(bundle_dir)
    manifest = load_experiment(source)["manifest"]
    body = bundle["bodies"][0]
    evidence = manifest["bodies"][0]
    assert body["descriptor_sha256"] == evidence["raw_sha256"]
    assert body["contract"] == evidence["contract"]
    assert body["contract_sha256"] == evidence["contract_sha256"]
    assert body["capture"] == evidence["capture"]
    assert body["model_xml_sha256"] == evidence["contract"]["model_xml_sha256"]
    xml_resource = next(item for item in body["resources"] if item["role"] == "xml")
    assert xml_resource["packaged"] is True
    assert (bundle_dir / xml_resource["packaged_path"]).is_file()
    assert bundle["plugins"][0]["sha256"] == manifest["plugins"][0]["sha256"]
    assert bundle["plugins"][0]["registered_tasks"] == ["corridor_traversal"]
    assert bundle["plugins"][1]["registered_controllers"] == ["corridor_hold"]
    assert bundle["external_resources"]["model_assets_packaged"] is False
    inventory = {item["path"]: item for item in bundle["inventory"]}
    for relative, item in inventory.items():
        path = bundle_dir / relative
        assert hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"]
        assert path.stat().st_size == item["size"]


def test_evidence_model_xml_preserves_exact_utf8_source_bytes(tmp_path):
    source, _ = _export(tmp_path)
    manifest = load_experiment(source)["manifest"]
    body = manifest["bodies"][0]
    xml_paths = list((source / "evidence/models").glob("*/model.xml"))
    assert len(xml_paths) == 1
    raw = xml_paths[0].read_bytes()
    assert hashlib.sha256(raw).hexdigest() == body["contract"]["model_xml_sha256"]
    assert b"\r\n" not in raw


def test_descriptor_model_pin_and_canonical_semantics_are_validated(tmp_path):
    _, bundle_dir = _export(tmp_path)
    bundle = read_contribution_bundle(bundle_dir)
    body = bundle["bodies"][0]
    raw = (bundle_dir / body["evidence"]["descriptor"]["evidence_path"]).read_bytes()
    descriptor = yaml.safe_load(raw)

    pinned = dict(descriptor)
    pinned["model"] = {**descriptor["model"], "sha256": "0" * 64}
    with pytest.raises(BundleError, match="descriptor.model.sha256"):
        _descriptor_from_evidence(
            yaml.safe_dump(pinned, sort_keys=False).encode("utf-8"), body)

    changed = dict(descriptor)
    changed["action"] = {
        **descriptor["action"],
        "joints": list(reversed(descriptor["action"]["joints"])),
    }
    with pytest.raises(BundleError, match="canonical semantics"):
        _descriptor_from_evidence(
            yaml.safe_dump(changed, sort_keys=False).encode("utf-8"), body)


def test_validate_body_descriptor_offline_relative_model_needs_no_file(tmp_path):
    data = yaml.safe_load(BODY.read_text(encoding="utf-8"))
    data["model"]["path"] = "definitely_missing_relative.xml"
    with pytest.raises(FileNotFoundError):
        validate_body_descriptor(data, base_dir=tmp_path)
    validated = validate_body_descriptor(
        data, base_dir=tmp_path, resolve_model=False)
    assert validated.resolved_model_path is None
    with pytest.raises(BodyDescriptorError, match="resolve_model must be boolean"):
        validate_body_descriptor(data, base_dir=tmp_path, resolve_model=0)


def test_validate_body_descriptor_offline_absolute_model_keeps_default_validation(tmp_path):
    data = yaml.safe_load(BODY.read_text(encoding="utf-8"))
    missing = tmp_path / "definitely_missing_absolute.xml"
    data["model"]["path"] = str(missing)
    with pytest.raises(FileNotFoundError):
        validate_body_descriptor(data)
    validated = validate_body_descriptor(data, resolve_model=False)
    assert validated.resolved_model_path is None

    existing = tmp_path / "existing.xml"
    existing.write_text("<mujoco/>", encoding="utf-8")
    data["model"]["path"] = str(existing)
    default_validated = validate_body_descriptor(data)
    assert default_validated.resolved_model_path == existing.resolve()


def test_replay_outcome_changes_are_reported_without_weakening_provenance():
    before = {
        "robot": "r", "controller": "c", "task": "t", "seed": 0,
        "task_canonical_sha256": "a" * 64,
        "task_parameters_sha256": "b" * 64,
        "metrics_version": "metrics-v1",
        "task_spec": {"id": "t"}, "task_parameters": {"x": 1},
        "controller_parameters": {"y": 2},
        "controller_source": {"kind": "plugin", "plugin_sha256": "c" * 64},
        "task_source": {"kind": "plugin", "plugin_sha256": "d" * 64},
        "status": "error", "success": False, "terminal_reason": "error",
        "error": "original failure", "error_stage": "control", "reason": None,
        "steps": 0, "horizon_steps": 10, "metrics": {"x": 1.0},
    }
    after = {
        **before,
        "status": "completed", "success": True, "terminal_reason": "horizon",
        "error": None, "error_stage": None, "reason": "finished",
        "steps": 10, "metrics": {"x": 2.0},
    }
    comparison = _verify_replay_rows({"rows": [before]}, {"rows": [after]})
    assert comparison["all_outcomes_equal"] is False
    assert len(comparison["outcome_changes"]) == 1
    change = comparison["outcome_changes"][0]
    assert change["original"]["success"] is False
    assert change["replay"]["success"] is True
    assert change["original"]["error"] == "original failure"

    changed_provenance = {**after, "task_parameters": {"x": 9}}
    with pytest.raises(BundleError, match="task_parameters differs"):
        _verify_replay_rows({"rows": [before]}, {"rows": [changed_provenance]})


def test_tampered_captured_plugin_fails_even_with_updated_inventory(tmp_path):
    _, bundle = _export(tmp_path)
    data = json.loads((bundle / "bundle.json").read_text(encoding="utf-8"))
    plugin = bundle / data["plugins"][0]["bundled_path"]
    plugin.write_bytes(plugin.read_bytes() + b"\n# tampered\n")
    _refresh_inventory(bundle)
    with pytest.raises(BundleError):
        check_bundle(bundle)


@pytest.mark.parametrize("target", ["descriptor", "model_xml"])
def test_tampered_descriptor_or_model_xml_fails(tmp_path, target):
    _, bundle = _export(tmp_path)
    data = json.loads((bundle / "bundle.json").read_text(encoding="utf-8"))
    body = data["bodies"][0]
    relative = (body["evidence"]["descriptor"]["evidence_path"]
                if target == "descriptor" else body["evidence"]["model"]["xml_path"])
    path = bundle / relative
    path.write_bytes(path.read_bytes() + b"\n")
    _refresh_inventory(bundle)
    with pytest.raises(BundleError):
        check_bundle(bundle)


def test_tampered_resource_requirement_fails(tmp_path):
    _, bundle = _export(tmp_path)
    data = json.loads((bundle / "bundle.json").read_text(encoding="utf-8"))
    data["external_resources"]["resources"][0]["sha256"] = "0" * 64
    (bundle / "bundle.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    _refresh_inventory(bundle)
    with pytest.raises(BundleError):
        check_bundle(bundle)


def test_external_asset_missing_and_tampered_bindings_fail_before_output(tmp_path):
    if not BERKELEY.is_file():
        pytest.skip("external Berkeley descriptor is unavailable")
    source, bundle = _export(
        tmp_path, name="berkeley", body=BERKELEY, robot_id="berkeley_body",
        duration=0.005)
    report = check_bundle(bundle)
    assert report["ready_for_preflight"] is False
    unbound = [entry for entry in report["resources"]["entries"]
               if entry["status"] == "unbound"]
    assert unbound, "the external asset case must have unpackaged resources"
    output = tmp_path / "must_not_exist"
    with pytest.raises(BundleError):
        run_bundle(bundle, output=output)
    assert not output.exists()
    wrong = tmp_path / "wrong.bin"
    wrong.write_bytes(b"not the asset")
    key = unbound[0]["key"]
    report = check_bundle(bundle, resources=[f"{key}={wrong}"])
    assert report["ready_for_preflight"] is False
    wrong_entry = next(item for item in report["resources"]["entries"] if item["key"] == key)
    assert wrong_entry["status"] in {"sha256_mismatch", "size_mismatch"}
    with pytest.raises(BundleError):
        run_bundle(bundle, output=output, resources=[f"{key}={wrong}"])
    assert not output.exists()


def test_malformed_inventory_path_and_symlink_are_rejected(tmp_path):
    _, bundle = _export(tmp_path)
    data = json.loads((bundle / "bundle.json").read_text(encoding="utf-8"))
    data["inventory"][0]["path"] = "../escape"
    (bundle / "bundle.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with pytest.raises(BundleError):
        check_bundle(bundle)

    _, bundle2 = _export(tmp_path, name="bundle_symlink")
    target = tmp_path / "outside.txt"
    target.write_text("outside", encoding="utf-8")
    link = bundle2 / "linked.txt"
    try:
        os.symlink(target, link)
    except (OSError, NotImplementedError):
        pytest.skip("symlink creation is unavailable")
    with pytest.raises(BundleError):
        check_bundle(bundle2)


def test_bundle_root_symlink_is_rejected_before_output(tmp_path):
    _, bundle = _export(tmp_path)
    link = tmp_path / "bundle_link"
    try:
        os.symlink(bundle, link, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("directory symlink creation is unavailable")
    output = tmp_path / "symlink_output"
    with pytest.raises(BundleError, match="must not be a symlink"):
        run_bundle(link, output=output)
    assert not output.exists()


def test_bundle_check_never_imports_plugins(tmp_path):
    _, bundle = _export(tmp_path)
    for name in list(sys.modules):
        if name.startswith("openmotion_external_"):
            sys.modules.pop(name, None)
    report = check_bundle(bundle)
    assert report["ready_for_preflight"] is True
    assert report["plugins_executed"] is False
    assert not [name for name in sys.modules if name.startswith("openmotion_external_")]


def test_error_outcome_is_not_rewritten_as_success(tmp_path):
    plugin = tmp_path / "bomb_controller.py"
    plugin.write_text(
        "from openmotion.runtime import register_controller\n"
        "class Bomb:\n"
        "    capabilities = frozenset({'task_command'})\n"
        "    task_command_fields = {'forward_target_m': 'm'}\n"
        "    def reset(self, robot): self.robot = robot\n"
        "    def act(self, observation): raise RuntimeError('deliberate')\n"
        "register_controller('bomb', Bomb, description='test failure')\n",
        encoding="utf-8")
    source, bundle = _export(
        tmp_path, name="error", plugins=[TASK_PLUGIN, plugin], controller="bomb",
        seeds=(0,), duration=0.02)
    original = load_experiment(source)
    assert original["rows"][0]["status"] == "error"
    assert original["rows"][0]["success"] is False
    replay = tmp_path / "error_replay"
    run_bundle(bundle, output=replay)
    replayed = load_experiment(replay)
    assert replayed["rows"][0]["status"] == "error"
    assert replayed["rows"][0]["success"] is False
    assert replayed["rows"][0]["error_stage"] == original["rows"][0]["error_stage"]
