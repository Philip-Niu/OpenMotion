"""Portable experiment bundle integrity, relocation, and replay contracts."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from openmotion.bundles import BundleError, check_bundle, parse_model_bindings

ROOT = Path(__file__).resolve().parents[1]
PLUGIN_NAME = "bundle_fixture_hold"

MINIMAL_MODEL = """<mujoco><option timestep="0.002" gravity="0 0 0"/>
  <worldbody><geom type="plane" size="2 2 .1"/>
    <body name="base" pos="0 0 .5"><freejoint/>
      <geom type="sphere" size=".04" mass="1"/>
      <body name="left_foot" pos="0 .05 -.3"><joint name="left_knee" range="-1 1"/>
        <geom type="box" size=".04 .02 .01" mass=".1"/></body>
      <body name="right_foot" pos="0 -.05 -.3"><joint name="right_knee" range="-1 1"/>
        <geom type="box" size=".04 .02 .01" mass=".1"/></body>
    </body></worldbody>
  <actuator><position joint="left_knee" kp="10"/>
    <position joint="right_knee" kp="10"/></actuator>
</mujoco>"""

PLUGIN = """import os
from pathlib import Path
import numpy as np
from openmotion.runtime import JointCommand, register_controller

_marker = os.environ.get("BUNDLE_PLUGIN_SENTINEL")
if _marker:
    Path(_marker).write_text("imported\\n")

class Hold:
    def __init__(self, **parameters):
        self.parameters = parameters

    def reset(self, robot):
        self.robot = robot

    def act(self, observation):
        return JointCommand(np.zeros_like(self.robot.home), self.robot.joint_names)

register_controller("bundle_fixture_hold", Hold, description="bundle fixture")
"""


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _cli(*args, cwd=ROOT, marker=None):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    if marker is None:
        env.pop("BUNDLE_PLUGIN_SENTINEL", None)
    else:
        env["BUNDLE_PLUGIN_SENTINEL"] = str(marker)
    return subprocess.run(
        [sys.executable, "-m", "openmotion", *map(str, args)],
        cwd=cwd, env=env, text=True, capture_output=True,
    )


def _write_case(root, *, include=False):
    root.mkdir(parents=True, exist_ok=True)
    model = root / "scene.xml"
    if include:
        body = root / "body.xml"
        inner = MINIMAL_MODEL.removeprefix("<mujoco>").removesuffix("</mujoco>")
        body.write_text("<mujocoinclude>" + inner + "</mujocoinclude>", encoding="utf-8")
        model.write_text('<mujoco><include file="body.xml"/></mujoco>', encoding="utf-8")
    else:
        model.write_text(MINIMAL_MODEL, encoding="utf-8")
    plugin = root / "plugin.py"
    plugin.write_text(PLUGIN, encoding="utf-8")
    config = {
        "schema_version": 1,
        "name": "bundle_fixture",
        "plugins": [plugin.name],
        "robots": [{"id": "fixture", "model_path": model.name}],
        "controllers": [{"id": PLUGIN_NAME, "parameters": {}}],
        "simulation": {"dt": 0.01, "settle_time": 0.0},
        "evaluation": {
            "task": "walk", "duration_s": 0.04, "seeds": [0],
            "joint_noise_std": 0.0, "stop_on_fall": True,
            "max_tilt_rad": 0.6, "min_forward_height_ratio": 0.5,
        },
    }
    config_path = root / "experiment.yaml"
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    return model, plugin, config_path


def _make_run(root, *, include=False):
    model, plugin, config = _write_case(root, include=include)
    run = root / "run"
    marker = root / "initial-import.sentinel"
    result = _cli("run", config, "--output", run, "--root", root, marker=marker)
    assert result.returncode == 0, result.stderr
    assert marker.is_file(), "the fixture plugin should execute during the ordinary run"
    return model, plugin, config, run


def _export(root, run, *, marker=None):
    bundle = root / "bundle"
    result = _cli("bundle-export", run, "--output", bundle, "--root", root,
                  marker=marker)
    return bundle, result


def _case(tmp_path, *, include=False):
    model, plugin, config, run = _make_run(tmp_path, include=include)
    export_marker = tmp_path / "export-import.sentinel"
    bundle, result = _export(tmp_path, run, marker=export_marker)
    assert result.returncode == 0, result.stderr
    assert not export_marker.exists(), "bundle-export must not execute the plugin"
    return model, plugin, config, run, bundle


def test_fresh_process_export_relocate_check_run_and_exact_hashes(tmp_path):
    model, plugin, _config, run, bundle = _case(tmp_path)
    data = json.loads((bundle / "bundle.json").read_text(encoding="utf-8"))
    assert data["schema"] == "openmotion-experiment-bundle"
    assert data["schema_version"] == 1
    assert data["models"][0]["robot"] == "fixture"
    assert data["external_resources"]["model_assets_packaged"] is False
    assert data["plugins"][0]["dependencies_note"]

    for name in ("manifest.json", "runs.jsonl", "summary.json", "summary.csv"):
        assert (bundle / "evidence" / name).read_bytes() == (run / name).read_bytes()
    for trace in data["evidence"]["traces"]:
        relative = trace["path"].removeprefix("evidence/")
        assert (bundle / "evidence" / relative).read_bytes() == (run / relative).read_bytes()
    bundled_plugin = bundle / data["plugins"][0]["bundled_path"]
    assert bundled_plugin.read_bytes() == plugin.read_bytes()
    assert _digest(bundled_plugin) == data["plugins"][0]["sha256"]

    relocated = tmp_path / "relocated"
    shutil.copytree(bundle, relocated)
    plugin.unlink()
    assert not plugin.exists()

    check_marker = tmp_path / "check-import.sentinel"
    checked = _cli("bundle-check", relocated, "--model", f"fixture={model}",
                   "--json", marker=check_marker)
    assert checked.returncode == 0, checked.stderr
    assert not check_marker.exists(), "bundle-check must not execute the plugin"
    report = json.loads(checked.stdout)
    assert report["integrity"]["ok"] is True
    assert report["resources"]["ok"] is True
    assert report["ready_for_preflight"] is True
    assert report["runtime_dependencies"] == "unchecked"
    assert report["compiled_model_identity"] == "unchecked"
    assert "runnable" not in report

    plain = _cli("bundle-check", relocated, "--model", f"fixture={model}",
                 marker=check_marker)
    assert plain.returncode == 0, plain.stderr
    assert "ready for preflight: yes" in plain.stdout
    assert "runtime dependencies: unchecked" in plain.stdout
    assert "compiled model identity: unchecked" in plain.stdout
    assert "does not certify execution" in plain.stdout

    replay = tmp_path / "replay"
    replay_marker = tmp_path / "replay-import.sentinel"
    result = _cli("bundle-run", relocated, "--model", f"fixture={model}",
                  "--output", replay, marker=replay_marker)
    assert result.returncode == 0, result.stderr
    assert replay_marker.exists()
    summary = json.loads((replay / "summary.json").read_text(encoding="utf-8"))
    assert summary["groups"][0]["successes"] == 0
    assert summary["groups"][0]["errors"] == 0
    manifest = json.loads((replay / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["plugins"][0]["sha256"] == data["plugins"][0]["sha256"]
    assert str(relocated / data["plugins"][0]["bundled_path"]) == manifest["plugins"][0]["path"]
    assert manifest["config"]["robots"][0]["model_path"] == str(model)


def test_tamper_missing_symlink_and_unsafe_paths_are_rejected(tmp_path):
    _model, _plugin, _config, _run, bundle = _case(tmp_path)
    trace = next((bundle / "evidence").glob("trace_*.npz"))
    trace.write_bytes(trace.read_bytes() + b"tamper")
    result = _cli("bundle-check", bundle)
    assert result.returncode == 2
    assert "mismatch" in result.stderr

    _model, _plugin, _config, _run, missing = _case(tmp_path / "missing_case")
    plugin_path = missing / "plugins" / "0000_plugin.py"
    plugin_path.unlink()
    result = _cli("bundle-check", missing)
    assert result.returncode == 2
    assert "missing" in result.stderr

    _model, _plugin, _config, _run, linked = _case(tmp_path / "symlink_case")
    source = linked / "plugins" / "0000_plugin.py"
    target = tmp_path / "outside.py"
    shutil.copyfile(source, target)
    source.unlink()
    try:
        os.symlink(target, source)
    except OSError:
        pytest.skip("symlink creation is unavailable on this host")
    result = _cli("bundle-check", linked)
    assert result.returncode == 2
    assert "symlink" in result.stderr

    _model, _plugin, _config, _run, unsafe = _case(tmp_path / "unsafe_case")
    data = json.loads((unsafe / "bundle.json").read_text(encoding="utf-8"))
    data["inventory"][0]["path"] = "../escape"
    (unsafe / "bundle.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    result = _cli("bundle-check", unsafe)
    assert result.returncode == 2
    assert "unsafe path" in result.stderr


def test_source_drift_and_plugin_provenance_conflict_are_rejected(tmp_path):
    _model, plugin, _config, run = _make_run(tmp_path)
    plugin.write_text(plugin.read_text(encoding="utf-8") + "\n# drift\n", encoding="utf-8")
    _bundle, result = _export(tmp_path, run)
    assert result.returncode == 2
    assert "source drift" in result.stderr

    _model, _plugin, _config, run2 = _make_run(tmp_path / "provenance")
    manifest_path = run2 / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["plugins"] = []
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    _bundle2, conflict = _export(tmp_path / "provenance", run2)
    assert conflict.returncode == 2
    assert "provenance conflict" in conflict.stderr


def test_export_validates_staging_before_publish(tmp_path, monkeypatch):
    _model, plugin, _config, run = _make_run(tmp_path)
    from openmotion import bundles

    output = tmp_path / "bundle"
    staging_paths = []
    before = plugin.read_bytes()

    def reject_staging(staging):
        staging_paths.append(Path(staging))
        raise BundleError("staged bundle rejected")

    monkeypatch.setattr(bundles, "_load_and_check", reject_staging)
    with pytest.raises(BundleError, match="staged bundle rejected"):
        bundles.export_bundle(run, output, root=tmp_path)

    assert len(staging_paths) == 1
    assert staging_paths[0].name.startswith(".bundle.tmp-")
    assert not output.exists()
    assert plugin.read_bytes() == before


def test_export_aborts_when_copied_plugin_bytes_race_with_source(tmp_path, monkeypatch):
    _model, plugin, _config, run = _make_run(tmp_path)
    from openmotion import bundles

    real_copy = bundles._copy_byte_exact
    output = tmp_path / "bundle"
    before = plugin.read_bytes()

    def racing_copy(source, destination):
        digest = real_copy(source, destination)
        if Path(source).resolve() == plugin.resolve():
            with Path(destination).open("ab") as stream:
                stream.write(b"\n# simulated copy race\n")
            return bundles._sha256_file(Path(destination))
        return digest

    monkeypatch.setattr(bundles, "_copy_byte_exact", racing_copy)
    with pytest.raises(BundleError, match="plugin source changed"):
        bundles.export_bundle(run, output, root=tmp_path)

    assert not output.exists()
    assert plugin.read_bytes() == before


def test_check_uses_exact_opaque_original_plugin_provenance(tmp_path, monkeypatch):
    model, plugin, _config, _run, bundle = _case(tmp_path)
    foreign_path = r"C:\archived\plugins\plugin.py"
    bundle_path = bundle / "bundle.json"
    data = json.loads(bundle_path.read_text(encoding="utf-8"))
    data["plugins"][0]["original_path"] = foreign_path

    manifest_path = bundle / "evidence" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["plugins"][0]["path"] = foreign_path
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    from openmotion import bundles
    data["source_experiment"]["manifest_sha256"] = _digest(manifest_path)
    data["inventory"] = bundles._inventory(bundle)
    bundle_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    plugin.unlink()

    monkeypatch.setattr(
        bundles, "_resolve_declared",
        lambda *_args, **_kwargs: pytest.fail("original plugin path must not be resolved"))
    report = bundles.check_bundle(bundle, models=[f"fixture={model}"])
    assert report["ready_for_preflight"] is True
    assert report["runtime_dependencies"] == "unchecked"
    assert report["compiled_model_identity"] == "unchecked"


def test_metadata_claims_conflicting_with_nested_evidence_are_rejected(tmp_path):
    model, _plugin, _config, _run, bundle = _case(tmp_path)

    def claim_packaged_assets(data):
        data["external_resources"]["model_assets_packaged"] = True

    def alter_original_versions(data):
        data["runtime"]["original_versions"] = {"python": "fabricated"}

    def alter_experiment_metric(data):
        data["experiment"]["metrics_version"] = "fabricated"

    cases = [
        ("packaged_assets", claim_packaged_assets, "bundle.external_resources"),
        ("original_versions", alter_original_versions, "original_versions"),
        ("experiment_metric", alter_experiment_metric, "bundle.experiment"),
    ]
    for name, mutate, message in cases:
        tampered = tmp_path / name
        shutil.copytree(bundle, tampered)
        data_path = tampered / "bundle.json"
        data = json.loads(data_path.read_text(encoding="utf-8"))
        mutate(data)
        data_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        result = _cli("bundle-check", tampered, "--model", f"fixture={model}")
        assert result.returncode == 2, (name, result.stdout, result.stderr)
        assert message in result.stderr, (name, result.stderr)


def test_duplicate_unknown_and_mismatched_bindings(tmp_path):
    model, _plugin, _config, _run, bundle = _case(tmp_path)
    with pytest.raises(BundleError, match="duplicate model binding"):
        parse_model_bindings([f"fixture={model}", f"fixture={model}"])

    missing = _cli("bundle-check", bundle, "--json")
    assert missing.returncode == 1
    report = json.loads(missing.stdout)
    assert report["resources"]["missing_bindings"] == ["fixture"]
    assert report["ready_for_preflight"] is False

    other = tmp_path / "other.xml"
    other.write_text("<mujoco/>", encoding="utf-8")
    mismatched = _cli("bundle-check", bundle, "--model", f"fixture={other}", "--json")
    assert mismatched.returncode == 1
    report = json.loads(mismatched.stdout)
    assert report["resources"]["mismatched_bindings"] == ["fixture"]

    unknown = _cli("bundle-check", bundle, "--model", f"other={model}")
    assert unknown.returncode == 1


def test_changed_include_is_rejected_by_compiled_model_preflight(tmp_path):
    model, _plugin, _config, _run, bundle = _case(tmp_path, include=True)
    checked = _cli("bundle-check", bundle, "--model", f"fixture={model}", "--json")
    assert checked.returncode == 0

    body = tmp_path / "body.xml"
    body.write_text(body.read_text(encoding="utf-8").replace('size=".04"', 'size=".05"'),
                    encoding="utf-8")
    output = tmp_path / "replay"
    marker = tmp_path / "must-not-import.sentinel"
    result = _cli("bundle-run", bundle, "--model", f"fixture={model}",
                  "--output", output, marker=marker)
    assert result.returncode == 2
    assert "compiled model hash differs" in result.stderr
    assert not marker.exists(), "controller must not start after preflight mismatch"
    assert not output.exists()


def test_existing_output_is_preserved_before_preflight_or_import(tmp_path):
    model, _plugin, _config, _run, bundle = _case(tmp_path)
    output = tmp_path / "existing"
    output.mkdir()
    sentinel = output / "keep.txt"
    sentinel.write_text("preserve", encoding="utf-8")
    marker = tmp_path / "must-not-import.sentinel"
    result = _cli("bundle-run", bundle, "--model", f"fixture={model}",
                  "--output", output, marker=marker)
    assert result.returncode == 2
    assert "refusing to overwrite" in result.stderr
    assert sentinel.read_text(encoding="utf-8") == "preserve"
    assert not marker.exists()


def test_unsupported_schema_and_controller_resources_are_explicit(tmp_path):
    _model, _plugin, _config, run = _make_run(tmp_path)
    manifest_path = run / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["schema_version"] = 99
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    _bundle, result = _export(tmp_path, run)
    assert result.returncode == 2
    assert "unsupported manifest schema" in result.stderr

    from openmotion.bundles import _controller_requirements
    requirements = _controller_requirements({"controllers": [{"id": "onnx"}]}, [])
    assert requirements[0]["supported"] is False
    assert "ONNX" in requirements[0]["reason"]


def test_invalid_output_is_refused_before_bundle_loading_or_simulation(tmp_path, monkeypatch):
    import openmotion.bundles as bundles
    source = tmp_path / "source"
    source.mkdir()
    def unexpected(*args, **kwargs):
        raise AssertionError("invalid output must be refused before bundle loading")
    monkeypatch.setattr(bundles, "_load_and_check", unexpected)
    with pytest.raises(bundles.BundleError, match="inside the source bundle"):
        bundles.run_bundle(source, models=[], output=source / "replay")
    assert not (source / "replay").exists()
    link = tmp_path / "broken-output"
    try:
        link.symlink_to(tmp_path / "missing-target", target_is_directory=True)
    except OSError:
        pytest.skip("symlink creation is unavailable on this host")
    with pytest.raises(FileExistsError, match="overwrite"):
        bundles.run_bundle(source, models=[], output=link)
    assert link.is_symlink()
