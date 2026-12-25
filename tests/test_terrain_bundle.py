# Portable terrain bundle, resource relocation and native identity tests.
from __future__ import annotations

import hashlib
import json
import shutil
import struct
import zlib
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_obj(path: Path, z: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "v 0 0 0\nv 1 0 0\nv 0 1 0\n"
        f"v 0 0 {z}\n"
        "f 1 2 3\nf 1 3 4\nf 1 4 2\nf 2 4 3\n",
        encoding="utf-8")


def _write_png(path: Path, value: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + kind + data +
                struct.pack(">I", zlib.crc32(kind + data) & 0xffffffff))

    raw = bytes([0, value, value, value, 255])
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n" +
        chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 6, 0, 0, 0)) +
        chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def _write_terrain_experiment(run: Path, *, profile: str = "catalog",
                              method: str = "stand", terrain: str = "flat",
                              seed: int = 1001, duration: float = .10) -> dict:
    from openmotion.bench.terrain_matrix import terrain_parameters, trial
    run.mkdir(parents=True)
    for name in ("runs", "traces", "models"):
        (run / name).mkdir()
    row = trial(("microduck" if profile == "catalog" else "unitree_g1",
                 method, terrain, seed, duration, str(run), .2, profile,
                 "diagnostic_unchecked", 1.0))
    assert row["status"] == "completed", row.get("error")
    (run / "runs.jsonl").write_text(json.dumps(row, allow_nan=False) + "\n",
                                    encoding="utf-8")
    source = {str(path.relative_to(ROOT)): _sha(path)
              for path in (ROOT / "openmotion").rglob("*.py")}
    manifest = {
        "schema": 4, "role": "diagnostic", "created_utc": "2026-01-01T00:00:00Z",
        "robots": [row["robot"]], "methods": [row["method"]],
        "terrains": [row["terrain"]], "seeds": [row["seed"]],
        "duration_s": duration, "command_scale": .2,
        "body_profile": row["body_profile"], "difficulty": row.get("difficulty", 1.),
        "terrain_parameters": {row["terrain"]: terrain_parameters(
            row["terrain"], row.get("difficulty", 1.))},
        "requests": 1, "preflight_sha256": None, "source_sha256": source,
        "protocol": row["protocol"],
    }
    (run / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"run": run, "row": row, "manifest": manifest}


def _bindings(bundle: dict, directory: Path, run_root: Path | None = None) -> list[str]:
    values = []
    for index, record in enumerate(bundle["resources"]):
        source = Path(record["original_path"])
        if not source.is_absolute() and run_root is not None:
            source = run_root / source
        target = directory / str(index) / source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        values.append(f"{record['key']}={target}")
    return values


def _export(case: dict, tmp_path: Path):
    from openmotion.terrain_bundle import export_terrain_bundle
    bundle = tmp_path / "bundle"
    export_terrain_bundle(case["run"], bundle)
    return bundle, json.loads((bundle / "bundle.json").read_text(encoding="utf-8"))


def test_capture_matches_native_lookup_and_relocates_without_original_paths(tmp_path):
    from openmotion.model_assets import (assets_from_bindings, capture_xml_model,
                                         semantic_model_sha256)
    scene = tmp_path / "source"
    (scene / "sub").mkdir(parents=True)
    (scene / "main.xml").write_text(
        '<mujoco><compiler meshdir="meshes"/><include file="sub/child.xml"/>'
        '<worldbody><geom type="mesh" mesh="m"/></worldbody></mujoco>',
        encoding="utf-8")
    (scene / "sub" / "child.xml").write_text(
        '<mujoco><asset><mesh name="m" file="tet.obj"/></asset></mujoco>',
        encoding="utf-8")
    _write_obj(scene / "meshes" / "tet.obj", 10.)
    _write_obj(scene / "sub" / "tet.obj", 3.)
    capture = capture_xml_model(scene / "main.xml", key_prefix="fixture")
    assert capture["native_verification"]["performed"] is True
    assert Path(capture["resources"][-1]["original_path"]) == (
        scene / "meshes" / "tet.obj").resolve()

    relocated = tmp_path / "elsewhere"
    bindings = {}
    for index, record in enumerate(capture["resources"]):
        target = relocated / f"file-{index}.bin"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(Path(record["original_path"]).read_bytes())
        bindings[record["key"]] = target
    assets = assets_from_bindings(capture, bindings)
    shutil.rmtree(scene)
    import mujoco
    rebuilt = mujoco.MjSpec.from_string(capture["xml"], assets=assets).compile()
    assert semantic_model_sha256(rebuilt) == capture["compiled_semantic_sha256"]


def test_semantic_identity_covers_physics_mesh_and_texture_without_path_dependence(tmp_path):
    from openmotion.model_assets import semantic_model_sha256
    import mujoco

    def compile_model(tag, *, z="1", texture=10):
        mesh = tmp_path / f"{tag}-{z}.obj"
        _write_obj(mesh, float(z))
        tex = tmp_path / f"{tag}-{texture}.png"
        _write_png(tex, texture)
        xml = (f'<mujoco><compiler angle="radian"/>'
               f'<asset><mesh name="m" file="{mesh}"/>'
               f'<texture name="t" type="2d" file="{tex}"/></asset>'
               f'<worldbody><body name="b" pos="0 0 1"><freejoint/>'
               f'<geom name="g" type="mesh" mesh="m" mass="1" friction=".8 .1 .1"/>'
               f'</body><geom type="plane" size="2 2 .1"/></worldbody></mujoco>')
        return mujoco.MjModel.from_xml_string(xml)

    base_xml = ('<mujoco><worldbody><body name="b">'
                '<joint name="j" type="hinge" damping=".1"/>'
                '<geom type="sphere" size=".1" mass="1"/></body></worldbody>'
                '<actuator><general joint="j" gaintype="fixed" gainprm="1 0 0"/></actuator></mujoco>')
    base = mujoco.MjModel.from_xml_string(base_xml)
    baseline = semantic_model_sha256(base)
    variants = {
        "gravity": base_xml.replace("<worldbody>", '<option gravity="0 0 -9.8"/><worldbody>'),
        "timestep": base_xml.replace("<worldbody>", '<option timestep=".003"/><worldbody>'),
        "damping": base_xml.replace('damping=".1"', 'damping=".2"'),
        "mass": base_xml.replace('mass="1"', 'mass="2"'),
        "gain": base_xml.replace('gainprm="1 0 0"', 'gainprm="1.01 0 0"'),
        "geom": base_xml.replace('size=".1"', 'size=".12"'),
    }
    for label, xml in variants.items():
        assert semantic_model_sha256(mujoco.MjModel.from_xml_string(xml)) != baseline, label
    assert semantic_model_sha256(compile_model("base")) != semantic_model_sha256(
        compile_model("base", z="2"))
    assert semantic_model_sha256(compile_model("base")) != semantic_model_sha256(
        compile_model("base", texture=20))


def test_seed_1000_and_10_scene_model_actual_save(tmp_path):
    from openmotion.bench.terrain_matrix import trial
    out = tmp_path / "run"
    for name in ("runs", "traces", "models"):
        (out / name).mkdir(parents=True)
    for seed in (1000, 10):
        row = trial(("microduck", "stand", "flat", seed, .02, str(out), .2,
                     "catalog", "diagnostic_unchecked", 1.0))
        assert row["status"] == "completed", row.get("error")
        assert row["scene_model"]["path"].endswith(
            f"microduck__stand__flat__s{seed}__catalog.mjb")
        saved = out / row["scene_model"]["path"]
        assert saved.is_file() and saved.stat().st_size == row["scene_model"]["size"]
        saved.unlink()
        assert row["scene_model"]["path"] != (
            f"models/microduck__stand__flat__s{seed}.mjb")


def test_classical_bundle_relocates_and_preserves_input_evidence(tmp_path):
    from openmotion.bench.compare import load_experiment
    from openmotion.terrain_bundle import check_terrain_bundle, run_terrain_bundle
    case = _write_terrain_experiment(tmp_path / "run")
    original = {name: (case["run"] / name).read_bytes()
                for name in ("manifest.json", "runs.jsonl")}
    trace = case["run"] / case["row"]["trace"]
    original_trace = trace.read_bytes()
    bundle, data = _export(case, tmp_path)
    assert data["requirements"]["replayable"] is True
    assert (bundle / "evidence" / "manifest.json").read_bytes() == original["manifest.json"]
    assert (bundle / "evidence" / "runs.jsonl").read_bytes() == original["runs.jsonl"]
    assert (bundle / "evidence" / case["row"]["trace"]).read_bytes() == original_trace

    bindings = _bindings(data, tmp_path / "relocated", case["run"])
    assert check_terrain_bundle(bundle, resources=bindings)["ready_for_preflight"] is True
    output = tmp_path / "replay"
    result = run_terrain_bundle(bundle, resources=bindings, output=output, root=ROOT)
    assert result["completed"] == 1
    assert (case["run"] / "manifest.json").read_bytes() == original["manifest.json"]
    assert (case["run"] / "runs.jsonl").read_bytes() == original["runs.jsonl"]
    assert trace.read_bytes() == original_trace
    replay = load_experiment(output)
    assert replay["manifest"]["replay_of"] == "bundle"
    row = json.loads((output / "runs.jsonl").read_text(encoding="utf-8"))
    assert row["replay_verification"]["checks"]
    assert row["wall_s"] > 0
    assert row["model_xml"]["resources"] == case["row"]["model_xml"]["resources"]
    assert row["controller_recipe"] == case["row"]["controller_recipe"]
    replay_bundle = tmp_path / "replay-bundle"
    from openmotion.terrain_bundle import export_terrain_bundle
    export_terrain_bundle(output, replay_bundle)
    nested = json.loads((replay_bundle / "bundle.json").read_text(encoding="utf-8"))
    assert nested["requirements"]["replayable"] is True


def test_bundle_rejects_missing_unknown_and_wrong_resources_before_simulation(
        tmp_path, monkeypatch):
    import openmotion.bench.terrain_matrix as terrain
    from openmotion.terrain_bundle import BundleError, run_terrain_bundle
    case = _write_terrain_experiment(tmp_path / "run")
    bundle, data = _export(case, tmp_path)
    bindings = _bindings(data, tmp_path / "relocated", case["run"])
    calls = []
    monkeypatch.setattr(terrain, "trial", lambda *a, **k: calls.append(1))

    with pytest.raises(BundleError, match="resources are not ready"):
        run_terrain_bundle(bundle, resources=bindings[:-1], output=tmp_path / "r1")
    with pytest.raises(BundleError, match="unknown"):
        run_terrain_bundle(bundle, resources=bindings + ["not:a:key=x"],
                           output=tmp_path / "r2")
    wrong = list(bindings)
    target = next(record for record in data["resources"] if record["role"] == "asset")
    for value in wrong:
        key, path = value.split("=", 1)
        if key == target["key"]:
            Path(path).write_bytes(Path(path).read_bytes() + b"tamper")
            break
    else:
        raise AssertionError("no asset resource")
    with pytest.raises(BundleError, match="mismatched"):
        run_terrain_bundle(bundle, resources=wrong, output=tmp_path / "r3")
    assert calls == []


def test_legacy_missing_provenance_exports_non_replayable(tmp_path):
    from openmotion.terrain_bundle import (BundleError, check_terrain_bundle,
                                           run_terrain_bundle)
    case = _write_terrain_experiment(tmp_path / "original")
    legacy = tmp_path / "legacy"
    shutil.copytree(case["run"], legacy)
    row = json.loads((legacy / "runs.jsonl").read_text(encoding="utf-8"))
    for key in ("model_xml", "resources", "controller_recipe", "first_action_sha256"):
        row.pop(key, None)
    (legacy / "runs.jsonl").write_text(json.dumps(row, allow_nan=False) + "\n",
                                       encoding="utf-8")
    case["run"] = legacy
    bundle, data = _export(case, tmp_path)
    assert data["requirements"]["replayable"] is False
    assert data["requirements"]["reasons"]
    checked = check_terrain_bundle(bundle)
    assert checked["integrity"]["ok"] is True
    assert checked["ready_for_preflight"] is False
    with pytest.raises(BundleError, match="non-replayable"):
        run_terrain_bundle(bundle, resources=[], output=tmp_path / "nope")
    with pytest.raises(BundleError, match="rejects resource"):
        check_terrain_bundle(bundle, resources=["anything=x"])


def test_extra_or_tampered_bundle_evidence_is_rejected(tmp_path):
    from openmotion.terrain_bundle import BundleError, check_terrain_bundle
    case = _write_terrain_experiment(tmp_path / "run")
    bundle, _ = _export(case, tmp_path)
    (bundle / "extra.txt").write_text("extra", encoding="utf-8")
    with pytest.raises(BundleError, match="inventory mismatch"):
        check_terrain_bundle(bundle)
    (bundle / "extra.txt").unlink()
    runs = bundle / "evidence" / "runs.jsonl"
    runs.write_bytes(runs.read_bytes() + b" ")
    with pytest.raises(BundleError, match="inventory|evidence"):
        check_terrain_bundle(bundle)


@pytest.mark.parametrize("field", [
    "scene_sha256", "semantic_model_sha256", "reset_qpos_sha256",
    "initial_observation_sha256", "first_action_sha256"])
def test_strict_replay_rejects_each_frozen_identity_before_action(tmp_path, field):
    from openmotion.bench.terrain_matrix import trial
    case = _write_terrain_experiment(tmp_path / "run")
    row = case["row"]
    model_xml = (case["run"] / row["model_xml"]["path"]).read_text(encoding="utf-8")
    model_assets = {record["original_path"]: Path(record["original_path"]).read_bytes()
                    for record in row["model_xml"]["resources"]}
    expected = json.loads(json.dumps(row))
    expected[field] = "0" * 64
    context = {"expected": expected, "resources": {}, "model_xml": model_xml,
               "model_assets": model_assets}
    dest = tmp_path / ("replay-" + field)
    for name in ("runs", "traces", "models"):
        (dest / name).mkdir(parents=True)
    job = ("microduck", "stand", "flat", 1001, .10, str(dest), .2,
           "catalog", "diagnostic_unchecked", 1.0)
    result = trial(job, replay_context=context)
    assert result["status"] == "error"
    assert "differs" in result["error"] or "differ" in result["error"]


def test_difficulty_identity_mismatch_is_rejected_before_actions(tmp_path):
    from openmotion.bench.terrain_matrix import trial
    case = _write_terrain_experiment(tmp_path / "run", terrain="ramp")
    row = case["row"]
    model_xml = (case["run"] / row["model_xml"]["path"]).read_text(encoding="utf-8")
    model_assets = {record["original_path"]: Path(record["original_path"]).read_bytes()
                    for record in row["model_xml"]["resources"]}
    dest = tmp_path / "difficulty"
    for name in ("runs", "traces", "models"):
        (dest / name).mkdir(parents=True)
    job = ("microduck", "stand", "ramp", 1001, .10, str(dest), .2,
           "catalog", "diagnostic_unchecked", 1.5)
    result = trial(job, replay_context={
        "expected": row, "resources": {}, "model_xml": model_xml,
        "model_assets": model_assets})
    assert result["status"] == "error"
    assert "scene" in result["error"] or "protocol" in result["error"]


def _combine_experiments(target: Path, cases: list[dict]) -> None:
    for name in ("runs", "traces", "models"):
        (target / name).mkdir(parents=True)
    rows = []
    for case in cases:
        for name in ("runs", "traces", "models"):
            for source in (case["run"] / name).rglob("*"):
                if source.is_file():
                    relative = source.relative_to(case["run"])
                    destination = target / relative
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, destination)
        rows.append(json.loads((case["run"] / "runs.jsonl").read_text(encoding="utf-8")))
    (target / "runs.jsonl").write_text(
        "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows),
        encoding="utf-8")
    manifest = json.loads(json.dumps(cases[0]["manifest"]))
    manifest["robots"] = sorted({row["robot"] for row in rows})
    manifest["methods"] = sorted({row["method"] for row in rows})
    manifest["terrains"] = sorted({row["terrain"] for row in rows})
    manifest["seeds"] = sorted({row["seed"] for row in rows})
    manifest["requests"] = len(rows)
    manifest["body_profile"] = "mixed"
    (target / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")


def test_heterogeneous_profiles_and_recipes_replay_per_row(tmp_path):
    from openmotion.terrain_bundle import check_terrain_bundle, run_terrain_bundle
    classical = _write_terrain_experiment(
        tmp_path / "classical", method="stand", duration=.04)
    native = _write_terrain_experiment(
        tmp_path / "native", profile="playground", method="playground",
        duration=.04)
    combined = tmp_path / "combined"
    _combine_experiments(combined, [classical, native])
    bundle, data = _export({"run": combined, "row": classical["row"],
                            "manifest": json.loads(
                                (combined / "manifest.json").read_text())}, tmp_path)
    requirements = data["requirements"]
    assert requirements["replayable"] is True, requirements["reasons"]
    assert requirements["body_profiles"] == ["catalog", "playground"]
    assert len(requirements["controller_recipe_sha256"]) == 2
    bindings = _bindings(data, tmp_path / "relocated", combined)
    assert check_terrain_bundle(bundle, resources=bindings)["ready_for_preflight"] is True
    result = run_terrain_bundle(bundle, resources=bindings,
                                output=tmp_path / "replay", root=ROOT)
    assert result["completed"] == 2
    rows = [json.loads(line) for line in
            (tmp_path / "replay" / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {row["controller_recipe"]["kind"] for row in rows} == {
        "classical", "playground"}
    assert {row["body_profile"] for row in rows} == {"catalog", "playground"}


def test_export_packages_no_model_or_policy_payloads(tmp_path):
    case = _write_terrain_experiment(
        tmp_path / "run", profile="playground", method="playground", duration=.04)
    bundle, data = _export(case, tmp_path)
    payload_suffixes = {".mjb", ".obj", ".stl", ".png", ".onnx", ".yaml",
                        ".safetensors", ".xml"}
    files = [path for path in bundle.rglob("*") if path.is_file()]
    relative = [path.relative_to(bundle).as_posix() for path in files]
    assert not [name for name in relative
                if Path(name).suffix.lower() in payload_suffixes], relative
    assert not [name for name in relative if name.startswith("evidence/models/")]
    roles = {record["role"] for record in data["resources"]}
    assert "deployment_xml" in roles
    assert "policy_weights" in roles
    snapshot = bundle / "evidence" / "source_snapshot.zip"
    if snapshot.is_file():
        import zipfile
        with zipfile.ZipFile(snapshot) as archive:
            assert not [name for name in archive.namelist()
                        if Path(name).suffix.lower() in payload_suffixes]


def test_replay_output_is_rejected_anywhere_inside_bundle_root(tmp_path):
    from openmotion.terrain_bundle import BundleError, run_terrain_bundle
    case = _write_terrain_experiment(tmp_path / "run", duration=.04)
    bundle, data = _export(case, tmp_path)
    bindings = _bindings(data, tmp_path / "relocated", case["run"])
    for index, target in enumerate((bundle, bundle / "new",
                                    bundle / "evidence" / "nested")):
        with pytest.raises((BundleError, FileExistsError), match="inside|itself|exist"):
            run_terrain_bundle(bundle, resources=bindings,
                               output=target, root=ROOT)
    alias = tmp_path / "bundle-alias"
    try:
        alias.symlink_to(bundle, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks unavailable")
    with pytest.raises(BundleError, match="inside"):
        run_terrain_bundle(bundle, resources=bindings,
                           output=alias / "replay", root=ROOT)


def test_late_trace_mismatch_keeps_partial_replay_evidence(tmp_path, monkeypatch):
    import openmotion.bench.terrain_matrix as terrain
    from openmotion.terrain_bundle import BundleError, run_terrain_bundle
    case = _write_terrain_experiment(tmp_path / "run", duration=.04)
    bundle, data = _export(case, tmp_path)
    bundle_before = {path.relative_to(bundle).as_posix(): _sha(path)
                     for path in bundle.rglob("*") if path.is_file()}
    bindings = _bindings(data, tmp_path / "relocated", case["run"])
    real = terrain.trial

    def tampered(job, replay_context=None):
        row = real(job, replay_context=replay_context)
        if row.get("status") == "completed":
            trace = Path(job[5]) / row["trace"]
            with np.load(trace, allow_pickle=False) as loaded:
                arrays = {name: np.asarray(loaded[name]) for name in loaded.files}
            arrays["qpos"] = arrays["qpos"] + 1e-6
            np.savez(trace, **arrays)
        return row

    monkeypatch.setattr(terrain, "trial", tampered)
    output = tmp_path / "partial"
    with pytest.raises(BundleError, match="partial evidence retained"):
        run_terrain_bundle(bundle, resources=bindings, output=output, root=ROOT)
    assert (output / "manifest.json").is_file()
    assert (output / "runs.jsonl").is_file()
    assert (output / "replay_status.json").is_file()
    status = json.loads((output / "replay_status.json").read_text(encoding="utf-8"))
    assert status["status"] == "validation_failed"
    assert status["validation"]["partial"] is True
    assert status["validation"]["failure"]
    assert status["validation"]["timing_semantics"]
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["replay_status"] == "validation_failed"
    rows = (output / "runs.jsonl").read_text(encoding="utf-8").splitlines()
    assert rows
    assert "replay_verification" in json.loads(rows[0])
    after = {path.relative_to(bundle).as_posix(): _sha(path)
             for path in bundle.rglob("*") if path.is_file()}
    assert after == bundle_before


def test_cli_terrain_bundle_export_check_and_run(tmp_path):
    from openmotion.cli import main
    case = _write_terrain_experiment(tmp_path / "run")
    bundle = tmp_path / "cli-bundle"
    assert main(["bundle-export", str(case["run"]), "--output", str(bundle)]) == 0
    data = json.loads((bundle / "bundle.json").read_text(encoding="utf-8"))
    bindings = _bindings(data, tmp_path / "cli-relocated", case["run"])
    check_args = ["bundle-check", str(bundle)]
    for value in bindings:
        check_args += ["--resource", value]
    assert main(check_args) == 0
    output = tmp_path / "cli-replay"
    run_args = ["bundle-run", str(bundle), "--output", str(output)]
    for value in bindings:
        run_args += ["--resource", value]
    assert main(run_args) == 0
    assert (output / "manifest.json").is_file()
    assert (output / "runs.jsonl").is_file()


def test_microduck_onnx_terrain_relocated_smoke(tmp_path):
    from openmotion.terrain_bundle import run_terrain_bundle
    case = _write_terrain_experiment(tmp_path / "run", method="velstand",
                                     duration=.06)
    bundle, data = _export(case, tmp_path)
    assert data["requirements"]["replayable"] is True, data["requirements"]["reasons"]
    keys = {record["key"] for record in data["resources"]}
    assert "policy:weights" in keys
    bindings = _bindings(data, tmp_path / "relocated", case["run"])
    result = run_terrain_bundle(bundle, resources=bindings,
                                output=tmp_path / "replay", root=ROOT)
    assert result["completed"] == 1
    row = json.loads((tmp_path / "replay" / "runs.jsonl").read_text(encoding="utf-8"))
    assert row["controller_recipe"]["kind"] == "onnx"
    assert row["replay_verification"]["first_action_sha256"] == (
        case["row"]["first_action_sha256"])


@pytest.mark.parametrize("profile,method", [("playground", "playground"),
                                            ("agile", "agile")])
def test_native_playground_and_agile_relocated_smoke(tmp_path, profile, method):
    from openmotion.terrain_bundle import check_terrain_bundle, run_terrain_bundle
    case = _write_terrain_experiment(tmp_path / "run", profile=profile,
                                     method=method, duration=.06)
    bundle, data = _export(case, tmp_path)
    assert data["requirements"]["replayable"] is True, data["requirements"]["reasons"]
    bindings = _bindings(data, tmp_path / "relocated", case["run"])
    assert check_terrain_bundle(bundle, resources=bindings)["ready_for_preflight"] is True
    result = run_terrain_bundle(bundle, resources=bindings,
                                output=tmp_path / "replay", root=ROOT)
    assert result["completed"] == 1
    row = json.loads((tmp_path / "replay" / "runs.jsonl").read_text(encoding="utf-8"))
    assert row["replay_verification"]["semantic_model_sha256"] == (
        case["row"]["semantic_model_sha256"])
    keys = {record["key"] for record in data["resources"]}
    assert any(key.endswith(":weights") for key in keys)


@pytest.mark.parametrize("profile,method,tamper_role", [
    ("playground", "playground", "policy_weights"),
    ("agile", "agile", "policy_metadata"),
    ("agile", "agile", "policy_state")])
def test_native_policy_resource_tamper_is_refused_before_controller(
        tmp_path, monkeypatch, profile, method, tamper_role):
    import openmotion.bench.terrain_matrix as terrain
    from openmotion.terrain_bundle import BundleError, run_terrain_bundle
    case = _write_terrain_experiment(tmp_path / "run", profile=profile,
                                     method=method, duration=.04)
    bundle, data = _export(case, tmp_path)
    bindings = _bindings(data, tmp_path / "relocated", case["run"])
    target = next(record for record in data["resources"]
                  if record["role"] == tamper_role)
    for index, value in enumerate(bindings):
        key, path = value.split("=", 1)
        if key == target["key"]:
            Path(path).write_bytes(Path(path).read_bytes() + b"wrong")
            break
    else:
        raise AssertionError(f"resource role {tamper_role} not found")
    calls = []
    monkeypatch.setattr(terrain, "trial", lambda *a, **k: calls.append(1))
    with pytest.raises(BundleError, match="mismatched"):
        run_terrain_bundle(bundle, resources=bindings,
                           output=tmp_path / "replay", root=ROOT)
    assert calls == []
