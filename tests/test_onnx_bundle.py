"""Declaration-driven ONNX policy provenance and portable bundle contracts."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from openmotion.bundles import (
    BundleError, _inventory, _sha256_file, check_bundle, export_bundle,
    parse_policy_bindings, run_bundle,
)
from openmotion.policies.onnx import (
    CONTRACT_SCHEMA, PROVENANCE_SCHEMA, STORAGE_EXTERNAL_DATA,
    STORAGE_SELF_CONTAINED, STORAGE_UNVERIFIED, ObservationBlock,
    OnnxPolicyController, OnnxPolicySpec, contract_sha256, inspect_model_storage,
    normalize_contract,
)

ROOT = Path(__file__).resolve().parents[1]

SCENE = """<mujoco><option timestep="0.002" gravity="0 0 0"/>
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


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _cli(*args, cwd=ROOT):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run(
        [sys.executable, "-m", "openmotion", *map(str, args)],
        cwd=cwd, env=env, text=True, capture_output=True,
    )


def _write_scene(root, *, include=False):
    model = root / "scene.xml"
    if include:
        body = root / "body.xml"
        body.write_text("<mujocoinclude>" + SCENE.removeprefix("<mujoco>").removesuffix("</mujoco>")
                        + "</mujocoinclude>", encoding="utf-8")
        model.write_text('<mujoco><include file="body.xml"/></mujoco>', encoding="utf-8")
    else:
        model.write_text(SCENE, encoding="utf-8")
    return model


def _tiny_onnx(path, *, state=False, external=False, dynamic_state=False):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper
    inputs = [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, 4])]
    outputs = []
    bias = numpy_helper.from_array(
        np.array([[0.2, -0.1]], dtype=np.float32), name="action_bias")
    if external:
        nodes = [helper.make_node("Identity", ["action_bias"], ["actions"])]
        initializers = [bias]
    else:
        nodes = [
            helper.make_node("Slice", ["obs", "starts", "ends", "axes"], ["obs_slice"]),
            helper.make_node("Add", ["obs_slice", "action_bias"], ["actions"]),
        ]
        initializers = [
            numpy_helper.from_array(np.array([0], dtype=np.int64), name="starts"),
            numpy_helper.from_array(np.array([2], dtype=np.int64), name="ends"),
            numpy_helper.from_array(np.array([1], dtype=np.int64), name="axes"),
            bias,
        ]
    outputs.append(helper.make_tensor_value_info("actions", TensorProto.FLOAT, [1, 2]))
    if state:
        state_shape = ["batch", "state"] if dynamic_state else [1, 2]
        inputs.append(helper.make_tensor_value_info("h_in", TensorProto.FLOAT, state_shape))
        outputs.append(helper.make_tensor_value_info("h_out", TensorProto.FLOAT, state_shape))
        nodes.append(helper.make_node("Identity", ["h_in"], ["h_out"]))
    graph = helper.make_graph(nodes, "tiny_policy", inputs, outputs, initializer=initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    if external:
        onnx.external_data_helper.convert_model_to_external_data(
            model, all_tensors_to_one_file=True, location="weights.bin",
            size_threshold=0, convert_attribute=False)
        onnx.save_model(model, str(path), save_as_external_data=True,
                        all_tensors_to_one_file=True, location="weights.bin",
                        size_threshold=0)
    else:
        onnx.save(model, str(path))
    return path


def _policy_mapping(model_name, *, state=False, action_scale=0.5):
    mapping = {
        "model": model_name,
        "control_hz": 50,
        "output_mode": "raw_offset",
        "action_scale": action_scale,
        "command_size": 1,
        "initial_command": [0.0],
        "observation_input": "obs",
        "action_output": "actions",
        "policy_joints": ["left_knee", "right_knee"],
        "observation": [
            {"key": "joint_pos_rel_home", "size": 2, "scale": [1.0, 1.0]},
            {"key": "last_action", "size": 2},
        ],
    }
    if state:
        mapping["state_io"] = [{"input": "h_in", "output": "h_out"}]
        mapping["state_shapes"] = {"h_in": [1, 2]}
    return mapping


def _write_case(root, *, state=False, include=False, external=False):
    root.mkdir(parents=True, exist_ok=True)
    model = _write_scene(root, include=include)
    policy = _tiny_onnx(root / "policy.onnx", state=state, external=external)
    (root / "policy.json").write_text(
        json.dumps(_policy_mapping("policy.onnx", state=state)), encoding="utf-8")
    config = {
        "schema_version": 1,
        "name": "onnx_bundle_fixture",
        "robots": [{"id": "fixture", "model_path": model.name}],
        "controllers": [{"id": "onnx", "parameters": {"spec": "policy.json"}}],
        "simulation": {"dt": 0.01, "settle_time": 0.0},
        "evaluation": {
            "task": "stand", "duration_s": 0.06, "seeds": [0],
            "joint_noise_std": 0.0, "stop_on_fall": True,
            "max_tilt_rad": 0.6, "min_forward_height_ratio": 0.5,
        },
    }
    (root / "experiment.yaml").write_text(json.dumps(config, indent=2), encoding="utf-8")
    run = root / "run"
    result = _cli("run", root / "experiment.yaml", "--output", run, "--root", root)
    assert result.returncode == 0, result.stderr
    return {
        "root": root, "model": model, "policy": policy, "config": root / "experiment.yaml",
        "run": run, "data": json.loads((run / "runs.jsonl").read_text(encoding="utf-8")),
    }


def _export(case):
    bundle = case["root"] / "bundle"
    result = _cli("bundle-export", case["run"], "--output", bundle,
                  "--root", case["root"])
    assert result.returncode == 0, result.stderr
    data = json.loads((bundle / "bundle.json").read_text(encoding="utf-8"))
    return bundle, data


def test_contract_roundtrip_is_source_path_independent():
    spec = OnnxPolicySpec(
        "a.onnx", ("left_knee", "right_knee"),
        (ObservationBlock("joint_pos_rel_home", 2, scale=(1.0, 1.0)),
         ObservationBlock("last_action", 2)),
        50, action_scale=0.5, command_size=1, initial_command=(0.0,),
        observation_input="obs", action_output="actions",
        state_io=(("h_in", "h_out"),), state_shapes=(("h_in", (1, 2)),),
    )
    contract = spec.to_contract()
    assert "model" not in contract
    assert contract["state_io"] == [{"input": "h_in", "output": "h_out"}]
    assert contract["state_shapes"] == {"h_in": [1, 2]}
    assert normalize_contract(contract) == contract
    rebuilt = OnnxPolicySpec.from_mapping({**contract, "model": "b.onnx"})
    assert rebuilt.to_contract() == contract
    assert contract_sha256(contract) == contract_sha256(spec.to_contract())
    assert contract_sha256(contract) == contract_sha256(
        OnnxPolicySpec.from_mapping({**contract, "model": "elsewhere.onnx"}).to_contract())
    with pytest.raises(ValueError, match="checkpoint location"):
        normalize_contract({**contract, "model": "a.onnx"})


def test_storage_inspection_and_optional_parser(tmp_path, monkeypatch):
    internal = tmp_path / "internal.onnx"
    _tiny_onnx(internal)
    assert inspect_model_storage(internal.read_bytes())["status"] == STORAGE_SELF_CONTAINED

    external = tmp_path / "external.onnx"
    _tiny_onnx(external, external=True)
    report = inspect_model_storage(external.read_bytes())
    assert report["status"] == STORAGE_EXTERNAL_DATA
    assert (tmp_path / "weights.bin").is_file()

    monkeypatch.setitem(sys.modules, "onnx", None)
    report = inspect_model_storage(internal.read_bytes())
    assert report["status"] == STORAGE_UNVERIFIED
    assert "not importable" in report["reason"]


def test_controller_recurrence_timing_and_provenance(tmp_path):
    pytest.importorskip("onnxruntime")
    model = _tiny_onnx(tmp_path / "policy.onnx", state=True)
    spec = OnnxPolicySpec.from_mapping(
        {**_policy_mapping("policy.onnx", state=True), "model": str(model)})
    controller = OnnxPolicyController(spec)
    robot = type("R", (), {
        "joint_names": ("left_knee", "right_knee"),
        "home": np.zeros(2), "dt": 0.01,
    })()
    controller.reset(robot)
    observation = {"t": 0.0, "joint_pos_rel_home": np.zeros(2)}
    assert np.allclose(controller.act(observation).offsets, [0.1, -0.05])
    controller.act({**observation, "t": 0.01})
    controller.act({**observation, "t": 0.02})
    provenance = controller.provenance
    assert provenance["provenance_schema"] == PROVENANCE_SCHEMA
    assert provenance["policy_contract_schema"] == CONTRACT_SCHEMA
    assert provenance["storage"]["status"] == STORAGE_SELF_CONTAINED
    assert provenance["model_sha256"] == _digest(model)
    assert provenance["policy_contract"]["state_io"] == [{"input": "h_in", "output": "h_out"}]
    assert provenance["policy_contract"]["state_shapes"] == {"h_in": [1, 2]}
    assert provenance["policy_contract_sha256"] == contract_sha256(
        provenance["policy_contract"])


def test_dynamic_recurrent_state_uses_declared_shape(tmp_path):
    pytest.importorskip("onnxruntime")
    model = _tiny_onnx(tmp_path / "dynamic.onnx", state=True, dynamic_state=True)
    mapping = {**_policy_mapping("dynamic.onnx", state=True), "model": str(model)}
    controller = OnnxPolicyController(OnnxPolicySpec.from_mapping(mapping))
    robot = type("R", (), {
        "joint_names": ("left_knee", "right_knee"),
        "home": np.zeros(2), "dt": 0.01,
    })()
    controller.reset(robot)
    assert controller._state["h_in"].shape == (1, 2)
    assert controller.provenance["policy_contract"]["state_shapes"] == {"h_in": [1, 2]}
    assert np.allclose(
        controller.act({"t": 0.0, "joint_pos_rel_home": np.zeros(2)}).offsets,
        [0.1, -0.05])

    missing = dict(mapping)
    missing.pop("state_shapes")
    with pytest.raises(ValueError, match="requires state_shapes"):
        OnnxPolicyController(OnnxPolicySpec.from_mapping(missing)).reset(robot)


def test_fresh_bundle_relocates_policy_and_model(tmp_path):
    case = _write_case(tmp_path)
    bundle, data = _export(case)
    assert data["schema_version"] == 2
    policy = data["policies"][0]
    assert policy["robot"] == "fixture"
    assert policy["controller"] == "onnx"
    assert policy["storage"]["status"] == STORAGE_SELF_CONTAINED
    assert policy["contract"]["action_scale"] == 0.5
    assert policy["contract_sha256"] == contract_sha256(policy["contract"])
    assert data["external_resources"]["policies_required"] == ["fixture"]
    assert (bundle / "evidence" / "runs.jsonl").read_bytes() == (
        case["run"] / "runs.jsonl").read_bytes()

    relocated = tmp_path / "relocated"
    shutil.copytree(bundle, relocated)
    moved = tmp_path / "moved"
    moved.mkdir()
    moved_model = moved / "scene.xml"
    moved_policy = moved / "weights.onnx"
    shutil.copyfile(case["model"], moved_model)
    shutil.copyfile(case["policy"], moved_policy)
    case["model"].unlink()
    case["policy"].unlink()

    checked = _cli("bundle-check", relocated, "--model", f"fixture={moved_model}",
                   "--policy", f"fixture={moved_policy}", "--json")
    assert checked.returncode == 0, checked.stderr
    report = json.loads(checked.stdout)
    assert report["ready_for_preflight"] is True
    assert report["resources"]["policies"][0]["status"] == "verified"
    assert report["runtime_dependencies"] == "unchecked"
    assert report["compiled_model_identity"] == "unchecked"

    replay = tmp_path / "replay"
    result = _cli("bundle-run", relocated, "--model", f"fixture={moved_model}",
                  "--policy", f"fixture={moved_policy}", "--output", replay,
                  "--root", tmp_path)
    assert result.returncode == 0, result.stderr
    row = json.loads((replay / "runs.jsonl").read_text(encoding="utf-8").splitlines()[0])
    provenance = row["controller_provenance"]
    assert provenance["policy_contract_sha256"] == policy["contract_sha256"]
    assert provenance["model_path"] == str(moved_policy.resolve())
    assert provenance["model_sha256"] == _digest(moved_policy)
    assert row["parameters"]["spec"]["model"] == str(moved_policy.resolve())
    assert row["parameters"]["spec"]["action_scale"] == 0.5


def test_export_and_check_create_no_ort_session(tmp_path, monkeypatch):
    case = _write_case(tmp_path)
    import onnxruntime

    def forbidden(*args, **kwargs):
        raise AssertionError("bundle export/check must not create an ORT session")

    monkeypatch.setattr(onnxruntime, "InferenceSession", forbidden)
    export_bundle(case["run"], tmp_path / "bundle", root=tmp_path)
    report = check_bundle(tmp_path / "bundle", models=[f"fixture={case['model']}"],
                          policies=[f"fixture={case['policy']}"])
    assert report["ready_for_preflight"] is True
    assert report["integrity"]["ok"] is True


def test_missing_duplicate_unknown_and_tampered_policy_bindings(tmp_path, monkeypatch):
    case = _write_case(tmp_path)
    bundle, _data = _export(case)
    with pytest.raises(BundleError, match="duplicate policy binding"):
        parse_policy_bindings([f"fixture={case['policy']}", f"fixture={case['policy']}"])

    missing = _cli("bundle-check", bundle, "--model", f"fixture={case['model']}", "--json")
    assert missing.returncode == 1
    report = json.loads(missing.stdout)
    assert report["resources"]["missing_policy_bindings"] == ["fixture"]
    assert report["ready_for_preflight"] is False

    unknown = _cli("bundle-check", bundle, "--model", f"fixture={case['model']}",
                   "--policy", f"other={case['policy']}", "--json")
    assert unknown.returncode == 1
    report = json.loads(unknown.stdout)
    assert report["resources"]["unknown_policy_bindings"] == ["other"]

    tampered = tmp_path / "tampered.onnx"
    tampered.write_bytes(case["policy"].read_bytes() + b"tamper")
    mismatch = _cli("bundle-check", bundle, "--model", f"fixture={case['model']}",
                    "--policy", f"fixture={tampered}", "--json")
    assert mismatch.returncode == 1
    report = json.loads(mismatch.stdout)
    assert report["resources"]["mismatched_policy_bindings"] == ["fixture"]

    output = tmp_path / "replay"
    result = _cli("bundle-run", bundle, "--model", f"fixture={case['model']}",
                  "--policy", f"fixture={tampered}", "--output", output,
                  "--root", tmp_path)
    assert result.returncode == 2
    assert "policy hash mismatches" in result.stderr
    assert not output.exists()

    import onnxruntime
    sessions = []

    def forbidden(*args, **kwargs):
        sessions.append(True)
        raise AssertionError("invalid binding must fail before ORT session creation")

    monkeypatch.setattr(onnxruntime, "InferenceSession", forbidden)
    with pytest.raises(BundleError, match="policy hash mismatches"):
        run_bundle(bundle, models=[f"fixture={case['model']}"],
                   policies=[f"fixture={tampered}"],
                   output=tmp_path / "replay-invalid", root=tmp_path)
    assert sessions == []
    assert not (tmp_path / "replay-invalid").exists()


def test_changed_contract_with_recomputed_metadata_is_rejected(tmp_path):
    case = _write_case(tmp_path)
    bundle, _data = _export(case)
    tampered = tmp_path / "tampered"
    shutil.copytree(bundle, tampered)
    rows_path = tampered / "evidence" / "runs.jsonl"
    rows = [json.loads(line) for line in rows_path.read_text(encoding="utf-8").splitlines()]
    provenance = rows[0]["controller_provenance"]
    contract = provenance["policy_contract"]
    contract["action_scale"] = 0.75
    provenance["policy_contract"] = contract
    provenance["policy_contract_sha256"] = contract_sha256(normalize_contract(contract))
    rows_path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")

    bundle_path = tampered / "bundle.json"
    data = json.loads(bundle_path.read_text(encoding="utf-8"))
    data["source_experiment"]["manifest_sha256"] = _sha256_file(
        tampered / "evidence" / "manifest.json")
    data["source_experiment"]["runs_sha256"] = _sha256_file(rows_path)
    data["source_experiment"]["summary_sha256"] = _sha256_file(
        tampered / "evidence" / "summary.json")
    data["inventory"] = _inventory(tampered)
    bundle_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    result = _cli("bundle-check", tampered, "--model", f"fixture={case['model']}",
                  "--policy", f"fixture={case['policy']}")
    assert result.returncode == 2
    assert "policy requirements are inconsistent" in result.stderr


def test_external_data_checkpoint_is_not_ready(tmp_path):
    case = _write_case(tmp_path, external=True)
    bundle, data = _export(case)
    assert data["schema_version"] == 2
    assert data["policies"][0]["storage"]["status"] == STORAGE_EXTERNAL_DATA
    checked = _cli("bundle-check", bundle, "--model", f"fixture={case['model']}",
                   "--policy", f"fixture={case['policy']}", "--json")
    assert checked.returncode == 1
    report = json.loads(checked.stdout)
    assert report["ready_for_preflight"] is False
    assert report["resources"]["unsupported_policy_storage"] == ["fixture"]
    output = tmp_path / "replay"
    result = _cli("bundle-run", bundle, "--model", f"fixture={case['model']}",
                  "--policy", f"fixture={case['policy']}", "--output", output,
                  "--root", tmp_path)
    assert result.returncode == 2
    assert "unsupported policy storage" in result.stderr
    assert not output.exists()


def test_legacy_provenance_remains_v1_and_unsupported(tmp_path):
    case = _write_case(tmp_path)
    runs_path = case["run"] / "runs.jsonl"
    rows = [json.loads(line) for line in runs_path.read_text(encoding="utf-8").splitlines()]
    provenance = rows[0]["controller_provenance"]
    rows[0]["controller_provenance"] = {
        "spec": provenance["spec"],
        "model_path": provenance["model_path"],
        "model_sha256": provenance["model_sha256"],
    }
    runs_path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    bundle, data = _export(case)
    assert data["schema_version"] == 1
    assert "policies" not in data
    assert data["controller_requirements"][0]["supported"] is False
    assert "ONNX" in data["controller_requirements"][0]["reason"]
    assert (bundle / "evidence" / "runs.jsonl").read_bytes() == runs_path.read_bytes()

    checked = _cli("bundle-check", bundle, "--model", f"fixture={case['model']}", "--json")
    assert checked.returncode == 1
    report = json.loads(checked.stdout)
    assert report["resources"]["unsupported_controllers"] == ["onnx"]
    output = tmp_path / "replay"
    result = _cli("bundle-run", bundle, "--model", f"fixture={case['model']}",
                  "--policy", f"fixture={case['policy']}", "--output", output,
                  "--root", tmp_path)
    assert result.returncode == 2
    assert "unsupported controller resources" in result.stderr
    assert not output.exists()


def test_mixed_robot_overrides_apply_per_robot(tmp_path):
    root = tmp_path
    model = _write_scene(root)
    policy = _tiny_onnx(root / "policy.onnx")
    (root / "base.json").write_text(
        json.dumps(_policy_mapping("policy.onnx", action_scale=0.5)), encoding="utf-8")
    (root / "override.json").write_text(
        json.dumps(_policy_mapping("policy.onnx", action_scale=0.75)), encoding="utf-8")
    config = {
        "schema_version": 1,
        "name": "mixed_overrides",
        "robots": [
            {"id": "a", "model_path": model.name},
            {"id": "b", "model_path": model.name,
             "controller_parameters": {"onnx": {"spec": "override.json"}}},
        ],
        "controllers": [{"id": "onnx", "parameters": {"spec": "base.json"}}],
        "simulation": {"dt": 0.01, "settle_time": 0.0},
        "evaluation": {"task": "stand", "duration_s": 0.04, "seeds": [0],
                       "joint_noise_std": 0.0, "stop_on_fall": True,
                       "max_tilt_rad": 0.6, "min_forward_height_ratio": 0.5},
    }
    (root / "experiment.yaml").write_text(json.dumps(config, indent=2), encoding="utf-8")
    run = root / "run"
    result = _cli("run", root / "experiment.yaml", "--output", run, "--root", root)
    assert result.returncode == 0, result.stderr
    bundle = root / "bundle"
    exported = _cli("bundle-export", run, "--output", bundle, "--root", root)
    assert exported.returncode == 0, exported.stderr
    data = json.loads((bundle / "bundle.json").read_text(encoding="utf-8"))
    assert data["schema_version"] == 2
    by_robot = {policy["robot"]: policy for policy in data["policies"]}
    assert by_robot["a"]["contract"]["action_scale"] == 0.5
    assert by_robot["b"]["contract"]["action_scale"] == 0.75
    assert by_robot["a"]["contract_sha256"] != by_robot["b"]["contract_sha256"]

    checked = _cli("bundle-check", bundle, "--model", f"a={model}",
                   "--model", f"b={model}", "--policy", f"a={policy}",
                   "--policy", f"b={policy}", "--json")
    assert checked.returncode == 0, checked.stderr
    replay = root / "replay"
    replayed = _cli("bundle-run", bundle, "--model", f"a={model}",
                    "--model", f"b={model}", "--policy", f"a={policy}",
                    "--policy", f"b={policy}", "--output", replay, "--root", root)
    assert replayed.returncode == 0, replayed.stderr
    rows = [json.loads(line) for line in
            (replay / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2
    for row in rows:
        assert row["parameters"]["spec"]["action_scale"] == by_robot[
            row["robot"]]["contract"]["action_scale"]
        assert row["controller_provenance"]["policy_contract_sha256"] == by_robot[
            row["robot"]]["contract_sha256"]


def test_no_policy_construction_after_model_preflight_failure(tmp_path, monkeypatch):
    case = _write_case(tmp_path, include=True)
    bundle, _data = _export(case)
    body = tmp_path / "body.xml"
    body.write_text(body.read_text(encoding="utf-8").replace('size=".04"', 'size=".05"'),
                    encoding="utf-8")
    calls = []

    def forbidden(self, *args, **kwargs):
        calls.append(True)
        raise AssertionError("policy must not be constructed after preflight failure")

    monkeypatch.setattr(OnnxPolicyController, "__init__", forbidden)
    import onnxruntime
    sessions = []

    def no_session(*args, **kwargs):
        sessions.append(True)
        raise AssertionError("ORT session must not be created after preflight failure")

    monkeypatch.setattr(onnxruntime, "InferenceSession", no_session)
    output = tmp_path / "replay"
    with pytest.raises(BundleError, match="compiled model hash differs"):
        run_bundle(bundle, models=[f"fixture={case['model']}"],
                   policies=[f"fixture={case['policy']}"],
                   output=output, root=tmp_path)
    assert calls == []
    assert sessions == []
    assert not output.exists()
