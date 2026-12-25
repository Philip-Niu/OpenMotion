"""Static contract auditor tests; no simulator or ONNX inference is run."""
from pathlib import Path

from openmotion.policies.contract_audit import audit_contract, canonical_body, inspect_scene_xml


def _metadata(**overrides):
    data = {
        "robot": "unitree_g1",
        "joint_names": [f"j{i}" for i in range(29)],
        "observation_width": 103,
        "control_hz": 50,
        "action_scale": 0.5,
        "scene": {
            "schema": 1,
            "kind": "normalized_showcase_arena",
            "level_name": "flat",
            "height_m": 0.76,
            "native_dimensions": {"nq": 36, "nv": 35, "nu": 29, "nbody": 31, "ngeom": 72},
        },
    }
    data.update(overrides)
    return data


def test_aliases_and_declared_scale_are_preserved():
    assert canonical_body("G1") == "unitree_g1"
    report = audit_contract("g1", _metadata())
    assert report["policy"]["action_scale"] == 0.5
    assert report["policy"]["action_scale_status"] == "declared"
    assert report["static_only"] is True
    assert report["gpu_evaluation"] == "not_run"
    assert report["state"] == "pending_verification"  # ONNX/MJCF were not supplied


def test_scale_is_pending_when_omitted_and_never_guessed():
    data = _metadata()
    del data["action_scale"]
    report = audit_contract("unitree_g1", data)
    assert report["policy"]["action_scale"] is None
    assert "action_scale_not_declared" in report["pending"]
    assert "action_scale" not in report["policy"] or report["policy"]["action_scale"] is None


def test_scene_action_width_mismatch_is_blocked():
    data = _metadata()
    data["scene"]["native_dimensions"]["nu"] = 23
    report = audit_contract("unitree_g1", data)
    assert report["state"] == "blocked"
    assert "scene_action_count_mismatch" in report["blocked"]


def test_missing_metadata_is_explicitly_blocked():
    report = audit_contract("booster_t1")
    assert report["state"] == "blocked"
    assert "metadata_missing" in report["blocked"]
    assert report["policy"]["action_scale"] is None


def test_scene_xml_shape_check(tmp_path: Path):
    path = tmp_path / "scene.xml"
    path.write_text("<mujoco><worldbody><body><joint name='j'/></body></worldbody>"
                    "<actuator><position joint='j'/></actuator></mujoco>", encoding="utf-8")
    report = inspect_scene_xml(path)
    assert report["status"] == "passed"
    assert report["joint_count"] == 1
    assert report["actuator_count"] == 1
