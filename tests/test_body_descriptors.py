"""Declarative body descriptors: strict input, exact source, and real session."""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from openmotion.bodies import (
    BODY_DESCRIPTOR_SCHEMA,
    BodyDescriptorError,
    build_body_runtime,
    load_body_descriptor,
    validate_body_descriptor,
)
from openmotion.runtime import JointCommand
from openmotion.sim.model_identity import semantic_model_sha256

mujoco = pytest.importorskip("mujoco")

PLATFORM = Path(__file__).resolve().parents[1]
REAL_DESCRIPTOR = (PLATFORM / "examples" / "general" / "body_contribution" /
                   "berkeley_humanoid_external.yaml")


def robot_xml(*, timestep="0.003", kp="10", motor=False, slide=False,
              free_base=True, keyframes=True):
    left_type = "slide" if slide else "hinge"
    actuator = "motor" if motor else "position"
    gain = "" if motor else f' kp="{kp}"'
    key_xml = ""
    if keyframes and free_base:
        key_xml = """
        <keyframe>
          <key name="stand" qpos="0 0 .52 1 0 0 0 0 0"/>
          <key name="home" qpos="0 0 .52 1 0 0 0 .35 -.25"/>
        </keyframe>"""
    free_joint = "<freejoint name='root'/>" if free_base else ""
    return f"""<mujoco>
      <option timestep="{timestep}" gravity="0 0 -9.81"/>
      <worldbody>
        <geom name="ground" type="plane" size="2 2 .1"/>
        <body name="base" pos="0 0 .52">
          {free_joint}
          <geom name="torso_geom" type="sphere" size=".08" mass="2"/>
          <body name="left_leg" pos="0 .07 -.1">
            <joint name="left_knee" type="{left_type}" range="-1 1" axis="0 1 0"/>
            <body name="left_foot" pos="0 0 -.2">
              <geom name="left_sole" type="box" size=".04 .02 .01" mass=".1"/>
            </body>
          </body>
          <body name="right_leg" pos="0 -.07 -.1">
            <joint name="right_knee" type="hinge" range="-1 1" axis="0 1 0"/>
            <body name="right_foot" pos="0 0 -.2">
              <geom name="right_sole" type="box" size=".04 .02 .01" mass=".1"/>
            </body>
          </body>
        </body>
      </worldbody>
      <actuator>
        <{actuator} name="left_act" joint="left_knee"{gain}/>
        <{actuator} name="right_act" joint="right_knee"{gain}/>
      </actuator>
      {key_xml}
    </mujoco>"""


def descriptor(*, joints=None, keyframe=None, expected=None, model_path="robot.xml",
               transmission="position-servo", gains=None):
    result = {
        "schema": BODY_DESCRIPTOR_SCHEMA,
        "id": "tiny_position_body",
        "model": {"path": model_path},
        "units": {"length": "m", "angle": "rad", "angular_velocity": "rad/s",
                  "time": "s"},
        "action": {
            "type": "joint-position-offset",
            "transmission": transmission,
            "base": "floating",
            "joints": list(joints or ["left_knee", "right_knee"]),
        },
    }
    if gains is not None:
        result["action"]["gains"] = copy.deepcopy(gains)
    if keyframe is not None:
        result["reset"] = {"keyframe": keyframe}
    if expected is not None:
        result["expected"] = expected
    return result


def write_contribution(tmp_path, xml_text, data=None, *, model_name="robot.xml"):
    directory = tmp_path / "contribution"
    (directory / "assets").mkdir(parents=True, exist_ok=True)
    model_path = directory / "assets" / model_name
    model_path.write_text(xml_text, encoding="utf-8")
    body = copy.deepcopy(data if data is not None else descriptor())
    body.setdefault("model", {})["path"] = "assets/" + model_name
    path = directory / "body.yaml"
    path.write_text(yaml.safe_dump(body, sort_keys=False), encoding="utf-8")
    return path, model_path


def test_relative_model_resolves_against_descriptor_and_hashes_bytes(tmp_path):
    path, model_path = write_contribution(tmp_path, robot_xml())
    descriptor_obj = load_body_descriptor(path)
    assert descriptor_obj.resolved_model_path == model_path.resolve()
    assert descriptor_obj.descriptor_sha256 == hashlib.sha256(
        path.read_bytes()).hexdigest()
    assert descriptor_obj.model_sha256 is None
    assert json.loads(descriptor_obj.canonical_json)["model"]["path"] == "assets/robot.xml"
    original = path.read_text(encoding="utf-8")
    path.write_text("\n# comment\n" + original, encoding="utf-8")
    again = load_body_descriptor(path)
    assert again.semantic_sha256 == descriptor_obj.semantic_sha256
    assert again.descriptor_sha256 != descriptor_obj.descriptor_sha256


def test_exact_declared_scene_is_not_replaced_by_scene_pos(tmp_path):
    directory = tmp_path / "contribution"
    directory.mkdir()
    exact = directory / "scene.xml"
    alternate = directory / "scene_pos.xml"
    exact.write_text(robot_xml(timestep="0.003", kp="11"), encoding="utf-8")
    alternate.write_text(robot_xml(timestep="0.001", kp="99"), encoding="utf-8")
    body = descriptor(model_path="scene.xml")
    body["expected"] = {"timestep": 0.003}
    descriptor_path = directory / "body.yaml"
    descriptor_path.write_text(yaml.safe_dump(body), encoding="utf-8")

    runtime = build_body_runtime(load_body_descriptor(descriptor_path),
                                 settle_time=0.0)
    assert runtime.contract.source_path == str(exact.resolve())
    assert runtime.contract.native_timestep == pytest.approx(0.003)
    assert runtime.contract.actuators[0].gain == pytest.approx(11.0)


def test_declared_keyframe_overrides_native_stand_and_updates_home(tmp_path):
    path, _ = write_contribution(tmp_path, robot_xml())
    native = build_body_runtime(load_body_descriptor(path), settle_time=0.0)

    body = descriptor(keyframe="home", model_path="assets/robot.xml")
    requested_path = path.parent / "home.yaml"
    requested_path.write_text(yaml.safe_dump(body), encoding="utf-8")
    requested = build_body_runtime(load_body_descriptor(requested_path),
                                   settle_time=0.0)

    assert native.contract.reset_source == "native-profile"
    assert np.allclose(native.contract.home, [0.0, 0.0])
    assert requested.contract.reset_source == "declared-keyframe"
    assert requested.contract.reset_keyframe == "home"
    assert np.allclose(requested.contract.home, [0.35, -0.25])
    assert np.allclose([b.home for b in requested.contract.actuators],
                       requested.contract.home)
    assert requested.session.env.profile.standing_qpos.shape == (
        requested.session.env.model.nq,)
    assert np.allclose(requested.session.env.profile.standing_qpos,
                       requested.contract.reset_qpos)
    observation = requested.session.reset()
    assert requested.contract.stand_hip_height == pytest.approx(
        requested.session.env.profile.stand_hip_height)
    assert not np.isclose(native.contract.stand_hip_height,
                          requested.contract.stand_hip_height)
    assert np.allclose(observation["joint_pos"], requested.contract.home)
    free = requested.contract.free_joint_id
    assert requested.session.env.model.jnt_type[free] == mujoco.mjtJoint.mjJNT_FREE


def test_missing_keyframe_is_rejected(tmp_path):
    path, _ = write_contribution(tmp_path, robot_xml())
    body = descriptor(keyframe="does_not_exist", model_path="assets/robot.xml")
    path.write_text(yaml.safe_dump(body), encoding="utf-8")
    with pytest.raises(BodyDescriptorError, match="absent"):
        build_body_runtime(load_body_descriptor(path), settle_time=0.0)


@pytest.mark.parametrize("joints", [
    ["right_knee", "left_knee"],
    ["left_knee", "ghost_joint"],
])
def test_action_joint_mapping_mismatch_is_rejected(tmp_path, joints):
    path, _ = write_contribution(tmp_path, robot_xml(), descriptor(joints=joints))
    with pytest.raises(BodyDescriptorError, match="joint order"):
        build_body_runtime(load_body_descriptor(path), settle_time=0.0)


@pytest.mark.parametrize("section,key,value,message", [
    ("units", "length", "mm", "units.length"),
    ("units", "angle", "deg", "units.angle"),
    ("action", "type", "velocity", "action.type"),
    ("action", "transmission", "torque", "action.transmission"),
    ("action", "base", "fixed", "action.base"),
])
def test_units_and_unsupported_action_types_are_rejected(
        section, key, value, message):
    data = descriptor()
    data[section][key] = value
    with pytest.raises(BodyDescriptorError, match=message):
        validate_body_descriptor(data)


@pytest.mark.parametrize("mutate,message", [
    (lambda d: d.update(extra=True), "unknown descriptor"),
    (lambda d: d.update(id=""), "id"),
    (lambda d: d["action"].update(joints=["left_knee", "left_knee"]), "duplicate"),
    (lambda d: d.update(expected={"timestep": True}), "finite number"),
    (lambda d: d.update(expected={"timestep": float("nan")}), "finite"),
    (lambda d: d.update(expected={"timestep": float("inf")}), "finite"),
    (lambda d: d["model"].update(sha256="not-a-hash"), "SHA-256"),
])
def test_malformed_descriptions_are_rejected(mutate, message):
    data = descriptor()
    mutate(data)
    with pytest.raises(BodyDescriptorError, match=message):
        validate_body_descriptor(data)


def test_duplicate_yaml_field_is_rejected(tmp_path):
    path, _ = write_contribution(tmp_path, robot_xml())
    text = path.read_text(encoding="utf-8") + "\nid: duplicate\n"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(BodyDescriptorError, match="duplicate descriptor field"):
        load_body_descriptor(path)


def test_fixed_base_and_torque_or_slide_bodies_are_rejected(tmp_path):
    fixed, _ = write_contribution(
        tmp_path / "fixed", robot_xml(free_base=False, keyframes=False))
    with pytest.raises(BodyDescriptorError, match="floating base"):
        build_body_runtime(load_body_descriptor(fixed), settle_time=0.0)

    motor, _ = write_contribution(tmp_path / "motor", robot_xml(motor=True))
    with pytest.raises(BodyDescriptorError, match="torque/motor"):
        build_body_runtime(load_body_descriptor(motor), settle_time=0.0)

    slide, _ = write_contribution(tmp_path / "slide", robot_xml(slide=True))
    with pytest.raises(BodyDescriptorError, match="non-hinge|hinge-only"):
        build_body_runtime(load_body_descriptor(slide), settle_time=0.0)


@pytest.mark.parametrize("expected,message", [
    ({"root_body": "wrong_base"}, "root_body"),
    ({"bodies": ["missing_body"]}, "expected body"),
    ({"timestep": 0.002}, "timestep mismatch"),
])
def test_compiled_identity_expectations_are_enforced(tmp_path, expected, message):
    path, _ = write_contribution(tmp_path, robot_xml(),
                                  descriptor(expected=expected))
    with pytest.raises(BodyDescriptorError, match=message):
        build_body_runtime(load_body_descriptor(path), settle_time=0.0)


def test_model_hash_mismatch_is_rejected(tmp_path):
    path, model_path = write_contribution(tmp_path, robot_xml())
    body = descriptor(model_path="assets/robot.xml")
    body["model"]["sha256"] = "0" * 64
    path.write_text(yaml.safe_dump(body), encoding="utf-8")
    with pytest.raises(BodyDescriptorError, match="model.sha256 mismatch"):
        load_body_descriptor(path)


def test_bound_model_does_not_read_original_path_and_steps(tmp_path):
    xml = robot_xml()
    data = descriptor(model_path="missing/model.xml")
    # A descriptor assertion is not evidence about bytes supplied in bound mode.
    data["model"]["sha256"] = "0" * 64
    parsed = validate_body_descriptor(data)  # no base_dir, so no filesystem read
    assert parsed.resolved_model_path is None
    compiled = mujoco.MjModel.from_xml_string(xml)
    runtime = build_body_runtime(parsed, model=compiled, settle_time=0.0)
    assert runtime.contract.source_mode == "bound-model"
    assert runtime.contract.source_path is None
    assert runtime.contract.model_raw_sha256 is None
    assert runtime.contract.source_identity == "unknown-original-source"
    assert runtime.contract.original_source_sha256 is None
    assert not runtime.contract.source_hash_verified
    observation = runtime.session.reset()
    assert np.isfinite(observation["joint_pos"]).all()


def test_bound_xml_vfs_compiles_without_original_source(tmp_path):
    xml = robot_xml()
    data = descriptor(model_path="missing/model.xml")
    parsed = validate_body_descriptor(data)
    runtime = build_body_runtime(
        parsed, model_xml=xml, model_assets={}, settle_time=0.0)
    assert runtime.contract.source_mode == "bound-xml"
    assert runtime.contract.source_path is None
    assert runtime.contract.source_identity == "unknown-original-source"
    assert runtime.contract.original_source_sha256 is None
    assert runtime.contract.model_xml_sha256 == hashlib.sha256(
        xml.encode("utf-8")).hexdigest()
    observation = runtime.session.reset()
    assert np.isfinite(observation["joint_pos"]).all()


def test_resolved_contract_is_deterministic_and_json_safe(tmp_path):
    path, model_path = write_contribution(tmp_path, robot_xml())
    a = build_body_runtime(load_body_descriptor(path), settle_time=0.0)
    b = build_body_runtime(load_body_descriptor(path), settle_time=0.0)
    assert a.contract == b.contract
    assert a.contract.joint_names == ("left_knee", "right_knee")
    assert a.contract.actuator_names == ("left_act", "right_act")
    assert [item.joint_name for item in a.contract.actuators] == list(a.contract.joint_names)
    assert a.contract.base_type == "floating"
    assert a.contract.free_joint == "root"
    assert a.contract.body_count == b.contract.body_count
    payload = json.loads(json.dumps(a.as_dict(), allow_nan=False))
    assert payload["actuators"][0]["joint_name"] == "left_knee"
    assert payload["native_timestep"] == pytest.approx(0.003)
    assert payload["control_timestep"] == pytest.approx(0.005)
    assert payload["physics_timestep"] == pytest.approx(0.0025)
    assert payload["session_timestep"] == pytest.approx(0.0025)
    assert payload["physics_substeps"] == 2
    assert payload["source_identity"] == "declared-file-bytes"
    assert payload["original_source_sha256"] == hashlib.sha256(
        model_path.read_bytes()).hexdigest()
    assert a.contract.kp is None and a.contract.kd is None
    assert a.contract.actuation == "position-servo"
    assert a.contract.actuator_contract == "position"


def test_real_external_body_descriptor_builds_and_steps():
    if not REAL_DESCRIPTOR.is_file():
        pytest.skip("local external body example/model is unavailable")
    descriptor_obj = load_body_descriptor(REAL_DESCRIPTOR)
    runtime = build_body_runtime(descriptor_obj, dt=0.005, settle_time=0.0)
    assert runtime.contract.id == "berkeley_humanoid_external"
    assert runtime.contract.base_type == "floating"
    assert runtime.contract.root_body == "torso"
    assert len(runtime.contract.joint_names) == 12
    observation = runtime.session.reset()
    command = JointCommand(
        np.zeros_like(runtime.session.home), runtime.session.joint_names)
    following = runtime.session.step(command)
    assert following["t"] == pytest.approx(runtime.session.dt)
    assert np.isfinite(following["joint_pos"]).all()
    assert np.isfinite(following["base_pos"]).all()


def test_json_descriptor_uses_the_same_strict_semantics(tmp_path):
    path, _ = write_contribution(tmp_path, robot_xml())
    data = descriptor(model_path="assets/robot.xml")
    json_path = path.parent / "body.json"
    json_path.write_text(json.dumps(data), encoding="utf-8")
    from_json = load_body_descriptor(json_path)
    from_yaml = load_body_descriptor(path)
    assert from_json.semantic_sha256 == from_yaml.semantic_sha256
    runtime = build_body_runtime(from_json, settle_time=0.0)
    assert runtime.contract.joint_names == ("left_knee", "right_knee")

def test_absolute_model_path_is_explicitly_resolved_without_a_base_directory(tmp_path):
    _, model_path = write_contribution(tmp_path, robot_xml())
    parsed = validate_body_descriptor(
        descriptor(model_path=str(model_path.resolve())))
    assert parsed.resolved_model_path == model_path.resolve()
    runtime = build_body_runtime(parsed, settle_time=0.0)
    assert runtime.contract.source_path == str(model_path.resolve())



def motor_descriptor(*, kp=(7.5, 9.25), kd=(0.125, 0.25), joints=None):
    return descriptor(
        transmission="motor-pd",
        joints=joints,
        gains={"kp": list(kp), "kd": list(kd)})


def test_motor_pd_declared_gains_are_used_before_first_reset(tmp_path):
    path, _ = write_contribution(
        tmp_path, robot_xml(motor=True), motor_descriptor())
    runtime = build_body_runtime(load_body_descriptor(path), settle_time=0.0)
    contract = runtime.contract
    assert contract.actuation == "motor-pd"
    assert contract.transmission == "motor-pd"
    assert contract.actuator_contract == "motor"
    assert contract.gain_source == "descriptor-motor-pd"
    assert contract.kp == pytest.approx((7.5, 9.25))
    assert contract.kd == pytest.approx((0.125, 0.25))
    assert np.allclose(runtime.session.env.kp, [7.5, 9.25])
    assert np.allclose(runtime.session.env.kd, [0.125, 0.25])
    assert runtime.session.env.actuator_contract == "motor"
    assert not runtime.session.env.is_position_actuated

    observation = runtime.session.reset()
    assert np.isfinite(observation["joint_pos"]).all()
    command = JointCommand(
        np.zeros_like(runtime.session.home), runtime.session.joint_names)
    following = runtime.session.step(command)
    assert following["t"] == pytest.approx(runtime.session.dt)
    assert np.isfinite(following["joint_pos"]).all()
    assert np.isfinite(following["base_pos"]).all()


@pytest.mark.parametrize("gains,message", [
    (None, "gains"),
    ({"kp": [1.0], "kd": [0.1, 0.2]}, "exactly 2"),
    ({"kp": [1.0, 2.0, 3.0], "kd": [0.1, 0.2, 0.3]}, "exactly 2"),
    ({"kp": [1.0, 2.0]}, "action.gains"),
    ({"kp": [True, 2.0], "kd": [0.1, 0.2]}, "finite number"),
    ({"kp": [float("nan"), 2.0], "kd": [0.1, 0.2]}, "finite"),
    ({"kp": [float("inf"), 2.0], "kd": [0.1, 0.2]}, "finite"),
    ({"kp": [0.0, 2.0], "kd": [0.1, 0.2]}, "positive"),
    ({"kp": [-1.0, 2.0], "kd": [0.1, 0.2]}, "positive"),
    ({"kp": [1.0, 2.0], "kd": [-0.1, 0.2]}, "non-negative"),
    ({"kp": [1.0, 2.0], "kd": [0.1, 0.2], "extra": 1}, "unknown action.gains"),
])
def test_motor_pd_gain_declarations_are_rejected(gains, message):
    data = descriptor(transmission="motor-pd", gains=gains)
    with pytest.raises(BodyDescriptorError, match=message):
        validate_body_descriptor(data)


def test_position_servo_rejects_gain_declarations():
    data = descriptor(gains={"kp": [1.0, 2.0], "kd": [0.1, 0.2]})
    with pytest.raises(BodyDescriptorError, match="only valid for motor-pd"):
        validate_body_descriptor(data)


def test_actuation_variants_must_match_compiled_actuators(tmp_path):
    position_model = write_contribution(
        tmp_path / "position", robot_xml(), motor_descriptor())
    with pytest.raises(BodyDescriptorError, match="requires scalar motor"):
        build_body_runtime(load_body_descriptor(position_model[0]),
                           settle_time=0.0)

    motor_model = write_contribution(tmp_path / "motor", robot_xml(motor=True))
    with pytest.raises(BodyDescriptorError, match="torque/motor"):
        build_body_runtime(load_body_descriptor(motor_model[0]),
                           settle_time=0.0)


def test_mixed_actuator_kinds_are_rejected(tmp_path):
    xml = robot_xml(motor=True).replace(
        '<motor name="right_act" joint="right_knee"/>',
        '<position name="right_act" joint="right_knee" kp="10"/>')
    path, _ = write_contribution(tmp_path, xml, motor_descriptor())
    with pytest.raises((BodyDescriptorError, ValueError), match="Mixed actuator"):
        build_body_runtime(load_body_descriptor(path), settle_time=0.0)


def test_source_compiled_and_deployed_timing_identity_are_distinct(tmp_path):
    xml = robot_xml(timestep="0.002")
    path, _ = write_contribution(tmp_path, xml, descriptor())
    runtime = build_body_runtime(
        load_body_descriptor(path), dt=0.005, settle_time=0.0)
    contract = runtime.contract
    assert contract.native_timestep == pytest.approx(0.002)
    assert contract.control_timestep == pytest.approx(0.005)
    assert contract.physics_substeps == 3
    assert contract.physics_timestep == pytest.approx(0.005 / 3.0)
    assert contract.session_timestep == pytest.approx(contract.physics_timestep)
    assert contract.physics_timestep * contract.physics_substeps == pytest.approx(
        contract.control_timestep)
    assert contract.source_compiled_semantic_sha256 != contract.deployed_semantic_sha256
    assert contract.deployed_semantic_sha256 == semantic_model_sha256(
        runtime.session.env.model)
    source_model = mujoco.MjModel.from_xml_string(xml)
    assert contract.source_compiled_semantic_sha256 == semantic_model_sha256(
        source_model)


def test_pinned_model_cannot_change_between_precheck_and_capture(tmp_path, monkeypatch):
    import openmotion.bodies as bodies
    path, model = write_contribution(tmp_path, robot_xml(kp="10"))
    data = descriptor(model_path="assets/robot.xml")
    data["model"]["sha256"] = hashlib.sha256(model.read_bytes()).hexdigest()
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    parsed = load_body_descriptor(path)
    capture = bodies.capture_xml_model

    def swap_before_capture(source, **kwargs):
        model.write_text(robot_xml(kp="11"), encoding="utf-8")
        return capture(source, **kwargs)

    monkeypatch.setattr(bodies, "capture_xml_model", swap_before_capture)
    with pytest.raises(BodyDescriptorError, match="changed during capture"):
        build_body_runtime(parsed, settle_time=0.0)
