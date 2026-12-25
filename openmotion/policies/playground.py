"""Playground ONNX policies with native MJCF dynamics and callback formulas.

The optional Menagerie checkout is replaced only as an asset-file source.  The
robot bodies, joints, actuators, sensors and keyframes come from Playground XML.
Local mesh revision equality is not asserted; resolved asset hashes are recorded.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
from typing import Mapping, Sequence
import xml.etree.ElementTree as ET

import numpy as np


def _external_root(root: Path) -> Path:
    """Support the flat source checkout and the archived research layout."""
    flat = root / "external"
    archived = root / "../03_ecosystem/external"
    return flat if flat.is_dir() else archived


@dataclass(frozen=True)
class _Policy:
    scene: str
    checkpoint: str
    keyframe: str
    obs_width: int
    actions: int
    action_scale: float
    phase: str = "fixed"
    zero_first_two: bool = False
    reset_keyframe: str | None = None
    native_sim_dt: float = .002


_SPECS = {
    "unitree_go1": _Policy("go1/xmls/scene_mjx_feetonly_rough_terrain.xml", "go1_policy.onnx", "home", 48, 12, .5, "none", native_sim_dt=.004),
    "unitree_g1": _Policy("g1/xmls/scene_mjx_feetonly_flat_terrain.xml", "g1_policy.onnx", "knees_bent", 103, 29, .5),
    "booster_t1": _Policy("t1/xmls/scene_mjx_feetonly_rough_terrain.xml", "t1_policy.onnx", "home", 85, 23, 1.0, "fixed", True),
    "apptronik_apollo": _Policy("apollo/xmls/scene_mjx_feetonly_flat_terrain.xml", "apollo_policy.onnx", "knees_bent", 112, 32, .5, "apollo", reset_keyframe="stand", native_sim_dt=.005),
    "berkeley_humanoid": _Policy("berkeley_humanoid/xmls/scene_mjx_feetonly_flat_terrain.xml", "bh_policy.onnx", "home", 52, 12, .5),
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=16)
def _deployment(robot_key: str, root: Path) -> tuple[Path, dict]:
    """Capture native Playground XML bytes with an explicit local asset fallback."""
    import mujoco
    from openmotion.model_assets import capture_xml_model, semantic_model_sha256
    from openmotion.runtime import resolve_model
    source = _external_root(root) / "mujoco_playground/mujoco_playground/_src/locomotion" / _SPECS[robot_key].scene
    local_assets = resolve_model(robot_key, root=root).parent

    def fallback(raw: str, declaring_xml: Path, role: str) -> Path:
        # The historical Playground adapter first tried the authored path
        # relative to the declaring XML, then a uniquely named local Menagerie
        # asset. Keep that explicit primary-capture behavior only.
        direct = (declaring_xml.parent / raw).resolve()
        if direct.is_file():
            return direct
        matches = sorted(local_assets.rglob(Path(raw).name))
        if len(matches) != 1:
            raise FileNotFoundError(
                f"Cannot uniquely resolve local fallback for {robot_key} asset {raw!r} "
                f"declared by {declaring_xml}: {matches}")
        return matches[0].resolve()

    capture = capture_xml_model(
        source, key_prefix=f"playground:{robot_key}", fallback=fallback,
        verify_native=False)
    xml = capture["xml"]
    # The flattened XML carries explicit local absolute paths. Compile it both
    # from those files and exclusively from the captured VFS bytes, then compare
    # complete non-path model identity before materializing the deployment.
    filesystem_model = mujoco.MjModel.from_xml_string(xml)
    filesystem_semantic = semantic_model_sha256(filesystem_model)
    if filesystem_semantic != capture["compiled_semantic_sha256"]:
        raise ValueError(
            f"Playground {robot_key} filesystem and captured asset bytes compile differently")
    sources = {record["original_path"]: record["sha256"]
               for record in capture["resources"] if record["role"] == "xml"}
    assets = {record["original_path"]: record["sha256"]
              for record in capture["resources"] if record["role"] == "asset"}
    manifest = {
        "model_adaptation": "native_playground_xml_with_explicit_local_asset_bytes",
        "source_scene": str(source), "source_sha256": sources,
        "asset_sha256": assets, "local_asset_directory": str(local_assets),
        "asset_revision_equality": "unverified; hashes identify the actual local files",
        "deployment_resources": capture["resources"],
        "deployment_xml_sha256": capture["xml_sha256"],
        "capture_verification": {
            "performed": True,
            "method": "filesystem_vs_explicit_asset_bytes_compilation",
            "semantic_model_sha256": filesystem_semantic,
            "native_original_compilation": (
                "unavailable: authored dependency paths do not exist; "
                "explicit local Menagerie bytes supplied by fallback"),
        },
    }
    fingerprint = hashlib.sha256((xml + json.dumps(manifest, sort_keys=True)).encode()).hexdigest()
    path = root / ".cache/openmotion/playground" / robot_key / fingerprint / "scene.xml"
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(xml, encoding="utf-8")
        path.with_suffix(".provenance.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    manifest["deployment_fingerprint"] = fingerprint
    return path, manifest


class PlaygroundController:
    """Native observation/action formulas, sampled at t=0 and held at 50 Hz.

    Construct ``RobotSession(model_path(key))``, call ``configure_robot(robot)``
    before its seeded reset, then call ``reset(robot)`` to clear policy history.
    Inference starts immediately; upstream GUI callbacks wait N physics calls.
    ``set_command`` takes physical vx/vy/yaw-rate (m/s, m/s, rad/s), not joystick
    fractions. The caller owns body-normalized task command conversion.
    """

    control_hz = 50.0

    @staticmethod
    def _root(root: str | Path | None = None) -> Path:
        from openmotion.runtime import project_root
        return project_root(root)

    @classmethod
    def model_path(cls, robot_key: str, *, root: str | Path | None = None) -> Path:
        if robot_key not in _SPECS:
            raise ValueError(f"Unsupported Playground robot {robot_key!r}; choices: {', '.join(_SPECS)}")
        return _deployment(robot_key, cls._root(root))[0]

    def __init__(self, robot_key: str, *, command: Sequence[float] = (0., 0., 0.),
                 root: str | Path | None = None, providers: Sequence[str] = ("CPUExecutionProvider",),
                 resources: Mapping[str, Path] | None = None,
                 deployment_xml: str | None = None,
                 deployment_resources: Sequence[dict] | None = None):
        if robot_key not in _SPECS:
            raise ValueError(f"Unsupported Playground robot {robot_key!r}; choices: {', '.join(_SPECS)}")
        import onnxruntime as ort
        self.robot_key, self.spec = robot_key, _SPECS[robot_key]
        action_scale_override = os.environ.get('OPENMOTION_PLAYGROUND_ACTION_SCALE')
        if action_scale_override:
            self.spec = replace(self.spec, action_scale=float(action_scale_override))
        self.root = self._root(root)
        self._resources = dict(resources) if resources is not None else None
        self._reference_model = None
        self._deployment_xml = deployment_xml
        if self._resources is not None:
            if deployment_xml is None or not deployment_resources:
                raise ValueError("Relocated Playground replay requires deployment XML and resource records")
            assets = {}
            for record in deployment_resources:
                key = record.get("key")
                bound = self._resources.get(key)
                if bound is None:
                    raise FileNotFoundError(f"missing Playground resource binding {key}")
                if not bound.is_file() or _sha256(bound) != record["sha256"]:
                    raise ValueError(f"Playground resource bytes differ for {key}")
                assets[record["original_path"]] = bound.read_bytes()
            import mujoco
            self._reference_model = mujoco.MjModel.from_xml_string(deployment_xml, assets=assets)
            policy = self._resources.get(f"playground:{robot_key}:weights")
            if policy is None or not policy.is_file():
                raise FileNotFoundError(f"missing Playground weights binding playground:{robot_key}:weights")
            manifest = {
                "model_adaptation": "relocated_native_playground_xml_via_explicit_asset_bytes",
                "deployment_xml_sha256": hashlib.sha256(deployment_xml.encode("utf-8")).hexdigest(),
                "deployment_resources": list(deployment_resources),
                "asset_revision_equality": "exact resource bytes verified by SHA-256",
            }
            path = None
        else:
            policy = _external_root(self.root) / "mujoco_playground/mujoco_playground/experimental/sim2sim/onnx" / self.spec.checkpoint
            if not policy.is_file():
                raise FileNotFoundError(policy)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(policy), sess_options=options, providers=list(providers))
        inp, out = self.session.get_inputs(), self.session.get_outputs()
        if len(inp) != 1 or inp[0].name != "obs" or inp[0].shape != [1, self.spec.obs_width]:
            raise ValueError(f"Unexpected Playground ONNX input contract: {[(x.name, x.shape) for x in inp]}")
        if not any(x.name == "continuous_actions" and x.shape == [1, self.spec.actions] for x in out):
            raise ValueError(f"Unexpected Playground ONNX output contract: {[(x.name, x.shape) for x in out]}")
        self.set_command(command)
        if self._resources is None:
            path, manifest = _deployment(robot_key, self.root)
            self._deployment_xml = path.read_text(encoding="utf-8")
        callback = None
        if self._resources is None:
            callback = policy.parent.parent / f"play_{self.spec.checkpoint.removesuffix('_policy.onnx')}_joystick.py"
        deployment_resources = list(manifest.get("deployment_resources", []))
        deployment_resources.append({
            "key": f"playground:{robot_key}:weights", "role": "policy_weights",
            "original_path": str(policy.resolve()), "sha256": _sha256(policy),
            "size": policy.stat().st_size,
        })
        self.provenance = {
            **manifest, "implementation": "mujoco_playground.experimental.sim2sim callback formula port",
            "executed_runtime": "native Playground XML dynamics + ONNXRuntime + ported callback formulas",
            "native_callback_role": "provenance_only_not_executed",
            "deployment_xml_sha256": hashlib.sha256(self._deployment_xml.encode("utf-8")).hexdigest(),
            "deployment_resources": deployment_resources,
            "robot_key": robot_key, "model_path": str(path) if path is not None else None,
            "checkpoint_path": str(policy.resolve()), "checkpoint_sha256": _sha256(policy),
            "native_callback_path": str(callback) if callback is not None else None,
            "native_callback_sha256": _sha256(callback) if callback is not None else None,
            "native_callback_sim_dt_s": self.spec.native_sim_dt,
            "control_hz": self.control_hz, "keyframe": self.spec.keyframe,
            "reset_keyframe": self.spec.reset_keyframe or self.spec.keyframe,
            "action_scale": self.spec.action_scale, "observation_width": self.spec.obs_width,
            "action_scale_override": os.environ.get('OPENMOTION_PLAYGROUND_ACTION_SCALE'),
            "inference_schedule": "first act at reset epoch, then 0.02 s zero-order hold",
            "reset_adaptation": "named home (upstream loader requests out-of-range index 1)" if robot_key == "berkeley_humanoid" else "native named reset keyframe",
            "observation_side_effect_adaptation": "T1 first two velocity channels are masked on a copy; native get_obs writes through its qvel slice" if self.spec.zero_first_two else "none",
        }

    def deployment_xml_bytes(self) -> bytes:
        if self._deployment_xml is None:
            raise ValueError("Playground deployment XML is not loaded")
        return self._deployment_xml.encode("utf-8")

    def resource_requirements(self) -> list[dict]:
        """Files whose bytes this controller actually loaded for the deployment.

        The deployment XML/assets and the ONNX policy are captured by the same provenance
        record that produced the loaded session, so the runner can bind the declaration to
        actual bytes before any physics step.
        """
        requirements = []
        seen = set()
        for record in self.provenance.get('deployment_resources', []):
            if not isinstance(record, dict):
                continue
            key = record.get('key')
            if not key or key in seen:
                continue
            seen.add(key)
            requirements.append({'key': key, 'role': record.get('role', 'deployment_resource'),
                                 'original_path': record['original_path'],
                                 'sha256': record['sha256'], 'size': int(record['size'])})
        policy = self.provenance.get('checkpoint_path')
        if policy:
            path = Path(policy)
            key = f'playground:{self.robot_key}:weights'
            if key not in seen:
                requirements.append({'key': key, 'role': 'policy_weights',
                                     'original_path': str(path),
                                     'sha256': self.provenance['checkpoint_sha256'],
                                     'size': path.stat().st_size})
        callback = self.provenance.get('native_callback_path')
        if callback:
            path = Path(callback)
            key = f'playground:{self.robot_key}:callback'
            if key not in seen:
                requirements.append({'key': key, 'role': 'policy_callback',
                                     'original_path': str(path),
                                     'sha256': self.provenance['native_callback_sha256'],
                                     'size': path.stat().st_size})
        return requirements

    def bind_resources(self, bindings: Mapping[str, Path]) -> None:
        """Record verified bindings; the files were already loaded by this controller."""
        self._bound_resources = {str(key): Path(value) for key, value in bindings.items()}

    def set_command(self, command: Sequence[float]) -> None:
        value = np.asarray(command, dtype=np.float64).reshape(-1)
        if value.shape != (3,) or not np.isfinite(value).all():
            raise ValueError(f"Expected finite vx/vy/yaw-rate command shape (3,), got {value.shape}")
        self.command = value.copy()

    def configure_robot(self, robot) -> None:
        """Install shared native pose/servo metadata without touching live state.

        Idempotent. Use before robot.reset(seed=..., joint_noise_std=...). A
        terrain-recompiled model is accepted if its robot physics are unchanged.
        Appended jointless world bodies may be fixed or mocap-driven scenery;
        all native body IDs and native body/joint physics must remain intact.
        Native position actuators execute their XML gains; motor auto_gains are
        never substituted. The env kp/kd fields are updated for truthful logging.
        """
        model, mj = robot.env.model, robot.env.mujoco
        reference = self._reference_model
        if reference is None:
            reference = mj.MjModel.from_xml_path(str(self.model_path(self.robot_key, root=self.root)))
        if (model.nq, model.nv, model.nu) != (reference.nq, reference.nv, reference.nu):
            raise ValueError("Robot dimensions differ from the native Playground deployment")
        expected_names = tuple(reference.joint(int(j)).name for j in reference.actuator_trnid[:, 0])
        if tuple(robot.joint_names) != expected_names:
            raise ValueError("RobotSession action order differs from the native Playground joint order")
        # RobotSession/profile keep body IDs, so require the original prefix
        # rather than silently remapping a re-ordered robot. Environment bodies
        # are appended world children and cannot add robot links or joints.
        if model.nbody < reference.nbody or any(
            model.body(index).name != reference.body(index).name
            for index in range(reference.nbody)
        ):
            raise ValueError("Native Playground body order differs from deployment")
        for field in ("body_parentid", "body_rootid", "body_weldid", "body_mocapid",
                      "body_jntnum", "body_jntadr", "body_dofnum", "body_dofadr",
                      "body_mass", "body_inertia", "body_pos", "body_quat", "body_ipos", "body_iquat"):
            actual = np.asarray(getattr(model, field))[:reference.nbody]
            expected = np.asarray(getattr(reference, field))
            if actual.shape != expected.shape or not np.allclose(actual, expected, atol=1e-12, rtol=1e-12):
                raise ValueError(f"Deployment {field} differs from native Playground XML")
        extra = slice(reference.nbody, model.nbody)
        if (np.any(model.body_parentid[extra] != 0) or
                np.any(model.body_jntnum[extra] != 0) or np.any(model.body_dofnum[extra] != 0)):
            raise ValueError("Additional environment bodies must be jointless direct children of world")
        for field in ("jnt_type", "jnt_bodyid", "jnt_axis", "jnt_pos", "jnt_range", "jnt_qposadr", "jnt_dofadr", "jnt_actfrcrange",
                      "dof_bodyid", "dof_jntid", "dof_armature", "dof_damping", "dof_frictionloss", "actuator_trnid",
                      "actuator_gainprm", "actuator_biasprm", "actuator_gear", "actuator_ctrlrange",
                      "actuator_forcerange", "actuator_ctrllimited", "actuator_forcelimited"):
            actual, expected = np.asarray(getattr(model, field)), np.asarray(getattr(reference, field))
            if actual.shape != expected.shape or not np.allclose(actual, expected, atol=1e-12, rtol=1e-12):
                raise ValueError(f"Deployment {field} differs from native Playground XML")
        if robot.env.actuator_contract != "position":
            raise ValueError("Playground native deployment requires XML position servos")
        if not np.array_equal(robot.env.joint_qpos_adr(), np.arange(7, model.nq)):
            raise ValueError("Native action order must match scalar qpos order")
        default = reference.key(self.spec.keyframe).qpos[7:].copy()
        pose = reference.key(self.spec.reset_keyframe or self.spec.keyframe).qpos.copy()
        scratch = mj.MjData(model)
        scratch.qpos[:] = pose
        mj.mj_forward(model, scratch)
        robot.env.profile.standing_qpos = pose.copy()
        robot.env.profile.stand_hip_height = float(scratch.xpos[robot.env.profile.trunk_body, 2])
        robot.home[:] = default
        robot.env.kp[:] = model.actuator_gainprm[:, 0]
        robot.env.kd[:] = -model.actuator_biasprm[:, 2]
        self.default_angles = default
        self._configured_robot, self._configured_model = robot, model
        self.provenance.update(joint_names=list(expected_names), position_kp=robot.env.kp.tolist(),
                               position_kv=robot.env.kd.tolist(), passive_damping=model.dof_damping[6:].tolist(),
                               default_angles=default.tolist(), reset_qpos=pose.tolist(),
                               deployment_physics_dt_s=float(model.opt.timestep), deployment_session_dt_s=float(robot.dt),
                               environment_body_adaptation={
                                   "native_body_count": reference.nbody,
                                   "native_body_ids_preserved": True,
                                   "appended_world_bodies": [
                                       {"name": model.body(index).name, "mocap": bool(model.body_mocapid[index] >= 0)}
                                       for index in range(reference.nbody, model.nbody)
                                   ],
                               },
                               initialization="RobotSession seeded reset grounds the native reset pose on the benchmark floor")

    def reset(self, robot) -> None:
        from openmotion.runtime import JointCommand
        if getattr(self, "_configured_robot", None) is not robot or self._configured_model is not robot.env.model:
            raise ValueError("Call configure_robot(robot) before the seeded robot.reset(), then controller.reset(robot)")
        ratio = .02 / float(robot.dt)
        if robot.dt <= 0 or robot.dt > .02 or not np.isclose(ratio, round(ratio), atol=1e-10, rtol=0):
            raise ValueError(f"50 Hz Playground policy requires .02/robot.dt integer; got dt={robot.dt}")
        self._JointCommand, self.robot = JointCommand, robot
        mode = getattr(robot, "reset_mode", "grounded")
        self.provenance.update(
            reset_mode=mode,
            initialization=("native named keyframe base pose with seeded joint noise"
                            if mode == "native_keyframe" else
                            "RobotSession seeded reset grounds the native reset pose on the benchmark floor"))
        self.last_action = np.zeros(self.spec.actions, dtype=np.float32)
        self.phase = np.array([0., np.pi], dtype=float)
        self._last_eval_t = None
        self._held_absolute = self.default_angles.copy()
        self.evaluations = 0
        self.diagnostics = {"evaluations": 0, "held_steps": 0, "last_observation_norm": 0.0}

    def assemble_observation(self) -> np.ndarray:
        model, data = self.robot.env.model, self.robot.env.data
        # mj_step leaves derived sensors at the preceding integration boundary.
        # The native control callback sees freshly forwarded current-state data.
        self.robot.env.mujoco.mj_forward(model, data)
        lin_name = "local_linvel_pelvis" if self.robot_key == "unitree_g1" else "local_linvel"
        gyro_name = "gyro_pelvis" if self.robot_key == "unitree_g1" else "gyro"
        imu_name = "imu_in_pelvis" if self.robot_key == "unitree_g1" else "imu"
        linvel, gyro = data.sensor(lin_name).data, data.sensor(gyro_name).data
        gravity = data.site_xmat[model.site(imu_name).id].reshape(3, 3).T @ np.array([0., 0., -1.])
        joint_angles = np.asarray(data.qpos[7:] - self.default_angles).copy()
        joint_velocities = np.asarray(data.qvel[6:]).copy()
        if self.spec.zero_first_two:
            joint_angles[:2] = 0.
            joint_velocities[:2] = 0.
        blocks = [linvel, gyro, gravity]
        # This is the exact array packed into the policy observation, so it is the command
        # actually consumed by the next network evaluation (not just the setter value).
        self.last_consumed_command = np.asarray(self.command, dtype=np.float64).copy()
        try:
            self.last_consumed_time_s = float(self.robot.env.data.time)
        except Exception:
            self.last_consumed_time_s = None
        if self.spec.phase == "none":
            blocks += [joint_angles, joint_velocities, self.last_action, self.command]
        else:
            phase_value = self.phase
            if self.robot_key in ("booster_t1", "apptronik_apollo") and np.linalg.norm(self.command) < .01:
                phase_value = np.full(2, np.pi)
            phase = np.concatenate([np.cos(phase_value), np.sin(phase_value)])
            blocks += [self.command, joint_angles, joint_velocities, self.last_action, phase]
        obs = np.hstack(blocks).astype(np.float32)
        if obs.shape != (self.spec.obs_width,) or not np.isfinite(obs).all():
            raise ValueError(f"Invalid {self.robot_key} observation {obs.shape}")
        return obs

    def _advance_phase(self) -> None:
        if self.spec.phase == "none":
            return
        if self.spec.phase == "apollo":
            magnitude = float(np.linalg.norm(self.command))
            freq = 1.25 if magnitude < .01 else 1.25 + .5 * min(magnitude, 1.5) / 1.5
            increment = 2 * np.pi * .02 * freq
        else:
            increment = 2 * np.pi * 1.5 * .02
        self.phase = np.fmod(self.phase + increment + np.pi, 2 * np.pi) - np.pi

    def act(self, observation: dict):
        t = float(observation["t"])
        if not np.isfinite(t) or (self._last_eval_t is not None and t < self._last_eval_t - 1e-12):
            raise ValueError("Simulation time must be finite and monotonic; reset policy history after environment reset")
        due = self._last_eval_t is None or t + 1e-12 >= self._last_eval_t + .02
        if due:
            packed = self.assemble_observation()
            raw = np.asarray(self.session.run(["continuous_actions"], {"obs": packed[None]})[0][0], dtype=np.float32)
            if raw.shape != (self.spec.actions,) or not np.isfinite(raw).all():
                raise ValueError(f"Invalid policy action {raw.shape}")
            self.last_action = raw.copy()
            self._held_absolute = self.default_angles + self.spec.action_scale * raw
            self._advance_phase()
            self._last_eval_t = t
            self.evaluations += 1
            self.diagnostics.update(evaluations=self.evaluations, last_observation_norm=float(np.linalg.norm(packed)))
        else:
            self.diagnostics["held_steps"] += 1
        return self._JointCommand((self._held_absolute - self.robot.home).copy(), self.robot.joint_names)


def register_playground_controller(key: str = "playground") -> None:
    from openmotion.runtime import register_controller
    register_controller(key, lambda robot_key, **kw: PlaygroundController(robot_key, **kw),
                        description="MuJoCo Playground packaged locomotion policy",
                        implementation="mujoco_playground_onnxruntime")
