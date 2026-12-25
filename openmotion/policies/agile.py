"""Adapter for NVIDIA WBC-AGILE's packaged G1 velocity/height policy.

The ONNX bundle emits absolute targets and PD gains for the 12 leg joints.  The
remaining 17 joints retain the full-robot home pose and gains exported beside
the checkpoint.  Inference runs at the bundle's native 50 Hz and commands are
held between calls.
"""
from __future__ import annotations

import dataclasses
import hashlib
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from openmotion.runtime import JointCommand, RobotSession


def _external_root(root: Path) -> Path:
    """Support the flat source checkout and the archived research layout."""
    flat = root / "external"
    archived = root / "../03_ecosystem/external"
    return flat if flat.is_dir() else archived


class AgileRobotSession(RobotSession):
    """Explicit AGILE motor bridge: 2 ms PD, unclipped targets, native reset.

    The packaged AGILE MuJoCo XML is not installed. ``model_path()`` pins a
    compatible local G1 revision; this bridge reproduces the upstream callback
    on that model and does not imply identical robot geometry or inertia.
    """

    def __init__(self, model_path, *, name="unitree_g1", dt=.002, settle_time=0,
                 model=None, model_xml=None, model_assets=None):
        if not np.isclose(dt, .002, atol=1e-12, rtol=0) or settle_time != 0:
            raise ValueError("AGILE motor bridge requires dt=.002 and settle_time=0")
        super().__init__(model_path, name=name, dt=dt, settle_time=settle_time,
                         model=model, model_xml=model_xml, model_assets=model_assets)
        if self.actuator_contract != "motor" or self.env.n_sub != 1:
            raise ValueError("AGILE bridge requires one physics step per call and torque motors")
        if not np.allclose(self.env.model.actuator_gear[:, 0], 1.):
            raise ValueError("AGILE native torque callback requires unit actuator gear")

    def reset(self, *, seed=0, joint_noise_std=0):
        # Retain RobotSession's seeded joint randomization. Its generic reset
        # places feet on the floor; AGILE instead starts at the configured root
        # pose (0, 0, .76), including when the joint pose has been randomized.
        super().reset(seed=seed, joint_noise_std=joint_noise_std)
        env = self.env
        qa = int(env.model.jnt_qposadr[env._free_joint_id()])
        env.data.qpos[qa:qa + 7] = env.profile.standing_qpos[qa:qa + 7]
        env.mujoco.mj_forward(env.model, env.data)
        env._reset_pose = env.data.qpos.copy()
        env._start_xy = env._base_xy()
        env._last_xy = env._start_xy.copy()
        env._was_upright = env._tilt() < .35 and env._base_pos()[2] > .6 * env._stand_height()
        return self.observe()

    def step(self, command: JointCommand) -> dict:
        if command.joint_names != self.joint_names:
            raise ValueError("Joint command order differs from robot contract")
        offsets = np.asarray(command.offsets, dtype=float)
        if offsets.shape != self.home.shape or not np.isfinite(offsets).all():
            raise ValueError("AGILE requires a finite full-robot position command")
        # Native Sim2MuJoCo does not clamp the policy's position targets to the
        # joint range. Physical torque/joint limits remain in the MuJoCo model.
        self.env.set_joint_target(self.home + offsets)
        self.env.step()
        return self.observe()


class AgileController:
    POLICY_JOINTS = (
        "left_hip_pitch_joint", "right_hip_pitch_joint",
        "left_hip_roll_joint", "right_hip_roll_joint",
        "left_hip_yaw_joint", "right_hip_yaw_joint",
        "left_knee_joint", "right_knee_joint",
        "left_ankle_pitch_joint", "right_ankle_pitch_joint",
        "left_ankle_roll_joint", "right_ankle_roll_joint",
    )
    BUNDLE = "Velocity-Height-G1-History-v0"

    def __init__(self, *, forward_speed: float = 0.0, lateral_speed: float = 0.0,
                 yaw_rate: float = 0.0, base_height: float = 0.72,
                 frequency: float = 50.0,
                 resources: Mapping[str, Path] | None = None,
                 deployment_xml: str | None = None,
                 deployment_resources: Sequence[dict] | None = None):
        command = np.array([forward_speed, lateral_speed, yaw_rate, base_height], dtype=np.float32)
        if not np.isfinite(command).all():
            raise ValueError("AGILE commands must be finite")
        if not np.isfinite(frequency) or frequency != 50.0:
            raise ValueError("The packaged AGILE policy requires its trained 50 Hz frequency")
        self.command = command.reshape(1, 4)
        self.frequency = float(frequency)
        self.control_dt = 1.0 / self.frequency
        self.inference_count = 0
        self.last_policy_info = None
        self._resources = dict(resources) if resources is not None else None
        self._deployment_xml = deployment_xml
        self._deployment_resources = list(deployment_resources or [])
        self._model_xml = deployment_xml
        self._model_assets = {}
        self._weights_path = None
        self._metadata_path = None
        self._state_path = None
        if self._resources is not None:
            if deployment_xml is None or not deployment_resources:
                raise ValueError("Relocated AGILE replay requires deployment XML and resource records")
            for record in deployment_resources:
                key = record.get("key")
                bound = self._resources.get(key)
                if bound is None or not bound.is_file():
                    raise FileNotFoundError(f"missing AGILE model resource binding {key}")
                digest = hashlib.sha256(bound.read_bytes()).hexdigest()
                if digest != record["sha256"]:
                    raise ValueError(f"AGILE model resource bytes differ for {key}")
                self._model_assets[record["original_path"]] = bound.read_bytes()
            requested = {
                "weights": "agile:weights",
                "metadata": "agile:metadata",
                "state": "agile:state",
            }
            paths = {}
            for role, key in requested.items():
                path = self._resources.get(key)
                if path is None or not path.is_file():
                    raise FileNotFoundError(f"missing AGILE resource binding {key}")
                paths[role] = path
            self._weights_path = paths["weights"]
            self._metadata_path = paths["metadata"]
            self._state_path = paths["state"]

    @classmethod
    def _root(cls) -> Path:
        return Path(__file__).resolve().parents[2]

    @classmethod
    def _bundle_dir(cls) -> Path:
        return (_external_root(cls._root()) / "WBC-AGILE" / "agile" / "data" / "policy" /
                "velocity_height_g1" / "leapp" / cls.BUNDLE)

    @classmethod
    def model_path(cls) -> Path:
        """Pinned compatible local G1 revision, not AGILE's absent native XML."""
        path = (_external_root(cls._root()) / "unitree_rl_mjlab" / "src" / "assets" /
                "robots" / "unitree_g1" / "xmls" / "scene_g1.xml")
        if not path.is_file():
            raise FileNotFoundError(path)
        return path

    def onnx_path(self) -> Path:
        if self._weights_path is not None:
            return self._weights_path
        return self._bundle_dir() / f"{self.BUNDLE}.onnx"

    def _initial_state_path(self) -> Path:
        if self._state_path is not None:
            return self._state_path
        return self._bundle_dir() / f"{self.BUNDLE}_initial_values.safetensors"

    def _metadata(self) -> dict:
        import yaml
        path = (self._metadata_path if self._metadata_path is not None
                else self._bundle_dir() / f"{self.BUNDLE}.yaml")
        with path.open(encoding="utf8") as stream:
            return yaml.safe_load(stream)

    def model_deployment(self) -> tuple[str | None, dict]:
        """Return explicitly supplied XML/assets; ordinary runs capture later."""
        if self._resources is None:
            return None, {}
        return self._model_xml, dict(self._model_assets)

    def configure_robot(self, robot) -> None:
        """Install the checkpoint's native home and PD gains before reset."""
        if robot.actuator_contract != "motor":
            raise ValueError("AGILE adapter requires torque motors so emitted PD gains are applied")
        metadata = self._metadata()["agile"]["articulations"]["robot"]
        names = tuple(metadata["joint_names"])
        if set(robot.joint_names) != set(names) or len(robot.joint_names) != 29:
            missing = sorted(set(names) - set(robot.joint_names))
            extra = sorted(set(robot.joint_names) - set(names))
            raise ValueError(f"AGILE requires its 29-DoF Unitree G1 contract; missing={missing}, extra={extra}")
        source_index = {name: i for i, name in enumerate(names)}
        order = np.array([source_index[name] for name in robot.joint_names], dtype=int)
        actuator_index = {name: i for i, name in enumerate(robot.joint_names)}
        self._state_indices = np.array([actuator_index[name] for name in names], dtype=int)
        home = np.asarray(metadata["default_joint_pos"], dtype=float)[order]
        kp = np.asarray(metadata["default_joint_stiffness"], dtype=float)[order]
        kd = np.asarray(metadata["default_joint_damping"], dtype=float)[order]
        robot.home = home.copy()
        robot.env.kp = kp.copy()
        robot.env.kd = kd.copy()
        # Match AGILE's native Sim2MuJoCo preprocessing. The exported damping
        # gains already provide velocity damping, so MuJoCo's passive damping
        # must not be counted a second time.
        for jid in robot.env.model.actuator_trnid[:, 0].astype(int):
            dof = int(robot.env.model.jnt_dofadr[jid])
            robot.env.model.dof_frictionloss[dof] = 0.1
            robot.env.model.dof_damping[dof] = 0.0
        qpos = np.asarray(robot.env.profile.standing_qpos, dtype=float).copy()
        free_qa = int(robot.env.model.jnt_qposadr[robot.env._free_joint_id()])
        qpos[free_qa:free_qa + 7] = [0., 0., .76, 1., 0., 0., 0.]
        qpos[robot.env.joint_qpos_adr()] = home
        robot.env.profile = dataclasses.replace(robot.env.profile, standing_qpos=qpos,
                                                stand_hip_height=.76)
        self._configured_robot = robot

    def _model_sha256(self, model_path: Path) -> str:
        """Original model XML digest; bound replay reads only relocated bytes."""
        if self._resources is None:
            return hashlib.sha256(model_path.read_bytes()).hexdigest()
        original = model_path.resolve()
        records = [record for record in self._deployment_resources
                   if record.get("role") == "xml"
                   and Path(record.get("original_path", "")).resolve() == original]
        if not records:
            raise FileNotFoundError(
                f"AGILE replay has no bound original XML resource for {original}")
        if len(records) != 1:
            keys = sorted(str(record.get("key")) for record in records)
            raise ValueError(
                f"AGILE replay has ambiguous bound original XML resources for {original}: {keys}")
        record = records[0]
        key = record.get("key")
        bound = self._resources.get(key)
        if bound is None or not bound.is_file():
            raise FileNotFoundError(f"missing AGILE model resource binding {key}")
        digest = hashlib.sha256(bound.read_bytes()).hexdigest()
        if digest != record.get("sha256"):
            raise ValueError(f"AGILE model resource bytes differ for {key}")
        return digest

    def reset(self, robot) -> None:
        import onnxruntime as ort
        from safetensors.numpy import load_file

        if getattr(self, "_configured_robot", None) is not robot:
            raise RuntimeError("Call AgileController.configure_robot(robot) before robot.reset() and reset()")
        self.robot = robot
        ratio = self.control_dt / robot.dt
        if robot.dt <= 0 or not np.isclose(ratio, round(ratio), atol=1e-10, rtol=0):
            raise ValueError("AGILE 50 Hz inference requires robot.dt to divide .02 seconds")
        self._joint_index = {name: i for i, name in enumerate(robot.joint_names)}
        self._policy_indices = np.array([self._joint_index[name] for name in self.POLICY_JOINTS], dtype=int)
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(self.onnx_path()), options,
                                           providers=["CPUExecutionProvider"])
        stored = load_file(str(self._initial_state_path()))
        prefix = self.BUNDLE + "/"
        self._feedback = {key.removeprefix(prefix): np.asarray(value, dtype=np.float32).copy()
                          for key, value in stored.items()}
        metadata = self._metadata()
        model_spec = metadata["models"][self.BUNDLE]
        articulation_names = metadata["agile"]["articulations"]["robot"]["joint_names"]
        inputs = {item["name"]: item for item in model_spec["inputs"]}
        for name in ("robot_joint_pos", "robot_joint_vel"):
            if inputs[name]["element_names"][0] != articulation_names:
                raise ValueError(f"AGILE {name} order differs from articulation metadata")
        if metadata["pipeline"]["configs"]["frequency"] != self.frequency:
            raise ValueError("AGILE checkpoint control frequency changed")
        self._input_shapes = {item["name"]: tuple(item["shape"]) for item in model_spec["inputs"]}
        self._output_shapes = {item["name"]: tuple(item["shape"]) for item in model_spec["outputs"]}
        for actual, expected in ((self.session.get_inputs(), self._input_shapes),
                                 (self.session.get_outputs(), self._output_shapes)):
            if {item.name: tuple(item.shape) for item in actual} != expected:
                raise ValueError("AGILE ONNX graph differs from its declared bundle contract")
        outputs = {item["name"]: item for item in model_spec["outputs"]}
        for name in ("joint_pos", "joint_pos_kp_gains", "joint_pos_kd_gains"):
            if tuple(outputs[name]["element_names"][0]) != self.POLICY_JOINTS:
                raise ValueError(f"AGILE {name} joint order changed")
        model_path = Path(robot.env.profile.path)
        self.provenance = {
            "checkpoint_path": str(self.onnx_path()),
            "checkpoint_sha256": hashlib.sha256(self.onnx_path().read_bytes()).hexdigest(),
            "model_path": str(model_path),
            "model_sha256": self._model_sha256(model_path),
            "model_revision_status": "compatible local unitree_rl_mjlab G1; AGILE native XML absent",
            "callback_contract": "AGILE LEAPP history5 observation and 12-of-29 absolute target/gain output",
            "physics_bridge": "native motor callback" if isinstance(robot, AgileRobotSession) else "generic RobotSession (not native physics callback)",
            "control_hz": self.frequency, "physics_dt": float(robot.env.model.opt.timestep),
            "executed_runtime": "AGILE ONNXRuntime + YAML contract + initial state; native callback formulas",
            "deployment_xml_sha256": (hashlib.sha256(self._model_xml.encode("utf-8")).hexdigest()
                                      if self._model_xml is not None else None),
            "deployment_resources": list(self._deployment_resources),
            "resource_sha256": {
                "weights": hashlib.sha256(self.onnx_path().read_bytes()).hexdigest(),
                "metadata": hashlib.sha256(self._metadata_path.read_bytes()).hexdigest()
                if self._metadata_path is not None else None,
                "state": hashlib.sha256(self._state_path.read_bytes()).hexdigest()
                if self._state_path is not None else None,
            },
        }
        self._held_absolute = robot.home.copy()
        self._last_inference_t = -np.inf
        self.inference_count = 0
        self.last_policy_info = None
        self._last_observation_t = -np.inf

    def _inputs(self, observation: dict) -> dict[str, np.ndarray]:
        quat_wxyz = np.asarray(observation["base_quat"], dtype=np.float32)
        if quat_wxyz.shape != (4,):
            raise ValueError("AGILE expects base_quat in OpenMotion wxyz format")
        angular = np.asarray(observation["angular_velocity"], dtype=np.float32)
        q = np.asarray(observation["joint_pos"], dtype=np.float32)
        qd = np.asarray(observation["joint_vel"], dtype=np.float32)
        if angular.shape != (3,) or q.shape != (29,) or qd.shape != (29,):
            raise ValueError("AGILE observation does not match its 29-DoF state contract")
        if not all(np.isfinite(x).all() for x in (quat_wxyz, angular, q, qd)):
            raise ValueError("AGILE observation must be finite")
        if not np.isclose(np.linalg.norm(quat_wxyz), 1., atol=1e-4, rtol=0):
            raise ValueError("AGILE expects a unit wxyz quaternion")
        # LEAPP metadata explicitly declares qx,qy,qz,qw for this input.
        quat_xyzw = quat_wxyz[[1, 2, 3, 0]].reshape(1, 4)
        result = {
            "base_velocity": self.command.copy(),
            "robot_root_ang_vel_b": angular.reshape(1, 3),
            "robot_root_quat_w": quat_xyzw,
            "robot_joint_pos": q[self._state_indices].reshape(1, 29),
            "robot_joint_vel": qd[self._state_indices].reshape(1, 29),
        }
        result.update({key: value.copy() for key, value in self._feedback.items()})
        if {key: value.shape for key, value in result.items()} != self._input_shapes:
            raise ValueError("AGILE input/history state differs from its bundle contract")
        return result

    def act(self, observation: dict) -> JointCommand:
        t = float(observation["t"])
        if not np.isfinite(t):
            raise ValueError("AGILE observation time must be finite")
        if t < self._last_observation_t - 1e-12:
            raise ValueError("AGILE clock moved backwards; reset the controller for a new episode")
        self._last_observation_t = t
        if t - self._last_inference_t + 1e-12 >= self.control_dt:
            self.last_consumed_command = np.asarray(self.command, dtype=float).reshape(-1)[:3].copy()
            inputs = self._inputs(observation)
            output_names = [out.name for out in self.session.get_outputs()]
            outputs = dict(zip(output_names, self.session.run(output_names, inputs), strict=True))
            for name, value in outputs.items():
                if value.shape != self._output_shapes[name] or not np.isfinite(value).all():
                    raise RuntimeError(f"Invalid AGILE output {name}: {value.shape}")
            target = np.asarray(outputs["joint_pos"], dtype=float).reshape(12)
            kp = np.asarray(outputs["joint_pos_kp_gains"], dtype=float).reshape(12)
            kd = np.asarray(outputs["joint_pos_kd_gains"], dtype=float).reshape(12)
            if not np.isfinite(target).all() or not np.isfinite(kp).all() or not np.isfinite(kd).all():
                raise RuntimeError("AGILE ONNX returned non-finite targets or gains")
            self._held_absolute = self.robot.home.copy()
            self._held_absolute[self._policy_indices] = target
            # The OpenMotion torque adapter consumes full-robot gains. ONNX gains
            # are policy outputs and therefore refreshed on every policy step.
            self.robot.env.kp[self._policy_indices] = kp
            self.robot.env.kd[self._policy_indices] = kd
            for name in list(self._feedback):
                output_name = name.removesuffix("_in") + "_out"
                self._feedback[name] = np.asarray(outputs[output_name], dtype=np.float32).copy()
            self._last_inference_t = t
            self.inference_count += 1
            self.last_policy_info = {"time": t, "command": self.command.reshape(4).copy(),
                                     "target": target.copy(), "kp": kp.copy(), "kd": kd.copy()}
        return JointCommand(self._held_absolute - self.robot.home, self.robot.joint_names)
