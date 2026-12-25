"""General MuJoCo robot sessions and explicitly registered controller plugins.

Legacy joint commands are SI position offsets from the session's nominal home.
Typed JointAction commands additionally support joint torque (N.m) and velocity
(rad/s), each through a validated, immutable body execution mode.
The legacy walker adapter converts its absolute targets at this boundary.
No robot id, action dimension, or policy observation layout is hard-coded here.
"""
from __future__ import annotations

import glob
import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol

import numpy as np


class UnsupportedController(ValueError):
    pass


@dataclass(frozen=True)
class JointCommand:
    offsets: np.ndarray
    joint_names: tuple[str, ...]


ACTION_UNITS = {"position-offset": "rad", "torque": "N.m", "velocity": "rad/s"}
ACTION_SEMANTICS = {"position-offset": "joint_position_offset_from_home_rad",
                    "torque": "joint_torque_Nm", "velocity": "joint_velocity_rad_s"}


@dataclass(frozen=True)
class JointAction:
    """Physical joint command, not a raw MuJoCo actuator-control vector."""
    mode: str
    values: np.ndarray
    joint_names: tuple[str, ...]

    @property
    def unit(self) -> str:
        if self.mode not in ACTION_UNITS:
            raise ValueError(f"Unsupported joint action mode {self.mode!r}")
        return ACTION_UNITS[self.mode]


def normalize_joint_action(command: JointCommand | JointAction) -> JointAction:
    if isinstance(command, JointCommand):
        return JointAction("position-offset", command.offsets, command.joint_names)
    if not isinstance(command, JointAction) or command.mode not in ACTION_UNITS:
        raise ValueError("Expected JointCommand or a supported typed JointAction")
    return command


def check_controller_compatibility(controller, robot, *, registered_mode="position-offset") -> dict:
    """Validate a constructed controller before any reset or physical step.

    Registration declares action_mode (legacy default: position-offset).
    Optional required_joint_names is an exact ordered interface; policy specs
    may instead declare a mapped subset. control_dt must be an integer multiple of the session control
    interval. A custom validate_compatibility(robot) must be read-only.
    """
    mode = getattr(controller, "action_mode", registered_mode)
    if mode != registered_mode:
        raise ValueError("Controller instance action mode differs from its registered contract")
    if mode != robot.action_mode:
        raise ValueError(f"Controller action mode {mode!r} is incompatible with body mode {robot.action_mode!r}")
    required_session = getattr(controller, "required_session_type", None)
    if required_session is not None and not isinstance(robot, required_session):
        raise ValueError("Controller requires a different RobotSession implementation")
    spec = getattr(controller, "spec", None)
    joints = getattr(controller, "required_joint_names", None)
    if joints is not None and tuple(joints) != robot.joint_names:
        raise ValueError("Controller required joint order differs from body contract")
    if joints is None and spec is not None:
        joints = getattr(spec, "policy_joints", None)
    if joints is not None and not set(joints).issubset(robot.joint_names):
        raise ValueError("Controller requires joints absent from the body contract")
    period = getattr(controller, "control_dt", None)
    if period is None and spec is not None and getattr(spec, "control_hz", None):
        period = 1.0 / spec.control_hz
    if period is not None:
        ratio = float(period) / robot.dt
        if not np.isfinite(ratio) or ratio < 1 or not np.isclose(ratio, round(ratio), rtol=0, atol=1e-9):
            raise ValueError("Controller period must be an integer multiple of body control dt")
    required_observations = getattr(controller, "required_observation_spec", None)
    if required_observations is not None:
        robot.observation_spec.require(required_observations)
    validator = getattr(controller, "validate_compatibility", None)
    if validator is not None:
        validator(robot)
    return {"action_mode": mode, "action_unit": ACTION_UNITS[mode],
            "joint_names": list(robot.joint_names), "control_dt": robot.dt}


class Controller(Protocol):
    def reset(self, robot: "RobotSession") -> None: ...
    def act(self, observation: dict) -> JointCommand | JointAction: ...


CONTROLLER_RESOURCE_SCHEMA = "openmotion-controller-resource-v1"
_CONTROLLER_RESOURCE_FIELDS = {"key", "role", "original_path", "sha256", "size"}
_RESOURCE_KEY = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/+-]*")
_RESOURCE_ROLE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
_SHA256 = re.compile(r"[0-9a-fA-F]{64}")


def _controller_resource_error(message: str) -> ValueError:
    return ValueError(f"controller resource: {message}")


def controller_resource_requirements(controller: Any) -> list[dict[str, Any]]:
    """Return validated external-file declarations exposed by a controller.

    A controller opts in with ``resource_requirements`` (a method or attribute)
    returning mappings with exactly key, role, original_path, sha256 and size.
    Declarations describe files the controller needs; they do not load them.
    """
    provider = getattr(controller, "resource_requirements", None)
    if provider is None:
        return []
    raw = provider() if callable(provider) else provider
    if raw is None:
        return []
    if not isinstance(raw, (list, tuple)):
        raise _controller_resource_error("resource_requirements must be a list")
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, value in enumerate(raw):
        if not isinstance(value, Mapping):
            raise _controller_resource_error(f"requirement {index} must be a mapping")
        if set(value) != _CONTROLLER_RESOURCE_FIELDS:
            raise _controller_resource_error(
                f"requirement {index} must have exactly {sorted(_CONTROLLER_RESOURCE_FIELDS)}")
        key = value["key"]
        role = value["role"]
        original_path = value["original_path"]
        digest = value["sha256"]
        size = value["size"]
        if not isinstance(key, str) or _RESOURCE_KEY.fullmatch(key) is None:
            raise _controller_resource_error(f"requirement {index} has an invalid key")
        if key in seen:
            raise _controller_resource_error(f"duplicate requirement key {key!r}")
        if not isinstance(role, str) or _RESOURCE_ROLE.fullmatch(role) is None:
            raise _controller_resource_error(f"requirement {index} has an invalid role")
        if (not isinstance(original_path, str) or not original_path.strip()
                or "\x00" in original_path):
            raise _controller_resource_error(
                f"requirement {index} has an invalid original_path")
        if not isinstance(digest, str) or _SHA256.fullmatch(digest) is None:
            raise _controller_resource_error(f"requirement {index} has an invalid sha256")
        if type(size) is not int or size < 0:
            raise _controller_resource_error(
                f"requirement {index}.size must be a non-negative integer")
        seen.add(key)
        result.append({"key": key, "role": role, "original_path": original_path,
                       "sha256": digest.lower(), "size": size})
    return result


def _resource_file_status(path: Path, digest: str, size: int) -> tuple[str, str | None, str | None]:
    if path.is_symlink():
        return "symlink", None, "controller resource must not be a symlink"
    if not path.is_file():
        return "missing", None, "controller resource file does not exist"
    actual_size = path.stat().st_size
    if actual_size != size:
        return "size_mismatch", None, "controller resource size differs from its declaration"
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    actual = hasher.hexdigest()
    if actual != digest:
        return "sha256_mismatch", actual, "controller resource bytes differ from its SHA-256"
    return "verified", actual, None


def apply_controller_resources(controller: Any, bindings: Mapping[str, str | Path] | None = None,
                               *, controller_id: str | None = None,
                               require_bound: bool = False,
                               allow_extra: bool = False) -> dict[str, Any]:
    """Verify controller resource bindings and pass them to ``bind_resources``.

    This runs before ``reset`` and before controllers may load a bound file.
    ``require_bound=True`` forbids falling back to a declared original path; it
    is used by relocated contribution replay. The method never rewrites the
    controller parameters or the run config.
    """
    requirements = controller_resource_requirements(controller)
    supplied = dict(bindings or {})
    expected = {item["key"] for item in requirements}
    unknown = sorted(set(supplied) - expected)
    if unknown and not allow_extra:
        raise _controller_resource_error(f"unknown binding keys: {unknown}")
    # Relocated bundle replay carries bundle-level resources (terrain XML,
    # model assets) that a controller need not consume. They are recorded as
    # ignored, never passed to bind_resources.
    ignored = list(unknown) if allow_extra else []
    entries: list[dict[str, Any]] = []
    accepted: dict[str, Path] = {}
    for requirement in requirements:
        key = requirement["key"]
        value = supplied.get(key)
        declared = Path(requirement["original_path"]).expanduser()
        path = Path(value).expanduser() if value is not None else declared
        status, actual, reason = _resource_file_status(
            path, requirement["sha256"], requirement["size"])
        if value is not None:
            if status != "verified":
                raise _controller_resource_error(
                    f"binding {key!r} failed: {reason or status}")
            accepted[key] = path
            source = "binding"
        elif status == "verified":
            if require_bound:
                raise _controller_resource_error(
                    f"binding {key!r} is required but no --resource path was supplied")
            accepted[key] = path
            source = "original"
        elif status == "missing":
            raise _controller_resource_error(
                f"declared original {key!r} is missing and no --resource binding was supplied")
        else:
            raise _controller_resource_error(
                f"declared original {key!r} is unusable: {reason or status}")
        entries.append({
            "key": key, "role": requirement["role"],
            "original_path": requirement["original_path"],
            "expected_sha256": requirement["sha256"],
            "expected_size": requirement["size"],
            "path": str(path),
            "actual_sha256": actual, "actual_size": path.stat().st_size,
            "source": source, "status": status, "reason": reason,
        })
    if requirements:
        binder = getattr(controller, "bind_resources", None)
        if not callable(binder):
            raise _controller_resource_error(
                "controller declares external resources but has no bind_resources(bindings) method")
        binder(dict(accepted))
    return {
        "schema": CONTROLLER_RESOURCE_SCHEMA,
        "controller": controller_id,
        "requirements": requirements,
        "bindings": entries,
        "bound_keys": sorted(accepted),
        "ignored_keys": ignored,
        "require_bound": bool(require_bound),
    }


@dataclass(frozen=True)
class ControllerEntry:
    key: str
    factory: Callable[..., Controller]
    description: str
    implementation: str
    action_mode: str = "position-offset"


_CONTROLLERS: dict[str, ControllerEntry] = {}


def register_controller(key: str, factory: Callable[..., Controller], *,
                        description: str, implementation: str = "native",
                        action_mode: str = "position-offset") -> None:
    """Register a factory and its physical output mode; duplicates fail.

    New torque/velocity controllers must opt in via action_mode. Existing
    factories retain the position-offset contract and constructor behavior.
    """
    if key in _CONTROLLERS:
        raise ValueError(f"Controller {key!r} already registered")
    if action_mode not in ACTION_UNITS:
        raise ValueError(f"Unsupported registered action mode {action_mode!r}")
    _CONTROLLERS[key] = ControllerEntry(key, factory, description, implementation, action_mode)


class WalkerAdapter:
    """Adapter for the existing model-based walker API, retaining model access."""
    def __init__(self, walker_key: str, **parameters):
        self.walker_key = walker_key
        self.parameters = parameters

    def reset(self, robot: "RobotSession") -> None:
        from openmotion.control.walkers import make_walker
        self.robot = robot
        self.walker = make_walker(self.walker_key, robot.env.profile, **self.parameters)
        self.walker.balance.sign = float(self.parameters.get("balance_sign", 1.0))
        self.walker.reset(robot.env)

    def act(self, observation: dict) -> JointCommand:
        absolute = self.walker.act(self.robot.env)
        return JointCommand(absolute - self.robot.home, self.robot.joint_names)

    @property
    def applied_command(self) -> list[float]:
        """The forward speed handed to the walker at construction (SI m/s)."""
        plan = getattr(self.walker, 'plan', None)
        speed = float(getattr(plan, 'forward_speed', 0.0)) if plan is not None else 0.0
        return [speed, 0.0, 0.0]


for _key, _description in {
    "stand": "Nominal joint hold with shared ankle/hip balance feedback",
    "cpg": "Sinusoidal joint oscillator with shared balance feedback",
    "raibert": "Raibert-inspired foot-placement baseline with leg IK",
    "dcm": "Capture-point-inspired foot-placement baseline with leg IK",
}.items():
    register_controller(_key, lambda k=_key, **p: WalkerAdapter(k, **p),
                        description=_description, implementation="legacy_adapter")


def list_controllers() -> list[ControllerEntry]:
    return list(_CONTROLLERS.values())


def _onnx_factory(spec, **parameters):
    from openmotion.policies.onnx import OnnxPolicyController
    return OnnxPolicyController(spec, **parameters)


register_controller("onnx", _onnx_factory,
                    description="Learned ONNX policy with a declared observation and action contract",
                    implementation="onnxruntime")


def make_controller(key: str, **parameters) -> Controller:
    if key not in _CONTROLLERS:
        raise UnsupportedController(
            f"{key!r} has no runtime adapter. Available: {', '.join(_CONTROLLERS)}. "
            "A catalog method is not automatically an executable controller.")
    return _CONTROLLERS[key].factory(**parameters)


def project_root(explicit: str | Path | None = None) -> Path:
    if explicit is not None:
        return Path(explicit).expanduser().resolve()
    if os.environ.get("OPENMOTION_ROOT"):
        return Path(os.environ["OPENMOTION_ROOT"]).expanduser().resolve()
    for candidate in [Path.cwd(), *Path.cwd().parents]:
        if (candidate / "pyproject.toml").is_file() and (candidate / "openmotion").is_dir():
            return candidate
    return Path(__file__).resolve().parents[1]


def resolve_model(robot_id: str, *, model_path: str | Path | None = None,
                  root: str | Path | None = None) -> Path:
    """Resolve portable candidates; no download or script execution occurs here."""
    if model_path is not None:
        path = Path(model_path).expanduser()
        if not path.is_absolute():
            path = project_root(root) / path
        path = path.resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    from openmotion.catalog import find
    record = find("robots", robot_id)
    base = project_root(root)
    roots = {"PROJECT_ROOT": str(base), "HOME": str(Path.home()),
             "ASSET_ROOT": os.environ.get("OPENMOTION_ASSET_ROOT", str(base / "assets"))}
    for candidate in record.get("model_candidates", []):
        for key, value in roots.items():
            candidate = candidate.replace("${" + key + "}", value)
        candidate = str(Path(candidate).expanduser())
        if not Path(candidate).is_absolute():
            candidate = str(base / candidate)
        hits = [Path(p) for p in sorted(glob.glob(candidate)) if Path(p).is_file()]
        if len(hits) > 1:
            raise ValueError(f"Ambiguous model for {robot_id}; pin model_path: {hits}")
        if hits:
            return hits[0].resolve()
    raise FileNotFoundError(f"No local model for {robot_id}; provide model_path or configure asset roots. "
                            f"Source: {record.get('model_source', record.get('source_urls'))}")


class RobotSession:
    """A robot-independent simulation session with an explicit action contract."""
    @property
    def action_mode(self) -> str:
        return getattr(self, "_action_mode", "position-offset")

    @property
    def observation_spec(self):
        from openmotion.observations import mujoco_session_spec
        return mujoco_session_spec(self)

    def __init__(self, model_path: str | Path, *, name: str = "custom_robot",
                 dt: float = 0.005, settle_time: float = 0.3, model=None,
                 model_xml: str | None = None,
                 model_assets: dict | None = None, action_mode: str = "position-offset"):
        from openmotion.robots.profile import profile_from_model
        from openmotion.sim import RobotEnv
        if model is None and model_xml is not None:
            import mujoco
            model = mujoco.MjModel.from_xml_string(
                model_xml, assets=model_assets or {})
        if model is None:
            from openmotion.robots.profile import profile_from_path
            profile = profile_from_path(model_path, name=name)
        else:
            profile = profile_from_model(model, name=name, path=str(model_path))
        if not profile.has_free_base:
            raise ValueError("Locomotion requires a floating-base model")
        self._action_mode = action_mode
        self.env = RobotEnv(profile, dt=dt, settle_time=settle_time, action_mode=action_mode,
                            tune_stand=False, model=model,
                            model_xml=model_xml, model_assets=model_assets)
        self.name = name
        adr = self.env.joint_qpos_adr()
        if np.any(adr < 0):
            raise ValueError("This position adapter requires scalar joint transmissions for every actuator")
        self.home = profile.standing_qpos[adr].copy()
        model = self.env.model
        self.actuator_contract = self.env.actuator_contract
        if model.nu == 0:
            raise ValueError("Model has no actuators; add a documented actuator adapter before control")
        joints = model.actuator_trnid[:, 0].astype(int)
        if len(set(joints)) != len(joints):
            raise ValueError("Multiple actuators per joint require a transmission adapter")
        if action_mode != "position-offset":
            hinge = self.env.mujoco.mjtJoint.mjJNT_HINGE
            if any(int(model.jnt_type[j]) != int(hinge) for j in joints):
                raise ValueError("Typed torque/velocity commands currently require hinge joints")
        self.joint_names = tuple(profile.joint_names[j] for j in joints)
        self._dt = self.env.dt

    @property
    def dt(self) -> float:
        return self._dt

    @dt.setter
    def dt(self, value) -> None:
        raise AttributeError(
            "RobotSession.dt is fixed at construction; rebuild the session instead of "
            "mutating the control interval at runtime")

    @property
    def physics_dt(self) -> float:
        return self.env.physics_dt

    @property
    def physical_elapsed_s(self) -> float:
        return self.env.physical_elapsed_s

    def clock_state(self) -> dict:
        return self.env.clock_state()

    def assert_clock(self) -> None:
        self.env.assert_clock()

    def reset(self, *, seed: int = 0, joint_noise_std: float = 0.0,
              reset_mode: str = "grounded") -> dict:
        if not np.isfinite(joint_noise_std) or joint_noise_std < 0:
            raise ValueError("joint_noise_std must be finite and non-negative")
        qpos = self.env.profile.standing_qpos.copy()
        adr = self.env.joint_qpos_adr()
        if joint_noise_std:
            qpos[adr] += np.random.default_rng(seed).normal(0.0, joint_noise_std, len(adr))
            model = self.env.model
            for a, qa in enumerate(adr):
                jid = int(model.actuator_trnid[a, 0])
                if model.jnt_limited[jid]:
                    qpos[qa] = np.clip(qpos[qa], *model.jnt_range[jid])
        self.env.reset(qpos=qpos, reset_mode=reset_mode)
        self.reset_mode = reset_mode
        return self.observe()

    def observe(self) -> dict:
        obs = self.env.observation()
        velocity = np.zeros(6)
        self.env.mujoco.mj_objectVelocity(
            self.env.model, self.env.data, self.env.mujoco.mjtObj.mjOBJ_BODY,
            self.env.profile.trunk_body, velocity, 1)
        obs["angular_velocity"] = velocity[:3].copy()  # trunk frame, rad/s
        obs["linear_velocity_body"] = velocity[3:].copy()  # trunk inertial COM, legacy signal
        rotation = self.env.data.xmat[self.env.profile.trunk_body].reshape(3, 3)
        obs["linear_velocity_origin_body"] = rotation.T @ obs["base_vel"]
        obs["joint_pos_rel_home"] = obs["joint_pos"] - self.home
        obs["joint_names"] = self.joint_names
        obs["dt"] = self.dt
        obs["clock"] = self.clock_state()
        return obs

    def step(self, command: JointCommand | JointAction) -> dict:
        action = normalize_joint_action(command)
        if action.mode != self.action_mode:
            raise ValueError(f"Action mode {action.mode!r} differs from body contract {self.action_mode!r}")
        if action.joint_names != self.joint_names:
            raise ValueError("Joint command order differs from robot contract")
        values = np.asarray(action.values, dtype=float)
        if values.shape != self.home.shape or not np.isfinite(values).all():
            raise ValueError(f"Expected finite action of shape {self.home.shape}, got {values.shape}")
        if action.mode == "position-offset":
            target = self.home + values
            model = self.env.model
            for a, jid in enumerate(model.actuator_trnid[:, 0].astype(int)):
                if model.jnt_limited[jid]:
                    target[a] = np.clip(target[a], *model.jnt_range[jid])
            self.env.set_joint_target(target)
        else:
            self.env.set_physical_command(values)
        self.env.step()
        if hasattr(self.env, "data"):
            self.last_action = {"mode": action.mode, "unit": action.unit,
                                "requested": values.copy(), "ctrl": self.env.data.ctrl.copy(),
                                "joint_force": self.env.data.qfrc_actuator[self.env.joint_dof_adr()].copy()}
            if action.mode != "position-offset":
                applied = self.env.data.ctrl.copy()
                if action.mode == "torque":
                    applied *= self.env.model.actuator_gear[:, 0] * self.env.model.actuator_gainprm[:, 0]
                self.last_action["control_target_after_limits"] = applied
                self.last_action["control_saturated"] = ~np.isclose(applied, values, rtol=1e-12, atol=1e-12)
                # Static fixed-gain/bias forms are validated at model construction.
                # MuJoCo's actuator_velocity/length and force arrays refer to the
                # same last evaluated physics stage, before its integration update.
                model, data = self.env.model, self.env.data
                raw_force = model.actuator_gainprm[:, 0] * data.ctrl
                if self.env.actuator_contract == "velocity":
                    bias = model.actuator_biasprm
                    raw_force = raw_force + bias[:, 0] + bias[:, 1] * data.actuator_length + bias[:, 2] * data.actuator_velocity
                unbounded_joint_force = raw_force * model.actuator_gear[:, 0]
                self.last_action["unclamped_joint_force"] = unbounded_joint_force.copy()
                self.last_action["force_saturated"] = ~np.isclose(
                    self.last_action["joint_force"], unbounded_joint_force, rtol=1e-10, atol=1e-12)
        return self.observe()



# Optional implementations are imported only when their factory is requested.
# Registration is discoverability, not a claim of compatibility with every body.
def _kinematic_qp_factory(**parameters):
    from openmotion.control.kinematic_qp import KinematicQPController
    return KinematicQPController(**parameters)


def _playground_factory(robot_key: str, **parameters):
    from openmotion.policies.playground import PlaygroundController
    return PlaygroundController(robot_key, **parameters)


def _agile_factory(**parameters):
    from openmotion.policies.agile import AgileController
    return AgileController(**parameters)


def _mpc_factory(**parameters):
    return WalkerAdapter("mpc", **parameters)


def _cmaes_factory(**parameters):
    return WalkerAdapter("cmaes", **parameters)


register_controller(
    "cmaes", _cmaes_factory,
    description="DCM-derived gait with supplied parameters; legacy cmaes ID, no CMA-ES search",
    implementation="legacy_adapter")


register_controller(
    "mpc", _mpc_factory,
    description="DCM-derived lookahead foot placement; legacy mpc ID, no predictive optimization solve",
    implementation="legacy_adapter")


register_controller(
    "kinematic_qp", _kinematic_qp_factory,
    description="Bounded kinematic QP with a Raibert-inspired foot reference; requires SciPy",
    implementation="bounded_kinematic_qp")
register_controller(
    "playground", _playground_factory,
    description="Robot-specific packaged Playground ONNX; requires its declared native XML deployment profile",
    implementation="mujoco_playground_onnxruntime")
register_controller(
    "agile", _agile_factory,
    description="G1 AGILE LEAPP checkpoint; native gain execution requires AgileRobotSession, not a generic session",
    implementation="agile_leapp_onnxruntime")
