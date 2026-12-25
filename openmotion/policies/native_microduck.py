"""CPU MicroDuck ONNX deployment with the official BAM M6 XL330 actuator.

Calls the locally bundled microduck_rl/scripts/infer_policy.py implementation.
Missing BAM or policy assets are fatal: there is no XML-PD fallback.

model_path is the original native scene XML. reset() explicitly replaces its
position-servo coefficients with the exact official BAM model coefficients.
This permits a scene builder to add terrain before reset without serializing
and rounding the robot's inertial/geometry parameters. Save MJB after reset.
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import inspect
import io
from pathlib import Path
import time
from types import SimpleNamespace

import mujoco
import numpy as np
import onnxruntime as ort


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class NativeMicroduckController:
    """Use load_model/nominal_qpos/reset/step_physics like NativeLegacyController.

    Each step runs one 5ms physics tick, with unfiltered 61D->14D policy at
    50Hz. Commands are [vx, vy, yaw_rate] and optionally all 13 native slots.
    reset() binds the BAM motor model. Physics state is private to the control
    loop, then copied to the caller's MjData for metrics/rendering, so external
    mj_forward calls cannot change native sensor/friction sampling phases.
    Caller changes to integration state, mocap poses and applied forces are
    copied into the next physics tick; root poses are never synthesized.
    """
    POLICIES = {
        "velstand": "checkpoints/microduck-policies/velstand.onnx",
        "alpha_walking": "checkpoints/microduck-policies/alpha_walking.onnx",
        "velocity_v1": "checkpoints/microduck_rl/velocity_v1.onnx",
    }
    # Settable physical parameters modified by the official MjSpec conversion.
    ACTUATOR_FIELDS = ("gainprm", "biasprm", "dynprm", "gaintype", "biastype", "dyntype",
                       "ctrllimited", "forcelimited", "ctrlrange", "forcerange", "gear",
                       "actlimited", "actrange")
    DOF_FIELDS = ("armature", "damping", "frictionloss", "solref", "solimp")

    def __init__(self, robot_key="microduck", *, root=None, command=(.16, 0., 0.), policy_key="velstand",
                 action_scale=1.0):
        if robot_key != "microduck" or policy_key not in self.POLICIES:
            raise ValueError("BAM adapter supports only the three named native MicroDuck checkpoints")
        self.action_scale = float(action_scale)
        self.root = Path(root) if root else Path(__file__).resolve().parents[2]
        self.robot_key, self.policy_key = robot_key, policy_key
        self.physics_dt, self.control_dt, self.decimation = .005, .02, 4
        self.root_body_name, self.n, self.xbot = "trunk_base", 14, False
        repo = self.root / "external/microduck_rl"
        self.source_path = repo / "scripts/infer_policy.py"
        self.model_path = repo / "src/mjlab_microduck/robot/microduck/scene.xml"
        self.policy_path = self.root / self.POLICIES[policy_key]
        spec = importlib.util.spec_from_file_location("_openmotion_native_duck_infer", self.source_path)
        self.upstream = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.upstream)
        # Replace this imported module's ORT handle only, not global ort state.
        def cpu_session(path):
            options = ort.SessionOptions()
            options.intra_op_num_threads = options.inter_op_num_threads = 1
            return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        self.upstream.ort = SimpleNamespace(InferenceSession=cpu_session)
        self.default = self.upstream.DEFAULT_POSE.copy()
        with contextlib.redirect_stdout(io.StringIO()):
            self._reference, _, _, self.actuator_names = self.upstream.load_mujoco_with_bam(
                str(self.model_path), self.upstream.load_bam_model(200., 7.4, None),
                self.physics_dt, .1, 6.)
        if self._reference.nu != self.n:
            raise ValueError("Expected the official 14-servo MicroDuck")
        self.joint_ids = np.asarray(self._reference.actuator_trnid[:, 0], dtype=int)
        self.qpos_indices = self._reference.jnt_qposadr[self.joint_ids].copy()
        self.qvel_indices = self._reference.jnt_dofadr[self.joint_ids].copy()
        self.free_qadr = int(self._reference.jnt_qposadr[self._reference.joint("trunk_base_freejoint").id])
        self.set_command(command)
        from bam.mujoco import MujocoController
        from bam.model import _resolve_json_path
        bam_source = Path(inspect.getfile(MujocoController))
        bam_parameters = Path(_resolve_json_path(None, "xl330", "m6"))
        files = [self.source_path, self.policy_path, bam_source, bam_parameters,
                 self.model_path, self.model_path.parent / "robot_groundcontact.xml"]
        self.provenance = {
            "source": str(self.source_path), "source_sha256": {str(p): sha256(p) for p in files},
            "checkpoint": str(self.policy_path), "checkpoint_sha256": sha256(self.policy_path),
            "device": "CPUExecutionProvider", "root_body_name": self.root_body_name,
            "native_physics_dt_s": self.physics_dt, "native_policy_dt_s": self.control_dt,
            "observation_size": 61, "action_size": 14, "action_scale": self.action_scale,
            "model_adaptation": "official BAM M6 XL330 motor/friction coefficients copied exactly onto native XML; no body or joint reordering",
            "motor_model": "BAM M6 XL330", "vin_V": 7.4, "kp_fw": 200.,
            "vin_drop_gain": .1, "vin_min_V": 6., "max_current": None,
            "bam_parameters": str(bam_parameters), "xml_pd_fallback": False,
            "physics_data_isolation": "native sensor/friction stage retained in private MjData; caller gets exact post-step copy",
            "command_contract": "[body-frame vx,vy,wz, neck_pitch,head_pitch,head_yaw,head_roll, body_x,body_y,body_z,body_roll,body_pitch,body_yaw]",
        }

    @property
    def nominal_qpos(self):
        q = self._reference.qpos0.copy()
        q[self.free_qadr:self.free_qadr+7] = [0, 0, .125, 1, 0, 0, 0]
        q[self.qpos_indices] = self.default
        return q

    def _apply_motor_coefficients(self, model):
        for field in self.ACTUATOR_FIELDS:
            getattr(model, "actuator_"+field)[:] = getattr(self._reference, "actuator_"+field)
        for field in self.DOF_FIELDS:
            getattr(model, "dof_"+field)[:] = getattr(self._reference, "dof_"+field)

    def load_model(self):
        model = mujoco.MjModel.from_xml_path(str(self.model_path))
        self._apply_motor_coefficients(model)
        model.opt.timestep = self.physics_dt
        mujoco.mj_setConst(model, mujoco.MjData(model))
        return model

    def set_command(self, command):
        a = np.asarray(command, dtype=np.float32)
        if a.shape not in [(3,), (13,)] or not np.isfinite(a).all():
            raise ValueError("Expected 3 velocity commands or all 13 native command slots")
        self.command13 = np.zeros(13, dtype=np.float32)
        self.command13[:len(a)] = a
        self.command = self.command13[:3].copy()
        if hasattr(self, "policy"):
            self.policy.command = self.command13.copy()
            self.policy.vel_cmd = self.command.copy()

    def reset(self, model, data, *, initialize=True):
        from bam.mujoco import MujocoController
        r = self._reference
        if (model.nq, model.nv, model.nu) != (r.nq, r.nv, r.nu):
            raise ValueError("Native MicroDuck dimensions mismatch")
        for field in ["jnt_type", "jnt_qposadr", "jnt_dofadr", "actuator_trnid"]:
            if not np.array_equal(getattr(model, field), getattr(r, field)):
                raise ValueError(f"Native MicroDuck layout differs: {field}")
        if [model.joint(i).name for i in range(model.njnt)] != [r.joint(i).name for i in range(r.njnt)]:
            raise ValueError("Native MicroDuck joint order differs")
        if abs(model.opt.timestep-self.physics_dt) > 1e-12:
            raise ValueError("BAM native physics timestep must remain .005s")
        self.model, self.data = model, data
        self._apply_motor_coefficients(model)
        self._physics_data = mujoco.MjData(model)
        p = self._physics_data
        if not initialize:
            mujoco.mj_copyData(p, model, data)
        state = {name: getattr(p, name).copy() for name in ["qpos", "qvel", "act", "mocap_pos", "mocap_quat", "qfrc_applied", "xfrc_applied"]}
        old_time = p.time
        self.bam = MujocoController(self.upstream.load_bam_model(200., 7.4, None),
                                   self.actuator_names, model, p, vin_drop_gain=.1, vin_min=6.)
        for name, value in state.items():
            getattr(p, name)[:] = value
        p.time = old_time
        with contextlib.redirect_stdout(io.StringIO()):
            self.policy = self.upstream.PolicyInference(model, p,
                walking_onnx_path=str(self.policy_path), action_scale=self.action_scale, bam_ctrl=self.bam,
                use_projected_gravity=True, new_cmd_obs=True)
        if initialize:
            p.qpos[:] = self.nominal_qpos
            p.qvel[:] = 0.
        self.bam.reset(p.qpos)
        self.policy.set_position_targets(self.default)
        self.set_command(self.command13)
        mujoco.mj_forward(model, p)
        mujoco.mj_copyData(data, model, p)
        self.root_body_id = model.body(self.root_body_name).id
        self.time_origin, self.counter = float(p.time), 0
        self.control_ms = []
        self.action = np.zeros(14, dtype=np.float32)
        self.last_observation = np.zeros(61, dtype=np.float32)
        self.provenance["reset_adaptation"] = "official infer_policy root z=.125m and STAND2 home" if initialize else "caller-provided state; BAM voltage history reset"

    @property
    def elapsed_s(self):
        return float(self._physics_data.time)-self.time_origin

    def base_pose(self):
        q = self.data.qpos
        return q[self.free_qadr:self.free_qadr+3].copy(), q[self.free_qadr+3:self.free_qadr+7].copy()

    def step_physics(self):
        d, p = self.data, self._physics_data
        # Inputs the task is permitted to change, excluding sensor/solver data.
        for name in ["qpos", "qvel", "act", "mocap_pos", "mocap_quat", "qfrc_applied", "xfrc_applied"]:
            getattr(p, name)[:] = getattr(d, name)
        p.time = d.time
        if self.counter % self.decimation == 0:
            self.last_consumed_command = np.asarray(self.command, dtype=float).reshape(-1)[:3].copy()
            self.last_observation = self.policy.get_observations().copy()
            stamp = time.perf_counter()
            self.action = self.policy.infer()
            self.control_ms.append((time.perf_counter()-stamp)*1000)
            if self.action.shape != (14,) or not np.isfinite(self.action).all():
                raise ValueError("MicroDuck policy returned invalid action")
            self.policy.apply_action(self.action)
        self.bam.update()
        mujoco.mj_step(self.model, p)
        if not np.isfinite(p.qpos).all():
            raise FloatingPointError("Nonfinite MicroDuck BAM state")
        mujoco.mj_copyData(d, self.model, p)
        self.counter += 1
