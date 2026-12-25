"""Cassie 49-observation PPO controller on modern MuJoCo.

The original XHN-1/OSU checkpoint uses the *deprecated* 49-dimensional state
estimator observation, not the repository's newer 50-dimensional CassieEnv.
Only StateOutput, PdInput and CassieCoreSim are called from its original binary;
its legacy MuJoCo simulator, renderer, and network functions are never called.
All physics is stepped by the caller's modern mujoco package. No applied
external force or root-position writes occur after reset.

Upstream: XHN-1/Cassie_mujoco_RL @ 5aa1e0e83f87628dd8af4f6d451edeba11dba3ef
Simulator bridge reference: osudrl/cassie-mujoco-sim
@ 188d3d7f04f0c4ed12db66bdec67884e1c0eb743 (ISC sensor/motor bridge).
"""
from __future__ import annotations

import hashlib
import importlib.util
import math
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


SOURCE_COMMIT = "5aa1e0e83f87628dd8af4f6d451edeba11dba3ef"
BRIDGE_COMMIT = "188d3d7f04f0c4ed12db66bdec67884e1c0eb743"
DEFAULT_CHECKPOINT = "nodelta_neutral_StateEst_symmetry_speed0-3_freq1-2"
DRIVE_NAMES = ("hipRollDrive", "hipYawDrive", "hipPitchDrive", "kneeDrive", "footDrive")
JOINT_NAMES = ("shinJoint", "tarsusJoint", "footJoint")
DRIVE_SENSOR_IDS = np.array([0, 1, 2, 3, 4, 8, 9, 10, 11, 12])
JOINT_SENSOR_IDS = np.array([5, 6, 7, 13, 14, 15])
DRIVE_B = np.array([2727, 534, -2658, -795, 72, 110, 19, -6, -3], dtype=np.int64)
JOINT_B = np.array([12.348, 12.348, -12.348, -12.348])
JOINT_A = np.array([1.0, -1.7658, .79045])
INITIAL_QPOS = np.array([
    0, 0, 1.01, 1, 0, 0, 0,
    .0045, 0, .4973, .9785, -.0164, .01787, -.2049,
    -1.1997, 0, 1.4267, 0, -1.5244, 1.5244, -1.5968,
    -.0045, 0, .4973, .9786, .00386, -.01524, -.2051,
    -1.1997, 0, 1.4267, 0, -1.5244, 1.5244, -1.5968])


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _quaternion_product(a, b):
    w, x, y, z = a
    v, i, j, k = b
    return np.array([w*v-x*i-y*j-z*k, w*i+x*v+y*k-z*j,
                     w*j-x*k+y*v+z*i, w*k+x*j-y*i+z*v])


class NativeCassieController:
    """Native body-specific Cassie PPO, sensor estimator, and motor dynamics.

    Call reset(model, data), then step_physics() once per 0.5 ms native tick.
    The constructor selects a deterministic checkpoint and a published clock
    frequency multiplier. Policy inference runs every 60 ticks (30 ms).
    set_command accepts [forward_speed, 0, yaw_rate]; the trained 49-input
    policy has no lateral-speed channel. Heading commands rotate observations.
    """
    robot_key = "agility_cassie"
    physics_dt = .0005
    decimation = 60
    control_dt = .03
    root_body_name = "cassie-pelvis"
    obs_size = 49
    n = 10

    def __init__(self, *, root=None, command=(.6, 0, 0),
                 checkpoint=DEFAULT_CHECKPOINT, phase_add=1., phaselen=27.,
                 initialization="nominal"):
        import torch
        self.torch = torch
        self.root = Path(root) if root else Path(__file__).resolve().parents[2]
        self.source = self.root / "external/cassie_native_source"
        self.checkpoint = checkpoint
        if checkpoint not in (DEFAULT_CHECKPOINT, "5k_retrain"):
            raise ValueError("Unknown audited Cassie checkpoint")
        self.policy_path = self.source / "converted" / checkpoint / "actor.npz"
        self.original_policy_path = self.source / "trained_models" / checkpoint / "actor.pt"
        self.phase_add, self.phaselen = float(phase_add), float(phaselen)
        if not (0 < self.phase_add <= 3 and self.phaselen > 0):
            raise ValueError("Invalid gait clock")
        self.initialization = initialization
        if initialization not in ("nominal", "trajectory"):
            raise ValueError("Initialization must be nominal or trajectory")
        self.offset = np.array([.0045, 0, .4973, -1.1997, -1.5968]*2)
        self.kp = np.array([100., 100., 88., 96., 50.]*2)
        self.kd = np.array([10., 10., 8., 9.6, 5.]*2)
        self._prepare_model()
        self._load_actor()
        self._load_native_abi()
        self.set_command(command)
        files = [self.original_model_path, self.model_path, self.policy_path,
                 self.original_policy_path, self.abi_path, self.library_path,
                 self.source / "cassiemujoco.c",
                 self.source / "cassie/deprecated/speed_no_delta_neutral_foot_env.py"]
        self.provenance = {
            "source_repository": "https://github.com/XHN-1/Cassie_mujoco_RL",
            "source_commit": SOURCE_COMMIT,
            "bridge_repository": "https://github.com/osudrl/cassie-mujoco-sim",
            "bridge_commit": BRIDGE_COMMIT,
            "source_sha256": {str(p): sha256(p) for p in files},
            "checkpoint": str(self.original_policy_path),
            "checkpoint_sha256": sha256(self.original_policy_path),
            "converted_checkpoint": str(self.policy_path),
            "observation_size": 49, "action_size": 10,
            "observation_contract": "46 native StateOutput values; sin/cos clock; forward speed",
            "model_adaptation": "original native Cassie XML; meshdir resolved absolutely",
            "state_estimator": "original binary StateOutput; no truth-state replacement",
            "motor_model": "original PdInput and CassieCoreSim, quantized/filtered encoders, speed-limited gear torque and six-tick delay",
            "native_physics_dt_s": self.physics_dt,
            "native_policy_dt_s": self.control_dt,
            "root_body_name": self.root_body_name,
            "phase_add": self.phase_add, "phaselen": self.phaselen,
            "initialization": initialization,
            "unsupported_command": "nonzero lateral speed",
            "seed_usage": "deterministic reset; no randomization or added sensor noise",
            "legacy_mujoco_used": False,
        }

    def _prepare_model(self):
        self.original_model_path = self.source / "cassie/cassiemujoco/cassie.xml"
        tree = ET.parse(self.original_model_path)
        tree.getroot().find("compiler").set("meshdir", str(self.original_model_path.parent / "cassie-stl-meshes"))
        cache = self.root / ".cache/openmotion/native_cassie" / sha256(self.original_model_path)
        cache.mkdir(parents=True, exist_ok=True)
        self.model_path = cache / "cassie.xml"
        payload = ET.tostring(tree.getroot(), encoding="unicode")
        if not self.model_path.exists():
            self.model_path.write_text(payload)
        elif self.model_path.read_text() != payload:
            raise ValueError("Existing Cassie cache differs from expected model")

    def _load_actor(self):
        t = self.torch
        self.policy = t.nn.Sequential(t.nn.Linear(49, 256), t.nn.ReLU(),
                                      t.nn.Linear(256, 256), t.nn.ReLU(),
                                      t.nn.Linear(256, 10)).eval()
        with np.load(self.policy_path, allow_pickle=False) as weights:
            for layer, prefix in ((0, "actor_layers.0"), (2, "actor_layers.1"), (4, "means")):
                with t.no_grad():
                    self.policy[layer].weight.copy_(t.from_numpy(weights[prefix+".weight"]))
                    self.policy[layer].bias.copy_(t.from_numpy(weights[prefix+".bias"]))
            self.obs_mean = t.from_numpy(weights["obs_mean"].copy())
            self.obs_std = t.from_numpy(weights["obs_std"].copy())
        if self.obs_mean.shape != (49,) or (self.obs_std <= 0).any():
            raise ValueError("Invalid normalization statistics")

    def _load_native_abi(self):
        self.abi_path = self.source / "cassie/cassiemujoco/cassiemujoco_ctypes.py"
        self.library_path = self.abi_path.parent / "libcassiemujoco.so"
        spec = importlib.util.spec_from_file_location("openmotion_cassie_native_abi", self.abi_path)
        self.abi = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.abi)
        self.core = self.abi.cassie_core_sim_alloc()
        self.estimator = self.abi.state_output_alloc()
        self.pd = self.abi.pd_input_alloc()

    def close(self):
        if getattr(self, "core", None):
            self.abi.cassie_core_sim_free(self.core)
            self.abi.state_output_free(self.estimator)
            self.abi.pd_input_free(self.pd)
            self.core = self.estimator = self.pd = None

    def set_command(self, command):
        command = np.asarray(command, dtype=float)
        if command.shape != (3,) or not np.isfinite(command).all():
            raise ValueError("Expected finite [vx, 0, yaw_rate]")
        if abs(command[1]) > 1e-10:
            raise ValueError("Cassie 49-observation policy has no lateral-speed command")
        self.command = command.copy()

    def load_model(self):
        return mujoco.MjModel.from_xml_path(str(self.model_path))

    @property
    def nominal_qpos(self):
        if self.initialization == "trajectory":
            return np.fromfile(self.source / "cassie/trajectory/stepdata.bin", dtype=np.float64).reshape(-1,98)[0,1:36].copy()
        return INITIAL_QPOS.copy()

    def reset(self, model, data, *, initialize=True):
        reference = self.load_model()
        if (model.nq, model.nv, model.nu) != (35,32,10):
            raise ValueError("Cassie requires original 35/32/10 native model dimensions")
        for key in ("jnt_type", "jnt_qposadr", "jnt_dofadr", "actuator_trnid", "actuator_gear", "sensor_type", "sensor_objid", "sensor_adr"):
            if not np.array_equal(getattr(model,key),getattr(reference,key)):
                raise ValueError("Cassie native model contract differs: "+key)
        if abs(model.opt.timestep-self.physics_dt)>1e-12:
            raise ValueError("Cassie requires 0.5 ms physics timestep")
        self.model, self.data = model, data
        self.root_body_id = model.body(self.root_body_name).id
        if initialize:
            mujoco.mj_resetData(model,data)
            data.qpos[:] = self.nominal_qpos
            if self.initialization == "trajectory":
                data.qvel[:] = np.fromfile(self.source / "cassie/trajectory/stepdata.bin", dtype=np.float64).reshape(-1,98)[0,36:68]
            mujoco.mj_forward(model,data)
        self.abi.cassie_core_sim_setup(self.core)
        self.abi.state_output_setup(self.estimator)
        self.abi.pd_input_setup(self.pd)
        self.cassie_out = self.abi.cassie_out_t()
        self.cassie_in = self.abi.cassie_in_t()
        self.user_in = self.abi.cassie_user_in_t()
        self.pd_in = self.abi.pd_in_t()
        self.state = self.abi.state_out_t()
        self._initialize_cassie_outputs()
        self.drive_filter = np.zeros((10,9),dtype=np.int64)
        self.joint_filter_x = np.zeros((6,4))
        self.joint_filter_y = np.zeros((6,3))
        self.torque_delay = np.zeros((10,6))
        self.drive_scale = 2*np.pi/(2.**model.sensor_user[DRIVE_SENSOR_IDS,0])/model.actuator_gear[:,0]
        self.joint_scale = 2*np.pi/(2.**model.sensor_user[JOINT_SENSOR_IDS,0])
        self.encoder_drive_scale = (2.**model.sensor_user[DRIVE_SENSOR_IDS,0])/(2*np.pi)
        self.encoder_joint_scale = (2.**model.sensor_user[JOINT_SENSOR_IDS,0])/(2*np.pi)
        self.action = np.zeros(10)
        self.target = self.offset.copy()
        self.phase = 0.
        self.heading = 0.
        self.counter = 0
        self.control_ms = []
        self.last_observation = np.zeros(49,dtype=np.float32)
        self._cached_sensors = data.sensordata.copy()
        # Original reset_for_test obtains StateOutput via a zero-PD native tick.
        self._native_tick()
        self.time_origin = float(data.time)

    @property
    def elapsed_s(self):
        return float(self.data.time)-self.time_origin

    def base_pose(self):
        return self.data.qpos[:3].copy(), self.data.qpos[3:7].copy()

    def _initialize_cassie_outputs(self):
        o = self.cassie_out
        o.isCalibrated = True
        p = o.pelvis
        p.medullaCounter, p.medullaCpuLoad, p.vtmTemperature = 1,159,40
        p.targetPc.etherCatStatus[1] = 8
        p.targetPc.etherCatStatus[4] = 1
        p.targetPc.taskExecutionTime, p.targetPc.cpuTemperature = .0002,60
        p.battery.dataGood, p.battery.stateOfCharge = True,1
        p.battery.temperature[:] = [30]*4
        p.battery.voltage[:] = [4.2]*12
        p.radio.radioReceiverSignalGood = p.radio.receiverMedullaSignalGood = True
        p.radio.channel[8] = 1
        p.vectorNav.dataGood = True
        p.vectorNav.pressure, p.vectorNav.temperature = 101.325,25
        self.drives, self.joints, self.drive_inputs = [], [], []
        for name in ("leftLeg", "rightLeg"):
            leg = getattr(o,name)
            leg.medullaCounter, leg.medullaCpuLoad = 1,94
            for n, limit, ratio in zip(DRIVE_NAMES,[140.63,140.63,216.16,216.16,45.14],[25,25,16,16,50]):
                drive = getattr(leg,n)
                drive.statusWord, drive.dcLinkVoltage, drive.driveTemperature = 0x0637,48,30
                drive.torqueLimit, drive.gearRatio = limit,ratio
                self.drives.append(drive)
                self.drive_inputs.append(getattr(getattr(self.cassie_in,name),n))
            self.joints.extend(getattr(leg,n) for n in JOINT_NAMES)

    def _sensor_data(self):
        s = self._cached_sensors
        enc = (s[DRIVE_SENSOR_IDS]*self.encoder_drive_scale).astype(np.int64)
        uninitialized = np.all(self.drive_filter == 0,axis=1)
        self.drive_filter[uninitialized] = enc[uninitialized,None]
        self.drive_filter[:,1:] = self.drive_filter[:,:-1]
        self.drive_filter[:,0] = enc
        positions = enc*self.drive_scale
        velocities = self.drive_filter @ DRIVE_B * self.drive_scale/np.pi
        for i,d in enumerate(self.drives):
            d.position,d.velocity = positions[i],velocities[i]
        enc = (s[JOINT_SENSOR_IDS]*self.encoder_joint_scale).astype(np.int64)
        positions = enc*self.joint_scale
        uninitialized = np.all(self.joint_filter_x == 0,axis=1)
        self.joint_filter_x[uninitialized] = positions[uninitialized,None]
        self.joint_filter_x[:,1:] = self.joint_filter_x[:,:-1]
        self.joint_filter_x[:,0] = positions
        self.joint_filter_y[:,1:] = self.joint_filter_y[:,:-1]
        self.joint_filter_y[:,0] = self.joint_filter_x @ JOINT_B - self.joint_filter_y[:,1:] @ JOINT_A[1:]
        for i,j in enumerate(self.joints):
            j.position,j.velocity = positions[i],self.joint_filter_y[i,0]
        vn = self.cassie_out.pelvis.vectorNav
        vn.orientation[:] = s[16:20]
        vn.angularVelocity[:] = s[20:23]
        vn.linearAcceleration[:] = s[23:26]
        vn.magneticField[:] = s[26:29]

    def _native_tick(self):
        a = self.abi
        a.pd_input_step(self.pd,self.pd_in,self.cassie_out,self.user_in)
        a.cassie_core_sim_step(self.core,self.user_in,self.cassie_out,self.cassie_in)
        ratio = self.model.actuator_gear[:,0]
        tmax = self.model.actuator_ctrlrange[:,1]
        wmax = self.model.actuator_user[:,0]*2*np.pi/60
        tlim = np.clip(2*tmax*(1-np.abs(self.data.actuator_velocity)/wmax),0,tmax)
        requested = np.array([drive.torque for drive in self.drive_inputs])
        tau = np.clip(requested/ratio,-tlim,tlim)
        self.data.ctrl[:] = self.torque_delay[:,-1]
        self.torque_delay[:,1:] = self.torque_delay[:,:-1]
        self.torque_delay[:,0] = tau
        for i,drive in enumerate(self.drives):
            drive.torque = float(self.data.ctrl[i]*ratio[i])
        self._sensor_data()
        # The upstream simulator samples sensors BEFORE mj_step1/mj_step2.
        mujoco.mj_step1(self.model,self.data)
        mujoco.mj_step2(self.model,self.data)
        self._cached_sensors = self.data.sensordata.copy()
        a.state_output_step(self.estimator,self.cassie_out,self.state)

    def observation(self):
        s = self.state
        orientation = np.array(s.pelvis.orientation[:])
        velocity = np.array(s.pelvis.translationalVelocity[:])
        acceleration = np.array(s.pelvis.translationalAcceleration[:])
        if self.heading:
            half = self.heading/2
            inverse = np.array([math.cos(half),0,0,-math.sin(half)])
            orientation = _quaternion_product(inverse,orientation)
            c, sn = math.cos(self.heading),math.sin(self.heading)
            rotation = np.array([[c,sn,0],[-sn,c,0],[0,0,1]])
            velocity,acceleration = rotation @ velocity,rotation @ acceleration
        if orientation[0] < 0:
            orientation *= -1
        angle = 2*np.pi*self.phase/self.phaselen
        return np.concatenate([
            [s.pelvis.position[2]-s.terrain.height],orientation,s.motor.position[:],
            velocity,s.pelvis.rotationalVelocity[:],s.motor.velocity[:],
            acceleration,s.joint.position[:],s.joint.velocity[:],
            [math.sin(angle),math.cos(angle),self.command[0]]]).astype(np.float32)

    def _infer(self):
        self.last_observation = self.observation()
        self.last_consumed_command = np.asarray(self.command, dtype=float).reshape(-1)[:3].copy()
        stamp = time.perf_counter()
        with self.torch.inference_mode():
            obs = (self.torch.from_numpy(self.last_observation)-self.obs_mean)/self.obs_std
            self.action = self.policy(obs).numpy().astype(np.float64)
        self.control_ms.append((time.perf_counter()-stamp)*1000)
        if not np.isfinite(self.action).all():
            raise FloatingPointError("Non-finite Cassie policy action")
        self.target = self.action+self.offset
        for side,start in (("leftLeg",0),("rightLeg",5)):
            pd = getattr(self.pd_in,side).motorPd
            pd.pGain[:] = self.kp[start:start+5]
            pd.dGain[:] = self.kd[start:start+5]
            pd.pTarget[:] = self.target[start:start+5]
            pd.dTarget[:] = [0]*5
            pd.torque[:] = [0]*5

    def step_physics(self):
        if self.counter % self.decimation == 0:
            self._infer()
        self._native_tick()
        self.counter += 1
        self.heading += self.command[2]*self.physics_dt
        if self.counter % self.decimation == 0:
            self.phase += self.phase_add
            if self.phase > self.phaselen:
                self.phase = 0.
        if not np.isfinite(self.data.qpos).all():
            raise FloatingPointError("Non-finite Cassie MuJoCo state")
