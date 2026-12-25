"""Body-specific CPU controllers reproducing bundled upstream deployment loops.

Supported: Unitree RL Gym H1 / H1-2 and Humanoid Gym XBot-L.  This module is
independent of RobotSession: callers own the model/data and scene. Call reset(),
then step_physics() for every native physics tick. Never also call mj_step().
The upstream H1 controllers infer after physics; XBot infers before physics.

Upstream references: unitree_rl_gym/deploy/deploy_mujoco/deploy_mujoco.py
(BSD-3-Clause); humanoid-gym/humanoid/scripts/sim2sim.py (BSD-3-Clause,
Copyright 2024 Beijing RobotEra TECHNOLOGY CO., LTD.).
"""
from __future__ import annotations

from collections import deque
import hashlib
import math
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import yaml


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def projected_gravity(quat):
    w, x, y, z = quat
    return np.array([2*(-z*x+w*y), -2*(z*y+w*x), 1-2*(w*w+z*z)])


def euler_wxyz(quat):
    w, x, y, z = quat
    return np.array([np.arctan2(2*(w*x+y*z), 1-2*(x*x+y*y)),
                     np.arcsin(np.clip(2*(w*y-z*x), -1, 1)),
                     np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))])


class NativeLegacyController:
    """A native-model controller, not a cross-body transferable adapter.

    Example::

        c = NativeLegacyController("unitree_h1", root=repo, command=(.5, 0, 0))
        model = c.load_model()       # may add terrain via MjSpec before binding
        data = mujoco.MjData(model)
        c.reset(model, data)         # reset to upstream initialization
        while c.elapsed_s < 12:
            c.step_physics()        # PD, policy schedule, and one mj_step

    Terrain runners can compile their own model from c.model_path and preserve
    the robot's joints, motors and native physics timestep. reset validates
    those contracts. For an already initialized model, use initialize=False.
    """

    KEYS = ("unitree_h1", "unitree_h1_2", "openloong_xbot_l")

    def __init__(self, robot_key, *, root=None, command=None, config_overrides=None):
        import torch
        self.torch = torch
        self.config_overrides = dict(config_overrides or {})
        self.root = Path(root) if root else Path(__file__).resolve().parents[2]
        self.robot_key = robot_key
        if robot_key not in self.KEYS:
            raise ValueError(f"Native legacy controller unavailable for {robot_key}")
        self.xbot = robot_key == "openloong_xbot_l"
        if not self.xbot:
            robot = robot_key.removeprefix("unitree_")
            repo = self.root / "external/unitree_rl_gym"
            config_path = repo / f"deploy/deploy_mujoco/configs/{robot}.yaml"
            self.config = yaml.safe_load(config_path.read_text())
            if self.config_overrides:
                scale = float(self.config_overrides.get('kps_scale', 1.0))
                dscale = float(self.config_overrides.get('kds_scale', 1.0))
                if scale != 1.0:
                    self.config['kps'] = [float(v) * scale for v in self.config['kps']]
                if dscale != 1.0:
                    self.config['kds'] = [float(v) * dscale for v in self.config['kds']]
            self.model_path = Path(self.config["xml_path"].replace("{LEGGED_GYM_ROOT_DIR}", str(repo)))
            self.policy_path = Path(self.config["policy_path"].replace("{LEGGED_GYM_ROOT_DIR}", str(repo)))
            source = repo / "deploy/deploy_mujoco/deploy_mujoco.py"
            self.physics_dt = float(self.config["simulation_dt"])
            self.decimation = int(self.config["control_decimation"])
            self.n = int(self.config["num_actions"])
            self.obs_size = int(self.config["num_obs"])
            self.default = np.asarray(self.config["default_angles"], dtype=np.float32)
            self.kp = np.asarray(self.config["kps"], dtype=np.float32)
            self.kd = np.asarray(self.config["kds"], dtype=np.float32)
            self.root_body_name = "pelvis"
            files = [source, config_path, self.policy_path, *self.model_path.parent.glob("*.xml")]
            adaptation = "none; native Unitree RL Gym reduced leg model"
            default_command = self.config["cmd_init"]
        else:
            repo = self.root / "external/humanoid-gym"
            source = repo / "humanoid/scripts/sim2sim.py"
            config_path = repo / "humanoid/envs/custom/humanoid_config.py"
            original = repo / "resources/robots/XBot/mjcf/XBot-L.xml"
            self.policy_path = repo / "logs/XBot_ppo/exported/policies/policy_example.pt"
            # MuJoCo 3 removed this global sensornoise flag. Sensor definitions
            # and all physical parameters are preserved; resolve local meshes.
            tree = ET.parse(original)
            flag = tree.getroot().find("option/flag")
            flag.attrib.pop("sensornoise", None)
            compiler = tree.getroot().find("compiler")
            compiler.set("meshdir", str((original.parent / compiler.attrib["meshdir"]).resolve()))
            cache = self.root / ".cache/openmotion/native_legacy" / sha256(original)
            cache.mkdir(parents=True, exist_ok=True)
            self.model_path = cache / "XBot-L.xml"
            payload = ET.tostring(tree.getroot(), encoding="unicode")
            if not self.model_path.exists() or self.model_path.read_text() != payload:
                self.model_path.write_text(payload)
            self.physics_dt, self.decimation = .001, 10
            self.n, self.obs_size = 12, 705
            self.default = np.zeros(12, dtype=np.float64)
            self.kp = np.array([200,200,350,350,15,15]*2, dtype=np.float64)
            self.kd = np.full(12, 10., dtype=np.float64)
            self.root_body_name = "base_link"
            files = [source, config_path, original, self.model_path, self.policy_path]
            adaptation = "removed obsolete option/flag sensornoise and made meshdir absolute; native root remains 3 slides plus a ball joint"
            default_command = [.4, 0, 0]
        self.control_dt = self.physics_dt*self.decimation
        self.policy = torch.jit.load(str(self.policy_path), map_location="cpu").eval()
        self.set_command(default_command if command is None else command)
        self.provenance = {
            "source": str(source), "source_sha256": {str(p): sha256(p) for p in files},
            "checkpoint": str(self.policy_path), "checkpoint_sha256": sha256(self.policy_path),
            "device": "cpu", "model_adaptation": adaptation,
            "body_note": "native reduced 12-leg-DOF XBot-L model" if self.xbot else "native leg-actuated model with rigid upper body",
            "observation_size": self.obs_size, "action_size": self.n,
            "native_physics_dt_s": self.physics_dt, "native_policy_dt_s": self.control_dt,
            "root_body_name": self.root_body_name,
            "config_overrides": self.config_overrides,
            "seed_usage": "deterministic upstream initialization; no randomization",
        }

    def set_command(self, command):
        command = np.asarray(command, dtype=np.float32)
        if command.shape != (3,) or not np.isfinite(command).all():
            raise ValueError("Expected finite [vx, vy, yaw_rate]")
        self.command = command.copy()

    def load_model(self):
        model = mujoco.MjModel.from_xml_path(str(self.model_path))
        model.opt.timestep = self.physics_dt
        return model

    @property
    def nominal_qpos(self):
        """Native initial generalized positions; XBot translation is relative."""
        return self.load_model().qpos0.copy()

    def reset(self, model, data, *, initialize=True):
        reference = self.load_model()
        if (model.nq, model.nv, model.nu) != (reference.nq, reference.nv, reference.nu):
            raise ValueError("Native controller model dimensions mismatch")
        for name in ["jnt_type", "jnt_qposadr", "jnt_dofadr", "actuator_trnid", "actuator_gear", "actuator_gainprm", "actuator_biasprm", "actuator_dyntype"]:
            if not np.array_equal(getattr(model, name), getattr(reference, name)):
                raise ValueError(f"Native controller contract differs: {name}")
        if [model.joint(i).name for i in range(model.njnt)] != [reference.joint(i).name for i in range(reference.njnt)]:
            raise ValueError("Native controller joint order differs")
        if abs(model.opt.timestep-self.physics_dt) > 1e-12:
            raise ValueError("Native physics timestep must be retained")
        self.model, self.data = model, data
        self.root_body_id = model.body(self.root_body_name).id
        if initialize:
            mujoco.mj_resetData(model, data)
            if self.xbot:
                # Upstream sim2sim performs one zero-control physics step
                # before initializing its observation history and counter.
                mujoco.mj_step(model, data)
        self.time_origin = float(data.time)
        self.counter = 0
        self.action = np.zeros(self.n, dtype=np.float64 if self.xbot else np.float32)
        self.target = self.default.copy()
        self.last_observation = np.zeros(self.obs_size, dtype=np.float32)
        self.history = deque([np.zeros(47, dtype=np.float64) for _ in range(15)], maxlen=15)
        self.control_ms = []
        self._cache_native_sensors()
        if initialize:
            self.provenance["reset_adaptation"] = "upstream reset plus one initial zero-control step" if self.xbot else "upstream MjData default qpos0 and zero qvel"
        else:
            self.provenance["reset_adaptation"] = "caller-provided initial state; no reset or native warmup step applied"

    @property
    def elapsed_s(self):
        return float(self.data.time)-self.time_origin

    def base_pose(self):
        # All native models have root axes aligned with world at initialization.
        # XBot qpos[:3] is displacement from body_pos=.88m, not world position.
        pos = self.data.qpos[:3].copy()
        if self.xbot:
            pos += self.model.body_pos[self.root_body_id]
        return pos, self.data.qpos[3:7].copy()

    def _cache_native_sensors(self):
        # XBot's upstream loop observes the sensor stage left by mj_step.
        # An arena's post-step mj_forward for metrics or mocap rendering must
        # not silently advance that native sensor sampling phase by one tick.
        if self.xbot:
            self._orientation = self.data.sensor("orientation").data.copy()
            self._angular_velocity = self.data.sensor("angular-velocity").data.copy()

    def _infer(self):
        d, n = self.data, self.n
        if self.xbot:
            obs = np.zeros(47, dtype=np.float32)
            phase = 2*math.pi*self.counter*self.physics_dt/.64
            obs[:2] = [math.sin(phase), math.cos(phase)]
            obs[2:5] = self.command*np.array([2., 2., 1.])
            self.last_consumed_command = np.asarray(self.command, dtype=float).reshape(-1)[:3].copy()
            obs[5:17] = d.qpos[-n:]
            obs[17:29] = d.qvel[-n:]*.05
            obs[29:41] = self.action
            obs[41:44] = self._angular_velocity
            obs[44:47] = euler_wxyz(self._orientation)
            self.history.append(np.clip(obs, -18., 18.))
            self.last_observation = np.concatenate(self.history).astype(np.float32)
        else:
            obs = np.zeros(self.obs_size, dtype=np.float32)
            obs[:3] = d.qvel[3:6]*self.config["ang_vel_scale"]
            obs[3:6] = projected_gravity(d.qpos[3:7])
            obs[6:9] = self.command*np.asarray(self.config["cmd_scale"], dtype=np.float32)
            obs[9:9+n] = (d.qpos[7:]-self.default)*self.config["dof_pos_scale"]
            obs[9+n:9+2*n] = d.qvel[6:]*self.config["dof_vel_scale"]
            obs[9+2*n:9+3*n] = self.action
            phase = (self.counter*self.physics_dt) % .8 / .8
            obs[-2:] = [np.sin(2*np.pi*phase), np.cos(2*np.pi*phase)]
            self.last_observation = obs
        stamp = time.perf_counter()
        with self.torch.inference_mode():
            raw = self.policy(self.torch.from_numpy(self.last_observation).unsqueeze(0)).numpy().squeeze()
        self.control_ms.append((time.perf_counter()-stamp)*1000)
        if raw.shape != (n,) or not np.isfinite(raw).all():
            raise ValueError("Native policy returned invalid action")
        self.action = np.clip(raw.astype(np.float64), -18., 18.) if self.xbot else raw
        self.target = self.action*.25+self.default

    def step_physics(self):
        """Advance precisely one native physics step; action held between calls."""
        if self.xbot and self.counter % self.decimation == 0:
            self._infer()
        torque = (self.target-self.data.qpos[-self.n:])*self.kp-self.data.qvel[-self.n:]*self.kd
        self.data.ctrl[:] = np.clip(torque, -200., 200.) if self.xbot else torque
        mujoco.mj_step(self.model, self.data)
        self._cache_native_sensors()
        self.counter += 1
        if not self.xbot and self.counter % self.decimation == 0:
            self._infer()
        if not np.isfinite(self.data.qpos).all():
            raise FloatingPointError("Non-finite MuJoCo state")
