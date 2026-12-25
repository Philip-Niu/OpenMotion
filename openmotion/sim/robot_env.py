"""统一腿式机器人环境：一套接口驱动任意 MJCF/URDF 机器人。

要解决的三个"不统一"：

1. **执行器类型不统一**：小机器人（MicroDuck / ToddlerBot）是位置伺服（PD 在模型里），
   大机器人（Unitree / Booster）是力矩电机。本环境统一成**关节位置目标**接口，
   对力矩型自动套一层 PD（增益按质量与关节角色自动整定，见 `auto_gains`）。
2. **观测不统一**：统一输出质心位置/速度、躯干姿态/角速度、关节位置/速度、足端高度与接触。
3. **初始状态不统一**：用 `LeggedProfile.standing_qpos`（模型关键帧或 qpos0）落地站立，
   并留出沉降时间，避免"出生就摔倒"被误判成算法不行。

用法::

    from openmotion.robots import profile_from_path
    from openmotion.sim import RobotEnv
    prof = profile_from_path("path/to/scene.xml", name="go2")
    env = RobotEnv(prof)
    env.reset()
    for _ in range(500):
        env.set_joint_target(q_des)      # 关节目标（本环境统一接口）
        env.step()
    print(env.metrics())
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

import mujoco

from openmotion.robots.profile import LeggedProfile

__all__ = ["RobotEnv", "WalkMetrics", "auto_gains", "validate_actuator_contract"]


def validate_actuator_contract(model) -> str:
    """Return ``position``, ``velocity`` or ``motor`` for static scalar actuators.

    Legacy position mode accepts radians through a standard unit-gear
    position servo or sampled outer PD on a static unit-gain motor. Direct
    torque mode uses that motor without added PD; velocity mode requires a
    standard unit-gear native velocity servo. Unsupported dynamics and mixed
    actuator kinds are rejected rather than reinterpreting command units.
    """
    if model.nu == 0:
        raise ValueError("Model has no actuators")
    joint_transmissions = {
        int(mujoco.mjtTrn.mjTRN_JOINT),
        int(mujoco.mjtTrn.mjTRN_JOINTINPARENT),
    }
    kinds: list[str] = []
    for a in range(model.nu):
        if int(model.actuator_trntype[a]) not in joint_transmissions:
            raise ValueError(f"Actuator {a} uses a non-joint transmission; no adapter is declared")
        jid = int(model.actuator_trnid[a, 0])
        if int(model.jnt_type[jid]) not in (
                int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
            raise ValueError(f"Actuator {a} does not drive one scalar hinge/slide joint")
        if int(model.actuator_dyntype[a]) != int(mujoco.mjtDyn.mjDYN_NONE) or int(model.actuator_actadr[a]) >= 0:
            raise ValueError(f"Actuator {a} has activation dynamics; this adapter has no activation-state contract")
        if int(model.actuator_gaintype[a]) != int(mujoco.mjtGain.mjGAIN_FIXED):
            raise ValueError(f"Actuator {a} has a non-fixed gain")

        gain = float(model.actuator_gainprm[a, 0])
        if not np.isfinite(gain) or not np.isfinite(model.actuator_gear[a]).all():
            raise ValueError("Actuator gain and gear must be finite")
        bias_type = int(model.actuator_biastype[a])
        if bias_type == int(mujoco.mjtBias.mjBIAS_AFFINE):
            bias = model.actuator_biasprm[a]
            velocity_servo = (gain > 0 and np.isclose(bias[0], 0.0)
                              and bias[1] == 0.0 and bias[2] < 0.0 and np.isclose(bias[2], -gain))
            gear = model.actuator_gear[a]
            if velocity_servo:
                if not (np.isclose(gear[0], 1.0) and np.allclose(gear[1:], 0.0)):
                    raise ValueError("Velocity servo requires unit scalar gear")
                kinds.append("velocity")
                continue
            standard_servo = (gain > 0 and np.isclose(bias[0], 0.0)
                              and np.isclose(bias[1], -gain)
                              and np.isfinite(bias[2]) and bias[2] <= 0.0)
            gear = model.actuator_gear[a]
            unit_gear = np.isclose(gear[0], 1.0) and np.allclose(gear[1:], 0.0)
            if not standard_servo or not unit_gear:
                raise ValueError(
                    f"Actuator {a} is not a standard unit-gear position servo; "
                    "joint-radian command semantics would be ambiguous")
            kinds.append("position")
        elif bias_type == int(mujoco.mjtBias.mjBIAS_NONE):
            if not np.isclose(gain, 1.0):
                raise ValueError(f"Motor actuator {a} has non-unit gain {gain:g}")
            gear = model.actuator_gear[a]
            if abs(float(gear[0])) <= 1e-9 or not np.allclose(gear[1:], 0.0):
                raise ValueError(f"Motor actuator {a} has an unsupported gear vector")
            kinds.append("motor")
        else:
            raise ValueError(f"Actuator {a} has unsupported bias semantics")

    if len(set(kinds)) != 1:
        raise ValueError(f"Mixed actuator kinds are unsupported: {kinds}")
    return kinds[0]


def auto_gains(m, profile: LeggedProfile, scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """按质量与关节角色自动整定 PD 增益（力矩型执行器用）。

    经验规律（人形/四足通用）：
    - 髋/膝这类承重关节要硬（kp 大、kd 也大），踝要软一点（否则会抖），
      手臂/颈这类非承重关节最软；
    - 整体按 `总质量 / 参考质量` 线性缩放（参考 35 kg 人形）；
    - kd = kp / 20（欠阻尼到临界阻尼之间，实测比较稳）。

    返回 (kp, kd)，长度 = m.nu。
    """
    m_ref, kp_ref = 35.0, 120.0
    s = float(np.clip(profile.total_mass / m_ref, 0.05, 3.0)) * scale
    kp = np.zeros(m.nu)
    kd = np.zeros(m.nu)
    leg_joint_set = {j for js in profile.leg_joints for j in js}
    joint_trn = (int(mujoco.mjtTrn.mjTRN_JOINT), int(mujoco.mjtTrn.mjTRN_JOINTINPARENT))
    for a in range(m.nu):
        if int(m.actuator_trntype[a]) not in joint_trn:      # 非关节执行器（tendon/site）
            kp[a], kd[a] = 0.0, 0.0
            continue
        jid = m.actuator_trnid[a, 0]
        name = (profile.joint_names[jid] if jid < len(profile.joint_names) else "").lower()
        if jid in leg_joint_set:
            if "knee" in name:
                f = 1.5
            elif "ankle" in name or "foot" in name or "toe" in name:
                f = 0.6
            elif "hip" in name or "thigh" in name:
                f = 1.2
            else:
                f = 1.0
        else:
            f = 0.35                        # 腰/臂/颈
        kp[a] = kp_ref * f * s
        kd[a] = kp[a] / 20.0
    return kp, kd


def _with_pose(profile: LeggedProfile, qpos: np.ndarray) -> LeggedProfile:
    """返回把 standing_qpos 换成整定结果的副本。"""
    import dataclasses

    return dataclasses.replace(profile, standing_qpos=np.asarray(qpos, dtype=float))


@dataclass
class WalkMetrics:
    """一次行走评估的结果。"""

    survived: float = 0.0          # 存活时长（s）
    distance: float = 0.0          # 水平位移（m）
    speed: float = 0.0             # 平均速度（m/s）
    min_trunk_height: float = 0.0  # 躯干最低高度（判摔倒）
    max_tilt: float = 0.0          # 躯干最大倾角（rad）
    fell: bool = True
    walked: bool = False
    upright_time: float = 0.0      # 直立状态累计时长（摔倒后不再累计）
    upright_distance: float = 0.0  # 首次跌倒前连续直立帧的水平位移向量净和之模（非路程）
    final_xy: np.ndarray = field(default_factory=lambda: np.zeros(2))

    def as_row(self) -> str:
        return (f"{self.survived:5.2f}s {self.distance*100:6.1f}cm {self.speed:5.2f}m/s "
                f"倾斜{np.degrees(self.max_tilt):5.1f}° {'✅走' if self.walked else '❌摔'}")


class RobotEnv:
    """Physical joint-command execution with a fixed control/physics clock.

    Legacy position commands use servo targets or control-rate sampled PD.
    Direct torque and velocity targets are held through all physics substeps.
    Native MuJoCo actuator-force limits remain in the compiled model.
    """

    def __init__(self, profile: LeggedProfile, dt: float = 0.005,
                 settle_time: float = 0.3, gains_scale: float = 1.0,
                 tune_stand: bool = True, *, model=None,
                 model_xml: str | None = None,
                 model_assets: dict | None = None, action_mode: str = "position-offset"):
        import mujoco

        self.mujoco = mujoco
        self.profile = profile
        self.model_xml = model_xml
        self.model_assets = model_assets
        if model is None:
            if model_xml is not None:
                model = mujoco.MjModel.from_xml_string(
                    model_xml, assets=model_assets or {})
            else:
                model = mujoco.MjModel.from_xml_path(str(profile.path))
        self.model = model
        self.data = mujoco.MjData(self.model)
        self.actuator_contract = validate_actuator_contract(self.model)
        allowed = {"position-offset": {"position", "motor"}, "torque": {"motor"},
                   "velocity": {"velocity"}}
        if action_mode not in allowed or self.actuator_contract not in allowed[action_mode]:
            raise ValueError(f"Action mode {action_mode!r} incompatible with {self.actuator_contract!r} actuators")
        if action_mode != "position-offset":
            # These mechanisms change qfrc_actuator independently of the static
            # motor/servo and force-limit model reported by typed traces.
            joints = self.model.actuator_trnid[:, 0].astype(int)
            if np.any(self.model.jnt_actgravcomp[joints]):
                raise ValueError(
                    "Typed torque/velocity does not support actuator-routed joint gravity compensation")
            disabled_groups = int(self.model.opt.disableactuator)
            if (int(self.model.opt.disableflags) & int(mujoco.mjtDisableBit.mjDSBL_ACTUATION)
                    or any(disabled_groups & (1 << int(group))
                           for group in self.model.actuator_group)):
                raise ValueError(
                    "Typed torque/velocity requires enabled actuators; disabled actuation is unsupported")
        self._action_mode = action_mode
        self._physical_command = np.zeros(self.model.nu)
        self._dt = float(dt)
        if self._dt <= 0.0:
            raise ValueError(f"dt 必须为正数，得到 {dt!r}")
        self.settle_steps = int(settle_time / self._dt)
        # 一次 env.step() 必须严格推进 self.dt。ceil 保留模型原始时间分辨率，
        # 再把子步长均分为 dt/n_sub，避免 round(0.005/0.002)=2 只走 0.004s。
        native_dt = float(self.model.opt.timestep)
        if native_dt <= 0.0:
            raise ValueError(f"模型 timestep 必须为正数，得到 {native_dt!r}")
        self.n_sub = max(int(np.ceil(self.dt / native_dt)), 1)
        self.model.opt.timestep = self.dt / self.n_sub
        self.kp, self.kd = auto_gains(self.model, profile, scale=gains_scale)
        # 站姿整定：出厂位形常常静态站不住（COM 在支撑外），先整定一次并缓存。
        # 这一步是工程上必要的"给机器人定标称站姿"，不是算法的一部分。
        if tune_stand:
            from openmotion.robots.stand_pose import load_or_tune_standing_pose

            self.profile = profile = _with_pose(profile, load_or_tune_standing_pose(profile))
        # Never rely on profile_from_model's broad catalog classification for
        # control semantics; the compiled model contract above is authoritative.
        self.is_position_actuated = self.actuator_contract == "position"
        self._q_target = None
        self._t = 0.0
        self._reset_pose = None
        self.time_origin = 0.0
        self._steps_since_reset = 0

    @property
    def action_mode(self) -> str:
        return self._action_mode

    @property
    def dt(self) -> float:
        """Fixed control interval in seconds.

        The physical substep count and MuJoCo timestep are derived once at
        construction; mutating this value at runtime would desynchronise the
        controller clock from the physics clock (a 20x error was observed when
        diagnostic scripts changed it after construction). Rebuild the session
        instead of assigning.
        """
        return self._dt

    @dt.setter
    def dt(self, value) -> None:
        raise AttributeError(
            "RobotEnv.dt is fixed at construction; rebuild the session with the desired "
            "control interval instead of mutating dt at runtime")

    @property
    def physics_dt(self) -> float:
        return float(self.model.opt.timestep)

    @property
    def physical_elapsed_s(self) -> float:
        return float(self.data.time) - float(self.time_origin)

    def clock_state(self) -> dict:
        """Observable clock contract for traces and assertions."""
        expected = self._steps_since_reset * self._dt
        return {
            'steps': int(self._steps_since_reset),
            'control_dt_s': self._dt,
            'physics_dt_s': self.physics_dt,
            'n_sub': int(self.n_sub),
            'observation_time_s': float(self._t),
            'planning_time_s': float(self._t),
            'physics_time_s': self.physical_elapsed_s,
            'expected_time_s': float(expected),
            'time_origin_s': float(self.time_origin),
        }

    def assert_clock(self, tolerance: float = 1e-9) -> None:
        state = self.clock_state()
        if abs(state['observation_time_s'] - state['expected_time_s']) > tolerance:
            raise AssertionError(f"observation clock drift: {state}")
        if abs(state['physics_time_s'] - state['expected_time_s']) > 1e-6:
            raise AssertionError(f"physics clock drift: {state}")
        if abs(state['n_sub'] * state['physics_dt_s'] - state['control_dt_s']) > tolerance:
            raise AssertionError(f"decimation contract violated: {state}")

    # ---------------- 基础 ----------------
    @property
    def nu(self) -> int:
        return self.model.nu

    def _free_joint_id(self) -> int:
        """浮动基的 freejoint 索引（-1 表示没有）。"""
        for j in range(self.model.njnt):
            if int(self.model.jnt_type[j]) == 0:      # mjJNT_FREE
                return j
        return -1

    def joint_qpos_adr(self) -> np.ndarray:
        """每个执行器对应关节在 qpos 中的下标（-1 表示非关节执行器）。"""
        adr = np.full(self.nu, -1, dtype=int)
        for a in range(self.nu):
            if int(self.model.actuator_trntype[a]) in (0, 1):   # JOINT / JOINTINPARENT
                j = self.model.actuator_trnid[a, 0]
                if int(self.model.jnt_type[j]) in (3, 2):        # HINGE / SLIDE
                    adr[a] = self.model.jnt_qposadr[j]
        return adr

    def joint_dof_adr(self) -> np.ndarray:
        """每个执行器对应关节在 qvel 中的下标（-1 表示非关节执行器）。"""
        adr = np.full(self.nu, -1, dtype=int)
        for a in range(self.nu):
            if int(self.model.actuator_trntype[a]) in (0, 1):
                j = self.model.actuator_trnid[a, 0]
                if int(self.model.jnt_type[j]) in (3, 2):        # HINGE / SLIDE
                    adr[a] = self.model.jnt_dofadr[j]
        return adr

    def reset(self, qpos: np.ndarray | None = None, settle: bool = True,
              *, reset_mode: str = "grounded") -> None:
        # Native deployments own their keyframe base pose; generic sessions retain
        # the historical upright-and-grounded reset unless explicitly requested.
        if reset_mode not in {"grounded", "native_keyframe"}:
            raise ValueError(f"Unknown reset mode: {reset_mode!r}")
        m, d = self.model, self.data
        self.mujoco.mj_resetData(m, d)
        base = self.profile.standing_qpos if qpos is None else np.asarray(qpos, dtype=float)
        if len(base) == m.nq:
            d.qpos[:] = base
        else:                                                # 长度不符时只填关节部分
            d.qpos[:] = m.qpos0
            n = min(len(base), m.nq)
            d.qpos[:n] = base[:n]
        self.mujoco.mj_forward(m, d)
        # 摆正机身姿态：很多模型的关键帧/默认位形带初始倾角（ToddlerBot 实测 22°），
        # 不摆正会被误判成"算法站不住"。只动基座姿态，不动关节。
        if self.profile.has_free_base and reset_mode == "grounded":
            qa = m.jnt_qposadr[self._free_joint_id()] if self._free_joint_id() >= 0 else None
            if qa is not None:
                d.qpos[qa + 3:qa + 7] = [1.0, 0.0, 0.0, 0.0]
                self.mujoco.mj_forward(m, d)
        # 关键：把机器人沿 z 落到地面（足端最低点贴地）。
        # 不这么做会悬空 3~14cm 生成，落地冲击直接把机器人震倒（实测：Unitree G1 0.29s 就摔）。
        if self.profile.has_free_base and reset_mode == "grounded":
            from openmotion.robots.profile import foot_contact_point

            foot_z = min(float(foot_contact_point(m, d, f)[2]) for f in self.profile.feet)
            free_jid = self._free_joint_id()
            if free_jid < 0:
                raise ValueError("profile.has_free_base=True，但模型中没有 freejoint")
            base_qa = int(m.jnt_qposadr[free_jid])
            d.qpos[base_qa + 2] += 0.002 - foot_z
            self.mujoco.mj_forward(m, d)
        self._reset_pose = d.qpos.copy()
        self._t = 0.0
        adr = self.joint_qpos_adr()
        self._physical_command = np.zeros(self.model.nu)
        self._q_target = np.array([d.qpos[a] if a >= 0 else 0.0 for a in adr], dtype=float)
        if settle and reset_mode == "grounded":
            for _ in range(self.settle_steps):
                self._apply()
                self._step_physics()
        self._t = 0.0
        self._steps_since_reset = 0
        self.time_origin = float(self.data.time)
        self._start_xy = self._base_xy()
        self._min_h = float("inf")
        self._max_tilt = 0.0
        self._fell_at = None
        self._upright_t = 0.0
        self._upright_d = 0.0
        self._upright_delta = np.zeros(2)
        self._last_xy = self._start_xy.copy()
        initial_h = float(self._base_pos()[2])
        initial_tilt = self._tilt()
        self._was_upright = initial_tilt < 0.35 and initial_h > 0.6 * self._stand_height()

    def _apply(self) -> None:
        """Apply the fixed physical command mode; legacy motor positions use PD."""
        m, d = self.model, self.data
        if self.action_mode != "position-offset":
            ctrl = self._physical_command.copy()
            if self.action_mode == "torque":
                ctrl = ctrl / (m.actuator_gear[:, 0] * m.actuator_gainprm[:, 0])
            limited = np.asarray(m.actuator_ctrllimited, dtype=bool)
            d.ctrl[:] = ctrl
            d.ctrl[limited] = np.clip(ctrl[limited], m.actuator_ctrlrange[limited, 0],
                                      m.actuator_ctrlrange[limited, 1])
            return
        if self._q_target is None:
            return
        adr = self.joint_qpos_adr()
        if self.is_position_actuated:
            d.ctrl[:] = self._q_target
            return
        adr_v = self.joint_dof_adr()
        q = np.array([d.qpos[a] if a >= 0 else 0.0 for a in adr])
        v = np.array([d.qvel[a] if a >= 0 else 0.0 for a in adr_v])
        tau = self.kp * (self._q_target - q) - self.kd * v
        # ctrl 单位 = 力矩 / gear（Unitree 这类模型的 ctrl 是 ±1 的归一化量，gear 才是力矩系数）
        gear = np.where(np.abs(m.actuator_gear[:, 0]) > 1e-9, m.actuator_gear[:, 0], 1.0)
        ctrl = tau / gear
        # Unlimited motors have the default ctrlrange [0, 0].  Applying
        # np.clip unconditionally therefore erased every PD torque.
        limited = np.asarray(m.actuator_ctrllimited, dtype=bool)
        d.ctrl[:] = ctrl
        d.ctrl[limited] = np.clip(ctrl[limited],
                                  m.actuator_ctrlrange[limited, 0],
                                  m.actuator_ctrlrange[limited, 1])

    def _step_physics(self) -> None:
        for _ in range(self.n_sub):
            self.mujoco.mj_step(self.model, self.data)

    def set_joint_target(self, q_des: np.ndarray) -> None:
        """设置关节目标（长度 = nu；对非关节执行器位置传 0）。"""
        if self.action_mode != "position-offset":
            raise ValueError("Position target is incompatible with this action mode")
        self._q_target = np.asarray(q_des, dtype=float).ravel()

    def set_physical_command(self, values: np.ndarray) -> None:
        if self.action_mode not in {"torque", "velocity"}:
            raise ValueError("Direct physical command requires torque or velocity mode")
        values = np.asarray(values, dtype=float)
        if values.shape != (self.model.nu,) or not np.isfinite(values).all():
            raise ValueError("Physical command must be a finite vector in actuator joint order")
        self._physical_command = values.copy()

    def step(self) -> None:
        self._apply()
        self._step_physics()
        self._steps_since_reset += 1
        self._t += self.dt
        self.assert_clock()
        # 记录指标
        h = float(self._base_pos()[2])
        tilt = self._tilt()
        self._min_h = min(self._min_h, h)
        self._max_tilt = max(self._max_tilt, tilt)
        xy = self._base_pos()[:2]
        # 直立判定：倾角 < 0.35 rad，且躯干高度 > 60% 标称站高。
        # 只累计摔倒前、连续直立帧之间的位移；向量净和能防止原地抖动按
        # 路径长度刷分，每帧刷新 _last_xy 则防止非直立期间的滑移被补记。
        upright = tilt < 0.35 and h > 0.6 * self._stand_height()
        if self._fell_at is None and upright:
            self._upright_t += self.dt
            if self._was_upright:
                self._upright_delta += xy - self._last_xy
                self._upright_d = float(np.linalg.norm(self._upright_delta))
        if self._fell_at is None and (h < 0.45 * self._stand_height() or tilt > 1.0):
            self._fell_at = self._t
        self._was_upright = upright and self._fell_at is None
        self._last_xy = xy.copy()

    # ---------------- 观测 ----------------
    def _base_pos(self) -> np.ndarray:
        return self.data.xpos[self.profile.trunk_body].copy()

    def _base_quat(self) -> np.ndarray:
        return self.data.xquat[self.profile.trunk_body].copy()

    def _tilt(self) -> float:
        """躯干 z 轴相对世界 z 的夹角（rad）。"""
        R = self.data.xmat[self.profile.trunk_body].reshape(3, 3)
        return float(np.arccos(np.clip(R[2, 2], -1.0, 1.0)))

    def _stand_height(self) -> float:
        return max(self.profile.stand_hip_height, 0.05)

    def _base_xy(self) -> np.ndarray:
        return self._base_pos()[:2].copy()

    def base_velocity(self) -> np.ndarray:
        """躯干线速度（世界系）。"""
        # The observed trunk can be a fixed/articulated descendant of the free
        # body.  Its origin velocity then includes the parent's rotation and
        # intervening joints; a missing freejoint does not mean zero velocity.
        # Match _base_pos() (body origin), not the body's inertial COM frame.
        jac = np.zeros((3, self.model.nv))
        self.mujoco.mj_jacBody(self.model, self.data, jac, None,
                               self.profile.trunk_body)
        return jac @ self.data.qvel

    def foot_positions(self) -> np.ndarray:
        """足端**接触点**（世界系）：用最低几何体的底点。

        不能用 body 原点：四足的"脚"body 原点是膝盖（实测 IK 误差 41mm）。
        """
        from openmotion.robots.profile import foot_contact_point

        return np.array([foot_contact_point(self.model, self.data, f)
                         for f in self.profile.feet])

    def foot_heights(self) -> np.ndarray:
        return self.foot_positions()[:, 2]

    def contacts(self) -> list[tuple[int, int, float]]:
        """(geom1, geom2, 法向力) 列表。"""
        out = []
        for c in range(self.data.ncon):
            con = self.data.contact[c]
            res = np.zeros(6)
            self.mujoco.mj_contactForce(self.model, self.data, c, res)
            out.append((con.geom1, con.geom2, float(res[0])))
        return out

    def observation(self) -> dict:
        """统一观测字典（各代控制器按需取用）。"""
        qa = self.joint_qpos_adr()
        va = self.joint_dof_adr()
        q = np.array([self.data.qpos[a] if a >= 0 else 0.0 for a in qa])
        v = np.array([self.data.qvel[a] if a >= 0 else 0.0 for a in va])
        R = self.data.xmat[self.profile.trunk_body].reshape(3, 3)
        return {
            "t": self._t,
            "base_pos": self._base_pos(),
            "base_quat": self._base_quat(),
            "base_vel": self.base_velocity(),
            "projected_gravity": R.T @ np.array([0.0, 0.0, -1.0]),
            "joint_pos": q,
            "joint_vel": v,
            "foot_pos": self.foot_positions(),
            "foot_height": self.foot_heights(),
            "stand_height": self._stand_height(),
        }

    # ---------------- 评估 ----------------
    def metrics(self) -> WalkMetrics:
        pos = self._base_pos()
        dist = float(np.linalg.norm(pos[:2] - self._start_xy))
        survived = self._t if self._fell_at is None else float(self._fell_at)
        fell = self._fell_at is not None
        # "走起来"的判据：不摔 + 位移超过自身体高的一半（避免原地晃也被算走）
        walked = (not fell) and dist > 0.5 * self._stand_height()
        return WalkMetrics(
            survived=survived, distance=dist,
            speed=dist / max(survived, 1e-6),
            min_trunk_height=self._min_h, max_tilt=self._max_tilt,
            fell=fell, walked=walked,
            upright_time=self._upright_t, upright_distance=self._upright_d,
            final_xy=pos[:2].copy(),
        )
