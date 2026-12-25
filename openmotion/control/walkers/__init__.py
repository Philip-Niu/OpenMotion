"""Local template walkers and educational reference scaffolding.

Legacy keys and numeric generation fields are kept for compatibility, not as
claims that each class reproduces a historical method. The shared gait/IK and
balance executor supports controller experiments. MPCWalker and CMAESWalker
are DCM-derived heuristics; PPOWalker has no learned-policy inference. Real
numerical solvers and deployed learned policies use separate entry points.
"""

from __future__ import annotations

import numpy as np

from openmotion.control.walkers.base import (WALKERS, AnkleStrategy, Walker, list_walkers,
                                            make_walker, register_walker)
from openmotion.control.walkers.gait import GaitPlan, LegIK, foot_trajectory, side_of_leg
from openmotion.robots.profile import LeggedProfile

__all__ = ["StandWalker", "CPGWalker", "RaibertWalker", "ZMPWalker", "DCMWalker",
           "WBCWalker", "MPCWalker", "CMAESWalker", "PPOWalker", "ImitateWalker",
           "WALKERS", "Walker", "AnkleStrategy", "make_walker", "list_walkers"]


# --------------------------------------------------------------------------
# 通用底座：把步态计划执行成关节目标
# --------------------------------------------------------------------------
class _GaitExecutor(Walker):
    """执行 `GaitPlan`：每条腿一个 IK，摆动/支撑分别给足端目标。"""

    def __init__(self, profile: LeggedProfile, **kw):
        super().__init__(profile, **kw)
        self.ik: list[LegIK] = []
        self.side: list[int] = []
        self._q_leg: list[np.ndarray] = []
        self.plan = GaitPlan(**{k: v for k, v in kw.items()
                                if k in ("period", "duty", "step_length", "step_height",
                                         "forward_speed")})
        self.k_vel = float(kw.get("k_vel", 0.0))
        self.plan.static_mode = bool(kw.get("static_mode", False))
        self.plan.lateral_shift = float(kw.get("lateral_shift", 0.0))
        self.k_body = float(kw.get("k_body", 0.5))     # 身体位置跟踪增益
        self.filter_tau = float(kw.get("filter_tau", 0.25))  # 目标一阶平滑时间常数
        self._land: list[np.ndarray] = []
        self._lift: list[np.ndarray] = []

    def reset(self, env) -> None:
        super().reset(env)
        m, d = env.model, env.data
        self.ik, self.side, self._q_leg = [], [], []
        for i in range(len(self.profile.feet)):
            self.ik.append(LegIK(self.profile, i))
            self.side.append(side_of_leg(self.profile, i))
            self._q_leg.append(np.array([self.profile.standing_qpos[a]
                                         for a in self.ik[-1].qadr]))
        # 足端 body 原点（步态的基准点，不用脚底接触点——见 gait.py 说明）
        feet = np.array([d.xpos[f] for f in self.profile.feet])
        self._nominal_z = feet[:, 2].copy()
        self._body_ref = d.xpos[self.profile.trunk_body].copy()
        self._foot_rel = feet - self._body_ref           # 足端相对骨盆的标称偏移
        self._planted = [f.copy() for f in feet]          # 已落地的足端世界位置
        self._lift = [f.copy() for f in feet]
        self._land = [f.copy() for f in feet]
        self._pelvis_x = 0.0
        self._plan_gaits(env)
        self._prev_stance = [True] * len(self.profile.feet)
        self._step_len = self.plan.step_length if self.plan.step_length > 0 else \
            0.18 * max(self.profile.stand_hip_height, 0.05)
        # 站宽（用于横移量）：左右腿在 y 方向的间距
        ys = [feet[i][1] for i in range(len(self.profile.feet))]
        self._stance_w = float(abs(max(ys) - min(ys))) if len(ys) > 1 else 0.1
        if kw_rel := float(self.cfg.get("lateral_shift_rel", 0.0)):
            self.plan.lateral_shift = kw_rel * self._stance_w
        if self.plan.lateral_shift == 0.0:
            # 横移量取站宽的一部分就够（取太大等于把机器人甩出去，实测 0.55×站宽
            # 让 G1 横移 0.75m 直接摔飞）；0.22 是保守可用值
            self.plan.lateral_shift = 0.22 * self._stance_w
        self._tgt_filt = [f.copy() for f in feet]        # 目标一阶平滑（限速）

    def act(self, env) -> np.ndarray:
        # This gait executor consumes the planned forward speed in its foot-placement and
        # body-tracking calculations; record it at the actual computation site.
        self.last_consumed_command = np.array([float(self.plan.forward_speed), 0.0, 0.0])
        m, d = env.model, env.data
        t = self.t
        # 期望骨盆位置：前进量 + 准静态横移
        lat = 0.0
        if self.plan.static_mode:
            lat = self.plan.weight_shift(t) * self.plan.lateral_shift
        body_des = self._body_ref + np.array([self._pelvis_x, lat, 0.0])

        foot_now = np.array([d.xpos[f] for f in self.profile.feet])
        for i in range(len(self.profile.feet)):
            stance = self.plan.in_stance(i, t)
            if self._prev_stance[i] and not stance:      # 刚离地：记录抬脚点、规划落点
                self._lift[i] = foot_now[i].copy()
                self._land[i] = self._next_land(env, i, body_des)
                self._land[i][2] = self._nominal_z[i]
            if not self._prev_stance[i] and stance:      # 刚落地：钉住实际足端，而不是计划落点
                self._planted[i] = foot_now[i].copy()
            self._prev_stance[i] = stance
        # 周期结束时骨盆前进一个步长
        if int(t / self.plan.period) != int((t - self.step_dt(env)) / self.plan.period):
            self._pelvis_x += self._step_len

        q = self._q0.copy()
        for i in range(len(self.profile.feet)):
            if self.plan.in_stance(i, t):
                # 支撑脚：世界系钉住 + **身体位置跟踪**。
                # 关键：把支撑脚朝"身体期望位置的反方向"命令，腿就会推着身体往目标走。
                # 少了这一项，机器人只会原地站着（实测：Go2 撑满 7s 但位移 0）。
                body_now = d.xpos[self.profile.trunk_body]
                push = (body_des - body_now)[:2] * self.k_body
                tgt = self._planted[i] - np.array([push[0], lat + push[1], 0.0])
            else:
                tgt, _ = foot_trajectory(self.plan, i, t, self._lift[i], self._land[i])
            # 目标一阶平滑：命令突变会把机器人弹飞（腿是"硬"位置伺服，
            # 目标跳变 = 巨大的瞬时力）。时间常数 ~0.25s。
            alpha = min(1.0, self.step_dt(env) / max(self.filter_tau, 1e-3))
            self._tgt_filt[i] += alpha * (tgt - self._tgt_filt[i])
            qj = self.ik[i].solve(self._q_leg[i], self._tgt_filt[i], base_qpos=d.qpos.copy())
            self._q_leg[i] = qj
            for a, target in self.ik[i].actuator_targets(qj).items():
                q[a] = target
        q = self._apply_balance(env, q)
        self.t += self.step_dt(env)
        return q

    def _next_land(self, env, leg: int, body_des: np.ndarray) -> np.ndarray:
        """默认落点：骨盆期望位置 + 标称足端偏移 + 前进一步。"""
        land = body_des + self._foot_rel[leg]
        land[0] += self._step_len
        return land


# --------------------------------------------------------------------------
# G1 静态站立
# --------------------------------------------------------------------------
@register_walker
class StandWalker(Walker):
    """G1 · 静态站立：保持标称站姿 + 踝策略。

    第一代的"最小可用形态"。很多模型出厂位形静态站不住（重心在支撑外），
    所以必须带重心反馈——这正是经典模型法在真机上的做法（踝/髋策略）。
    """

    key = "stand"
    label = "G1 静态站立（PD + 踝策略）"
    generation = 1

    def act(self, env) -> np.ndarray:
        q = self._q0.copy()
        q = self._apply_balance(env, q)
        self.t += self.step_dt(env)
        return q


# --------------------------------------------------------------------------
# G2 开环 CPG
# --------------------------------------------------------------------------
@register_walker
class CPGWalker(_GaitExecutor):
    """G2 · 正弦关节轨迹基线，叠加共享的平衡反馈。

    振荡器按时间产生左右反相的关节目标，不使用足端 IK。
    输出仍经过 ``_apply_balance``；相位生成是开环的，整个控制器含反馈。
    """

    key = "cpg"
    label = "G2 开环 CPG（正弦关节轨迹）"
    generation = 2

    def __init__(self, profile, amplitude: float = 0.35, **kw):
        kw.setdefault("period", 0.6)
        kw.setdefault("step_height", 0.04)
        super().__init__(profile, **kw)
        self.amplitude = amplitude

    def reset(self, env) -> None:
        """Initialize only the state needed by the joint-space oscillator.

        CPG does not execute a ``GaitPlan`` through foot-space IK, so calling
        ``_GaitExecutor.reset`` would build unused IK solvers and require a
        ``_plan_gaits`` method that this controller deliberately does not have.
        """
        Walker.reset(self, env)
        from openmotion.control.walkers.body_adapters import declared_cpg_roles
        self._joint_roles = declared_cpg_roles(self.profile)
        self.side = [side_of_leg(self.profile, i)
                     for i in range(len(self.profile.feet))]

    def act(self, env) -> np.ndarray:
        import mujoco

        m = env.model
        q = self._q0.copy()
        adr = env.joint_qpos_adr()
        # 每条腿的"髋 pitch / 膝"按正弦摆，左右反相 → 交替迈步
        for i in range(len(self.profile.feet)):
            ph = 2 * np.pi * (self.t / self.plan.period + (0.5 if self.side[i] else 0.0))
            for a in self.profile.leg_actuators:
                if int(m.actuator_trntype[a]) not in (0, 1):
                    continue
                jid = int(m.actuator_trnid[a, 0])
                if jid not in self.profile.leg_joints[i]:
                    continue
                name = (self.profile.joint_names[jid] if jid < len(self.profile.joint_names)
                        else "").lower()
                role = self._joint_roles.get(jid)
                if role == "knee" or "knee" in name or "calf" in name:
                    q[a] += self.amplitude * np.sin(ph)
                elif role == "hip" or "hip" in name or "thigh" in name:
                    q[a] += 0.6 * self.amplitude * np.sin(ph + np.pi / 2)
        q = self._apply_balance(env, q)
        self.t += self.step_dt(env)
        return q


# --------------------------------------------------------------------------
# G3 Raibert 虚拟腿
# --------------------------------------------------------------------------
@register_walker
class RaibertWalker(_GaitExecutor):
    """G3 · Raibert 虚拟腿（1986）：落脚点 = 髋 + 速度×半周期 + 对称修正。

    Raibert 的经典三部分控制：跳高（虚拟腿长度）、姿态（髋力矩）、
    **落脚点**（`x_foot = x_hip + ẋ·T_stance/2 + k·(ẋ − ẋ_des)`）。
    这是四足小跑/弹跳的祖师爷，至今仍是很多足端规划的基础。
    """

    key = "raibert"
    label = "G3 Raibert 虚拟腿（速度落脚点）"
    generation = 3

    def __init__(self, profile, k_vel: float = 0.12, **kw):
        kw.setdefault("period", 0.5)
        kw.setdefault("duty", 0.5)
        kw.setdefault("step_height", 0.06)
        super().__init__(profile, **kw)
        self.k_vel = k_vel
        self.v_cmd = np.array([kw.get("forward_speed", 0.0), 0.0])

    def _plan_gaits(self, env) -> None:
        n = len(self.profile.feet)
        # 对角步态：四足用 0/2 与 1/3 同相；双足用左右交替
        self.plan.phases = [(0.0 if i % 2 == 0 else 0.5) for i in range(n)]

    def _next_land(self, env, leg: int, body_des=None) -> np.ndarray:
        obs = env.observation()
        ref = body_des[:2] if body_des is not None else self._lift[leg][:2]
        v = obs["base_vel"]
        t_stance = self.plan.period * self.plan.duty
        land = self._lift[leg].copy()
        land[:2] = (ref + self._foot_rel[leg][:2] + self._step_len * np.array([1.0, 0.0])
                    + v[:2] * t_stance / 2 + self.k_vel * (v[:2] - self.v_cmd))
        return land


# --------------------------------------------------------------------------
# Legacy zmp: instantaneous LIPM-scale foot placement
# --------------------------------------------------------------------------
@register_walker
class ZMPWalker(_GaitExecutor):
    """Instantaneous LIPM-scale foot-placement heuristic; legacy `zmp` ID.

    Adds (measured velocity + commanded velocity) / omega to the nominal
    foot reference and executes the shared gait/IK pipeline. It does not
    generate a finite-horizon CoM trajectory or run Kajita-style ZMP preview
    control. gen1_classic.zmp_preview.PreviewController is a separate numerical
    component, not called by this walker. No stability advantage is implied.
    """

    key = "zmp"
    label = "LIPM-scale foot-placement heuristic (legacy zmp; no preview solve)"
    generation = 4

    def __init__(self, profile, **kw):
        kw.setdefault("period", 0.8)   # 传入 period 时以传入为准（整定器会覆盖）
        kw.setdefault("duty", 0.65)
        kw.setdefault("step_height", 0.05)
        super().__init__(profile, **kw)
        self.v_cmd = np.array([kw.get("forward_speed", 0.0), 0.0])
        # LIPM：用站立髋高当质心高度
        self.z_com = max(profile.stand_hip_height * 0.9, 0.08)
        self.omega = float(np.sqrt(9.81 / self.z_com))

    def _plan_gaits(self, env) -> None:
        n = len(self.profile.feet)
        self.plan.phases = [i / n for i in range(n)]

    def _next_land(self, env, leg: int, body_des=None) -> np.ndarray:
        obs = env.observation()
        ref = body_des[:2] if body_des is not None else self._lift[leg][:2]
        v = obs["base_vel"]
        # Instantaneous landing offset; no horizon rollout or preview solver.
        # Separate preview component: openmotion/control/gen1_classic/zmp_preview.py
        land = self._lift[leg].copy()
        land[:2] = ref + self._foot_rel[leg][:2] + (v[:2] + self.v_cmd) / self.omega
        return land


# --------------------------------------------------------------------------
# G5 捕获点 / DCM
# --------------------------------------------------------------------------
@register_walker
class DCMWalker(_GaitExecutor):
    """G5 · 捕获点/DCM（Pratt 2006）：落脚点 = 捕获点 ξ = x + v/ω。

    本地 DCMWalker 与 ZMPWalker 均采用瞬时落脚公式，不求解整段质心轨迹。
    v_cmd ≠ 0 时用稳态式 p = ξ − v·T/(e^{ωT}−1)（见 gen1_classic/dcm.py）。
    """

    key = "dcm"
    label = "G5 捕获点/DCM（ξ = x + v/ω）"
    generation = 5

    def __init__(self, profile, **kw):
        kw.setdefault("period", 0.6)   # 传入 period 时以传入为准（整定器会覆盖）
        kw.setdefault("duty", 0.6)
        kw.setdefault("step_height", 0.05)
        super().__init__(profile, **kw)
        self.v_cmd = np.array([kw.get("forward_speed", 0.0), 0.0])
        self.z_com = max(profile.stand_hip_height * 0.9, 0.08)
        self.omega = float(np.sqrt(9.81 / self.z_com))
        T = self.plan.period * self.plan.duty
        self.offset = T / max(np.exp(self.omega * T) - 1.0, 1e-6)

    def _plan_gaits(self, env) -> None:
        n = len(self.profile.feet)
        if self.plan.static_mode and n == 2:
            # 准静态双足：两腿反相（0 与 0.5），配合 weight_shift 的四段时序
            self.plan.phases = [0.0, 0.5]
        else:
            self.plan.phases = [i / n for i in range(n)]

    def _next_land(self, env, leg: int, body_des=None) -> np.ndarray:
        obs = env.observation()
        ref = body_des[:2] if body_des is not None else self._lift[leg][:2]
        v = obs["base_vel"]
        xi = ref + v[:2] / self.omega                     # 捕获点式：骨盆 + v/ω
        land = self._lift[leg].copy()
        land[:2] = xi + self._foot_rel[leg][:2] + self._step_len * np.array([1.0, 0.0]) \
            - self.v_cmd * self.offset
        return land


# --------------------------------------------------------------------------
# Legacy wbc: posture feedback
# --------------------------------------------------------------------------
@register_walker
class WBCWalker(DCMWalker):
    """DCM-derived posture-feedback heuristic; legacy `wbc` walker ID.

    Adds a tilt-dependent hip correction to the shared gait. It does not call
    WholeBodyQP or solve a contact-force/inverse-dynamics QP. The separate
    gen2_opt.wbc.WholeBodyQP component retains its actual solver scope.
    """

    key = "wbc"
    label = "DCM posture-feedback heuristic (legacy wbc)"
    generation = 6

    def __init__(self, profile, kp_posture: float = 0.5, **kw):
        super().__init__(profile, **kw)
        self.kp_posture = kp_posture

    def act(self, env) -> np.ndarray:
        q = super().act(env)
        # 姿态任务：躯干倾角 → 髋关节修正（WBC 里是 QP 的一个任务项）
        tilt = env._tilt()
        if tilt > 0.02:
            R = env.data.xmat[self.profile.trunk_body].reshape(3, 3)
            ax = np.cross(np.array([0.0, 0.0, 1.0]), R[:, 2])
            import mujoco

            m = env.model
            for a in range(m.nu):
                if int(m.actuator_trntype[a]) not in (0, 1):
                    continue
                jid = int(m.actuator_trnid[a, 0])
                name = (self.profile.joint_names[jid]
                        if jid < len(self.profile.joint_names) else "").lower()
                if "hip" in name and "roll" not in name:
                    q[a] += self.kp_posture * float(ax[1])
        return q


# --------------------------------------------------------------------------
# Legacy mpc: DCM-derived algebraic lookahead
# --------------------------------------------------------------------------
@register_walker
class MPCWalker(DCMWalker):
    """DCM-derived algebraic lookahead foot-placement heuristic.

    The legacy `mpc` ID changes the landing formula using horizon * dt and
    current/commanded velocity. It does not solve a prediction or contact-force
    optimization problem. The separate gen2_opt.convex_mpc.ConvexMPC component
    and external native centroidal MPC deployment are different implementations.
    """

    key = "mpc"
    label = "DCM-derived lookahead heuristic (legacy mpc)"
    generation = 7

    def __init__(self, profile, horizon: int = 10, **kw):
        super().__init__(profile, **kw)
        self.horizon = horizon

    def _next_land(self, env, leg: int, body_des=None) -> np.ndarray:
        # MPC 与 DCM 的落点差异：MPC 用**预测视野内**的速度积分（前瞻更远）
        obs = env.observation()
        ref = body_des[:2] if body_des is not None else self._lift[leg][:2]
        v = obs["base_vel"]
        T = self.horizon * self.step_dt(env)
        land = self._lift[leg].copy()
        land[:2] = (ref + self._foot_rel[leg][:2] + self._step_len * np.array([1.0, 0.0])
                    + v[:2] * T * 0.5 + self.v_cmd * (T + self.offset))
        return land


# --------------------------------------------------------------------------
# Legacy cmaes: supplied-parameter DCM gait
# --------------------------------------------------------------------------
@register_walker
class CMAESWalker(DCMWalker):
    """DCM-derived gait using supplied parameters; legacy `cmaes` ID.

    This class sets gait/feedback parameters and executes an algebraic landing
    rule. It neither runs CMA-ES nor proves that supplied parameters came from
    CMA-ES. bench.tune uses a separate (1+lambda) evolution strategy.
    """

    key = "cmaes"
    label = "DCM gait with supplied parameters (legacy cmaes)"
    generation = 8
    needs_training = True

    def __init__(self, profile, params: dict | None = None, **kw):
        super().__init__(profile, **kw)
        p = params or {}
        self.plan.period = p.get("period", self.plan.period)
        self.plan.step_height = p.get("step_height", self.plan.step_height)
        self.plan.duty = p.get("duty", self.plan.duty)
        self.k_vel = p.get("k_vel", 1.0)
        self.balance.kp_ankle = p.get("kp_ankle", self.balance.kp_ankle)
        self.balance.kp_hip = p.get("kp_hip", self.balance.kp_hip)
        self.balance.sign = p.get("balance_sign", self.balance.sign)

    def _next_land(self, env, leg: int, body_des=None) -> np.ndarray:
        obs = env.observation()
        ref = body_des[:2] if body_des is not None else self._lift[leg][:2]
        v = obs["base_vel"]
        xi = ref + v[:2] / self.omega
        land = self._lift[leg].copy()
        land[:2] = (xi + self._foot_rel[leg][:2] + self._step_len * np.array([1.0, 0.0])
                    - self.v_cmd * self.offset * self.k_vel)
        return land


# --------------------------------------------------------------------------
# Legacy ppo: phase/PD placeholder
# --------------------------------------------------------------------------
@register_walker
class PPOWalker(Walker):
    """Phase-driven PD/balance placeholder; legacy `ppo` walker ID.

    act() creates sinusoidal joint targets and applies balance feedback; it
    does not evaluate a policy network or perform PPO updates. policy_path is
    retained as a legacy argument but is not loaded here. Actual learned
    policies use the ONNX/Playground/AGILE/native policy adapters; PPO training
    is provided through the separate mjlab integration.
    """

    key = "ppo"
    label = "Phase/PD placeholder (legacy ppo; no policy inference)"
    generation = 9
    needs_training = True

    def __init__(self, profile, policy_path: str | None = None, **kw):
        super().__init__(profile, **kw)
        self.policy_path = policy_path
        self._sess = None
        self.period = kw.get("period", 0.6)

    def reset(self, env) -> None:
        super().reset(env)
        self._actuators = self.profile.leg_actuators

    def act(self, env) -> np.ndarray:
        q = self._q0.copy()
        # 相位驱动 + 平衡反馈（占位策略）
        for a in self._actuators:
            import mujoco

            m = env.model
            if int(m.actuator_trntype[a]) not in (0, 1):
                continue
            jid = int(m.actuator_trnid[a, 0])
            name = (self.profile.joint_names[jid] if jid < len(self.profile.joint_names) else "").lower()
            leg = next((i for i, js in enumerate(self.profile.leg_joints) if jid in js), 0)
            ph = 2 * np.pi * (self.t / self.period + 0.5 * leg)
            if "knee" in name or "calf" in name:
                q[a] += 0.30 * np.sin(ph)
            elif "hip" in name or "thigh" in name:
                q[a] += 0.18 * np.sin(ph + np.pi / 2)
        q = self._apply_balance(env, q)
        self.t += self.step_dt(env)
        return q


# --------------------------------------------------------------------------
# G10 模仿 / 运动重定向
# --------------------------------------------------------------------------
@register_walker
class ImitateWalker(Walker):
    """G10 · 模仿学习/运动重定向：跟踪参考动作片段。

    参考动作来自 `openmotion.control.gen4_retarget`（人体动捕 → 机器人关节轨迹，
    经 IK 重定向）。没有参考数据时退化成"相位驱动的关节轨迹跟踪"（本实现），
    有数据时直接回放参考并做接触一致性修正。
    """

    key = "imitate"
    label = "G10 模仿/重定向（参考动作跟踪）"
    generation = 10
    needs_training = True

    def __init__(self, profile, reference=None, **kw):
        super().__init__(profile, **kw)
        self.reference = reference
        self.period = kw.get("period", 0.7)

    def act(self, env) -> np.ndarray:
        q = self._q0.copy()
        if self.reference is not None:      # 有参考数据：直接回放
            idx = int((self.t / self.step_dt(env))) % len(self.reference)
            q[:len(self.reference[idx])] = self.reference[idx]
        else:                                # 无参考：相位驱动的"仿人"轨迹
            import mujoco

            m = env.model
            for a in self.profile.leg_actuators:
                if int(m.actuator_trntype[a]) not in (0, 1):
                    continue
                jid = int(m.actuator_trnid[a, 0])
                name = (self.profile.joint_names[jid] if jid < len(self.profile.joint_names) else "").lower()
                leg = next((i for i, js in enumerate(self.profile.leg_joints) if jid in js), 0)
                ph = 2 * np.pi * (self.t / self.period + 0.5 * leg)
                if "knee" in name or "calf" in name:
                    q[a] += 0.32 * max(0.0, np.sin(ph))
                elif "hip" in name or "thigh" in name:
                    q[a] += 0.22 * np.sin(ph + np.pi / 2)
                elif "ankle" in name or "foot" in name:
                    q[a] -= 0.15 * np.sin(ph)
        q = self._apply_balance(env, q)
        self.t += self.step_dt(env)
        return q
