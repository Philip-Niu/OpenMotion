"""共享底座：腿式 IK + 步态生成器 + 十代控制器实现。

所有"会走路"的代际其实共享同一条流水线：

    步态相位 → 摆动/支撑足 → 足端目标（世界系）→ 腿 IK → 关节目标 → 踝策略修正

各代的差别只在**足端目标怎么定**：
- G2 CPG：足端按正弦摆动，落点固定（开环）
- G3 Raibert：落点 = 髋 + 速度×半周期（Raibert 1986 的经典公式）
- G4 ZMP：由 LIPM 预观控制生成质心轨迹，落点由支撑多边形决定
- G5 DCM：落点 = 捕获点 ξ（Pratt 2006）
- G6 WBC：足端目标由 QP 在任务空间里解出
- G7 MPC：落点与接触力由凸 MPC 解出
- G8 CMA-ES：步态参数（步频、步高、落点增益）用进化策略搜索
- G9 PPO：策略网络直接输出关节目标
- G10 模仿：足端/关节目标来自参考动作片段

IK 用阻尼最小二乘（对任意腿结构都成立，不需要解析解）：
    Δq = Jᵀ(JJᵀ + λ²I)⁻¹ · (目标 − 当前)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from openmotion.robots.profile import LeggedProfile, foot_contact_point

__all__ = ["LegIK", "GaitPlan", "foot_trajectory", "side_of_leg"]


def side_of_leg(profile: LeggedProfile, i: int) -> int:
    """第 i 条腿是左(0)还是右(1)：看腿根在 y 方向的正负。"""
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(profile.path))
    d = mujoco.MjData(m)
    d.qpos[:] = profile.standing_qpos[:m.nq] if len(profile.standing_qpos) >= m.nq else m.qpos0
    mujoco.mj_forward(m, d)
    root = d.xpos[profile.leg_root]
    return 0 if d.xpos[profile.feet[i]][1] >= root[1] else 1


class LegIK:
    """单腿阻尼最小二乘 IK：把**足端 body 原点**的目标（世界系）解成关节角。

    为什么用 body 原点而不是脚底接触点：不同模型的"脚"body 定义不同——
    人形是 ankle_roll_link（原点在踝、离脚底 3~7cm），四足是 calf（原点是膝盖）。
    用接触点会让目标随模型漂移（实测 G1 的脚尖偏移 69mm、右脚 145mm，IK 反而解不出）；
    用 body 原点则统一且数值稳定（实测 Booster 0.7mm / H1 3.8mm / 四足 0.0mm）。
    步态的"站立高度"相应地用原点在标称站姿下的高度，而不是 0。
    """

    _MODEL_CACHE: dict = {}

    def __init__(self, profile: LeggedProfile, leg: int, damping: float = 0.02,
                 iters: int = 60, step_limit: float = 0.5, tol: float = 2e-4):
        import mujoco

        self.profile = profile
        self.leg = leg
        self.damping = damping
        self.iters = iters
        self.step_limit = step_limit
        self.tol = tol
        # 模型缓存：同一路径只加载一次（4 条腿 × 10 机器人 = 40 次加载，很慢）
        key = str(profile.path)
        if key not in LegIK._MODEL_CACHE:
            LegIK._MODEL_CACHE[key] = mujoco.MjModel.from_xml_path(key)
        self.model = LegIK._MODEL_CACHE[key]
        self.data = mujoco.MjData(self.model)
        self.foot_body = profile.feet[leg]
        self.joints = [j for j in profile.leg_joints[leg]
                       if int(self.model.jnt_type[j]) in (3, 2)]
        self.qadr = np.array([self.model.jnt_qposadr[j] for j in self.joints])
        self.dadr = np.array([self.model.jnt_dofadr[j] for j in self.joints])
        # MuJoCo stores the default range [0, 0] for an unlimited hinge.  It is
        # metadata, not a zero-width physical joint limit.  Clipping against it
        # made every IK target a no-op on otherwise valid models such as OP3.
        limited = np.asarray([self.model.jnt_limited[j] for j in self.joints], dtype=bool)
        ranges = np.asarray([self.model.jnt_range[j] for j in self.joints], dtype=float)
        self.lo = np.where(limited, ranges[:, 0], -np.inf)
        self.hi = np.where(limited, ranges[:, 1], np.inf)
        from openmotion.control.walkers.body_adapters import declared_leg_couplings
        self.couplings = tuple(c for c in declared_leg_couplings(self.model, profile)
                               if c.driven_joint in self.joints)
        for coupling in self.couplings:
            index = self.joints.index(coupling.driven_joint)
            lo, hi = coupling.driven_limits(self.model)
            self.lo[index] = max(self.lo[index], lo)
            self.hi[index] = min(self.hi[index], hi)
            if self.lo[index] > self.hi[index]:
                raise ValueError("Declared coupling has no feasible joint range")

    def actuator_targets(self, joint_positions: np.ndarray) -> dict[int, float]:
        """Map a solved leg vector to direct and explicitly coupled servos."""
        positions = dict(zip(self.joints, joint_positions))
        out = {a: float(positions[int(self.model.actuator_trnid[a, 0])])
               for a in range(self.model.nu)
               if int(self.model.actuator_trntype[a]) in (0, 1)
               and int(self.model.actuator_trnid[a, 0]) in positions}
        for coupling in self.couplings:
            out[coupling.actuator] = coupling.drive_position(positions[coupling.driven_joint])
        return out

    def solve(self, q_seed: np.ndarray, target: np.ndarray,
              base_qpos: np.ndarray | None = None) -> np.ndarray:
        """从 q_seed（全机 qpos 片段）出发，让足端到达 target（世界系）。"""
        import mujoco

        q = q_seed.copy()
        tgt = np.asarray(target, dtype=float)
        base = self.model.qpos0 if base_qpos is None else base_qpos
        best_q, best_e = q.copy(), 1e9

        def err_at(qq):
            self.data.qpos[:] = base
            self.data.qpos[self.qadr] = qq
            for coupling in self.couplings:
                coupling.synchronize(self.model, self.data.qpos)
            mujoco.mj_forward(self.model, self.data)
            pt = self.data.xpos[self.foot_body].copy()
            return float(np.linalg.norm(tgt - pt)), pt

        e, pt = err_at(q)
        for _ in range(self.iters):
            if e < self.tol:
                break
            J = np.zeros((3, self.model.nv))
            mujoco.mj_jac(self.model, self.data, J, None, pt, self.foot_body)
            Jl = J[:, self.dadr].copy()
            for coupling in self.couplings:
                column = self.joints.index(coupling.driven_joint)
                Jl[:, column] += J[:, self.model.jnt_dofadr[coupling.drive_joint]] / coupling.slope
            dq = Jl.T @ np.linalg.solve(Jl @ Jl.T + self.damping**2 * np.eye(3), tgt - pt)
            n = float(np.linalg.norm(dq))
            if n > self.step_limit:
                dq *= self.step_limit / n
            # 回溯线搜索：步长减半直到误差下降（比自适应阻尼稳，实测阻尼一涨就卡住）
            alpha, improved = 1.0, False
            for _ in range(6):
                q_try = np.clip(q + alpha * dq, self.lo, self.hi)
                e_try, pt_try = err_at(q_try)
                if e_try < e:
                    q, e, pt, improved = q_try, e_try, pt_try, True
                    break
                alpha *= 0.5
            if e < best_e:
                best_q, best_e = q.copy(), e
            if not improved:
                break                       # 线搜索失败 → 已到局部最优/奇异位形
        return best_q


@dataclass
class GaitPlan:
    """步态参数：由各代控制器填好后交给通用执行器。

    两种步态结构：
    - **准静态（static_mode=True）**：先移重心到支撑脚、再迈另一只脚。慢但稳，
      是双足/人形唯一"不靠动力学"就能走的办法（第一代经典方法的本体）。
    - **动态（static_mode=False）**：摆动腿与支撑腿同时进行，靠落点把质心甩稳。
      四足小跑/双足快走用这个。
    """

    period: float = 0.7               # 一个完整步态周期（s）
    duty: float = 0.6                 # 支撑相占比（>0.5 表示有双脚支撑）
    step_length: float = 0.10         # 标称步长（m）
    step_height: float = 0.05         # 摆动腿抬升高度（m）
    stance_width: float = 0.0         # 期望站宽（0 = 用模型自带）
    forward_speed: float = 0.0        # 期望前进速度（m/s）
    phases: list[float] = field(default_factory=list)   # 每条腿的相位偏移
    foot_offsets: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    foot_targets: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))  # 每腿落点（世界系）
    static_mode: bool = False         # 准静态步态（重心先转移再迈步）
    lateral_shift: float = 0.0        # 准静态步态的重心横移量（m，× 站宽）
    pelvis_x: float = 0.0             # 期望骨盆前进量（世界系 x，由执行器维护）

    def weight_shift(self, t: float) -> float:
        """准静态步态的横移系数 ∈ [-1,1]：+1 = 重心完全压到 +y 侧的脚上。

        一个周期分四段：0~0.25 移向 A 脚、0.25~0.5 迈 B 脚、
        0.5~0.75 移向 B 脚、0.75~1.0 迈 A 脚。
        """
        p = (t / self.period) % 1.0
        if p < 0.25:
            return 2.0 * (p / 0.25) - 1.0        # -1 → +1（移向 A）
        if p < 0.5:
            return 1.0
        if p < 0.75:
            return 1.0 - 2.0 * ((p - 0.5) / 0.25)  # +1 → -1（移向 B）
        return -1.0

    def phase_of(self, leg: int, t: float) -> float:
        """第 leg 条腿在时刻 t 的相位（0..1）。"""
        ph = self.phases[leg] if self.phases else leg / max(len(self.foot_offsets), 1)
        return (t / self.period + ph) % 1.0

    def in_stance(self, leg: int, t: float) -> bool:
        return self.phase_of(leg, t) < self.duty

    def swing_progress(self, leg: int, t: float) -> float:
        """摆动相进度 0..1（支撑相时返回 1）。"""
        p = self.phase_of(leg, t)
        if p < self.duty:
            return 1.0
        return (p - self.duty) / max(1.0 - self.duty, 1e-6)


def foot_trajectory(plan: GaitPlan, leg: int, t: float, lift_off: np.ndarray,
                    land: np.ndarray) -> tuple[np.ndarray, bool]:
    """摆动腿的足端轨迹：抬升 → 前摆 → 落地（三次样条）。返回 (足端目标, 是否支撑相)。"""
    if plan.in_stance(leg, t):
        return land.copy(), True
    s = plan.swing_progress(leg, t)
    # 水平：三次 smoothstep；垂直：抛物线抬升
    a = s * s * (3 - 2 * s)
    xy = lift_off[:2] + (land[:2] - lift_off[:2]) * a
    z = lift_off[2] + (land[2] - lift_off[2]) * a + plan.step_height * np.sin(np.pi * s)
    return np.array([xy[0], xy[1], z]), False
