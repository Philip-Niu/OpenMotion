"""DCM / 捕获点行走控制：把"步态规划"变成两步的解析问题。

核心洞察（Pratt 2006 捕获点；Takenaka 2009；Englsberger 2011 的 DCM 形式化）：

    ξ = x + v/ω          （捕获点 / 发散分量）
    ξ̇ = ω (ξ − p)        （一阶！不再有 cosh/sinh）

也就是说，LIPM 的二阶动力学可以拆成：
- **发散分量 ξ**：不稳定的一阶系统（管"什么时候必须迈步"）；
- **收敛分量**：稳定，会自动跟着 ξ 走（不用管）。

于是行走控制变成两条规则：
1. **踩哪里**：把脚踩到"当前 ξ 再往前一点"（`step_location`）；
2. **什么时候踩**：ξ 越过支撑域边界就必须迈（`time_to_impact`）。

本文件给出可直接用于小机器人的实现：给定落脚点序列 → 生成 ZMP → 生成质心/DCM 轨迹，
每一步都用解析式，50 行核心代码，方便初学者一行行对照。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from openmotion.control.gen1_classic.lipm import LIPM, LIPMState

__all__ = ["StepPlan", "DCMWalkingController"]


@dataclass
class StepPlan:
    """落脚点序列：每只脚在什么时候踩到哪里（世界系，米/秒）。"""

    positions: list[np.ndarray] = field(default_factory=list)   # 每步的落脚点 xy
    times: list[float] = field(default_factory=list)            # 每步的落地时刻
    swing_times: list[float] = field(default_factory=list)      # 每步的摆动时长
    dcm: list[np.ndarray] = field(default_factory=list)         # 该步开始时的 DCM（规划副产品）

    def add(self, xy, t_land: float, swing_time: float,
            dcm: np.ndarray | None = None) -> "StepPlan":
        self.positions.append(np.asarray(xy, dtype=float))
        self.times.append(float(t_land))
        self.swing_times.append(float(swing_time))
        self.dcm.append(np.asarray(dcm, dtype=float) if dcm is not None else np.asarray(xy, dtype=float))
        return self

    @property
    def zmp_ref(self) -> np.ndarray:
        """由落脚点序列生成 ZMP 参考（每段恒定 = 该支撑脚的落点）。"""
        return np.array(self.positions)

    def __len__(self) -> int:
        return len(self.positions)


class DCMWalkingController:
    """基于 DCM 的行走控制器（单质点 + 落脚点规划）。

    Parameters
    ----------
    z_com:
        质心高度。
    step_time:
        标称步时（s）。
    step_gain:
        落脚点超前系数：ξ 超过支撑域后，脚踩到 ξ + gain·(ξ − 支撑中心)。
        gain=0 → 踩在 ξ 上（最快刹住，但步频高）；gain 大 → 步子大、更平滑。
    support_margin:
        支撑域半宽（用于判断"什么时候必须迈步"）。
    """

    def __init__(self, z_com: float = 0.30, step_time: float = 0.35,
                 step_gain: float = 0.0, support_margin: float = 0.06,
                 gravity: float = 9.81):
        self.lipm = LIPM(z_com=z_com, gravity=gravity)
        self.step_time = float(step_time)
        self.step_gain = float(step_gain)
        self.support_margin = float(support_margin)

    # ---------- 规划 ----------
    @property
    def step_offset(self) -> float:
        """稳态行走时"支撑点应落在 DCM 后方多远"。

        步间稳态条件：DCM 每步前进 vT，而一步内 DCM 按 ξ(T)=p+(ξ0−p)e^{ωT} 演化，
        两式相等解出 offset = vT/(e^{ωT}−1)。

        注意：T 固定时它只与 ω 有关，**不是**瞬时式的 v/ω——后者在 ωT 较大时
        会让 DCM 每步涨 e^{ωT} 倍（质心高度低的小机器人尤其明显）。
        """
        return self.step_time / (np.exp(self.lipm.omega * self.step_time) - 1.0)


    def plan(self, v_cmd: np.ndarray, n_steps: int = 8,
             x0: np.ndarray | None = None, v0: np.ndarray | None = None,
             foot_offset: float = 0.0) -> StepPlan:
        """按期望速度生成落脚点序列（解析式：v_cmd·步时 的等距步）。

        foot_offset：左右脚横向偏置（每步交替 ±foot_offset），0 表示单列直线。
        """
        v_cmd = np.asarray(v_cmd, dtype=float).ravel()
        x = np.zeros(2) if x0 is None else np.asarray(x0, dtype=float).ravel()
        v = v_cmd.copy() if v0 is None else np.asarray(v0, dtype=float).ravel()
        plan = StepPlan()
        t = 0.0
        xi = self.lipm.capture_point(LIPMState(pos=x, vel=v))
        for i in range(n_steps):
            # 落脚点 p = ξ − v/ω：DCM 要领先支撑点 v/ω，系统才处在"匀速行走"的稳态。
            # v = 0 时退化成 p = ξ —— 正好就是"踩到捕获点刹住"，两条规则是同一个式子。
            p = xi - v_cmd * self.step_offset
            if foot_offset > 0:
                p = p + np.array([0.0, foot_offset * (1 if i % 2 == 0 else -1)])
            t += self.step_time
            plan.add(p, t_land=t, swing_time=self.step_time * 0.6, dcm=xi)
            xi = self.lipm.step_dcm(xi, p, self.step_time)     # DCM 一阶解析推进
        return plan

    # ---------- 在线调节 ----------
    def time_to_impact(self, state: LIPMState, support_center: np.ndarray) -> float:
        """距离"必须迈步"还有多久（s）：解 ξ(t) 到达支撑域边界的时间。

        ξ(t) = p + (ξ0 − p) e^{ωt}，令 |ξ(t) − p| = margin 解得
        t = (1/ω) ln(margin / |ξ0 − p|)。
        """
        xi = self.lipm.capture_point(state)
        d = float(np.linalg.norm(xi - np.asarray(support_center, dtype=float)))
        if d <= self.support_margin:
            return 0.0
        return float(np.log(d / self.support_margin) / self.lipm.omega)

    def step_location(self, state: LIPMState, support_center: np.ndarray,
                      v_cmd: np.ndarray | None = None) -> np.ndarray:
        """下一次落脚点：踩在 DCM 前方一点。

        v_cmd 给出期望速度时，落点再往前 `v_cmd/ω`，相当于"提前把速度建起来"。
        """
        xi = self.lipm.capture_point(state)
        # 基础规则：p = ξ − v_cmd·offset（要停下时 v_cmd=0 → 踩到捕获点）
        target = xi - (np.asarray(v_cmd, dtype=float) * self.step_offset
                       if v_cmd is not None else 0.0)
        # step_gain 让步子再往外张一点，避免高频换脚（保守策略）
        target = target + self.step_gain * (xi - np.asarray(support_center, dtype=float))
        return target

    def com_reference(self, plan: StepPlan, dt: float = 0.005) -> tuple[np.ndarray, np.ndarray]:
        """由落脚点序列生成 DCM 参考与质心轨迹（分段解析推进）。

        DCM 初值取**规划出的** ξ（不是第一个落脚点）——这是稳态行走的充要条件，
        取错会让 DCM 每步放大 e^{ωT} 倍（本文件早期版本的 bug）。
        """
        if len(plan) == 0:
            return np.zeros((1, 2)), np.zeros((1, 2))
        t_end = plan.times[-1]
        n = max(int(t_end / dt), 2)
        ts = np.arange(n) * dt
        times = np.array(plan.times)
        xi = np.zeros((n, 2))
        xi[0] = plan.dcm[0]
        for k in range(n - 1):
            idx = int(np.searchsorted(times, ts[k], side="right"))
            p = plan.positions[min(idx, len(plan) - 1)]
            xi[k + 1] = self.lipm.step_dcm(xi[k], p, dt)
        # 质心 = DCM 的**收敛分量**：ẋ = ω(ξ − x)
        #   注意不是 ξ − ξ̇/ω（那是把 DCM 变化率当质心速度，物理上错）。
        #   段内 ξ(s) = p + (ξ0−p)e^{ωs} 时，上式有闭式解：
        #       x(t) = e^{−ωt} x0 + p(1 − e^{−ωt}) + (ξ0 − p) sinh(ωt)
        #   用闭式解而不是递推积分，长时间行走不会积累误差。
        w = self.lipm.omega
        times = np.array(plan.times)
        xi = np.zeros((n, 2))
        com = np.zeros((n, 2))
        xi[0] = plan.dcm[0]
        com[0] = xi[0] - (plan.positions[0] - xi[0]) / w if len(plan) else xi[0]
        for k in range(n - 1):
            idx = int(np.searchsorted(times, ts[k], side="right"))
            idx = min(idx, len(plan) - 1)
            p = plan.positions[idx]
            xi0 = plan.dcm[idx]
            # 该步内的局部时间
            t_local = ts[k] - (times[idx - 1] if idx > 0 else 0.0)
            e_neg, sh = np.exp(-w * dt), np.sinh(w * dt)
            com[k + 1] = e_neg * com[k] + p * (1 - e_neg) + (xi0 - p) * sh
            xi[k + 1] = p + (xi0 - p) * np.exp(w * (t_local + dt))
        return com, xi
