"""线性倒立摆（LIPM）：足式运动控制里最有用的一块积木。

模型（Kajita 2001）：把整机质量压到质心，腿当作无质量伸缩杆，质心高度恒定，
于是水平动力学退化成**线性**系统：

    ẍ = ω² (x - p),      ω = sqrt(g / z_c)

其中 x 是质心水平位置，p 是 ZMP（地面反力作用点）。这一个方程就支撑了
ZMP 预观控制、捕获点、DCM 行走这一整代方法。

本文件给出：
- `LIPM.omega` / `LIPM.zmp_from_com`：正反算
- `LIPM.step_analytic`：解析解（双曲函数，精确、无积分误差）
- `LIPM.orbital_energy`：轨道能量（判断"能不能停下来"）
- `LIPM.capture_point` / `LIPM.from_capture_point`：捕获点（Pratt 2006）与反解
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["LIPM", "LIPMState"]

G = 9.81


@dataclass
class LIPMState:
    """质心水平状态（位置 + 速度），单位 m / (m/s)。"""

    pos: np.ndarray
    vel: np.ndarray

    @property
    def as_array(self) -> np.ndarray:
        return np.concatenate([self.pos, self.vel])

    @staticmethod
    def from_array(v: np.ndarray) -> "LIPMState":
        v = np.asarray(v, dtype=float).ravel()
        return LIPMState(pos=v[:2].copy(), vel=v[2:4].copy())


class LIPM:
    """恒定质心高度的线性倒立摆。

    Parameters
    ----------
    z_com:
        质心离地高度（m）。越高越"难站"（ω 越小、恢复越慢）。
    gravity:
        重力加速度。
    """

    def __init__(self, z_com: float = 0.30, gravity: float = G):
        if z_com <= 0:
            raise ValueError("质心高度必须为正")
        self.z_com = float(z_com)
        self.gravity = float(gravity)

    # ---------- 基本量 ----------
    @property
    def omega(self) -> float:
        """自然频率 ω = sqrt(g / z_c)，单位 1/s。"""
        return float(np.sqrt(self.gravity / self.z_com))

    def zmp_from_com(self, pos: np.ndarray, acc: np.ndarray) -> np.ndarray:
        """由质心位置与加速度算 ZMP：p = x - ẍ / ω²。"""
        return np.asarray(pos, dtype=float) - np.asarray(acc, dtype=float) / self.omega**2

    def com_acc_from_zmp(self, pos: np.ndarray, zmp: np.ndarray) -> np.ndarray:
        """由质心位置与 ZMP 算质心加速度：ẍ = ω²(x - p)。"""
        return self.omega**2 * (np.asarray(pos, dtype=float) - np.asarray(zmp, dtype=float))

    # ---------- 解析解 ----------
    def step_analytic(self, state: LIPMState, zmp: np.ndarray, dt: float) -> LIPMState:
        """ZMP 恒定的解析推进（双曲函数，精确解）。

        解形式（每轴独立）::

            x(t) = (x0 - p) cosh(ωt) + (v0/ω) sinh(ωt) + p
            v(t) = (x0 - p) ω sinh(ωt) + v0 cosh(ωt)
        """
        p = np.asarray(zmp, dtype=float)
        w, c, s = self.omega, np.cosh(self.omega * dt), np.sinh(self.omega * dt)
        d = state.pos - p
        pos = d * c + state.vel / w * s + p
        vel = d * w * s + state.vel * c
        return LIPMState(pos=pos, vel=vel)

    # ---------- 轨道能量 / 捕获点 ----------
    def orbital_energy(self, state: LIPMState, zmp: np.ndarray) -> np.ndarray:
        """轨道能量 E = ½v² − ½ω²(x−p)²（每轴）。

        E < 0 → 质心会折返（能停在 ZMP 上方）；E > 0 → 会越过 ZMP 继续走。
        """
        d = state.pos - np.asarray(zmp, dtype=float)
        return 0.5 * state.vel**2 - 0.5 * self.omega**2 * d**2

    def capture_point(self, state: LIPMState) -> np.ndarray:
        """捕获点 ξ = x + v/ω（Pratt 2006）：脚踩到这里，质心才能刹住。"""
        return state.pos + state.vel / self.omega

    def from_capture_point(self, xi: np.ndarray, pos: np.ndarray) -> LIPMState:
        """已知捕获点与当前位置，反解速度（用于规划"踩到某点停住"）。"""
        xi = np.asarray(xi, dtype=float)
        return LIPMState(pos=np.asarray(pos, dtype=float).copy(), vel=(xi - pos) * self.omega)

    def divergent_component(self, state: LIPMState) -> np.ndarray:
        """DCM（= 捕获点），Englsberger 2011 的叫法，与 ZMP 构成一阶系统：

            ξ̇ = ω (ξ − p)
        """
        return self.capture_point(state)

    def step_dcm(self, xi: np.ndarray, zmp: np.ndarray, dt: float) -> np.ndarray:
        """DCM 的一阶解析推进：ξ(t) = p + (ξ0 − p) e^{ωt}。"""
        p = np.asarray(zmp, dtype=float)
        return p + (np.asarray(xi, dtype=float) - p) * np.exp(self.omega * dt)

    # ---------- 小工具 ----------
    def com_from_capture(self, xi: np.ndarray, vel: np.ndarray) -> np.ndarray:
        """由捕获点与速度反解位置：x = ξ − v/ω。"""
        return np.asarray(xi, dtype=float) - np.asarray(vel, dtype=float) / self.omega

    def __repr__(self) -> str:  # pragma: no cover
        return f"LIPM(z_com={self.z_com:.3f} m, ω={self.omega:.2f} 1/s)"
