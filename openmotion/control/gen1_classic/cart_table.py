"""小车-桌子模型：ZMP 概念最简载体，也是理解"预观控制"的入口。

一根质量 m 的滑块在无质量、长 L 的桌子上滑，桌子由桌腿支撑（桌腿可放在任意位置）。
滑块的加减速产生惯性力矩，ZMP 就是**地面反力合力矩为零的那一点**：

    p = x − (z_c / g) ẍ

把它写成状态空间就是 LIPM 的等价形式，但推导里"桌子会不会翻"的直觉更清楚：
- 只要 ZMP 落在支撑多边形（这里是两桌腿之间）内，桌子就不翻；
- 预观控制做的事就是"让 ZMP 平滑地跟着参考走"，而不是让质心硬跟。
"""

from __future__ import annotations

import numpy as np

__all__ = ["CartTable"]

G = 9.81


class CartTable:
    """小车-桌子模型（连续时间状态空间 + 离散化）。

    状态 x = [质心位置, 质心速度, 质心加速度]'，控制 u = 加加速度（jerk）。
    ZMP 输出 p = [1, 0, −z_c/g] x —— 这正是预观控制里"用未来 ZMP 反推控制"的模型。
    """

    def __init__(self, z_com: float = 0.30, gravity: float = G):
        self.z_com = float(z_com)
        self.gravity = float(gravity)

    # ---------- 连续时间 ----------
    @property
    def A(self) -> np.ndarray:
        """d/dt [x, v, a] = A [x, v, a] + B jerk。"""
        return np.array([[0.0, 1.0, 0.0],
                         [0.0, 0.0, 1.0],
                         [0.0, 0.0, 0.0]])

    @property
    def B(self) -> np.ndarray:
        return np.array([[0.0], [0.0], [1.0]])

    @property
    def C(self) -> np.ndarray:
        """ZMP 输出矩阵：p = C x。"""
        return np.array([[1.0, 0.0, -self.z_com / self.gravity]])

    # ---------- 离散化（零阶保持，解析） ----------
    def discretize(self, dt: float) -> tuple[np.ndarray, np.ndarray]:
        """精确离散化（jerk 在步内恒定）。"""
        A, B = self.A, self.B
        Ad = np.eye(3) + A * dt + 0.5 * A @ A * dt**2        # A 幂零，展开到二阶即精确
        Bd = (np.eye(3) * dt + 0.5 * A * dt**2 + (A @ A) * dt**3 / 6.0) @ B
        return Ad, Bd.ravel()

    # ---------- 正反算 ----------
    def zmp(self, pos: float, acc: float) -> float:
        """p = x − (z_c/g) ẍ。"""
        return float(pos - self.z_com / self.gravity * acc)

    def acc_from_zmp(self, pos: float, zmp: float) -> float:
        """ẍ = (x − p) g / z_c。"""
        return float((pos - zmp) * self.gravity / self.z_com)

    def com_trajectory_from_zmp(self, zmp: np.ndarray, dt: float,
                                x0: float = 0.0, v0: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """给定 ZMP 序列，用解析解积分出质心轨迹（用于校验预观控制的结果）。"""
        w = np.sqrt(self.gravity / self.z_com)
        n = len(zmp)
        x = np.zeros(n)
        v = np.zeros(n)
        x[0], v[0] = x0, v0
        for i in range(n - 1):
            p = zmp[i]
            c, s = np.cosh(w * dt), np.sinh(w * dt)
            x[i + 1] = (x[i] - p) * c + v[i] / w * s + p
            v[i + 1] = (x[i] - p) * w * s + v[i] * c
        return x, v
