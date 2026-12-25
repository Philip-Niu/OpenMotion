"""单刚体动力学（SRBD）：第二代优化法里最常用的降阶模型。

比 LIPM 多两件事：**机身姿态**和**多接触点**。于是能做：
- 机身俯仰/滚转的主动控制（LIPM 只管质心平动）；
- 四足/双足的接触力分配（摩擦锥约束）；
- 腾空相（所有接触力为 0）——这是跳跃/小跑的必要条件。

状态（12 维）::

    x = [Θ (机身欧拉角), p (质心位置), ω (机体系角速度), v (世界系速度)]

输入（每条腿 3 维）::

    u = [f_1, ..., f_n]    世界系接触力

动力学（连续）::

    ṗ = v
    v̇ = (Σf)/m + g
    Θ̇ = T(Θ) ω             ← 欧拉角速率（本文件用 ZYX 约定）
    ω̇ = I⁻¹ (Σ r_i × f_i)   ← 忽略 ω×Iω（小角速度假设，Cheetah 系列的标准做法）

线性化：在标称姿态附近把 T(Θ) 与 Σr×f 视为常数 → 得到**线性时变**系统，
于是整段 MPC 就是一个 QP。这就是 Di Carlo 2018 / Bledt 2018 的做法。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["SRBD", "ContactSchedule", "GRAVITY"]

GRAVITY = np.array([0.0, 0.0, -9.81])


@dataclass
class ContactSchedule:
    """接触时序：每只脚在每个时刻是否着地，以及相对机身的落点。

    ``stance[i][k]``：第 i 只脚在第 k 个采样点是否着地（bool）。
    ``offsets[i]``：第 i 只脚相对机身质心的位置（机体系，米）。
    """

    stance: np.ndarray                     # (n_feet, N) bool
    offsets: np.ndarray                    # (n_feet, 3)
    names: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.stance = np.asarray(self.stance, dtype=bool)
        self.offsets = np.asarray(self.offsets, dtype=float)
        if not self.names:
            self.names = [f"foot{i}" for i in range(self.n_feet)]

    @property
    def n_feet(self) -> int:
        return self.offsets.shape[0]

    def at(self, k: int) -> np.ndarray:
        """第 k 个采样点着地的脚索引。"""
        return np.nonzero(self.stance[:, k])[0]

    @staticmethod
    def trot(offsets: np.ndarray, N: int, duty: float = 0.5,
             names: list[str] | None = None) -> "ContactSchedule":
        """对角小跑（四足最常用）：{0,3} 与 {1,2} 交替着地。"""
        n = len(offsets)
        stance = np.zeros((n, N), dtype=bool)
        period = max(int(round(N / 2)), 2)
        for k in range(N):
            phase = (k // period) % 2
            for i in range(n):
                # 偶数脚在 phase0 着地，奇数脚在 phase1；duty<1 留出腾空
                on = (i % 2 == phase)
                stance[i, k] = on and (k % period) < int(period * duty)
        return ContactSchedule(stance=stance, offsets=offsets, names=names or [])

    @staticmethod
    def all_stance(offsets: np.ndarray, N: int,
                   names: list[str] | None = None) -> "ContactSchedule":
        """四脚（或双脚）全程着地——站立/慢走用。"""
        n = len(offsets)
        return ContactSchedule(stance=np.ones((n, N), dtype=bool),
                               offsets=offsets, names=names or [])


class SRBD:
    """单刚体模型（含机身姿态与多接触力）。

    Parameters
    ----------
    mass:
        总质量（kg）。
    inertia:
        机体系转动惯量对角元 (Ixx, Iyy, Izz)。
    gravity:
        重力向量。
    """

    def __init__(self, mass: float, inertia, gravity: np.ndarray | None = None):
        self.mass = float(mass)
        self.inertia = np.diag(np.asarray(inertia, dtype=float))
        self.inertia_inv = np.linalg.inv(self.inertia)
        self.gravity = GRAVITY.copy() if gravity is None else np.asarray(gravity, dtype=float)
        self.nx = 12

    # ---------- 线性化 ----------
    @staticmethod
    def _euler_rate_matrix(angles: np.ndarray) -> np.ndarray:
        """ZYX 欧拉角速率矩阵 T(Θ)：Θ̇ = T ω（小角度时 ≈ 单位阵）。"""
        r, p, y = angles
        cr, sr, cp, tp = np.cos(r), np.sin(r), np.cos(p), np.tan(p)
        return np.array([[1.0, sr * tp, cr * tp],
                         [0.0, cr, -sr],
                         [0.0, sr / max(cp, 1e-6), cr / max(cp, 1e-6)]])

    def gravity_offset(self) -> np.ndarray:
        """仿射项：v̇ 里的重力（线性化时必须带上，否则 MPC 预测出"不用力也不掉"）。"""
        c = np.zeros(12)
        c[9:12] = self.gravity
        return c

    def linearize(self, angles: np.ndarray, foot_pos_body: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """在给定姿态/落脚点附近线性化，得到连续 A、B。

        B 的第 i 块（对应第 i 只脚的力）::

            [ 0                       ]
            [ 0                       ]
            [ I⁻¹ [r_i]×               ]
            [ I/m                     ]

        其中 [r]× 是叉乘矩阵。重力在 `gravity_offset()` 里，作为仿射项单独加。
        """
        A = np.zeros((12, 12))
        A[0:3, 6:9] = self._euler_rate_matrix(angles)   # Θ̇ = T ω
        A[3:6, 9:12] = np.eye(3)                        # ṗ = v
        B = np.zeros((12, 3 * len(foot_pos_body)))
        for i, r in enumerate(foot_pos_body):
            rx = np.array([[0, -r[2], r[1]], [r[2], 0, -r[0]], [-r[1], r[0], 0]])
            B[6:9, 3 * i:3 * i + 3] = self.inertia_inv @ rx
            B[9:12, 3 * i:3 * i + 3] = np.eye(3) / self.mass
        return A, B

    def discretize(self, A: np.ndarray, B: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
        """一阶（矩阵指数）离散化：Ad = I + A dt，Bd = B dt（dt 小时足够）。"""
        return np.eye(12) + A * dt, B * dt

    # ---------- 正向仿真（校验 MPC 结果用） ----------
    def rollout(self, x0: np.ndarray, forces: np.ndarray, foot_pos_body: np.ndarray,
                dt: float, stance: np.ndarray | None = None) -> np.ndarray:
        """用给定接触力序列做非线性正向仿真（Euler 积分），返回状态轨迹 (N+1, 12)。"""
        x = np.asarray(x0, dtype=float).copy()
        N = forces.shape[0] // (3 * len(foot_pos_body))
        traj = [x.copy()]
        for k in range(N):
            f = forces[3 * len(foot_pos_body) * k: 3 * len(foot_pos_body) * (k + 1)]
            if stance is not None:
                for i in range(len(foot_pos_body)):
                    if not stance[i, k]:
                        f[3 * i:3 * i + 3] = 0.0
            angles = x[0:3]
            R = self._rotation(angles)
            tau = np.zeros(3)
            for i, r_b in enumerate(foot_pos_body):
                r_w = R @ r_b
                tau += np.cross(r_w, f[3 * i:3 * i + 3])
            acc = f.reshape(-1, 3).sum(axis=0) / self.mass + self.gravity
            domega = self.inertia_inv @ tau
            x = x.copy()
            x[0:3] += self._euler_rate_matrix(angles) @ x[6:9] * dt
            x[3:6] += x[9:12] * dt
            x[6:9] += domega * dt
            x[9:12] += acc * dt
            traj.append(x.copy())
        return np.array(traj)

    @staticmethod
    def _rotation(angles: np.ndarray) -> np.ndarray:
        """ZYX 欧拉角 → 旋转矩阵（机体系 → 世界系）。"""
        r, p, y = angles
        cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
        return np.array([
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ])

    def __repr__(self) -> str:  # pragma: no cover
        return f"SRBD(m={self.mass:.2f} kg, I=diag{np.round(np.diag(self.inertia), 4).tolist()})"
