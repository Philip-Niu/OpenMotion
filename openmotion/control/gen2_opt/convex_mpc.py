"""凸 MPC（单刚体 + 接触力，Di Carlo 2018 / Bledt 2018 的路子）。

思路：把 SRBD 在标称点线性化 → 整段预测变成一个 **QP**：

    min  Σ_k ‖x_k − x_ref‖²_Q + ‖u_k‖²_R + ‖u_k − u_{k−1}‖²_Rd
    s.t. x_{k+1} = A_d x_k + B_d u_k        （线性化动力学）
         0 ≤ f_z ≤ f_max                    （只能推不能拉）
         |f_x| ≤ μ f_z,  |f_y| ≤ μ f_z      （摩擦锥，线性化成正四棱锥）
         f = 0（腾空脚）                      （接触时序）

难点与对策：
- **QP 变量随预测步数线性增长**（12×N 状态 + 12×N 控制），本仓库自带 ADMM QP
  求解器，几百维毫无压力；装了 osqp 会自动切过去。
- **接触时序**是预先给定的（`ContactSchedule`），不是优化出来的——这是"凸"的前提。
  要同时优化接触时序就得用 MIQP（Drake/Atlas 那条路）或接触隐式（Posa 那条路），
  见 `docs/00-算法代际主线.md` 的对比。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from openmotion.control.gen2_opt.srbd import SRBD, ContactSchedule
from openmotion.core.qp import QPResult, solve_qp

__all__ = ["ConvexMPC", "MPCResult"]


@dataclass
class MPCResult:
    forces: np.ndarray          # (N, 3*n_feet) 世界系接触力
    states: np.ndarray          # (N+1, 12) 预测状态
    solve: QPResult
    cost: float = 0.0

    def force_at(self, k: int, foot: int) -> np.ndarray:
        return self.forces[k, 3 * foot:3 * foot + 3]


class ConvexMPC:
    """单刚体凸 MPC。

    Parameters
    ----------
    model:
        `SRBD` 实例。
    dt:
        MPC 采样周期（通常 20-30 ms；比底层关节控制慢一个量级）。
    horizon:
        预测步数 N。
    q_pos, q_ang, q_vel, q_omega:
        状态权重（位置/姿态/速度/角速度）。
    r_force, r_force_rate:
        接触力幅值与变化率权重（后者让力更平滑，真机上很重要）。
    mu:
        摩擦系数（线性化摩擦锥）。
    fz_max:
        单脚最大垂直力（通常取 2~3 倍体重/脚数）。
    """

    def __init__(self, model: SRBD, dt: float = 0.025, horizon: int = 16,
                 q_pos: float = 60.0, q_ang: float = 400.0,
                 q_vel: float = 3.0, q_omega: float = 3.0,
                 r_force: float = 1e-4, r_force_rate: float = 1e-4,
                 mu: float = 0.6, fz_max: float | None = None):
        self.model = model
        self.dt = float(dt)
        self.N = int(horizon)
        self.Q = np.diag([q_ang] * 3 + [q_pos] * 3 + [q_omega] * 3 + [q_vel] * 3)
        self.R = r_force * np.eye(3)
        self.Rd = r_force_rate * np.eye(3)
        self.mu = float(mu)
        self.fz_max = fz_max if fz_max is not None else 3.0 * model.mass * 9.81 / 2.0

    # ---------- 构造 QP（消元后的"condensed"形式）----------
    def _build(self, x0: np.ndarray, x_ref: np.ndarray, sched: ContactSchedule):
        """用线性动力学把状态消掉，只留接触力做决策变量。

        预测：X = Φ x0 + Γ U（U = [u_0..u_{N-1}]）
        代价：‖X − X_ref‖²_Q + ‖U‖²_R + ‖ΔU‖²_Rd
        约束：只剩摩擦锥 + 法向力上下限（**没有等式约束**）——ADMM/OSQP 都更容易收敛。
        """
        nf = sched.n_feet
        nu, N = 3 * nf, self.N
        nx = 12
        angles = x0[0:3]
        A, B = self.model.linearize(angles, sched.offsets)
        Ad, Bd = self.model.discretize(A, B, self.dt)
        cd = self.model.gravity_offset() * self.dt

        # Φ (N*nx, nx), Γ (N*nx, N*nu)：逐行递推（N 小，直接展开，可读优先）
        Phi = np.zeros((N * nx, nx))
        Gam = np.zeros((N * nx, N * nu))
        Ak = np.eye(nx)
        cvec = np.zeros(N * nx)
        c_acc = np.zeros(nx)
        for k in range(N):
            c_acc = Ad @ c_acc + cd                     # 重力仿射项逐步累积
            cvec[k * nx:(k + 1) * nx] = c_acc
            Ak = Ad @ Ak
            Phi[k * nx:(k + 1) * nx, :] = Ak
            for j in range(k + 1):
                Gam[k * nx:(k + 1) * nx, j * nu:(j + 1) * nu] = \
                    np.linalg.matrix_power(Ad, k - j) @ Bd
        # 参考里也把仿射项补上，否则会一直想"抬起来"
        Xref = np.asarray(x_ref, dtype=float)[1:N + 1].reshape(-1)
        Xfree = Phi @ x0 + cvec
        # 代价
        Qblk = np.kron(np.eye(N), self.Q)
        Rblk = np.kron(np.eye(N), np.kron(np.eye(nf), self.R))
        Dm = np.zeros((N * nu, N * nu))
        for k in range(N):
            Dm[k * nu:(k + 1) * nu, k * nu:(k + 1) * nu] = np.kron(np.eye(nf), self.Rd)
            if k > 0:
                Dm[k * nu:(k + 1) * nu, (k - 1) * nu:k * nu] = -np.kron(np.eye(nf), self.Rd)
        H = 2.0 * (Gam.T @ Qblk @ Gam + Rblk + Dm)
        g = 2.0 * Gam.T @ Qblk @ (Xfree - Xref)

        # 不等式：摩擦锥 + fz 上下限 + 腾空脚 f=0
        rows, lo, hi = [], [], []
        for k in range(N):
            for i in range(nf):
                s0 = k * nu + 3 * i
                if not sched.stance[i, k]:
                    for c in range(3):
                        row = np.zeros(N * nu); row[s0 + c] = 1.0
                        rows.append(row); lo.append(0.0); hi.append(0.0)
                    continue
                row = np.zeros(N * nu); row[s0 + 2] = 1.0
                rows.append(row); lo.append(0.0); hi.append(self.fz_max)
                for c in (0, 1):
                    row = np.zeros(N * nu); row[s0 + c] = 1.0; row[s0 + 2] = -self.mu
                    rows.append(row); lo.append(-np.inf); hi.append(0.0)
                    row = np.zeros(N * nu); row[s0 + c] = -1.0; row[s0 + 2] = -self.mu
                    rows.append(row); lo.append(-np.inf); hi.append(0.0)
        return H, g, np.array(rows), np.array(lo), np.array(hi), Phi, Gam, cvec

    # ---------- 求解 ----------
    def solve(self, x0: np.ndarray, x_ref: np.ndarray, sched: ContactSchedule,
              u_prev: np.ndarray | None = None) -> MPCResult:
        """解一步 MPC。x_ref 形状 (N+1, 12)，第一项通常等于当前状态。"""
        H, g, A, l, u, Phi, Gam, cvec = self._build(x0, x_ref, sched)
        res = solve_qp(H, g, A, l, u)
        nf = sched.n_feet
        forces = res.x.reshape(self.N, 3 * nf)
        states = np.vstack([x0[None, :], (Phi @ x0 + cvec + Gam @ res.x).reshape(self.N, 12)])
        return MPCResult(forces=forces, states=states, solve=res, cost=res.obj)

    # ---------- 参考轨迹小工具 ----------
    def reference(self, x_now: np.ndarray, v_cmd: np.ndarray, yaw_cmd: float = 0.0,
                  height: float | None = None) -> np.ndarray:
        """按"匀速前进 + 保持机身水平 + 保持高度"生成参考轨迹 (N+1, 12)。"""
        x_ref = np.zeros((self.N + 1, 12))
        p = x_now[3:6].copy()
        if height is not None:
            p[2] = height
        for k in range(self.N + 1):
            x_ref[k] = x_now.copy()
            x_ref[k, 0:3] = np.array([0.0, 0.0, yaw_cmd])       # 姿态：水平、指向 yaw
            x_ref[k, 3:6] = p + np.concatenate([v_cmd[:2], [0.0]]) * (k * self.dt)
            x_ref[k, 6:9] = 0.0
            x_ref[k, 9:12] = np.concatenate([v_cmd[:2], [0.0]])
        return x_ref
