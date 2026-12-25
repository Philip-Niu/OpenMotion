"""全身 QP 控制（WBC）：把"任务"和"约束"放进同一个 QP，一次解出关节加速度与接触力。

第一代的 ZMP 只管质心，第二代的 MPC 只管质心+姿态——它们的输出最终都要靠**全身**
去实现：手要伸、脚要落、姿态要正、力矩不能超。WBC 就是做这件事的层。

标准形式（浮基机器人）::

    M(q) q̈ + h(q, q̇) = Sᵀ τ + Σ J_c,iᵀ f_i        ← 浮动基动力学
    J_t q̈ + J̇_t q̇ = a_t^des                       ← 任务（期望加速度）
    摩擦锥 / 力矩上限 / 关节限位                     ← 不等式约束

本实现把决策变量取为 [q̈, f_c, τ]（比"消去 τ"的写法更直观，也方便加力矩约束），
目标为**加权最小二乘**（软任务分层；硬分层请用 HQP，见文末说明）。

动力学量（M、h、雅可比）由外部提供 → 不绑定仿真器：

    from openmotion.control.gen2_opt.wbc import WholeBodyQP, mujoco_dynamics
    M, h, J, Jdot_v = mujoco_dynamics(model, data, task_bodies, contact_bodies)
    qp = WholeBodyQP(nv=model.nv, n_contacts=len(contact_bodies), ...)
    sol = qp.solve(M, h, tasks=[...], contacts=[...])
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from openmotion.core.qp import QPResult, solve_qp

__all__ = ["WBCTask", "ContactConstraint", "WholeBodyQP", "WBCSolution", "mujoco_dynamics"]


@dataclass
class WBCTask:
    """一个任务（笛卡尔加速度级）。

    jacobian:
        (6, nv) 任务雅可比（前 3 行平动、后 3 行转动；只要平动就传 3 行）。
    desired_acc:
        期望任务加速度（含前馈 + PD：a = a_ff + kp(p*−p) + kd(v*−v)）。
    weight:
        任务权重（加权最小二乘，越大越优先）。
    bias:
        J̇ q̇（雅可比漂移项），没有就传 0。
    name:
        便于调试。
    """

    jacobian: np.ndarray
    desired_acc: np.ndarray
    weight: float = 1.0
    bias: np.ndarray | None = None
    name: str = "task"

    @property
    def rows(self) -> int:
        return self.jacobian.shape[0]


@dataclass
class ContactConstraint:
    """接触约束（可选：把接触点加速度钉住 → 不打滑）。

    jacobian: (3, nv) 接触点平动雅可比
    desired_acc: 期望的接触点加速度（通常 = −J̇q̇，即保持不动）
    mu: 摩擦系数
    fz_max: 法向力上限
    """

    jacobian: np.ndarray
    desired_acc: np.ndarray | None = None
    mu: float = 0.6
    fz_max: float = 500.0
    name: str = "contact"


@dataclass
class WBCSolution:
    qdd: np.ndarray
    forces: np.ndarray
    tau: np.ndarray
    solve: QPResult
    task_errors: dict[str, float] = field(default_factory=dict)


class WholeBodyQP:
    """全身 QP（加权最小二乘 + 摩擦锥/力矩约束）。

    Parameters
    ----------
    nv:
        速度自由度（浮动基 = 6 + 关节数）。
    n_contacts:
        接触点数量。
    n_actuated:
        执行器数量（S 矩阵的列数；浮动基时通常 = nv − 6）。
    tau_max:
        力矩上限（标量或每关节数组）。
    """

    def __init__(self, nv: int, n_contacts: int, n_actuated: int | None = None,
                 tau_max: float | np.ndarray = 100.0, dt: float = 0.001):
        self.nv = int(nv)
        self.nc = int(n_contacts)
        self.na = int(n_actuated if n_actuated is not None else nv - 6)
        self.tau_max = tau_max
        self.dt = float(dt)

    # ---------- 组装并求解 ----------
    def solve(self, M: np.ndarray, h: np.ndarray, tasks: list[WBCTask],
              contacts: list[ContactConstraint] | None = None,
              tau_max: float | np.ndarray | None = None) -> WBCSolution:
        """解 [q̈, f, τ]。M (nv,nv) 质量阵；h (nv,) 偏置（科氏+重力）。"""
        contacts = contacts or []
        nv, nc, na = self.nv, self.nc, self.na
        nz = nv + 3 * nc + na
        H = np.zeros((nz, nz))
        g = np.zeros(nz)

        def sq(sl, J, a, w):
            """加权最小二乘块：min w‖J q̈ + bias − a‖²。"""
            H[sl, sl] += 2.0 * w * (J.T @ J)
            g[sl] += -2.0 * w * (J.T @ a)

        # 任务项
        for t in tasks:
            b = np.zeros(t.rows) if t.bias is None else np.asarray(t.bias).ravel()
            J = np.asarray(t.jacobian, dtype=float)
            a = np.asarray(t.desired_acc, dtype=float).ravel() - b
            sl = slice(0, nv)
            H[sl, sl] += 2.0 * t.weight * (J.T @ J)
            g[sl] += -2.0 * t.weight * (J.T @ a)

        # 正则：让问题严格凸、数值稳定
        H[0:nv, 0:nv] += 1e-8 * np.eye(nv)
        H[nv:nv + 3 * nc, nv:nv + 3 * nc] += 1e-8 * np.eye(3 * nc)
        H[nv + 3 * nc:, nv + 3 * nc:] += 1e-6 * np.eye(na)

        # 等式：浮动基动力学 M q̈ + h = Sᵀτ + ΣJᵀf
        Aeq = np.zeros((nv, nz))
        Aeq[:, 0:nv] = M
        for i in range(nc):
            Aeq[:, nv + 3 * i: nv + 3 * i + 3] = -contacts[i].jacobian.T
        Aeq[:, nv + 3 * nc:] = -np.eye(nv, na)      # Sᵀ（前 6 行 = 浮动基，不受控）
        beq = -h

        # 不等式
        ineq_rows, lo, hi = [], [], []
        for i, c in enumerate(contacts):
            s = nv + 3 * i
            row = np.zeros(nz); row[s + 2] = 1.0
            ineq_rows.append(row); lo.append(0.0); hi.append(c.fz_max)
            for ax in (0, 1):
                row = np.zeros(nz); row[s + ax] = 1.0; row[s + 2] = -c.mu
                ineq_rows.append(row); lo.append(-np.inf); hi.append(0.0)
                row = np.zeros(nz); row[s + ax] = -1.0; row[s + 2] = -c.mu
                ineq_rows.append(row); lo.append(-np.inf); hi.append(0.0)
        tm = self.tau_max if tau_max is None else tau_max
        tm = np.broadcast_to(np.asarray(tm, dtype=float), (na,))
        for a in range(na):
            row = np.zeros(nz); row[nv + 3 * nc + a] = 1.0
            ineq_rows.append(row); lo.append(-tm[a]); hi.append(tm[a])

        A = np.vstack([Aeq] + ([np.array(ineq_rows)] if ineq_rows else []))
        lo_all = np.concatenate([beq, np.array(lo)])
        hi_all = np.concatenate([beq, np.array(hi)])
        res = solve_qp(H, g, A, lo_all, hi_all)

        qdd = res.x[0:nv]
        forces = res.x[nv:nv + 3 * nc].reshape(nc, 3) if nc else np.zeros((0, 3))
        tau = res.x[nv + 3 * nc:]
        errs = {t.name: float(np.linalg.norm(np.asarray(t.jacobian) @ qdd
                                             + (0 if t.bias is None else t.bias)
                                             - np.asarray(t.desired_acc).ravel()))
                for t in tasks}
        return WBCSolution(qdd=qdd, forces=forces, tau=tau, solve=res, task_errors=errs)


# --------------------------------------------------------------------------
# MuJoCo 适配器：从 mjModel/mjData 取 M、h、雅可比
# --------------------------------------------------------------------------
def mujoco_dynamics(model, data, task_bodies, contact_bodies,
                    task_points: dict | None = None):
    """从 MuJoCo 取 WBC 需要的动力学量。

    返回 (M, h, tasks_J, contacts_J, task_bias, contact_bias)，其中
    M 是 (nv, nv)、h 是 (nv,)（含重力与科氏）、J 是各 body 的 (3, nv) 平动雅可比。

    约定：调用前先 `mujoco.mj_forward(model, data)`（或 mj_step 之后），
    task_bias/contact_bias 用 `mj_jac` 的结果近似为 0（低速时足够；要精确可加 J̇q̇）。
    """
    import mujoco

    nv = model.nv
    M = np.zeros((nv, nv))
    mujoco.mj_fullM(model, M, data.qM)
    h = data.qfrc_bias.copy()
    Jt, Jc = [], []
    for bid in task_bodies:
        J = np.zeros((3, nv))
        mujoco.mj_jac(model, data, J, None, data.xpos[bid], bid)
        Jt.append(J)
    for bid in contact_bodies:
        J = np.zeros((3, nv))
        mujoco.mj_jac(model, data, J, None, data.xpos[bid], bid)
        Jc.append(J)
    return M, h, Jt, Jc, [np.zeros(3) for _ in task_bodies], [np.zeros(3) for _ in contact_bodies]
