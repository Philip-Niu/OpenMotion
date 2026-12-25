"""自包含的稠密 QP 求解器（ADMM）——不依赖 osqp/cvxpy，装完 numpy 就能跑。

标准形式::

    minimize    0.5 x' H x + g' x
    subject to  l <= A x <= u

算法：OSQP 同款的 **ADMM**（分裂成"无约束二次 + 投影到箱式约束"），
对足式控制里常见的几百维问题（凸 MPC、全身 QP）足够快，且实现只有几十行、可读。
装了 osqp 会自动优先用 osqp（同一套 API）。

用法::

    from openmotion.core.qp import solve_qp
    res = solve_qp(H, g, A, l, u)          # -> QPResult(x, y, iters, converged)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["QPResult", "solve_qp", "available_solver"]


@dataclass
class QPResult:
    x: np.ndarray
    y: np.ndarray            # 约束的对偶变量（力的量纲，可用于接触力分配）
    iters: int
    converged: bool
    obj: float = 0.0


def available_solver() -> str:
    """当前会使用的后端（osqp 优先，否则内置 ADMM）。"""
    try:
        import osqp  # noqa: F401

        return "osqp"
    except ImportError:
        return "admm"


def solve_qp(
    H: np.ndarray,
    g: np.ndarray,
    A: np.ndarray | None = None,
    l: np.ndarray | None = None,
    u: np.ndarray | None = None,
    *,
    rho: float = 1.0,
    max_iter: int = 4000,
    eps_abs: float = 1e-6,
    eps_rel: float = 1e-5,
    x0: np.ndarray | None = None,
) -> QPResult:
    """解 0.5 x'Hx + g'x，s.t. l <= Ax <= u（H 只需半正定，自动加正则保证可解）。"""
    H = np.atleast_2d(np.asarray(H, dtype=float))
    g = np.asarray(g, dtype=float).ravel()
    n = H.shape[0]
    # 轻微正则：保证严格凸，ADMM 收敛更稳（对控制问题无实际影响）
    H = 0.5 * (H + H.T) + 1e-9 * np.eye(n)
    if A is None:
        return _solve_unconstrained(H, g)
    A = np.atleast_2d(np.asarray(A, dtype=float))
    m = A.shape[0]
    l = np.full(m, -np.inf) if l is None else np.asarray(l, dtype=float).ravel()
    u = np.full(m, np.inf) if u is None else np.asarray(u, dtype=float).ravel()

    if available_solver() == "osqp":
        return _solve_osqp(H, g, A, l, u, eps_abs, eps_rel, max_iter)

    # ---- 对角预条件：变量按 H 对角归一，约束按行范数归一 ----
    # 控制问题里权重常差 6 个数量级（姿态 400 vs 力 1e-4），不缩放 ADMM 会退化。
    d = np.sqrt(np.maximum(np.diag(H), 1e-12))
    D = 1.0 / d
    Hs = D[:, None] * H * D[None, :]
    gs = g * D
    As = A * D[None, :]
    row = np.linalg.norm(As, axis=1)
    E = 1.0 / np.maximum(row, 1e-12)
    As = E[:, None] * As
    ls, us = l * E, u * E

    # ---- ADMM（OSQP 形式 + 有界自适应 rho）----
    #   x 更新: (Hs + rho As'As) x = -gs + rho As'(z - y)
    #   z 更新: z = clip(As x + y, ls, us)；y 更新: y += As x - z
    # rho 必须有上下界：一直往小调会让 x-更新忽略约束、算法退化（实测踩过）。
    xs = np.zeros(n)
    z = np.clip(As @ xs, ls, us)
    y = np.zeros(m)
    rho_cur = float(rho)
    L = _factor(Hs, As, rho_cur)
    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        rhs = -gs + rho_cur * (As.T @ (z - y))
        xs = np.linalg.solve(L.T, np.linalg.solve(L, rhs))
        Ax = As @ xs
        z_prev = z
        z = np.clip(Ax + y, ls, us)
        y = y + Ax - z
        r_prim = float(np.linalg.norm(Ax - z))
        r_dual = float(rho_cur * np.linalg.norm(As.T @ (z - z_prev)))
        eps_p = eps_abs * np.sqrt(m) + eps_rel * max(np.linalg.norm(Ax), np.linalg.norm(z))
        eps_d = eps_abs * np.sqrt(n) + eps_rel * np.linalg.norm(As.T @ y)
        if r_prim <= eps_p and r_dual <= eps_d:
            converged = True
            break
        if it % 25 == 0:
            if r_prim > 10.0 * r_dual and rho_cur < 1e6:
                rho_cur = min(rho_cur * 2.0, 1e6)
                L = _factor(Hs, As, rho_cur)
            elif r_dual > 10.0 * r_prim and rho_cur > 1e-6:
                rho_cur = max(rho_cur / 2.0, 1e-6)
                L = _factor(Hs, As, rho_cur)
    x = xs * D
    obj = float(0.5 * x @ H @ x + g @ x)
    return QPResult(x=x, y=y / np.maximum(E, 1e-12), iters=it, converged=converged, obj=obj)


def _factor(H: np.ndarray, A: np.ndarray, rho: float) -> np.ndarray:
    """(H + rho A'A) 的 Cholesky 因子（带特征值兜底，保证正定）。"""
    Hr = H + rho * (A.T @ A)
    Hr = 0.5 * (Hr + Hr.T) + 1e-10 * np.eye(H.shape[0])
    try:
        return np.linalg.cholesky(Hr)
    except np.linalg.LinAlgError:
        w, V = np.linalg.eigh(Hr)
        return np.linalg.cholesky(V @ np.diag(np.maximum(w, 1e-12)) @ V.T)


def _solve_unconstrained(H: np.ndarray, g: np.ndarray) -> QPResult:
    x = np.linalg.solve(H, -g)
    return QPResult(x=x, y=np.zeros(0), iters=1, converged=True,
                    obj=float(0.5 * x @ H @ x + g @ x))


def _solve_osqp(H, g, A, l, u, eps_abs, eps_rel, max_iter) -> QPResult:
    import osqp
    from scipy import sparse

    prob = osqp.OSQP()
    prob.setup(P=sparse.csc_matrix(H), q=g, A=sparse.csc_matrix(A), l=l, u=u,
               eps_abs=eps_abs, eps_rel=eps_rel, max_iter=max_iter, verbose=False)
    res = prob.solve()
    return QPResult(x=res.x, y=res.y, iters=res.info.iter, converged=res.info.status_val == 1,
                    obj=float(res.info.obj_val))
