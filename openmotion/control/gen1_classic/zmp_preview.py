"""ZMP preview control for the discrete cart-table model.

This is the incremental-state LQ preview servo used by Kajita et al.
(ICRA 2003, equations 13--15).  For one horizontal axis, the plant is

    x[k+1] = A x[k] + B u[k]
    p[k]   = C x[k]

where ``x = [position, velocity, acceleration]`` and ``u`` is jerk.  The
Riccati problem is written for ``[e[k], dx[k]]`` and ``du[k]``, exactly as
in the paper's performance index.  The reference increment
``dr[k+1] = r[k+1] - r[k]`` enters that augmented system through a separate
disturbance channel; it is not a control-input disturbance.

The implementation uses only NumPy and keeps the original public API.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from openmotion.control.gen1_classic.cart_table import CartTable

__all__ = ["PreviewController", "PreviewResult"]


@dataclass
class PreviewResult:
    com_pos: np.ndarray
    com_vel: np.ndarray
    com_acc: np.ndarray
    zmp_actual: np.ndarray

    @property
    def zmp_error_max(self) -> float:
        return float(np.max(np.abs(self.zmp_actual - self.zmp_ref))) if hasattr(self, "zmp_ref") else float("nan")


class PreviewController:
    """Single-axis ZMP preview controller.

    Parameters
    ----------
    z_com:
        Constant center-of-mass height.
    dt:
        Sampling period.
    preview_steps:
        Number of future reference increments available to the controller.
    qe, qx:
        Weights on ZMP error and incremental CoM state, respectively.
    R_jerk:
        Weight on incremental jerk.  The historical argument name is kept
        for API compatibility; in the Kajita cost this is the weight on
        ``du``, not on the absolute jerk.

    Notes
    -----
    ``K`` is the feedback gain for ``[e, dx, dv, da]``.  ``G[i]`` multiplies
    ``r[k+i+1] - r[k+i]``.  Both attributes retain their previous shapes.
    """

    def __init__(self, z_com: float = 0.30, dt: float = 0.005,
                 preview_steps: int = 240, qe: float = 1.0, qx: float = 1e-6,
                 R_jerk: float = 1e-6):
        self.model = CartTable(z_com=z_com)
        self.dt = float(dt)
        self.N = int(preview_steps)
        self.qe = float(qe)
        self.qx = float(qx)
        self.R_jerk = float(R_jerk)
        if self.dt <= 0.0:
            raise ValueError("dt must be positive")
        if self.N < 0:
            raise ValueError("preview_steps must be non-negative")
        if self.qe < 0.0 or self.qx < 0.0 or self.R_jerk <= 0.0:
            raise ValueError("qe and qx must be non-negative and R_jerk positive")
        self.K, self.G = self._gains()

    def _gains(self) -> tuple[np.ndarray, np.ndarray]:
        """Solve the augmented DARE and calculate the preview gains.

        With ``z[k] = [e[k], dx[k]]`` and ``dr[k+1] = r[k+1]-r[k]``, the
        incremental dynamics are

            z[k+1] = A_aug z[k] + B_aug du[k] - I_aug dr[k+1].

        Dynamic programming therefore propagates the preview term through
        ``I_aug``.  Using ``B_aug`` there, as the old implementation did,
        gives the right-looking DC cancellation but the wrong frequency
        response.
        """
        Ad, Bd = self.model.discretize(self.dt)
        C = self.model.C.ravel()

        A_aug = np.zeros((4, 4))
        A_aug[0, 0] = 1.0
        A_aug[0, 1:] = C @ Ad
        A_aug[1:, 1:] = Ad
        B_aug = np.concatenate(([float(C @ Bd)], Bd))
        I_aug = np.array([1.0, 0.0, 0.0, 0.0])

        Q_aug = np.diag([self.qe, self.qx, self.qx, self.qx])
        r = self.R_jerk
        P = Q_aug.copy()
        converged = False
        for _ in range(50000):
            PB = P @ B_aug
            S = r + float(B_aug @ PB)
            APB = A_aug.T @ PB
            P_new = Q_aug + A_aug.T @ P @ A_aug - np.outer(APB, APB) / S
            P_new = 0.5 * (P_new + P_new.T)
            scale = max(1.0, float(np.max(np.abs(P_new))))
            if np.max(np.abs(P_new - P)) <= 1e-13 * scale:
                P = P_new
                converged = True
                break
            P = P_new
        if not converged:
            raise RuntimeError("discrete Riccati iteration did not converge")

        S = r + float(B_aug @ P @ B_aug)
        K = (B_aug @ P @ A_aug) / S
        A_closed = A_aug - np.outer(B_aug, K)

        # The plant sees -I_aug * dr.  The minus sign in the optimal control
        # law cancels that disturbance sign, hence these positive gains.
        propagated = P @ I_aug
        G = np.empty(self.N)
        for i in range(self.N):
            G[i] = float(B_aug @ propagated) / S
            propagated = A_closed.T @ propagated

        # Retained privately to make numerical verification of the DARE and
        # closed-loop poles possible without changing the public API.
        self._A_aug = A_aug
        self._B_aug = B_aug
        self._Q_aug = Q_aug
        self._P = P
        self._A_closed = A_closed
        return K, G

    def run(self, zmp_ref: np.ndarray, x0: float = 0.0, v0: float = 0.0) -> PreviewResult:
        """Track a ZMP reference and return the generated CoM trajectory.

        Jerk is held constant over each sample.  State propagation uses the
        same exact zero-order-hold ``A`` and ``B`` matrices used to design the
        controller, including the jerk contributions to position and velocity.
        The last reference value is held beyond the supplied trajectory.
        """
        p_ref = np.asarray(zmp_ref, dtype=float).ravel()
        T = len(p_ref)
        if T == 0:
            empty = np.empty(0)
            res = PreviewResult(empty.copy(), empty.copy(), empty.copy(), empty.copy())
            res.zmp_ref = p_ref
            return res

        Ad, Bd = self.model.discretize(self.dt)
        C = self.model.C.ravel()
        state = np.array([float(x0), float(v0), 0.0])
        previous_state = state.copy()
        jerk = 0.0

        states = np.empty((T, 3))
        zmp_actual = np.empty(T)
        for k in range(T):
            states[k] = state
            zmp_actual[k] = float(C @ state)
            if k == T - 1:
                break

            error = zmp_actual[k] - p_ref[k]
            delta_state = state - previous_state
            if self.N:
                indices = np.minimum(np.arange(k, k + self.N + 1), T - 1)
                delta_reference = np.diff(p_ref[indices])
                preview = float(self.G @ delta_reference)
            else:
                preview = 0.0
            delta_jerk = -float(self.K @ np.concatenate(([error], delta_state))) + preview
            jerk += delta_jerk

            next_state = Ad @ state + Bd * jerk
            previous_state = state
            state = next_state

        res = PreviewResult(
            com_pos=states[:, 0].copy(),
            com_vel=states[:, 1].copy(),
            com_acc=states[:, 2].copy(),
            zmp_actual=zmp_actual,
        )
        res.zmp_ref = p_ref
        return res
