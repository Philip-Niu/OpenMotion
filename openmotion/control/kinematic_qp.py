"""Bounded kinematic task-space optimizer for locomotion.

This controller deliberately has a narrow claim: a Raibert walker supplies a
gait reference, while a weighted, linearized kinematic QP tracks the implied
foot positions and joint posture.  It is not inverse-dynamics WBC and does not
optimize contact forces.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import lsq_linear

from openmotion.runtime import JointCommand


class KinematicQPController:
    """Constrained Cartesian/joint tracking using a bounded least-squares QP."""

    def __init__(
        self,
        *,
        control_dt: float = 0.02,
        cartesian_weight: float = 8.0,
        joint_weight: float = 1.0,
        regularization: float = 0.08,
        max_joint_speed: float = 7.0,
        solver_tol: float = 1e-7,
        solver_max_iter: int = 100,
        **raibert_parameters: Any,
    ):
        values = (control_dt, cartesian_weight, joint_weight, regularization,
                  max_joint_speed, solver_tol)
        if not np.isfinite(values).all() or min(values) <= 0:
            raise ValueError("QP weights, timing, speed, and tolerance must be finite and positive")
        if solver_max_iter < 1:
            raise ValueError("solver_max_iter must be positive")
        self.control_dt = float(control_dt)
        self.cartesian_weight = float(cartesian_weight)
        self.joint_weight = float(joint_weight)
        self.regularization = float(regularization)
        self.max_joint_speed = float(max_joint_speed)
        self.solver_tol = float(solver_tol)
        self.solver_max_iter = int(solver_max_iter)
        self.raibert_parameters = dict(raibert_parameters)
        self.solve_count = 0
        self.last_qp_info: dict[str, Any] | None = None

    def reset(self, robot) -> None:
        import mujoco
        from openmotion.control.walkers import make_walker

        self.robot = robot
        self.env = robot.env
        self.model = self.env.model
        self._mujoco = mujoco
        if len(self.model.actuator_trnid) != len(robot.home):
            raise ValueError("Kinematic QP requires one scalar joint target per actuator")
        self._joint_ids = self.model.actuator_trnid[:, 0].astype(int)
        if len(set(self._joint_ids.tolist())) != len(self._joint_ids):
            raise ValueError("Kinematic QP does not support multiple actuators for one joint")
        if any(int(self.model.actuator_trntype[a]) not in (0, 1)
               for a in range(self.model.nu)):
            raise ValueError("Kinematic QP requires joint transmissions")
        self._qadr = np.array([self.model.jnt_qposadr[j] for j in self._joint_ids], dtype=int)
        self._dadr = np.array([self.model.jnt_dofadr[j] for j in self._joint_ids], dtype=int)
        self._lo = np.full(self.model.nu, -np.inf)
        self._hi = np.full(self.model.nu, np.inf)
        for a, jid in enumerate(self._joint_ids):
            if self.model.jnt_limited[jid]:
                self._lo[a], self._hi[a] = self.model.jnt_range[jid]
        self.reference = make_walker("raibert", self.env.profile, **self.raibert_parameters)
        self.reference.balance.sign = float(self.raibert_parameters.get("balance_sign", 1.0))
        self.reference.reset(self.env)
        self._reference_data = mujoco.MjData(self.model)
        self._last_command = np.asarray(self.env.data.qpos[self._qadr], dtype=float).copy()
        self.solve_count = 0
        self.last_qp_info = None

    def _foot_task(self, q_now: np.ndarray, q_reference: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return stacked foot Jacobian and reference displacement."""
        m, d = self.model, self.env.data
        rd = self._reference_data
        rd.qpos[:] = d.qpos
        rd.qpos[self._qadr] = q_reference
        self._mujoco.mj_forward(m, rd)
        rows, rhs = [], []
        for foot in self.env.profile.feet:
            jac = np.zeros((3, m.nv))
            point = d.xpos[foot].copy()
            self._mujoco.mj_jac(m, d, jac, None, point, foot)
            rows.append(jac[:, self._dadr])
            rhs.append(rd.xpos[foot] - point + jac[:, self._dadr] @ q_now)
        if not rows:
            raise ValueError("Kinematic QP requires at least one foot body")
        return np.vstack(rows), np.concatenate(rhs)

    def _solve(self, A: np.ndarray, b: np.ndarray,
               lower: np.ndarray, upper: np.ndarray):
        return lsq_linear(A, b, bounds=(lower, upper), method="trf",
                          tol=self.solver_tol, max_iter=self.solver_max_iter,
                          lsmr_tol=self.solver_tol, verbose=0)

    def act(self, observation: dict) -> JointCommand:
        q_now = np.asarray(observation["joint_pos"], dtype=float)
        if q_now.shape != self.robot.home.shape or not np.isfinite(q_now).all():
            raise ValueError("Observation joint_pos does not match the robot joint contract")
        obs_t = observation.get("t")
        if obs_t is not None and np.isfinite(obs_t):
            self.reference.t = float(obs_t)
        q_reference = np.asarray(self.reference.act(self.env), dtype=float)
        J, foot_target = self._foot_task(q_now, q_reference)
        n = len(q_now)
        A = np.vstack((
            self.cartesian_weight * J,
            self.joint_weight * np.eye(n),
            self.regularization * np.eye(n),
        ))
        b = np.concatenate((
            self.cartesian_weight * foot_target,
            self.joint_weight * q_reference,
            self.regularization * q_now,
        ))
        rate = self.max_joint_speed * self.control_dt
        lower = np.maximum(self._lo, self._last_command - rate)
        upper = np.minimum(self._hi, self._last_command + rate)
        if np.any(lower > upper):
            self.last_qp_info = {"success": False, "status": -2,
                                 "message": "empty joint-limit/rate feasible set"}
            raise RuntimeError("Kinematic QP has an empty feasible set")
        result = self._solve(A, b, lower, upper)
        self.solve_count += 1
        self.last_qp_info = {
            "success": bool(result.success),
            "status": int(result.status),
            "message": str(result.message),
            "cost": float(result.cost),
            "optimality": float(result.optimality),
            "iterations": int(result.nit),
            "active_constraints": int(np.count_nonzero(result.active_mask)),
        }
        if not result.success or not np.isfinite(result.x).all():
            raise RuntimeError(f"Kinematic QP solve failed: {result.message}")
        command = np.asarray(result.x, dtype=float)
        self._last_command = command.copy()
        return JointCommand(command - self.robot.home, self.robot.joint_names)
