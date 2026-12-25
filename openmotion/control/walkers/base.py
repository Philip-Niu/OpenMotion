"""Local walker interface for template controllers and educational scaffolding.

The ten legacy keys and generation numbers are retained for compatibility;
they are not ten reproduced algorithm generations or a walking qualification.
`mpc` is DCM-derived algebraic lookahead, `cmaes` consumes gait parameters,
and `ppo` is a phase/PD placeholder rather than a trained policy. `wbc` is a
posture-feedback heuristic; the separate WholeBodyQP component is not called
by that walker. Actual policy adapters and solver components have separate
entry points and deployment contracts.

The common AnkleStrategy and LeggedProfile support body-specific feedback
experiments. A declared profile does not prove stable walking on every body.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from openmotion.robots.profile import LeggedProfile

__all__ = ["Walker", "AnkleStrategy", "WALKERS", "make_walker", "list_walkers"]


# --------------------------------------------------------------------------
# 踝策略：经典模型法的"平衡底座"
# --------------------------------------------------------------------------
@dataclass
class AnkleStrategy:
    """重心反馈（踝/髋策略）：把 COM 的偏差压回支撑中心。

    经典做法（Vukobratović 的 ZMP 补偿 / 踝策略）：
    - 质心偏出支撑 → 踝关节往反方向压，把地面反力作用点（ZMP）移回来；
    - 同时用髋关节做"配重"（髋策略），提高响应速度。

    本实现输出**关节目标角的修正量**，叠加到步态输出上，因此对位置伺服与
    力矩电机（外层 PD）都适用。

    Parameters
    ----------
    kp_ankle, kp_hip:
        踝/髋反馈增益（按关节角色自动选关节，不写死名字）。
    kd:
        速度反馈（抑制振荡；用捕获点 ξ = x + v/ω 一起反馈更稳）。
    """

    kp_ankle: float = 0.8
    kp_hip: float = 0.4
    kd: float = 0.15
    enable_hip: bool = True
    sign: float = 1.0                    # 反馈方向（不同机器人踝关节正方向不同，可整定）

    def correction(self, env, profile: LeggedProfile) -> dict[int, float]:
        """返回 {关节索引: 角度修正}。"""
        import mujoco

        m, d = env.model, env.data
        obs = env.observation()
        com = np.sum(m.body_mass[:, None] * d.xpos, axis=0) / m.body_mass.sum()
        feet = env.foot_positions()
        center = feet.mean(axis=0)
        err = com[:2] - center[:2]
        vel = env.base_velocity()[:2]
        # 捕获点式反馈：ξ − 支撑中心（含速度项，抑制来回振荡）
        w = float(np.sqrt(9.81 / max(profile.stand_hip_height, 0.05)))
        xi = err + vel / w
        out: dict[int, float] = {}
        for leg in profile.leg_joints:
            for j in leg:
                name = (profile.joint_names[j] if j < len(profile.joint_names) else "").lower()
                if "ankle" not in name and "foot" not in name:
                    continue
                # 踝 pitch 管前后、踝 roll 管左右；用名字判断
                if "roll" in name:
                    axis_err, axis_vel = xi[1], vel[1]
                else:
                    axis_err, axis_vel = xi[0], vel[0]
                # 足端在质心前方时符号相反（不同腿结构），用足端相对质心的 x 判断
                s = np.sign(center[0] - com[0]) or 1.0 if "pitch" in name or "roll" not in name else 1.0
                out[j] = out.get(j, 0.0) - self.sign * s * (self.kp_ankle * axis_err
                                                            + self.kd * axis_vel)
        if self.enable_hip:
            for leg in profile.leg_joints:
                for j in leg:
                    name = (profile.joint_names[j] if j < len(profile.joint_names) else "").lower()
                    if "hip" not in name or "roll" in name:
                        continue
                    out[j] = out.get(j, 0.0) + self.sign * self.kp_hip * xi[0]
        return out


# --------------------------------------------------------------------------
# 基类
# --------------------------------------------------------------------------
class Walker:
    """行走控制器基类：输出关节目标（长度 = nu）。"""

    key = "base"
    label = "基类"
    generation = 0
    needs_training = False

    def __init__(self, profile: LeggedProfile, **kw):
        self.profile = profile
        self.cfg = kw
        self.control_dt = float(kw.get("control_dt", 0.0)) or None
        bal = {k: v for k, v in kw.items() if k in ("kp_ankle", "kp_hip", "kd", "enable_hip")}
        if "balance_sign" in kw:
            bal["sign"] = float(np.sign(kw["balance_sign"]) or 1.0)
        if "sign" in kw:
            bal["sign"] = float(kw["sign"])
        self.balance = AnkleStrategy(**bal)

    def step_dt(self, env) -> float:
        """Planning/control interval.

        This is an explicit property of the controller, not a mutated
        ``env.dt``. The environment's physics/control clock is fixed at
        construction; a walker that plans at another interval must declare it
        here so a runtime mutation of the environment clock is never needed.
        """
        return float(self.control_dt) if self.control_dt else float(env.dt)

    # ---- 子类实现 ----
    def reset(self, env) -> None:
        self.t = 0.0
        self._q0 = self._nominal(env)
        self._last = self._q0.copy()

    def act(self, env) -> np.ndarray:
        raise NotImplementedError

    # ---- 工具 ----
    def _nominal(self, env) -> np.ndarray:
        """标称站姿对应的执行器目标（长度 nu）。"""
        import mujoco

        m, d = env.model, env.data
        adr = env.joint_qpos_adr()
        q = np.array([self.profile.standing_qpos[a] if 0 <= a < len(self.profile.standing_qpos) else 0.0
                      for a in adr])
        return q

    def _apply_balance(self, env, q: np.ndarray) -> np.ndarray:
        """叠加踝策略修正。"""
        import mujoco

        m = env.model
        corr = self.balance.correction(env, self.profile)
        if not corr:
            return q
        adr = env.joint_qpos_adr()
        for a in range(m.nu):
            j = int(m.actuator_trnid[a, 0]) if int(m.actuator_trntype[a]) in (0, 1) else -1
            if j in corr:
                q[a] += corr[j]
        return q

    def _leg_joint_actuator(self, name_key: str, side: int | None = None) -> int:
        """按名字片段找腿执行器（如 "knee"、"ankle_pitch"）。side: 0/1 选左右。"""
        m = self.profile
        hits = []
        for a in range(len(m.actuator_names)):
            n = m.actuator_names[a].lower()
            if name_key.lower() not in n:
                continue
            if side is not None:
                is_left = ("left" in n) or n.startswith("l_") or ("_l_" in n)
                is_right = ("right" in n) or n.startswith("r_") or ("_r_" in n)
                if side == 0 and not is_left:
                    continue
                if side == 1 and not is_right:
                    continue
            hits.append(a)
        return hits

    def _group_by_leg(self) -> list[list[int]]:
        """把腿执行器按所属腿分组（用 joint → body → 腿链 的归属判断）。"""
        if getattr(self, "_leg_groups", None) is not None:
            return self._leg_groups
        # 由 profile.leg_joints 与 actuator→joint 映射直接分组
        groups: list[list[int]] = [[] for _ in self.profile.leg_joints]
        joint_to_leg = {}
        for i, js in enumerate(self.profile.leg_joints):
            for j in js:
                joint_to_leg[j] = i
        import mujoco

        m = self.model
        for a in self.profile.leg_actuators:
            if int(m.actuator_trntype[a]) not in (0, 1):
                continue
            j = int(m.actuator_trnid[a, 0])
            i = joint_to_leg.get(j)
            if i is not None:
                groups[i].append(a)
        self._leg_groups = groups
        return groups


WALKERS: dict[str, type[Walker]] = {}


def register_walker(cls: type[Walker]) -> type[Walker]:
    WALKERS[cls.key] = cls
    return cls


def list_walkers() -> list[tuple[str, str, int, bool]]:
    """Return (key, description, legacy display order, training/data flag).

    Legacy display order is not evidence of an implemented algorithm generation.
    """
    return sorted([(k, c.label, c.generation, c.needs_training) for k, c in WALKERS.items()],
                  key=lambda x: x[2])


def make_walker(key: str, profile: LeggedProfile, **kw) -> Walker:
    execution_version = kw.pop("execution_version", "legacy")
    if execution_version != "legacy":
        if key != "dcm":
            raise ValueError("Revised executor is currently declared only for dcm")
        from openmotion.control.walkers.physical_v2 import PhysicalDCMWalker, BalanceOnlyDCMWalker
        versions = {"physical_v2": PhysicalDCMWalker, "balance_v2": BalanceOnlyDCMWalker}
        if execution_version not in versions:
            raise ValueError(f"Unknown gait execution version {execution_version!r}")
        return versions[execution_version](profile, **kw)
    if key not in WALKERS:
        raise KeyError(f"未知行走器 {key!r}；可选 {sorted(WALKERS)}")
    return WALKERS[key](profile, **kw)
