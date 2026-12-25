"""站姿整定：把机器人调成"重心落在支撑多边形内、双脚等高"的静态站姿。

为什么需要这一步：很多开源模型的出厂位形（qpos0 或关键帧）**不是**静态可站立的——
Unitree H1、Booster T1、Fourier N1 等模型的默认位形重心落在支撑多边形之外，
纯位置伺服保持会直接倒下。这不是算法不行，而是缺了工程上必要的一步：
**先给机器人定一个标称站姿**（真机上也是这么做的：示教/整定出一个 nominal pose）。

做法：在出厂位形附近做坐标下降 + 随机扰动，最小化

    J = w1·‖COM_xy − 支撑中心‖  +  w2·(双脚高度差)  +  w3·(躯干高度损失)  +  w4·‖Δq‖

只用正运动学（mj_forward），不跑动力学，几百次评估在秒级完成。

结果按机器人路径缓存到 `configs/stand_poses.json`，保证矩阵评测可复现。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

__all__ = ["tune_standing_pose", "load_or_tune_standing_pose", "needs_tuning", "CACHE_PATH"]

CACHE_PATH = Path(__file__).resolve().parents[2] / "configs" / "stand_poses.json"


def _pose_cost(m, d, profile, qpos: np.ndarray, q0: np.ndarray) -> tuple[float, dict]:
    """评估一个候选站姿。返回 (代价, 明细)。"""
    import mujoco

    d.qpos[:] = qpos[:m.nq]
    mujoco.mj_forward(m, d)
    # 质心（用 body 质量与位置）
    com = np.sum(m.body_mass[:, None] * d.xpos, axis=0) / m.body_mass.sum()
    # 足端接触点（每个足 body 下最低 geom 的中心）
    feet = []
    for f in profile.feet:
        gids = [g for g in range(m.ngeom) if m.geom_bodyid[g] == f]
        if gids:
            g = min(gids, key=lambda g: d.geom_xpos[g][2] - m.geom_rbound[g])
            feet.append(d.geom_xpos[g].copy())
        else:
            feet.append(d.xpos[f].copy())
    feet = np.array(feet)
    center = feet.mean(axis=0)
    com_off = float(np.linalg.norm(com[:2] - center[:2]))
    foot_spread = float(feet[:, 2].max() - feet[:, 2].min())      # 双脚高度差
    # 支撑范围（用于判断 COM 是否在里面）
    sx = max(feet[:, 0].max() - feet[:, 0].min(), 1e-3)
    sy = max(feet[:, 1].max() - feet[:, 1].min(), 1e-3)
    inside = (abs(com[0] - center[0]) < 0.5 * sx) and (abs(com[1] - center[1]) < 0.5 * sy)
    height = float(d.xpos[profile.trunk_body][2])
    dq = float(np.linalg.norm(qpos[:m.nq] - q0[:m.nq]))
    # 不用"偏好更高"这类项：会把腿蹬直、反而更不稳（实测把本来能站的 G1 整倒过）
    cost = (3.0 * com_off + 2.0 * foot_spread + 1.0 * dq
            + (0.0 if inside else 1.0))                   # 硬惩罚：COM 出支撑
    return cost, {"com_off": com_off, "foot_spread": foot_spread,
                  "inside": inside, "height": height}


def needs_tuning(profile) -> bool:
    """出厂位形是否已经静态可站（COM 在支撑内 + 双脚等高）。

    **只对站不住的模型整定**——对本来能站的模型动手会把它改坏（实测：
    把已能站立的 Unitree G1 整定成倒下）。这是"别修没坏的东西"。
    """
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(profile.path))
    d = mujoco.MjData(m)
    q = np.array(profile.standing_qpos[:m.nq], dtype=float)
    if len(q) < m.nq:
        q = np.array(m.qpos0, dtype=float)
    d.qpos[:] = q
    mujoco.mj_forward(m, d)
    _, info = _pose_cost(m, d, profile, q, q)
    return (not info["inside"]) or info["foot_spread"] > 0.02


def tune_standing_pose(profile, iters: int = 600, seed: int = 0,
                       verbose: bool = False) -> np.ndarray:
    """在出厂位形附近搜索静态可站立位形。返回 qpos（长度 = nq）。"""
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(profile.path))
    d = mujoco.MjData(m)
    q0 = np.array(profile.standing_qpos[:m.nq], dtype=float)
    if len(q0) < m.nq:
        q0 = np.array(m.qpos0, dtype=float)
        n = min(len(profile.standing_qpos), m.nq)
        q0[:n] = profile.standing_qpos[:n]

    # 可调关节：腿关节 + 腰（不动手臂/头，避免把手臂姿态也改乱）
    leg_joint_set = {j for js in profile.leg_joints for j in js}
    root = profile.leg_root
    adj = [j for j in range(m.njnt)
           if int(m.jnt_type[j]) in (3, 2) and (
               j in leg_joint_set
               or "waist" in (profile.joint_names[j] if j < len(profile.joint_names) else "").lower())]
    if not adj:
        return q0
    lo = np.array([m.jnt_range[j][0] for j in adj])
    hi = np.array([m.jnt_range[j][1] for j in adj])
    adr = np.array([m.jnt_qposadr[j] for j in adj])

    def set_pose(delta: np.ndarray) -> np.ndarray:
        q = q0.copy()
        q[adr] = np.clip(q0[adr] + delta, lo, hi)
        return q

    # 先落地对齐（否则高度项无意义）
    def land(q: np.ndarray) -> np.ndarray:
        q = q.copy()
        d.qpos[:] = q[:m.nq]
        mujoco.mj_forward(m, d)
        if profile.has_free_base:
            fj = next((j for j in range(m.njnt) if int(m.jnt_type[j]) == 0), -1)
            if fj >= 0:
                a = m.jnt_qposadr[fj]
                q[a + 3:a + 7] = [1.0, 0.0, 0.0, 0.0]
                d.qpos[:] = q[:m.nq]
                mujoco.mj_forward(m, d)
                fz = min(float(d.geom_xpos[g][2] - m.geom_rbound[g])
                         for f in profile.feet
                         for g in [g for g in range(m.ngeom) if m.geom_bodyid[g] == f]
                         or [0])
                q[a + 2] += 0.002 - fz
        return q

    rng = np.random.default_rng(seed)
    best = np.zeros(len(adj))
    qb = land(set_pose(best))
    cb, info = _pose_cost(m, d, profile, qb, q0)

    # 坐标下降 + 随机扰动
    step = 0.35
    for it in range(iters):
        if it % 100 == 99:
            step = max(step * 0.6, 0.03)
        cand = best + rng.normal(0, step, size=len(adj))
        if it % 3 == 0:                                  # 部分迭代只动一个关节（坐标下降）
            k = rng.integers(len(adj))
            cand = best.copy()
            cand[k] += rng.normal(0, step * 1.5)
        q = land(set_pose(cand))
        c, inf = _pose_cost(m, d, profile, q, q0)
        if c < cb:
            best, cb, info = cand, c, inf
    if verbose:
        print(f"    整定后: COM 偏移 {info['com_off']*1000:.1f}mm, 双脚高度差 "
              f"{info['foot_spread']*1000:.1f}mm, 支撑内={info['inside']}, 髋高 {info['height']:.3f}m")
    return land(set_pose(best))


def q0_default(profile) -> np.ndarray:
    import mujoco

    return np.array(mujoco.MjModel.from_xml_path(str(profile.path)).qpos0, dtype=float)


def load_or_tune_standing_pose(profile, iters: int = 600, verbose: bool = False) -> np.ndarray:
    """带缓存：同一个模型只整定一次（结果写进 configs/stand_poses.json）。"""
    key = f"{profile.name}:{Path(profile.path).name}"
    cache: dict = {}
    if CACHE_PATH.is_file():
        try:
            cache = json.loads(CACHE_PATH.read_text())
        except Exception:
            cache = {}
    if key in cache:
        q = np.array(cache[key], dtype=float)
        import mujoco

        m = mujoco.MjModel.from_xml_path(str(profile.path))
        if len(q) == m.nq:
            return q
    if not needs_tuning(profile):
        return profile.standing_qpos[:] if len(profile.standing_qpos) else q0_default(profile)
    q = tune_standing_pose(profile, iters=iters, verbose=verbose)
    cache[key] = np.asarray(q, dtype=float).tolist()
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False, indent=1))
    return q
