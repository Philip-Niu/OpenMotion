"""步态参数整定：用进化策略为每台机器人搜出"能走"的步态参数。

这是 G8（黑箱优化）那一代的实际用途——不建模型、不训网络，
直接在参数空间里搜索。参数空间（全部按机器人尺度归一，保证跨机器人可比）：

| 参数 | 范围 | 含义 |
|---|---|---|
| `period` | 0.35–1.3 s | 步态周期（步频的倒数） |
| `duty` | 0.5–0.9 | 支撑相占比（>0.5 才有双支撑） |
| `step_height` | 0.02–0.15 | 摆动腿抬升（× 腿长归一） |
| `forward_speed` | 0–0.5 | 前进速度（× 腿长/s 归一） |
| `k_vel` | 0–2 | 落点速度增益 |
| `kp_ankle` / `kp_hip` / `kd` | 0–2 / 0–1.5 / 0–0.6 | 平衡反馈增益 |
| `balance_sign` | ±1 | 反馈方向（不同机器人踝正方向不同） |

目标函数（越大越好）::

    score = 3·存活时长 + 8·位移 − 2·max(0, 倾斜−0.3) − 2·摔倒

算法：(1+λ) 进化策略——每代在当前最优附近采样 λ 个候选，保留最好的，
步长逐步收缩。简单、无需梯度、对不连续目标（摔/不摔）鲁棒。

结果缓存到 `configs/gait_params.json`，按 `机器人键` 索引，
所有代际（G1–G7）共享这套底座参数。
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

__all__ = ["PARAM_SPACE", "load_params", "save_params", "tune_robot", "score_run", "PARAMS_PATH"]

ROOT = Path(__file__).resolve().parents[2]
PARAMS_PATH = ROOT / "configs" / "gait_params.json"

# 参数名 → (下界, 上界, 是否归一化到腿长)
PARAM_SPACE: dict[str, tuple[float, float]] = {
    "period": (0.35, 1.30),
    "duty": (0.50, 0.90),
    "step_height_rel": (0.05, 0.60),     # × 腿长
    "speed_rel": (0.00, 1.20),           # × 腿长/周期
    "k_vel": (0.00, 2.00),
    "kp_ankle": (0.00, 2.00),
    "kp_hip": (0.00, 1.50),
    "kd": (0.00, 0.60),
    "balance_sign": (-1.0, 1.0),         # 取符号
    # ↓ 以下三项是"准静态步态 + 身体跟踪"的关键：必须与 period/duty 联合搜，
    #   单独调任何一个都会在"推不动"和"推飞"之间跳（实测）
    "k_body": (0.05, 1.20),              # 身体位置跟踪增益（推着身体走的力度）
    "lateral_shift_rel": (0.0, 0.45),    # 重心横移量（× 站宽）
    "static_mode": (0.0, 1.0),           # >0.5 = 准静态步态（先移重心再迈步）
}

DEFAULTS: dict[str, float] = {
    "period": 0.7, "duty": 0.65, "step_height_rel": 0.22, "speed_rel": 0.35,
    "k_vel": 0.8, "kp_ankle": 0.8, "kp_hip": 0.4, "kd": 0.15, "balance_sign": 1.0,
    "k_body": 0.4, "lateral_shift_rel": 0.22, "static_mode": 1.0,
}


def load_params(robot_key: str) -> dict:
    """读某机器人的整定参数（没有就返回默认）。"""
    if PARAMS_PATH.is_file():
        try:
            data = json.loads(PARAMS_PATH.read_text())
            if robot_key in data:
                p = dict(DEFAULTS)
                p.update(data[robot_key])
                return p
        except Exception:
            pass
    return dict(DEFAULTS)


def save_params(robot_key: str, params: dict, extra: dict | None = None) -> None:
    data = {}
    if PARAMS_PATH.is_file():
        try:
            data = json.loads(PARAMS_PATH.read_text())
        except Exception:
            data = {}
    data[robot_key] = {k: (float(v) if k != "balance_sign" else float(np.sign(v)))
                       for k, v in params.items()}
    if extra:
        data[f"{robot_key}__meta"] = extra
    PARAMS_PATH.parent.mkdir(parents=True, exist_ok=True)
    PARAMS_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=1))


def score_run(mt, stand_height: float, leg_len: float) -> float:
    """把一次评测转成分数（越大越好）。

    关键：用**直立状态下的**时长与位移。否则"摔出去很远"会拿高分
    （实测：Go2 摔倒翻滚 68cm 拿了 40 分，比稳稳走路还高）。
    """
    upright_dist = mt.upright_distance / max(leg_len, 1e-3)   # 按腿长归一
    tilt_pen = max(0.0, mt.max_tilt - 0.3)
    return (2.0 * mt.upright_time + 12.0 * upright_dist
            - 3.0 * tilt_pen - (2.0 if mt.fell else 0.0))


def _make_env(robot_key: str, path: str, tune_stand: bool):
    from openmotion.robots.profile import profile_from_path
    from openmotion.sim import RobotEnv

    prof = profile_from_path(path, name=robot_key)
    if not prof.has_free_base:
        raise ValueError("fixed-base model; locomotion tuning requires a free joint")
    return RobotEnv(prof, tune_stand=tune_stand), prof


def evaluate_params(robot_key: str, path: str, walker_key: str, params: dict,
                    duration: float = 3.0, tune_stand: bool = True) -> tuple[float, object, object]:
    """用一组参数跑一次，返回 (分数, 指标, 机器人剖析)。"""
    from openmotion.control import walkers

    env, prof = _make_env(robot_key, path, tune_stand)
    leg_len = max(prof.stand_hip_height, 0.05)
    kw = {
        "period": params["period"],
        "duty": params["duty"],
        "step_height": params["step_height_rel"] * leg_len,
        "forward_speed": params["speed_rel"] * leg_len / max(params["period"], 0.1),
        "k_vel": params["k_vel"],
        "kp_ankle": params["kp_ankle"],
        "kp_hip": params["kp_hip"],
        "kd": params["kd"],
        "balance_sign": np.sign(params["balance_sign"]) or 1.0,
        "k_body": params.get("k_body", 0.4),
        "lateral_shift_rel": params.get("lateral_shift_rel", 0.22),
        "static_mode": params.get("static_mode", 1.0) > 0.5,
    }
    w = walkers.make_walker(walker_key, env.profile, **kw)
    w.balance.sign = kw["balance_sign"]
    if hasattr(w, "k_vel"):
        w.k_vel = kw["k_vel"]
    env.reset()
    w.reset(env)
    for _ in range(int(duration / env.dt)):
        env.set_joint_target(w.act(env))
        env.step()
    mt = env.metrics()
    return score_run(mt, prof.stand_hip_height, leg_len), mt, prof


def tune_robot(robot_key: str, path: str, walker_key: str = "dcm",
               iters: int = 8, lam: int = 12, duration: float = 3.0,
               seed: int = 0, tune_stand: bool = True, verbose: bool = True,
               init: dict | None = None) -> dict:
    """(1+λ) 进化策略搜索。返回最优参数（并写缓存）。"""
    rng = np.random.default_rng(seed)
    names = list(PARAM_SPACE)
    lo = np.array([PARAM_SPACE[k][0] for k in names])
    hi = np.array([PARAM_SPACE[k][1] for k in names])
    base = dict(init or load_params(robot_key))

    def to_vec(p: dict) -> np.ndarray:
        return np.array([p.get(k, DEFAULTS[k]) for k in names], dtype=float)

    def to_params(v: np.ndarray) -> dict:
        v = np.clip(v, lo, hi)
        return {k: float(v[i]) for i, k in enumerate(names)}

    best_v = to_vec(base)
    t0 = time.time()
    best_score, mt, prof = evaluate_params(robot_key, path, walker_key,
                                           to_params(best_v), duration, tune_stand)
    if verbose:
        print(f"  [{robot_key}/{walker_key}] 初始分数 {best_score:6.2f} "
              f"({mt.survived:.2f}s, {mt.distance*100:.1f}cm, 倾斜{np.degrees(mt.max_tilt):.0f}°)",
              flush=True)
    sigma = 0.25 * (hi - lo)
    n_eval = 1
    for it in range(iters):
        improved = False
        cands = best_v + rng.normal(0, 1, size=(lam, len(names))) * sigma
        cands = np.clip(cands, lo, hi)
        for c in cands:
            try:
                s, m, _ = evaluate_params(robot_key, path, walker_key, to_params(c),
                                          duration, tune_stand)
            except Exception:
                continue
            n_eval += 1
            if s > best_score:
                best_v, best_score, mt, improved = c, s, m, True
        sigma *= 0.75 if improved else 0.6
        if verbose:
            print(f"    iter {it+1}/{iters}: 分数 {best_score:6.2f} "
                  f"({mt.survived:.2f}s, {mt.distance*100:5.1f}cm, "
                  f"倾斜{np.degrees(mt.max_tilt):4.0f}°) σ={sigma.mean():.3f} "
                  f"{'↑' if improved else ''}", flush=True)
        if mt.survived >= duration - 1e-6 and mt.distance > 0.1 and mt.max_tilt < 0.35:
            break                                   # 已经稳定走起来，早停
    best = to_params(best_v)
    save_params(robot_key, best, extra={"walker": walker_key, "score": round(best_score, 2),
                                        "evals": n_eval, "seconds": round(time.time() - t0, 1)})
    if verbose:
        print(f"  [{robot_key}] 完成：{n_eval} 次评估 / {time.time()-t0:.0f}s，"
              f"分数 {best_score:.2f}，参数已缓存", flush=True)
    return best


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description="步态参数整定（G8 黑箱优化）")
    ap.add_argument("--robot", required=True)
    ap.add_argument("--walker", default="dcm")
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--lam", type=int, default=12)
    ap.add_argument("--duration", type=float, default=3.0)
    args = ap.parse_args()
    from openmotion.bench.walk_matrix import ROBOT_CATALOG

    path = ROBOT_CATALOG.get(args.robot)
    if not path or not Path(path).is_file():
        print(f"未知机器人 {args.robot}；可选 {[k for k, v in ROBOT_CATALOG.items() if v]}")
        return 2
    tune_robot(args.robot, path, args.walker, args.iters, args.lam, args.duration)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
