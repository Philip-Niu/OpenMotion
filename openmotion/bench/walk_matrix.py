"""行走矩阵评测器：N 台机器人 × M 代算法，统一跑一遍并出表。

    python -m openmotion.bench.walk_matrix                     # 全跑
    python -m openmotion.bench.walk_matrix --robots go2,g1     # 指定机器人
    python -m openmotion.bench.walk_matrix --walkers stand,dcm # 指定代际
    python -m openmotion.bench.walk_matrix --json out.json     # 存结果

判据（`WalkMetrics.walked`）：不摔 + 水平位移 > 半个站高。
对"站立"这一代用 `stood`（不摔 + 倾角小）——它本来就不该位移。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

__all__ = ["ROBOT_CATALOG", "evaluate", "run_matrix", "format_table"]

CACHE = Path.home() / ".cache" / "mujoco_menagerie" / "models"
ROOT = Path(__file__).resolve().parents[2]


def _menagerie(name: str, scene: str = "scene.xml") -> str | None:
    hits = sorted(CACHE.glob(f"{name}-*"))
    if not hits:
        return None
    p = hits[-1] / scene
    return str(p) if p.is_file() else None


# 10 台机器人：覆盖 0.9kg 双足 → 51kg 全尺寸人形 → 12-15kg 四足
ROBOT_CATALOG: dict[str, str | None] = {
    # Same unhanded, floating-base walking scene as configs/microduck.yaml.
    # The gripper bench has no free joint and cannot measure locomotion.
    "microduck": str(ROOT / "external/microduck_rl/src/mjlab_microduck/robot/microduck/scene_walk.xml"),
    "toddlerbot": _menagerie("toddlerbot_2xc"),
    "berkeley_h": _menagerie("berkeley_humanoid"),
    "booster_t1": _menagerie("booster_t1"),
    "unitree_g1": _menagerie("unitree_g1"),
    "unitree_h1": _menagerie("unitree_h1"),
    "fourier_n1": _menagerie("fourier_n1"),
    "pnd_adam": _menagerie("pndbotics_adam_lite"),
    "unitree_go2": _menagerie("unitree_go2"),
    "unitree_go1": _menagerie("unitree_go1"),
    "unitree_a1": _menagerie("unitree_a1"),
    "robotis_op3": _menagerie("robotis_op3"),
}


@dataclass
class Cell:
    robot: str
    walker: str
    generation: int
    ok: bool
    metric: str = ""
    survived: float = 0.0
    distance: float = 0.0
    speed: float = 0.0
    max_tilt_deg: float = 0.0
    note: str = ""

    def as_row(self) -> str:
        mark = "✅" if self.ok else "❌"
        return (f"  {self.robot:14s} G{self.generation:<2d} {self.walker:9s} {mark} "
                f"{self.survived:5.2f}s {self.distance*100:6.1f}cm {self.speed:5.2f}m/s "
                f"倾斜{self.max_tilt_deg:5.1f}° {self.note}")


@dataclass
class MatrixResult:
    cells: list[Cell] = field(default_factory=list)

    def ok_count(self) -> int:
        return sum(1 for c in self.cells if c.ok)


def _balance_sign(profile, env_factory, duration: float) -> float:
    """自动整定踝策略反馈方向（不同机器人踝关节正方向不同）。取站得更稳的符号。"""
    best_sign, best_score = 1.0, -1e9
    for sign in (1.0, -1.0):
        try:
            env = env_factory()
            env.balance_sign = sign
            from openmotion.control import walkers

            w = walkers.make_walker("stand", env.profile)
            w.balance.sign = sign
            env.reset()
            w.reset(env)
            steps = int(duration / env.dt)
            for _ in range(steps):
                env.set_joint_target(w.act(env))
                env.step()
            mt = env.metrics()
            score = -mt.max_tilt - (1.0 if mt.fell else 0.0)
            if score > best_score:
                best_sign, best_score = sign, score
        except Exception:
            continue
    return best_sign


def evaluate(robot_key: str, path: str, walker_key: str, duration: float = 4.0,
             balance_sign: float | None = None, tune_stand: bool = True) -> Cell:
    """跑一个格子：机器人在某代算法下走 `duration` 秒。"""
    from openmotion.control import walkers
    from openmotion.robots.profile import profile_from_path
    from openmotion.sim import RobotEnv

    try:
        prof = profile_from_path(path, name=robot_key)
        if not prof.has_free_base:
            return Cell(robot=robot_key, walker=walker_key,
                        generation=walkers.WALKERS[walker_key].generation,
                        ok=False, metric="invalid",
                        note="fixed-base model; locomotion requires a free joint")
        env = RobotEnv(prof, tune_stand=tune_stand)
        w = walkers.make_walker(walker_key, env.profile)
        if balance_sign is not None:
            w.balance.sign = balance_sign
        env.reset()
        w.reset(env)
        steps = int(duration / env.dt)
        for _ in range(steps):
            env.set_joint_target(w.act(env))
            env.step()
        mt = env.metrics()
        gen = type(w).generation
        # 站立代际用"站住"判据，其余用"走起来"
        if walker_key == "stand":
            ok = (not mt.fell) and mt.max_tilt < 0.35
            metric = "站住" if ok else "倒"
        else:
            ok = mt.walked
            metric = "走" if ok else "倒"
        return Cell(robot=robot_key, walker=walker_key, generation=gen, ok=ok, metric=metric,
                    survived=round(mt.survived, 2), distance=round(mt.distance, 3),
                    speed=round(mt.speed, 3), max_tilt_deg=round(float(np.degrees(mt.max_tilt)), 1))
    except Exception as e:
        return Cell(robot=robot_key, walker=walker_key,
                    generation=walkers.WALKERS[walker_key].generation, ok=False,
                    note=f"err: {str(e)[:38]}")


def run_matrix(robots: list[str] | None = None, walkers_keys: list[str] | None = None,
               duration: float = 4.0, tune_stand: bool = True, verbose: bool = True) -> MatrixResult:
    from openmotion.control import walkers as W

    robots = robots or [k for k, v in ROBOT_CATALOG.items() if v and Path(v).is_file()]
    walkers_keys = walkers_keys or [k for k, _, _, _ in W.list_walkers()]
    res = MatrixResult()
    # 每台机器人先整定一次平衡方向，之后所有代际共用
    signs: dict[str, float] = {}
    for rk in robots:
        path = ROBOT_CATALOG.get(rk)
        if not path or not Path(path).is_file():
            if verbose:
                print(f"  {rk:14s} 缺模型，跳过")
            continue
        t0 = time.time()
        from openmotion.robots.profile import profile_from_path
        from openmotion.sim import RobotEnv

        prof = profile_from_path(path, name=rk)
        if prof.has_free_base:
            signs[rk] = _balance_sign(prof,
                                      lambda p=path, k=rk: RobotEnv(profile_from_path(p, name=k),
                                                                    tune_stand=tune_stand),
                                      duration=min(2.0, duration))
        else:
            # evaluate() reports an invalid cell for each requested walker.
            # Do not calibrate a clamped model or populate its stand-pose cache.
            signs[rk] = 1.0
        if verbose:
            print(f"\n【{rk}】平衡方向 {signs[rk]:+.0f}（整定耗时 {time.time()-t0:.1f}s）")
        for wk in walkers_keys:
            cell = evaluate(rk, path, wk, duration=duration,
                            balance_sign=signs[rk], tune_stand=tune_stand)
            res.cells.append(cell)
            if verbose:
                print(cell.as_row())
    return res


def format_table(res: MatrixResult, robots: list[str], walkers_keys: list[str]) -> str:
    """二维矩阵表（行=机器人，列=代际）。"""
    from openmotion.control import walkers as W

    gen_of = {k: W.WALKERS[k].generation for k in walkers_keys}
    lookup = {(c.robot, c.walker): c for c in res.cells}
    header = "机器人".ljust(14) + "".join(f"G{gen_of[k]:<3d}" for k in walkers_keys)
    lines = [header, "-" * len(header)]
    for rk in robots:
        row = rk.ljust(14)
        for wk in walkers_keys:
            c = lookup.get((rk, wk))
            row += ("✅  " if c and c.ok else "❌  ") if c else "·   "
        lines.append(row)
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="行走矩阵：N 机器人 × M 代算法")
    ap.add_argument("--robots", default=None, help="逗号分隔的机器人键")
    ap.add_argument("--walkers", default=None, help="逗号分隔的代际键")
    ap.add_argument("--duration", type=float, default=4.0)
    ap.add_argument("--json", default=None)
    ap.add_argument("--no-tune", action="store_true")
    args = ap.parse_args()
    from openmotion.control import walkers as W

    robots = args.robots.split(",") if args.robots else None
    wks = args.walkers.split(",") if args.walkers else [k for k, _, _, _ in W.list_walkers()]
    res = run_matrix(robots, wks, duration=args.duration, tune_stand=not args.no_tune)
    robots_used = robots or [k for k, v in ROBOT_CATALOG.items() if v and Path(v).is_file()]
    print("\n" + "=" * 70)
    print(format_table(res, robots_used, wks))
    print("=" * 70)
    print(f"通过 {res.ok_count()}/{len(res.cells)} 格")
    if args.json:
        Path(args.json).write_text(json.dumps([asdict(c) for c in res.cells],
                                              ensure_ascii=False, indent=1))
        print(f"结果已存 {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
