"""第二代 · 优化法（2010-2020）：把"约束"显式写进优化问题。

第一代的 LIPM/ZMP 把机器人压成一个质点、假设脚不打滑、姿态不用管；
当机器人要跑、要跳、要在崎岖地面走、要手脚并用时，这些假设全破了。
第二代的做法是：**保留降阶模型，但把约束和目标写成一个优化问题**，每个控制周期解一次。

| 文件 | 内容 | 代表文献 |
|---|---|---|
| `srbd.py`         | 单刚体动力学（含机身姿态 + 多接触力） | Di Carlo 2018; Bledt 2018 |
| `convex_mpc.py`   | 单刚体凸 MPC（摩擦锥 + 接触时序 → QP） | Di Carlo et al., ICRA 2018 |
| `wbc.py`          | 全身 QP 控制（任务分层 + 接触约束） | Kanoun 2011; Sentis & Khatib 2005 |

**和第一代的接口关系**：两者都输出质心/接触力级的指令，再经同一套逆运动学下发关节。
所以可以在 `openmotion.bench` 里直接对同一台机器人做 A/B 对比。

**这一代的边界**（什么时候该换第三代）：
- 接触时序不能优化（凸的前提）→ 需要 MIQP（Drake/Atlas）或接触隐式（Posa）；
- 需要精确的动力学模型与地形 → 模型误差直接变成摔倒；
- 计算量随自由度/接触点数量爆炸 → 全身 NMPC 在小型机上跑不动。
"""

from openmotion.control.gen2_opt.convex_mpc import ConvexMPC, MPCResult
from openmotion.control.gen2_opt.srbd import SRBD, ContactSchedule
from openmotion.control.gen2_opt.wbc import (ContactConstraint, WBCSolution, WBCTask,
                                            WholeBodyQP, mujoco_dynamics)

__all__ = ["ConvexMPC", "MPCResult", "SRBD", "ContactSchedule", "WholeBodyQP", "WBCTask",
           "ContactConstraint", "WBCSolution", "mujoco_dynamics"]
