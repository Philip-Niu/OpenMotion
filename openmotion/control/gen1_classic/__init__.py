"""第一代 · 经典模型法（1969-2010）：ZMP / 倒立摆 / 预观控制 / 捕获点。

这一代的核心思想：**把整台机器人压成一个质心倒立摆**，用解析式写出"脚该踩哪里、
质心该走什么轨迹"，再交给关节做逆运动学。它在平坦地面、已知地形上极其可靠，
至今仍是人形机器人安全兜底与步态规划的主力（ASIMO、HRP 系列、Atlas 的 DRC 时代）。

本模块是**纯 numpy 实现，不依赖任何仿真器**，可以直接在笔记本里跑：

| 文件 | 内容 | 代表文献 |
|---|---|---|
| `cart_table.py`  | 小车-桌子模型（ZMP 的最简载体） | Vukobratović 1969; Kajita 2003 |
| `lipm.py`        | 线性倒立摆：动力学、解析解、轨道能量、捕获点 | Kajita 2001; Pratt 2006 |
| `zmp_preview.py` | ZMP 预观控制（Kajita 2003 的经典算法） | Kajita et al., ICRA 2003 |
| `dcm.py`         | 发散分量/捕获点行走控制（步长-步时调节） | Englsberger 2011/2015; Takenaka 2009 |

**代际坐标**：这一代之后是 ② 优化法（QP-WBC、凸 MPC、OCS2）→ ③ 学习法（RL、sim2real）
→ ④ 数据驱动/重定向（模仿、VLA）。详见 `docs/00-算法代际主线.md`。
"""

from openmotion.control.gen1_classic.cart_table import CartTable
from openmotion.control.gen1_classic.dcm import DCMWalkingController, StepPlan
from openmotion.control.gen1_classic.lipm import LIPM, LIPMState
from openmotion.control.gen1_classic.zmp_preview import PreviewController

__all__ = ["CartTable", "DCMWalkingController", "StepPlan", "LIPM", "LIPMState", "PreviewController"]
