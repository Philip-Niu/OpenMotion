"""机器人自动剖析：从任意 MJCF/URDF 里抽出"走路需要知道的一切"。

要让"10 台机器人用 10 种算法都走起来"，第一步是把机器人的差异**自动提取**成一份
统一描述，而不是给每台机器人手写配置。本模块从模型里自动找出：

- **足端**：叶子 body 中名字含 foot/ankle/sole/toe 的；
- **腿链**：从足端沿 parent 链上溯到躯干，记录 body 与 joint 索引；
- **腿执行器**：驱动腿关节的执行器；
- **站立位形**：优先用模型自带关键帧（名字含 stand/home/init），否则用 qpos0；
- **躯干 body**：浮动基所在的 body（freejoint 的 body）；
- **站立髋高**：由站立位形正运动学得到，用于设置 LIPM 的质心高度。

执行器类型也一并识别：位置伺服（position）还是力矩电机（motor）——
后者需要外层 PD 包装（见 `openmotion/sim/robot_env.py`）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

__all__ = ["LeggedProfile", "profile_from_model", "profile_from_path", "foot_contact_point"]

_FOOT_KEYS = ("foot", "ankle", "sole", "toe", "wheel")
_STAND_KEYS = ("stand", "home", "init", "default")


@dataclass
class LeggedProfile:
    """一台腿式机器人的"走路所需"统一描述。"""

    name: str
    path: str
    kind: str                          # biped / quadruped / humanoid
    n_legs: int
    total_mass: float
    trunk_body: int                    # 浮动基 body 索引
    feet: list[int]                    # 足端 body 索引
    leg_bodies: list[list[int]]        # 每条腿的 body 索引（髋 → 足）
    leg_joints: list[list[int]]        # 每条腿的关节索引
    leg_actuators: list[int]           # 腿执行器索引（顺序与 leg_joints 对应）
    joint_names: list[str] = field(default_factory=list)
    actuator_names: list[str] = field(default_factory=list)
    standing_qpos: np.ndarray = field(default_factory=lambda: np.zeros(0))
    stand_hip_height: float = 0.0
    actuator_kind: str = "position"    # position | motor
    has_free_base: bool = True
    leg_root: int = 0                  # 腿链的共同祖先（骨盆）
    source: str = ""

    def actuator_index(self, name: str) -> int:
        return self.actuator_names.index(name)

    def __repr__(self) -> str:  # pragma: no cover
        return (f"LeggedProfile({self.name}: {self.kind}, {self.n_legs} 腿, "
                f"{len(self.leg_actuators)} 腿执行器, m={self.total_mass:.2f}kg, "
                f"髋高={self.stand_hip_height:.3f}m, {self.actuator_kind})")


def resolve_scene(path: str | Path) -> Path:
    """优先选"位置伺服版"场景：Menagerie 很多模型同时给 scene.xml（力矩）与
    scene_pos.xml（位置伺服）。静态站立/运动学步态用力矩版会因增益难调而失败，
    有位置版就直接用（这也是这些模型的"开箱即用"入口）。"""
    p = Path(path)
    if p.name == "scene.xml":
        alt = p.with_name("scene_pos.xml")
        if alt.is_file():
            return alt
    return p


def profile_from_path(path: str | Path, name: str | None = None) -> LeggedProfile:
    import mujoco

    path = resolve_scene(path)
    m = mujoco.MjModel.from_xml_path(str(path))
    return profile_from_model(m, name=name or Path(path).stem, path=str(path))


def profile_from_model(m, name: str = "robot", path: str = "") -> LeggedProfile:
    """从已加载的 MjModel 抽取剖析信息。"""
    import mujoco

    def bname(i: int) -> str:
        return mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) or f"body{i}"

    def jname(i: int) -> str:
        return mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) or f"joint{i}"

    def aname(i: int) -> str:
        return mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or f"act{i}"

    # ---- 浮动基 ----
    trunk, has_free = 0, False
    for b in range(m.nbody):
        for j in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b]):
            if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                trunk, has_free = b, True
    if not has_free:      # 无浮动基（台架模型）→ 用最深的共同祖先
        trunk = 1 if m.nbody > 1 else 0

    # ---- 足端：叶子 body 里名字带 foot/ankle/sole/toe 的 ----
    children = {b: [] for b in range(m.nbody)}
    for b in range(1, m.nbody):
        children[m.body_parentid[b]].append(b)
    def looks_like_leg(b: int) -> bool:
        """父链里出现 thigh/calf/knee/shin/leg/hip → 这是一条腿的末端。
        四足模型（Unitree A1/Go2）的足端叫 FR_calf 之类，不带 foot 字样，只能靠结构判断。"""
        cur, depth = b, 0
        while cur != 0 and depth < 6:
            n = bname(cur).lower()
            if any(k in n for k in ("thigh", "calf", "knee", "shin", "leg", "hip")):
                return True
            cur, depth = m.body_parentid[cur], depth + 1
        return False

    contact_geoms = _contact_geom_ids(m)

    def has_contact_geom(b: int) -> bool:
        """Whether this terminal body owns geometry that can make contact."""
        return any(m.geom_bodyid[g] == b for g in contact_geoms)

    # Explicitly named feet remain valid for kinematic/visual-only models.  The
    # structural fallback is narrower: a mechanical transmission leaf below a
    # hip is not a foot unless it owns contact geometry.  ToddlerBot 2XC has
    # exactly this topology (two visual-only hip-yaw gear-drive leaves).
    feet = [b for b in range(m.nbody) if not children[b]
            and (any(k in bname(b).lower() for k in _FOOT_KEYS)
                 or (looks_like_leg(b) and has_contact_geom(b)))]
    if not feet:   # 退化：取所有叶子 body 里最靠下的两个/四个
        leaves = [b for b in range(m.nbody) if not children[b] and b != trunk]
        leaves.sort(key=lambda b: m.body_pos[b][2])
        feet = leaves[:2] if len(leaves) >= 2 else leaves

    # ---- 腿根：所有足端的最低共同祖先（骨盆），而不是浮动基 ----
    # 否则会把"腰"这类关节也算进腿链（Booster T1 实测踩过）
    def ancestors(b: int) -> list[int]:
        out = []
        while b != 0:
            out.append(b)
            b = m.body_parentid[b]
        out.append(0)
        return out

    if feet:
        common = set(ancestors(feet[0]))
        for f in feet[1:]:
            common &= set(ancestors(f))
        leg_root = max(common, key=lambda b: len(ancestors(b)))   # 最深的共同祖先
    else:
        leg_root = trunk

    # ---- 腿链：足端 → 腿根 ----
    leg_bodies, leg_joints = [], []
    for f in feet:
        chain, joints = [], []
        b = f
        while b != leg_root and b != 0:
            chain.append(b)
            for j in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b]):
                if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
                    joints.append(j)
            b = m.body_parentid[b]
        leg_bodies.append(list(reversed(chain)))
        leg_joints.append(list(reversed(joints)))

    # ---- 腿执行器 ----
    leg_joint_set = {j for js in leg_joints for j in js}
    leg_acts = [a for a in range(m.nu)
                if m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT
                and m.actuator_trnid[a, 0] in leg_joint_set]

    # ---- 执行器类型 ----
    kind = "position"
    if m.nu:
        n_pos = sum(1 for a in range(m.nu)
                    if m.actuator_biastype[a] == mujoco.mjtBias.mjBIAS_AFFINE
                    and abs(m.actuator_biasprm[a][1]) > 1e-9)
        kind = "position" if n_pos > m.nu / 2 else "motor"

    # ---- 站立位形 ----
    qpos = np.array(m.qpos0, dtype=float)
    keyframes = [(k, (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_KEY, k) or "").lower())
                 for k in range(m.nkey)]
    # Prefer a standing/home pose even if an all-zero INIT appears first in XML.
    # The previous first-match loop selected MicroDuck's INIT instead of STAND.
    for preferred in _STAND_KEYS:
        matches = [(name != preferred, k) for k, name in keyframes if preferred in name]
        if matches:
            _, k = min(matches)
            qpos = np.array(m.key_qpos[k], dtype=float)
            break

    # ---- 站立髋高（用站立位形做一次正运动学）----
    import mujoco as _mj

    d = _mj.MjData(m)
    d.qpos[:] = qpos[:m.nq]
    _mj.mj_forward(m, d)
    if feet:
        hip_z = float(np.mean([d.xpos[f][2] for f in feet]))
        hip_z = float(d.xpos[trunk][2] - hip_z)
    else:
        hip_z = 0.0

    n_legs = len(feet)
    # 类型判据用"腿的条数 + 有没有手臂链"，不再用执行器总数（鸭子 20 个执行器但是双足）
    has_arm = any(any(k in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "").lower()
                      for k in ("arm", "elbow", "shoulder", "wrist", "hand"))
                  for b in range(m.nbody))
    if n_legs >= 4:
        kind_str = "quadruped"
    elif has_arm and m.nbody > 20:
        kind_str = "humanoid"
    else:
        kind_str = "biped"
    return LeggedProfile(
        name=name, path=path, kind=kind_str, n_legs=n_legs,
        total_mass=float(m.body_mass.sum()), trunk_body=trunk, feet=feet,
        leg_bodies=leg_bodies, leg_joints=leg_joints, leg_actuators=leg_acts,
        joint_names=[jname(j) for j in range(m.njnt)],
        actuator_names=[aname(a) for a in range(m.nu)],
        standing_qpos=qpos, stand_hip_height=hip_z, actuator_kind=kind,
        has_free_base=has_free, leg_root=leg_root,
        source=path,
    )


def _contact_geom_ids(m) -> set[int]:
    """Collision masks and explicit pairs both enable MuJoCo contacts."""
    return ({g for g in range(m.ngeom)
             if int(m.geom_contype[g]) != 0 or int(m.geom_conaffinity[g]) != 0}
            | {int(g) for g in m.pair_geom1}
            | {int(g) for g in m.pair_geom2})


def foot_contact_point(m, d, body: int) -> np.ndarray:
    """足端 body 的**接触点**（世界系）：该 body 下所有几何体里最低的那个的底点。

    为什么不能用 body 原点：四足（Unitree Go2/Go1/A1）的"脚"是 `*_calf` body，
    它的原点是**膝盖**；用 body 原点做 IK 目标等于"把膝盖送到地面"，
    实测 IK 误差 41mm、机器人直接站不住。
    """
    import mujoco

    body_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == body]
    contact_geoms = _contact_geom_ids(m)
    collision_geoms = [g for g in body_geoms if g in contact_geoms]
    # visual mesh 可能比 sole 更低，但它不是地面接触点。若没有碰撞 geom，
    # 才回退到全部 geom，保留对纯可视运动学模型的兼容。
    candidates = collision_geoms or body_geoms
    best = None
    for g in candidates:
        R = d.geom_xmat[g].reshape(3, 3)
        c = d.geom_xpos[g]
        t = int(m.geom_type[g])
        if t == mujoco.mjtGeom.mjGEOM_SPHERE:
            bottom = c[2] - m.geom_size[g][0]
            xy = c[:2]
        elif t == mujoco.mjtGeom.mjGEOM_BOX:
            bottom = c[2] - float(np.sum(np.abs(R[2]) * m.geom_size[g]))
            xy = c[:2]
        elif t == mujoco.mjtGeom.mjGEOM_CAPSULE:
            # capsule 轴是局部 z；世界 z 方向支撑半径 = r + h*|Rzz|。
            bottom = c[2] - m.geom_size[g][0] - abs(R[2, 2]) * m.geom_size[g][1]
            xy = c[:2]
        elif t == mujoco.mjtGeom.mjGEOM_CYLINDER:
            # cylinder 的径向支撑为 r*sqrt(Rzx²+Rzy²)，轴向支撑为 h*|Rzz|。
            radial = m.geom_size[g][0] * float(np.hypot(R[2, 0], R[2, 1]))
            bottom = c[2] - radial - abs(R[2, 2]) * m.geom_size[g][1]
            xy = c[:2]
        elif t == mujoco.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[g]
            va, vn = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
            v = m.mesh_vert[va:va + vn].reshape(-1, 3) @ R.T + c
            i = int(np.argmin(v[:, 2]))
            bottom, xy = float(v[i, 2]), v[i, :2].copy()
        else:
            continue
        if best is None or bottom < best[2]:
            best = (float(xy[0]), float(xy[1]), bottom)
    if best is None:
        return d.xpos[body].copy()
    return np.array([best[0], best[1], best[2]])
