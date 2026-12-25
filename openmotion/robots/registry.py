"""机器人注册表：OpenMotion 支持的平台目录（含来源与**许可证**）。

设计原则：机器人差异只体现在"描述 + 关节映射 + 执行器模型"三件事上，
算法代码一行不改。所以注册表记录的是**资产从哪来、能不能商用、当前支持到什么程度**。

⚠️ 许可证是硬约束：小公司要商用就必须避开 CC BY-NC 的资产（见 `license_ok`）。
本表数据均来自公开仓库/产品页核实（核实日期 2026-09，来源 URL 见 `source`）。
"""

from __future__ import annotations

from dataclasses import dataclass, field

__all__ = ["RobotEntry", "ROBOTS", "list_robots", "get_robot", "license_ok"]

# 许可类别：商用是否安全
_COMMERCIAL_OK = {"Apache-2.0", "MIT", "BSD-3-Clause", "BSD-3", "Apache 2.0"}


@dataclass(frozen=True)
class RobotEntry:
    key: str                      # 注册键（用于 make_env / 契约文件名）
    name: str                     # 显示名
    vendor: str
    kind: str                     # biped / quadruped / humanoid / humanoid_arm
    dof: int                      # 总自由度（含被动/手，若已知）
    mass_kg: float | None
    height_m: float | None
    model: str                    # 模型来源类型：local / menagerie / upstream
    source: str                   # 资产 URL 或本仓库路径
    license: str                  # 资产许可证
    status: str                   # ready / contract_ready / planned
    notes: str = ""
    tags: tuple[str, ...] = field(default_factory=tuple)


ROBOTS: dict[str, RobotEntry] = {
    # ---------------- 本仓库自带（可打印/自研） ----------------
    "microduck": RobotEntry(
        key="microduck", name="MicroDuck", vendor="Pollen Robotics / Hugging Face",
        kind="biped", dof=15, mass_kg=0.737, height_m=0.25,
        model="local", source="external/microduck_rl/.../scene_walk.xml",
        license="BSD-3-Clause（上游 microduck / microduck_rl）",
        status="ready",
        notes="25cm 双足鸭，15 个 XL330 舵机，50Hz；本仓库主载体，走路/踩球全跑通",
        tags=("教学首选", "小尺寸", "已验证"),
    ),
    "microduck_grip": RobotEntry(
        key="microduck_grip", name="MicroDuck-Grip", vendor="本项目（build123d 可打印件）",
        kind="biped", dof=20, mass_kg=0.908, height_m=0.25,
        model="local", source="microduck_tasks/assets/duck_grip/microduck_grip.xml",
        license="MIT（本项目）",
        status="ready",
        notes="鸭子 + 两只 3 舵机抓取手（真舵机 + 可打印壳），抓取实测夹持力 4-5N",
        tags=("教学", "抓取", "已验证"),
    ),
    # ---------------- MuJoCo Menagerie（模型质量高） ----------------
    "toddlerbot_2xc": RobotEntry(
        key="toddlerbot_2xc", name="ToddlerBot 2XC", vendor="Stanford / Menagerie",
        kind="humanoid", dof=44, mass_kg=None, height_m=None,
        model="menagerie", source="~/.cache/mujoco_menagerie/toddlerbot_2xc-*",
        license="MIT",
        status="contract_ready",
        notes="小型人形，30 个驱动关节（XC330/XC430）；契约已生成 configs/toddlerbot_2xc.yaml",
        tags=("人形", "可打印", "MIT"),
    ),
    "unitree_g1": RobotEntry(
        key="unitree_g1", name="Unitree G1", vendor="Unitree",
        kind="humanoid", dof=29, mass_kg=35.0, height_m=1.32,
        model="menagerie", source="mujoco_menagerie/unitree_g1",
        license="BSD-3-Clause",
        status="planned",
        notes="生态最全的人形：mjlab asset zoo 自带、MuJoCo Playground 有 ONNX 策略、"
              "unitree_rl_gym 有预训练权重；**建议作为人形档第一台接入**",
        tags=("人形", "生态最全", "有预训练权重"),
    ),
    "unitree_go1": RobotEntry(
        key="unitree_go1", name="Unitree Go1", vendor="Unitree",
        kind="quadruped", dof=12, mass_kg=12.0, height_m=0.4,
        model="menagerie", source="mujoco_menagerie/unitree_go1",
        license="BSD-3-Clause",
        status="planned",
        notes="四足基线：mjlab 与 MuJoCo Playground 都自带，适合做跨代际对比的对照组",
        tags=("四足", "基线"),
    ),
    "unitree_h1": RobotEntry(
        key="unitree_h1", name="Unitree H1", vendor="Unitree",
        kind="humanoid", dof=19, mass_kg=47.0, height_m=1.8,
        model="menagerie", source="mujoco_menagerie/unitree_h1",
        license="BSD-3-Clause",
        status="planned",
        notes="全尺寸人形；OmniH2O/H2O、HumanoidBench 使用 H1；HumanoidBench 核心为 MIT，Unitree 等资产按各自许可核查，不代表全部可分发（官方 LICENSE：https://github.com/carlosferrazza/humanoid-bench/blob/cb1189039151c8aadaaa987b442da54383c87fab/LICENSE）",
        tags=("人形", "全尺寸"),
    ),
    "booster_t1": RobotEntry(
        key="booster_t1", name="Booster T1", vendor="Booster Robotics",
        kind="humanoid", dof=23, mass_kg=None, height_m=1.18,
        model="menagerie", source="mujoco_menagerie/booster_t1",
        license="BSD-3-Clause",
        status="planned",
        notes="国产小型人形，官方有 Booster Gym（Isaac Gym + 部署链路）",
        tags=("人形", "国产"),
    ),
    "fourier_n1": RobotEntry(
        key="fourier_n1", name="Fourier N1", vendor="Fourier Intelligence",
        kind="humanoid", dof=23, mass_kg=None, height_m=1.3,
        model="menagerie", source="mujoco_menagerie/fourier_n1",
        license="BSD-3-Clause", status="planned",
        notes="国产人形，Menagerie 已收录", tags=("人形", "国产"),
    ),
    "berkeley_humanoid_lite": RobotEntry(
        key="berkeley_humanoid_lite", name="Berkeley Humanoid Lite", vendor="UC Berkeley",
        kind="humanoid", dof=12, mass_kg=None, height_m=None,
        model="menagerie", source="mujoco_menagerie/berkeley_humanoid_lite",
        license="BSD-3-Clause", status="planned",
        notes="全开源可打印人形（含 BOM 与制造文件），MuJoCo Playground 有 ONNX 策略",
        tags=("人形", "可打印", "全开源"),
    ),
    "pndbotics_adam_lite": RobotEntry(
        key="pndbotics_adam_lite", name="PNDbotics Adam Lite", vendor="PNDbotics",
        kind="humanoid", dof=25, mass_kg=None, height_m=1.3,
        model="menagerie", source="mujoco_menagerie/pndbotics_adam_lite",
        license="BSD-3-Clause", status="planned", notes="国产人形", tags=("人形", "国产"),
    ),
    # ---------------- 上游厂商资产（不在 Menagerie） ----------------
    "engineai_t800": RobotEntry(
        key="engineai_t800", name="T800", vendor="深圳众擎机器人 ENGINEAI",
        kind="humanoid", dof=29, mass_kg=80.0, height_m=1.73,
        model="upstream", source="github.com/engineai-robotics/engineai_robotics_description"
                                "（URDF）· engineai_robotics_native_sdk（模块化 MJCF + MuJoCo）",
        license="需按上游仓库许可确认（URDF/MJCF 仓未见明确 LICENSE 文件 → 商用前必须联系厂商）",
        status="planned",
        notes="2025-12-02 发布的全尺寸人形：25(基础)/29(Pro)/32(Max) 关节 + 7 DOF 灵巧手；"
              "峰值关节力矩 450N·m；官方有 Isaac Lab 2.3.2 的 RL 仓（tracking + AMP）与"
              "GMR 重定向配置；**不在 Menagerie / mjlab / GMR 上游**，需自行补资产并 PR 上游",
        tags=("人形", "全尺寸", "国产", "许可证待确认"),
    ),
    "engineai_pm01": RobotEntry(
        key="engineai_pm01", name="PM01", vendor="深圳众擎机器人 ENGINEAI",
        kind="humanoid", dof=23, mass_kg=None, height_m=1.38,
        model="upstream", source="github.com/engineai-robotics/engineai_robotics_description",
        license="同上（待确认）", status="planned",
        notes="众擎小型人形；GMR 上游已支持它的重定向配置（可作为 T800 的参考实现）",
        tags=("人形", "国产", "重定向已支持"),
    ),
    # ---------------- 明确标注风险（许可） ----------------
    "unitree_h1_omni": RobotEntry(
        key="unitree_h1_omni", name="H1 (OmniH2O/H2O 资产)", vendor="LeCAR Lab",
        kind="humanoid", dof=19, mass_kg=47.0, height_m=1.8,
        model="upstream", source="github.com/LeCAR-Lab/human2humanoid",
        license="CC BY-NC 4.0 —— **非商用**，商用项目请避开",
        status="reference_only",
        notes="遥操作/运动跟踪的经典实现，但许可证禁止商用；仅作算法参考",
        tags=("人形", "非商用", "仅参考"),
    ),
}


def list_robots(status: str | None = None, kind: str | None = None,
                commercial_only: bool = False) -> list[RobotEntry]:
    """列出机器人（可按状态/类型过滤，`commercial_only=True` 只留商用安全的）。"""
    out = []
    for r in ROBOTS.values():
        if status and r.status != status:
            continue
        if kind and r.kind != kind:
            continue
        if commercial_only and not license_ok(r):
            continue
        out.append(r)
    return sorted(out, key=lambda r: (r.status != "ready", r.kind, r.key))


def get_robot(key: str) -> RobotEntry:
    if key not in ROBOTS:
        raise KeyError(f"未注册的机器人 {key!r}；已有：{sorted(ROBOTS)}")
    return ROBOTS[key]


def license_ok(entry: RobotEntry) -> bool:
    """该机器人的资产是否可安全商用（保守判断：许可证里出现 NC/待确认 就返回 False）。"""
    lic = entry.license
    if any(tag in lic for tag in ("NC", "非商用", "待确认", "未见明确")):
        return False
    return any(ok in lic for ok in _COMMERCIAL_OK)
