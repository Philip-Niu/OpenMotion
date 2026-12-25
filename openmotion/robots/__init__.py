"""机器人注册表：OpenMotion 支持的平台目录（含来源与许可证约束）。

核心主张：**换机器人只改契约，算法代码一行不改**。
从 25 cm / 0.8 kg 的 MicroDuck 到 173 cm / 80 kg 的 T800，跨度两个数量级，
所以"机器人描述 + 关节映射 + 执行器模型"必须做成注册表而不是硬编码。

    from openmotion.robots import list_robots, license_ok
    for r in list_robots(commercial_only=True):      # 商用安全清单
        print(r.name, r.kind, r.dof, r.license)
"""

from openmotion.robots.registry import ROBOTS, RobotEntry, get_robot, license_ok, list_robots

__all__ = ["ROBOTS", "RobotEntry", "get_robot", "license_ok", "list_robots"]
