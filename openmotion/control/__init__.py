"""四代算法 + 十代行走控制器。

    from openmotion.control import walkers
    walkers.list_walkers()          # 十代清单
    w = walkers.make_walker("dcm", profile)
"""

from openmotion.control import walkers
from openmotion.control.corridor_guidance import (
    CorridorGuidanceConfig,
    CorridorGuidanceWrapper,
    compute_corridor_yaw_rate,
    wrap_angle_rad,
    yaw_from_quat_wxyz,
)

__all__ = [
    "walkers",
    "CorridorGuidanceConfig",
    "CorridorGuidanceWrapper",
    "compute_corridor_yaw_rate",
    "wrap_angle_rad",
    "yaw_from_quat_wxyz",
]
