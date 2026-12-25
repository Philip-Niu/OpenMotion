"""统一仿真层：一套接口驱动任意 MJCF/URDF 机器人。

    from openmotion.robots import profile_from_path
    from openmotion.sim import RobotEnv

    prof = profile_from_path(".../scene.xml", name="go2")
    env = RobotEnv(prof); env.reset()
    env.set_joint_target(q_des); env.step()
"""

from openmotion.sim.robot_env import RobotEnv, WalkMetrics, auto_gains

__all__ = ["RobotEnv", "WalkMetrics", "auto_gains"]
