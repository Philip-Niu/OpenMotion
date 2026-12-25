"""Physical torque/velocity examples: zero-gravity hinge response, not walking."""
import numpy as np
from openmotion.runtime import JointAction, register_controller
from openmotion.tasks import TaskSpec, TaskEvaluation, register_task


class TorqueController:
    action_mode = "torque"
    def __init__(self, torque_Nm=.4):
        self.target = float(torque_Nm)
        if not np.isfinite(self.target): raise ValueError("torque_Nm must be finite")
    def reset(self, robot): self.robot = robot
    def act(self, observation):
        return JointAction(self.action_mode, np.array([self.target]), self.robot.joint_names)


class VelocityController:
    action_mode = "velocity"
    def __init__(self, velocity_rad_s=.4):
        self.target = float(velocity_rad_s)
        if not np.isfinite(self.target): raise ValueError("velocity_rad_s must be finite")
    def reset(self, robot): self.robot = robot
    def act(self, observation):
        return JointAction(self.action_mode, np.array([self.target]), self.robot.joint_names)


class JointExcursion:
    def reset(self, robot, observation): self.start = float(observation['joint_pos'][0])
    def commands(self, observation, step): return None
    def monitor(self, observation, step): return None
    def finalize(self, robot, observation, *, terminal_reason, steps, horizon_steps):
        delta = float(observation['joint_pos'][0]) - self.start
        return TaskEvaluation(delta > .001, {'joint_excursion_rad': delta,
            'final_joint_velocity_rad_s': float(observation['joint_vel'][0])}, 'physical hinge response')


register_controller('typed_torque_demo', TorqueController,
    description='Constant physical joint torque fixture', action_mode='torque')
register_controller('typed_velocity_demo', VelocityController,
    description='Constant physical joint velocity fixture', action_mode='velocity')
register_task(TaskSpec('typed_joint_excursion', JointExcursion,
    'Measure positive joint excursion in the zero-gravity fixture'))
