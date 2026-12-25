"""Small contributor integration fixture; this is not a locomotion policy."""
import numpy as np
from openmotion.runtime import JointCommand, register_controller
from openmotion.tasks import CommandField, TaskEvaluation, TaskSpec, register_task


class TargetController:
    capabilities = frozenset({"task_command"})
    task_command_fields = {"target_rad": "rad"}

    def reset(self, robot):
        self.robot = robot

    def act(self, observation):
        return JointCommand(np.array([observation["task_command"]["target_rad"]]),
                            self.robot.joint_names)


class JointExcursion:
    def reset(self, robot, observation):
        self.initial = float(observation["joint_pos"][0])

    def commands(self, observation, step):
        return {"target_rad": 0.1}

    def monitor(self, observation, step):
        return None

    def finalize(self, robot, observation, *, terminal_reason, steps, horizon_steps):
        excursion = abs(float(observation["joint_pos"][0]) - self.initial)
        return TaskEvaluation(excursion > 0.01, {"excursion_rad": excursion},
                              "joint excursion measured")


register_controller("contributor_target", TargetController,
                    description="Single-joint target fixture")
register_task(TaskSpec("contributor_excursion", JointExcursion,
                      "Measure physical single-joint response",
                      command_fields=(CommandField("target_rad", "rad"),),
                      required_capabilities=("task_command",)))
