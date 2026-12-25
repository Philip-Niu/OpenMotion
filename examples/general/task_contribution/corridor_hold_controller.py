"""Capability-declaring hold controller for the corridor task example.

This controller proves integration eligibility only: it consumes the declared
command and reports it, but it deliberately holds the nominal pose. Runtime
eligibility is not task success; a corridor run with this controller should
end without claiming target completion.

Load the task plugin first, then this controller plugin, or vice versa. Both
are independent explicit modules.
"""
from __future__ import annotations

import numpy as np

from openmotion.runtime import JointCommand, register_controller


class CorridorHoldController:
    capabilities = frozenset({"task_command"})
    task_command_fields = {"forward_target_m": "m"}

    def __init__(self):
        self.last_forward_target_m = None
        self.target_history = []

    def reset(self, robot) -> None:
        self.robot = robot
        self.target_history.clear()

    def act(self, observation) -> JointCommand:
        target = float(observation["task_command"]["forward_target_m"])
        self.last_forward_target_m = target
        self.target_history.append(target)
        return JointCommand(np.zeros_like(self.robot.home), self.robot.joint_names)


register_controller(
    "corridor_hold",
    CorridorHoldController,
    description="Evidence-only corridor command consumer; does not walk.",
    implementation="documentation_example",
)
