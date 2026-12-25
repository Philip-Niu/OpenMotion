# Plugin contracts

OpenMotion's composition boundary is **robot → controller → task → record**. Each boundary carries concrete dimensions, units and provenance; robot names or algorithm family names do not substitute for those declarations.

## Robot and session

`RobotSession` exposes a MuJoCo model/environment, actuator-ordered `joint_names`, joint home positions in radians, a simulation step `dt`, and `reset`, `observe`, `step` methods. The generic position-command bridge validates its deliberately narrow actuator contract. It does not silently handle arbitrary tendon transmissions, mixed actuators or unknown gains.

`JointCommand(offsets, joint_names)` contains position offsets from the session home in the named actuator order. Every offset must be finite. A controller that internally produces absolute targets converts them at this boundary; a torque- or gain-producing policy requires an explicitly documented execution adapter.

Model resolution is local and non-downloading. Record the source, actual path, model/checkpoint hashes, adaptation and asset-revision uncertainty. A scene compiled with local replacement mesh files must not be described as a verified upstream mesh revision unless that equality was established.

## Controller lifecycle

The minimal controller interface is:

```python
class Controller:
    def reset(self, robot):
        """Initialize controller history while preserving seeded simulator state."""

    def act(self, observation) -> JointCommand:
        """Return a finite command in the session's named joint order."""
```

Controllers that require a deployment profile also provide `configure_robot(robot)`. The intended sequence is:

1. Resolve the declared model and construct its required session class.
2. Configure the shared pose, sensor/actuator mapping and gains.
3. Apply task geometry, preserving the robot model contract; reconfigure if compilation replaced the model.
4. Reset the robot with the declared seed/noise.
5. Reset controller history without resetting physical state or simulation time.
6. Execute at the documented cadence, holding commands between inference times.

For matched comparisons, install the same body profile for all controllers in a cohort. A profile is part of the experiment, not a hidden advantage granted only to the learned policy.

## Lazy registration

```python
from openmotion.runtime import register_controller

def create_controller(**parameters):
    from my_package.controller import MyController
    return MyController(**parameters)

register_controller(
    "my_controller", create_controller,
    description="Concrete behavior and compatibility limits",
    implementation="my_package_controller",
)
```

Keys must be unique. Imports for optional implementations belong inside the factory. Registration makes a factory discoverable; it does not establish body compatibility or experimental success. Do not register a family label such as PPO merely to make a catalog entry appear executable.

`make_controller("kinematic_qp", ...)`, `make_controller("playground", robot_key=..., ...)` and `make_controller("agile", ...)` construct the actual corresponding classes. Playground is already registered by the runtime; its legacy explicit registration helper is only needed when declaring a separate custom key.

## Policy-specific execution adapters

Playground policies require their declared native robot XML, native position servos, sensor sites, default keyframe and joint order. The adapter resolves existing local mesh assets and records their hashes. It samples at 50 Hz, beginning at the reset epoch. The benchmark replaces the original native floor with the requested common task floor. Named-keyframe and startup differences from GUI callbacks are recorded in provenance; generic catalog model substitution is not an equivalent deployment.

AGILE requires the 29-DoF G1 contract and its packaged metadata/history state. The checkpoint controls 12 leg joints while the remaining joints retain exported home/gain values. For the validated execution path:

```python
from openmotion.runtime import make_controller
from openmotion.policies.agile import AgileRobotSession

controller = make_controller("agile", forward_speed=0.2)
robot = AgileRobotSession(controller.model_path(), dt=0.002, settle_time=0)
controller.configure_robot(robot)
observation = robot.reset(seed=10, joint_noise_std=0.005)
controller.reset(robot)
observation = robot.step(controller.act(observation))
```

This uses existing local assets only. The native AGILE XML is absent in this workspace; the adapter declares its compatible local G1 revision and callback bridge. It does not claim identical native geometry/inertia. A generic `RobotSession` is not silently upgraded by calling the controller factory. The benchmark's `--body-profile agile` selects the special session explicitly and must remain a separate cohort from Playground G1.

## Task and record

A task declares geometry/friction, coordinate convention, command, horizon, control/physics cadence, randomization and success/fall gates. Current terrain experiments use world +x motion and a dimensionless speed `v / sqrt(g H)`. Log the physical command and height as well as the coefficient.

Save a record for every requested execution. Keep `completed` with Boolean success distinct from explicit unavailability and adapter errors. Preserve seeds, all failure reasons, initial-state and compiled-model digests, controller provenance, trace path and trace hash. The matrix data contract defines aggregation boundaries and evidence-browser interpretation.
