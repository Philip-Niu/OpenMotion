# Community SDK: contribute through the existing runner

Use this guide from the Source directory in an environment with OpenMotion's core dependencies installed. The implementation described here is MuJoCo. This is not a cross-simulator or hardware backend API. Core installation and the stand example have been qualified offline using a prepared wheelhouse; this does not include optional training, external benchmark stacks or every upstream checkpoint.

![Existing public interfaces](assets/community_contracts.svg)

## Choose a route

| Contribution | Existing entry point | Minimal source fixture |
|---|---|---|
| Body | `from openmotion.bodies import load_body_descriptor, validate_body_descriptor` | `examples/general/contributor_roundtrip/body.yaml`, `body.xml`; also `examples/general/body_contribution/motor_pd_example.yaml` |
| Controller | `from openmotion.runtime import JointCommand, JointAction, register_controller` | `examples/general/contributor_roundtrip/plugin.py`, TargetController |
| Executable task | `from openmotion.tasks import CommandField, TaskSpec, TaskEvaluation, register_task` | same plugin, JointExcursion; also `examples/general/task_contribution/corridor_task.py` |

The complete four-file fixture is in [contributor_roundtrip](../examples/general/contributor_roundtrip/README.md). It measures a physical hinge excursion in zero gravity, not walking quality. Copy it before adapting it. Its schema-2 experiment is dispatched through the existing `openmotion.experiments.run_experiment` public runner; no separate contributed runner is needed.

## Body route

`load_body_descriptor(path: str | Path) -> BodyDescriptor` reads YAML/JSON, hashes its bytes and resolves its declared MJCF. `validate_body_descriptor(data, *, base_dir=None, descriptor_sha256=None, resolve_model=True) -> BodyDescriptor` accepts a mapping or descriptor. Use schema `openmotion-body-v1` for the unchanged position interface, or `openmotion-body-v2` for an explicitly typed action; neither requires a Python body-registration call. Reference the descriptor in the schema-2 experiment's robot `body` field.

Declare model path, units, action type, transmission, base, ordered joints, reset keyframe and expected model properties. The fixture declares metres, radians, rad/s and seconds; joint-position offsets with motor-PD gains; one floating base; physics timestep 0.002 s. Supply model assets and their relative dependencies, licenses and provenance. Descriptor validation is not evidence of successful locomotion. Adding an entry to the robot catalog is a separate discoverability step; it does not make a descriptor executable or a body trainable.

## Controller route

Implement `reset(self, robot) -> None` and `act(self, observation: dict) -> JointCommand | JointAction`. Register with `register_controller(key, factory, *, description, implementation="native", action_mode="position-offset")`; factory parameters come from the experiment. Duplicate keys are rejected.

`JointCommand(offsets, joint_names)` contains finite position offsets from home, in exactly the body's joint order, in radians for hinge joints. It remains a position command. For direct physical commands use `JointAction("torque", values, joint_names)` in N.m or `JointAction("velocity", values, joint_names)` in rad/s, and register the matching `action_mode`. The session validates order and shape. An adapter with upstream absolute targets or different PD behavior must reproduce and document that callback rather than reinterpret offsets.

RobotSession observations include elapsed simulation time `t`, joint position/velocity, home-relative positions, base pose, projected gravity and foot data. `angular_velocity` uses the trunk frame in rad/s. `base_vel` measures the trunk **body origin** in world coordinates, and `linear_velocity_origin_body` expresses that same point's velocity in trunk coordinates. The existing `linear_velocity_body` signal measures the trunk **inertial center of mass** in trunk coordinates, as returned by MuJoCo's body-object velocity function. These linear velocities differ when a trunk with an offset inertial frame rotates. All use m/s. Base position is the trunk body origin in world metres; orientation is trunk-to-world quaternion (w,x,y,z). These are simulator-state signals; projected gravity is the world minus-z direction expressed in the trunk frame.

### Declare required observations

The schema-2 runner accepts an opt-in `required_observation_spec`. Each required field declares its exact name, numeric shape, unit, coordinate frame, measurement point, source and clock. `robot.observation_spec` describes the core session signals above. A mismatch fails before reset, settling, output creation or physical stepping; numeric shape and finiteness are then checked before every controller inference. The declared and available specs are stored in each run record. The adapter performs any intended transformation explicitly.

```python
from openmotion.observations import ObservationField, ObservationSpec

class Controller:
    required_observation_spec = ObservationSpec((
        ObservationField("base_vel", (3,), "m/s", "world",
                         "trunk_origin", "mujoco_state"),
    ))
    # Implement reset(robot) and act(observation) as above.
```

Joint fields additionally require exact ordered `joint_names`. The current joint signal spec covers all-hinge sessions; a mixed prismatic/hinge model needs an explicit per-unit adapter. Foot heuristics, image sensors, observation history and estimator privileges require their own declarations and are not inferred by this core signal spec. Existing controllers without the opt-in spec retain their input dictionary and execution behavior. Declare checkpoint/model hashes and additional information privileges in provenance.

`dt` is the control interval; the physics timestep can differ. Use the session's `physics_dt`, `physical_elapsed_s`, `clock_state()` and `assert_clock()` where applicable rather than wall time. The original fixture requests 0.005 s control from a native XML timestep of 0.002 s; its executed three substeps are each 0.005/3 s; do not infer elapsed physical time by multiplying steps without checking the clock contract.

If consuming task commands, declare `capabilities = frozenset({"task_command"})` and the actual `task_command_fields` unit mapping, as TargetController does. Read `observation["task_command"]`; avoid silently substituting a requested command for a consumed-command measurement.

External asynchronous controllers can preserve repeated simulator timestamps, preparation and first-delivery latency through the [ordered physical command journal](asynchronous_commands.md). Global event IDs retain causal order while the simulator is paused. The trace distinguishes a known preparation command from an actual task command, and evaluation measures tracking against the requested physical schedule.

External checkpoint owners must provide identity, hash and resource requirements. Existing `controller_resource_requirements(controller)` and `apply_controller_resources(controller, bindings=None, *, controller_id=None, require_bound=False, allow_extra=False)` in runtime.py implement resource validation/binding; follow their actual schema rather than placing private paths in configs. Bundle CLI bindings distinguish model, policy and resource keys. A package install does not distribute every checkpoint.

## Typed physical-action route

See the directly runnable [torque and velocity examples](../examples/general/typed_joint_actions/README.md). Both use the same shared floating hinge model, a real MuJoCo actuator and the existing schema-2 public runner. They require no training or third-party asset.

| Body action type / unit | Transmission | Controller registration mode | Execution |
|---|---|---|---|
| `joint-position-offset` / rad | `position-servo` or `motor-pd` | `position-offset` (legacy default) | Existing position target or explicitly declared PD |
| `joint-torque` / `N.m` | `direct-motor` | `torque` | Physical joint torque divided by compiled gear/gain; no added PD |
| `joint-velocity` / `rad/s` | `velocity-servo` | `velocity` | Standard unit-gear native velocity servo |

Body-v2 requires `action.unit`; incompatible type/transmission/unit combinations are rejected. The mode is fixed at construction. The initial typed action scope is floating-base one-to-one hinge joints with homogeneous static actuator kinds. Activation dynamics, mixed kinds and implicit velocity-on-motor conversion are unsupported. Position/motor-PD behavior and body-v1 declarations are preserved; sampled PD still updates at the control interval, not automatically at every physics substep.

Typed commands also require enabled actuators and reject joint gravity compensation routed through the actuator-force channel (`actuatorgravcomp`). Otherwise zero requested torque can produce nonzero joint actuator force, or disabled actuation can look like force clipping. Passive gravity compensation remains part of the model's passive forces; `joint_actuator_force_Nm` is actuator force, not total joint force.

The smallest physical contribution runs from the repository root are:

```powershell
python -m openmotion --root examples/general/typed_joint_actions run examples/general/typed_joint_actions/torque_experiment.yaml --output NEW_TORQUE_RUN
python -m openmotion --root examples/general/typed_joint_actions run examples/general/typed_joint_actions/velocity_experiment.yaml --output NEW_VELOCITY_RUN
```

Use fresh output paths. [The typed example README](../examples/general/typed_joint_actions/README.md) gives export/check/replay/compare commands and the expected control-versus-force limits; no downloaded checkpoint or training is required.

Before reset/settling or output creation, the runner checks each body/controller mode pair, declared required joint order or mapped policy joints, control-period divisibility, and resources. `required_joint_names` optionally declares an exact ordered interface; `control_dt` must be an integer multiple of the session interval. An optional controller `validate_compatibility(robot)` must be read-only. Controllers own any slower inference/sample-and-hold schedule; the runner still calls `act` at its control interval. The returned command is validated again before each physical step. Existing position task-command error rows keep their earlier behavior; typed task-command incompatibilities are also refused before physics.

Typed traces retain the physical mode/unit and distinguish requested action, written `actuator_ctrl`, `control_target_after_limits`/`control_saturated`, the static actuator model's unclamped joint force, actual `joint_actuator_force_Nm`, and `force_saturated`. Native force clipping is separate from control clipping; neither a velocity target nor ctrl converted to torque is a substitute for measured actuator force. Force telemetry comes from the last evaluated physics stage. Legacy position traces retain `action_offset_rad`; typed traces are validated during compare, bundle export and replay. Relocation binds the captured body-v2 declaration and resources rather than guessing command units.

## Task route

Use the executable `openmotion.tasks.TaskSpec`, not the similarly named frozen benchmark catalog declaration in `openmotion.bench.task_registry`.

`TaskSpec(task_id, factory, description, command_fields=(), required_capabilities=(), declared_parameters=(), contract_version=1)`; `register_task(spec) -> TaskRecord`. Command fields use `CommandField(name, unit, description="")`. Only declared parameters reach the factory. A command-bearing task must require `task_command`.

The lifecycle is `reset(robot, observation)`, optional `start(robot, observation)`, `commands(observation, step)`, `monitor(observation, step)`, and `finalize(robot, observation, *, terminal_reason, steps, horizon_steps)`. Commands return a mapping of finite values with exactly the declared field contract. Monitor returns `StepMonitor | None`; finalize returns `TaskEvaluation(success, metrics, reason="")` with finite JSON-compatible metrics. See tasks.py for validation and ordering; define units, reference frames and success thresholds explicitly. The hinge fixture omits optional start.

Runtime registration and protocol promotion are separate: a `protocol_only` catalog task is not executable merely because its specification exists. Plugins are trusted Python executed in the process, not a sandbox.

## Contribution acceptance

These are real commands, using the existing fixture. Run from Source; replace NEW_* with new output directories. The explicit root resolves the fixture's plugin and descriptor paths.

```powershell
python -m openmotion plugin-check examples/general/contributor_roundtrip/plugin.py --json
python -m openmotion --root examples/general/contributor_roundtrip run examples/general/contributor_roundtrip/experiment.yaml --output NEW_RUN
python -m openmotion bundle-export NEW_RUN --output NEW_BUNDLE
python -m openmotion bundle-check NEW_BUNDLE --json
python -m openmotion bundle-run NEW_BUNDLE --output NEW_REPLAY
python -m openmotion compare NEW_RUN NEW_REPLAY --output NEW_COMPARISON --json
```

Plugin-check confirms explicit loading, not physical competence; its current JSON lists registered controllers, so inspect task evidence in the run too. Bundle-check validates integrity and readiness for preflight, not execution success. Require both expected trials, provenance/identity, finite traces, task outcomes and reproducible replay. Use `tools/qualify_contributor_roundtrip.py` for the stronger relocated fixture/bundle qualification described in the fixture README. Include a physical failure case for a real task; do not count infrastructure errors as physical failures.

`bundle-run --help` exposes `--model ROBOT_ID=PATH`, `--policy ROBOT_ID=PATH`, `--resource KEY=PATH`, and required `--output`. Hash and license requirements still apply. Schema 2 does not accept every schema-1 option; in particular do not copy schema-1 native_keyframe reset settings into this fixture.

JointAction and body-v2 implement the physical modes above. ObservationSpec validates the core MuJoCo signal contract for schema-2 contributors; a general sensor/history schema and cross-backend conformance protocol remain extension work. Optional mjlab training and external benchmark stacks require their own dependencies, assets and qualification. No training is required to contribute the core fixture.

Verification records for the typed source route, real MuJoCo tests and relocated replay are retained under `quality/algorithm_execution_20261201` at the project root. These checks use the current source; they do not certify optional training stacks, every upstream policy, or a previously built wheel.

## Discover methods and measured executions

`openmotion methods --scope all` joins the editorial taxonomy, recent-method review and current scoped execution records. Use `--scope execution` for measured runs or `--id supermimic --json` to inspect one method across those views. Each execution cohort identifies its body, configuration, protocol and evidence anchors. `--evidence-root /data/OpenMotion` checks those anchors locally without starting a simulator. Runtime availability is a separate integration-doctor result.

See current execution evidence for reproduction commands and remaining capability milestones.
