# Typed torque and velocity contributions

Run from `Source` using the current SDK source and its core dependencies. A previously built wheel must be rebuilt to include these APIs. No training, downloaded model or checkpoint is needed. Both fixtures share `shared_body.xml`; only their actuators differ. The zero-gravity floating hinge is a physical interface example, not a locomotion qualification.

```powershell
python -m openmotion plugin-check examples/general/typed_joint_actions/plugin.py --json
python -m openmotion --root examples/general/typed_joint_actions run examples/general/typed_joint_actions/torque_experiment.yaml --output NEW_TORQUE_RUN
python -m openmotion --root examples/general/typed_joint_actions run examples/general/typed_joint_actions/velocity_experiment.yaml --output NEW_VELOCITY_RUN
python -m openmotion bundle-export NEW_TORQUE_RUN --output NEW_TORQUE_BUNDLE
python -m openmotion bundle-check NEW_TORQUE_BUNDLE --json
python -m openmotion bundle-run NEW_TORQUE_BUNDLE --output NEW_TORQUE_REPLAY
python -m openmotion compare NEW_TORQUE_RUN NEW_TORQUE_REPLAY --output NEW_TORQUE_COMPARE --json
```

Use fresh output paths; repeat export/check/replay/compare for `NEW_VELOCITY_RUN`. Copy the entire example directory to contribute independently. A bundle retains the included XML and plugin; its replay does not need the original example directory. Use a separate process for CLI replay so contributor registration state is independent.

`JointAction("torque", values, joint_names)` means joint torque in N.m, not raw `ctrl`. The static unit-gain motor has gear 2: requested 0.4 N.m would require ctrl 0.2, but ctrlrange clips it to 0.1 (0.2 N.m equivalent target); native forcerange then caps the motor force at 0.05, yielding at most 0.1 N.m joint actuator torque. No external position PD is added.

`JointAction("velocity", values, joint_names)` means hinge velocity in rad/s, interpreted by a standard unit-gear MuJoCo velocity servo. Requested 0.4 rad/s is clipped to target 0.2 rad/s; the native actuator-force cap is separately enforced. A target is not the measured joint velocity or force.

The example requests 0.006 s control, retains 0.002 s physics, and performs three physics substeps per command. Reset initializes direct commands to zero. The same typed command mode is fixed for the whole session.

Each trace carries `action_values`, scalar `action_mode`/`action_unit`, `actuator_ctrl`, `control_target_after_limits`, `control_saturated`, `unclamped_joint_actuator_force_Nm`, actual `joint_actuator_force_Nm`, and `force_saturated`. The force values refer to the last evaluated MuJoCo physics stage. Control clipping and physical actuator-force clipping are distinct. Position traces retain their existing `action_offset_rad` representation.

The current typed path accepts floating-base, one-to-one hinge transmissions, static fixed-gain motors for torque and standard unit-gear velocity servos for velocity. Mixed actuators, activation dynamics, unsupported modes, wrong units, wrong joint interfaces and incompatible control periods are refused. A fully typed observation schema and a cross-backend/hardware protocol are not implemented by this example.

Actuators must be enabled in the compiled model. Typed commands reject `actuatorgravcomp` joint gravity compensation routed into actuator force, because it adds torque independently of the commanded motor/servo. These checks occur before reset or settling. Passive forces and contact forces are not included in the trace's `joint_actuator_force_Nm`.
